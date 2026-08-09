"""Vision-only Qwen3.5 encoder with packed, shape-bucketed media batches."""

from __future__ import annotations

import logging
import os
from collections import OrderedDict, defaultdict
from types import SimpleNamespace
from typing import Any, ClassVar

import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F

from ..config import EncoderConfig, _is_immutable_revision
from ..media import MediaInput, VideoFrames
from .base import BaseEncoder

logger = logging.getLogger(__name__)


class _UniformSDPAAttention(nn.Module):
    """Vectorize Qwen's per-sample SDPA loop for equal-length packed inputs."""

    def __init__(self, inner: nn.Module) -> None:
        super().__init__()
        self.inner = inner

    @staticmethod
    def _rotate_half(value: torch.Tensor) -> torch.Tensor:
        first, second = value.chunk(2, dim=-1)
        return torch.cat((-second, first), dim=-1)

    @classmethod
    def _apply_rotary(
        cls,
        query: torch.Tensor,
        key: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        query_dtype, key_dtype = query.dtype, key.dtype
        query, key = query.float(), key.float()
        cos, sin = cos.unsqueeze(-2).float(), sin.unsqueeze(-2).float()
        query = (query * cos) + (cls._rotate_half(query) * sin)
        key = (key * cos) + (cls._rotate_half(key) * sin)
        return query.to(query_dtype), key.to(key_dtype)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        uniform_seqlen: int | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        if uniform_seqlen is None or hidden_states.shape[0] % uniform_seqlen:
            return self.inner(
                hidden_states,
                cu_seqlens=cu_seqlens,
                position_embeddings=position_embeddings,
                **kwargs,
            )

        seq_length = hidden_states.shape[0]
        batch_size = seq_length // uniform_seqlen
        qkv = (
            self.inner.qkv(hidden_states)
            .reshape(seq_length, 3, self.inner.num_heads, -1)
            .permute(1, 0, 2, 3)
        )
        query, key, value = qkv.unbind(0)
        if position_embeddings is None:
            raise ValueError("Qwen vision attention requires position embeddings")
        query, key = self._apply_rotary(query, key, *position_embeddings)

        def batched(value: torch.Tensor) -> torch.Tensor:
            return value.reshape(
                batch_size,
                uniform_seqlen,
                self.inner.num_heads,
                -1,
            ).transpose(1, 2)

        output = F.scaled_dot_product_attention(
            batched(query),
            batched(key),
            batched(value),
            dropout_p=0.0,
            is_causal=False,
            scale=self.inner.scaling,
        )
        output = output.transpose(1, 2).reshape(seq_length, -1).contiguous()
        return self.inner.proj(output)


def _video_tensor(video: VideoFrames) -> torch.Tensor:
    if len(video) == 0:
        raise ValueError("Cannot encode an empty or closed VideoFrames clip")
    return video._as_tensor()


def _pin_if_cuda(value: torch.Tensor, device: torch.device) -> torch.Tensor:
    if device.type == "cuda" and value.device.type == "cpu" and not value.is_pinned():
        return value.pin_memory()
    return value


def _bucket_patches(
    pixel_values: torch.Tensor,
    grid_thw: torch.Tensor,
    device: torch.device,
) -> list[SimpleNamespace]:
    """Group packed patches by spatial grid for vectorized frame attention."""
    buckets: dict[
        tuple[int, int],
        list[tuple[int, torch.Tensor, torch.Tensor, int, int]],
    ] = defaultdict(list)
    offset = 0
    for index, grid in enumerate(grid_thw):
        temporal, height, width = (int(value) for value in grid.tolist())
        sample_length = temporal * height * width
        buckets[(height, width)].append(
            (
                index,
                pixel_values[offset : offset + sample_length],
                grid,
                sample_length,
                temporal,
            )
        )
        offset += sample_length
    if offset != pixel_values.shape[0]:
        raise ValueError(
            f"Packed patch count mismatch: grids describe {offset}, "
            f"got {pixel_values.shape[0]}"
        )

    groups: list[SimpleNamespace] = []
    for (height, width), items in buckets.items():
        patches = (
            items[0][1] if len(items) == 1 else torch.cat([item[1] for item in items])
        )
        grids = torch.stack([item[2] for item in items])
        groups.append(
            SimpleNamespace(
                indices=[item[0] for item in items],
                pixel_values=_pin_if_cuda(patches.contiguous(), device),
                grid_thw=_pin_if_cuda(grids.contiguous(), device),
                attention_seqlen=height * width,
                sample_lengths=[item[3] for item in items],
                metadata_key=(
                    items[0][4],
                    height,
                    width,
                    len(items),
                ),
            )
        )
    return groups


class Qwen35Encoder(BaseEncoder):
    """Pooled Qwen3.5 vision embeddings for images and sampled videos.

    Only the 100.6M-parameter vision tower is loaded. Inputs retain Qwen's
    aspect-ratio-aware resizing, then equal spatial grids are bucketed so SDPA
    processes all temporal patch-frames in one real batch.
    """

    def __init__(
        self,
        config: EncoderConfig,
        device: str = "cuda",
        dtype: torch.dtype = torch.float16,
        compile_model: bool = False,
        cache_dir: str | os.PathLike[str] | None = None,
        force_download: bool = False,
        local_files_only: bool = False,
        token: str | bool | None = None,
    ) -> None:
        super().__init__(config)

        if config.pooling != "mean":
            raise ValueError("Qwen3.5 encoder requires pooling='mean'")
        if not _is_immutable_revision(config.revision):
            raise ValueError(
                "Qwen3.5 encoders require an immutable 40-hex model revision"
            )

        from transformers import (
            AutoImageProcessor,
            AutoVideoProcessor,
            Qwen3_5Config,
            Qwen3_5VisionModel,
        )
        from transformers.vision_utils import (
            get_vision_bilinear_indices_and_weights,
            get_vision_cu_seqlens,
            get_vision_position_ids,
        )

        self.model_id = config.model_id
        self.embed_dim = config.embed_dim
        self.num_tokens = config.num_tokens
        self.device = device
        self._device = torch.device(device)
        self._dtype = dtype if self._device.type != "cpu" else torch.float32
        self._resolution = config.resolution
        self._frames = config.frames_per_clip
        revision = config.revision or None
        code_revision = config.code_revision or revision

        self.image_processor = AutoImageProcessor.from_pretrained(
            config.model_id,
            revision=revision,
            trust_remote_code=config.trust_remote_code,
            code_revision=code_revision,
            backend="torchvision",
            cache_dir=cache_dir,
            force_download=force_download,
            local_files_only=local_files_only,
            token=token,
        )
        self.video_processor = AutoVideoProcessor.from_pretrained(
            config.model_id,
            revision=revision,
            trust_remote_code=config.trust_remote_code,
            code_revision=code_revision,
            cache_dir=cache_dir,
            force_download=force_download,
            local_files_only=local_files_only,
            token=token,
        )

        vision_config = Qwen3_5Config.from_pretrained(
            config.model_id,
            revision=revision,
            trust_remote_code=config.trust_remote_code,
            code_revision=code_revision,
            cache_dir=cache_dir,
            force_download=force_download,
            local_files_only=local_files_only,
            token=token,
        ).vision_config
        vision_config._attn_implementation = "sdpa"
        self._num_grid_per_side = int(vision_config.num_position_embeddings**0.5)
        self._spatial_merge_size = vision_config.spatial_merge_size
        self._metadata_helpers = (
            get_vision_bilinear_indices_and_weights,
            get_vision_position_ids,
            get_vision_cu_seqlens,
        )
        self._metadata_cache: OrderedDict[
            tuple[int, int, int, int],
            dict[str, torch.Tensor],
        ] = OrderedDict()

        class VisionOnlyModel(Qwen3_5VisionModel):
            _keys_to_ignore_on_load_unexpected: ClassVar[list[str]] = [
                r"^model\.language_model\.",
                r"^mtp\.",
            ]

        eager_model = (
            VisionOnlyModel.from_pretrained(
                config.model_id,
                revision=revision,
                config=vision_config,
                trust_remote_code=config.trust_remote_code,
                code_revision=code_revision,
                dtype=self._dtype,
                key_mapping={r"^model\.visual\.": ""},
                cache_dir=cache_dir,
                force_download=force_download,
                local_files_only=local_files_only,
                token=token,
            )
            .to(self._device)
            .eval()
        )
        for block in eager_model.blocks:
            block.attn = _UniformSDPAAttention(block.attn)

        self.model: nn.Module = eager_model
        self._compiled = False
        if compile_model:
            try:
                logger.info("Compiling Qwen3.5 vision tower...")
                self.model = torch.compile(
                    eager_model,
                    dynamic=True,
                    mode="reduce-overhead",
                )
                self._warmup()
                self._compiled = True
            except Exception as exc:
                logger.warning("torch.compile failed, retrying eager: %s", exc)
                self.model = eager_model
                self._warmup()
        else:
            self._warmup()

    def _warmup(self) -> None:
        image = Image.new("RGB", (self._resolution, self._resolution))
        media: list[MediaInput]
        clip: VideoFrames | None = None
        if self._frames > 1:
            clip = VideoFrames([image.copy() for _ in range(self._frames)])
            media = [clip]
        else:
            media = [image]
        try:
            self.encode_batch(media)
            if self._device.type == "cuda":
                torch.cuda.synchronize(self._device)
        finally:
            if clip is not None:
                clip.close()
            image.close()

    def preprocess(self, media: list[MediaInput]) -> dict[str, object]:
        if not media:
            raise ValueError("Cannot encode an empty batch")
        are_images = [isinstance(item, Image.Image) for item in media]
        if all(are_images):
            target_pixels = self._resolution * self._resolution
            inputs = self.image_processor(
                media,
                size={"shortest_edge": target_pixels, "longest_edge": target_pixels},
                do_convert_rgb=False,
                device=str(self._device),
                return_tensors="pt",
            )
            pixel_values = inputs["pixel_values"]
            grid_thw = inputs["image_grid_thw"]
        elif not any(are_images) and all(
            isinstance(item, VideoFrames) for item in media
        ):
            videos = [_video_tensor(item) for item in media]
            target_volume = self._resolution * self._resolution * len(videos[0])
            if any(video.shape[0] != videos[0].shape[0] for video in videos):
                raise ValueError("A Qwen video batch must have one temporal length")
            inputs = self.video_processor(
                videos,
                size={"shortest_edge": target_volume, "longest_edge": target_volume},
                do_sample_frames=False,
                do_convert_rgb=False,
                device=str(self._device),
                return_tensors="pt",
            )
            pixel_values = inputs["pixel_values_videos"]
            grid_thw = inputs["video_grid_thw"]
        else:
            raise ValueError("A Qwen batch cannot mix still images and videos")

        return {
            "batch_size": len(media),
            "groups": _bucket_patches(pixel_values, grid_thw, self._device),
        }

    def _vision_metadata(
        self,
        key: tuple[int, int, int, int],
        grid_thw: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        cached = self._metadata_cache.get(key)
        if cached is not None:
            self._metadata_cache.move_to_end(key)
            return cached

        bilinear, positions, cumulative = self._metadata_helpers
        bilinear_indices, bilinear_weights = bilinear(
            grid_thw,
            self._num_grid_per_side,
            self._spatial_merge_size,
        )
        metadata = {
            "bilinear_indices": bilinear_indices,
            "bilinear_weights": bilinear_weights,
            "position_ids": positions(grid_thw, self._spatial_merge_size),
            "cu_seqlens": cumulative(grid_thw),
        }
        self._metadata_cache[key] = metadata
        if len(self._metadata_cache) > 32:
            self._metadata_cache.popitem(last=False)
        return metadata

    @torch.inference_mode()
    def encode_preprocessed(self, inputs: dict[str, object]) -> torch.Tensor:
        batch_size = int(inputs["batch_size"])
        result = torch.empty((batch_size, 1, self.embed_dim), dtype=torch.float16)
        groups = inputs["groups"]
        if not isinstance(groups, list):
            raise TypeError("Qwen preprocessed groups must be a list")

        for group in groups:
            pixel_values = group.pixel_values.to(
                device=self._device,
                dtype=self._dtype,
                non_blocking=True,
            )
            grid_thw = group.grid_thw.to(device=self._device, non_blocking=True)
            metadata = self._vision_metadata(group.metadata_key, grid_thw)
            output = self.model(
                pixel_values,
                grid_thw=grid_thw,
                uniform_seqlen=group.attention_seqlen,
                return_dict=True,
                **metadata,
            ).pooler_output
            merged_lengths = [length // 4 for length in group.sample_lengths]
            if len(set(merged_lengths)) == 1:
                pooled = output.reshape(
                    len(group.indices), merged_lengths[0], self.embed_dim
                ).mean(dim=1, keepdim=True)
            else:
                pooled = torch.stack(
                    [tokens.mean(dim=0) for tokens in output.split(merged_lengths)]
                ).unsqueeze(1)
            result[group.indices] = pooled.to(device="cpu", dtype=torch.float16)
        return self._finalize_embeddings(result, batch_size)

    @torch.inference_mode()
    def encode_batch(self, media: list[MediaInput]) -> torch.Tensor:
        return self.encode_preprocessed(self.preprocess(media))
