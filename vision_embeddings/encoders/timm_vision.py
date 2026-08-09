"""Pinned timm vision backbones exposed through the encoder contract."""

from __future__ import annotations

import logging
import os
from collections.abc import Mapping
from typing import Any

import torch
from PIL import Image

from ..config import EncoderConfig, _is_immutable_revision
from ..media import MediaInput, VideoFrames
from .base import BaseEncoder

logger = logging.getLogger(__name__)


def _require_images(media: list[MediaInput]) -> list[Image.Image]:
    images: list[Image.Image] = []
    for index, item in enumerate(media):
        if isinstance(item, VideoFrames):
            raise TypeError(
                "TimmVisionEncoder accepts still images only; "
                f"received VideoFrames at batch index {index}"
            )
        if not isinstance(item, Image.Image):
            raise TypeError(
                "TimmVisionEncoder accepts PIL images only; "
                f"received {type(item).__name__} at batch index {index}"
            )
        images.append(item)
    return images


def _extract_timm_features(output: Any) -> torch.Tensor:
    """Convert common timm feature layouts to ``[batch, tokens, dim]``."""
    features: object = output
    if isinstance(output, Mapping):
        for key in (
            "x_norm_patchtokens",
            "last_hidden_state",
            "features",
            "x_prenorm",
        ):
            value = output.get(key)
            if isinstance(value, torch.Tensor):
                features = value
                break
        else:
            features = next(
                (value for value in output.values() if isinstance(value, torch.Tensor)),
                output,
            )
    elif isinstance(output, (tuple, list)) and output:
        features = output[0]

    if not isinstance(features, torch.Tensor):
        raise TypeError(f"Cannot extract timm features from {type(output).__name__}")
    if features.ndim == 4:
        features = features.flatten(2).transpose(1, 2)
    elif features.ndim == 2:
        features = features.unsqueeze(1)
    if features.ndim != 3:
        raise ValueError(
            "timm features must have shape [batch, tokens, dim] or [batch, dim, h, w], "
            f"got {tuple(features.shape)}"
        )
    return features


class TimmVisionEncoder(BaseEncoder):
    """Load a pinned vision-only timm checkpoint without a text tower."""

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

        try:
            import timm
            from timm.data import create_transform, resolve_model_data_config
        except ImportError as exc:
            raise ImportError(
                "TimmVisionEncoder requires `pip install 'vision-embeddings[timm]'`"
            ) from exc
        from huggingface_hub import hf_hub_download

        if not config.hub_name:
            raise ValueError("A timm encoder requires hub_name")
        if not _is_immutable_revision(config.revision):
            raise ValueError(
                "A timm encoder requires an immutable 40-hex model revision"
            )

        self.model_id = config.model_id
        self.embed_dim = config.embed_dim
        self.num_tokens = config.num_tokens
        self.device = device
        self._device = torch.device(device)
        if self._device.type == "cuda" and self._device.index is None:
            self._device = torch.device("cuda", torch.cuda.current_device())
        self._dtype = dtype if self._device.type == "cuda" else torch.float32
        self._normalize = config.normalize

        checkpoint = hf_hub_download(
            config.model_id,
            "model.safetensors",
            revision=config.revision,
            cache_dir=cache_dir,
            force_download=force_download,
            local_files_only=local_files_only,
            token=token,
        )
        model = timm.create_model(
            config.hub_name,
            pretrained=False,
            checkpoint_path=checkpoint,
            num_classes=0,
        )
        data_config = resolve_model_data_config(model)
        self.transform = create_transform(**data_config, is_training=False)
        self.model = (
            model.to(device=self._device, dtype=self._dtype)
            .to(memory_format=torch.channels_last)
            .eval()
        )
        eager_forward = self.model.forward_features
        self._forward = eager_forward
        self._compiled = False
        if compile_model:
            try:
                self._forward = torch.compile(eager_forward, dynamic=True)
                self._warmup(config.resolution)
                self._compiled = True
            except Exception as exc:
                logger.warning("torch.compile failed, using eager timm model: %s", exc)
                self._forward = eager_forward
                self._warmup(config.resolution)
        else:
            self._warmup(config.resolution)

    def _warmup(self, resolution: int) -> None:
        image = Image.new("RGB", (resolution, resolution))
        try:
            self.encode_batch([image])
            if self._device.type == "cuda":
                torch.cuda.synchronize(self._device)
        finally:
            image.close()

    def preprocess(self, media: list[MediaInput]) -> torch.Tensor:
        images = _require_images(media)
        if not images:
            raise ValueError("Cannot encode an empty batch")
        first = self.transform(images[0])
        batch = torch.empty(
            (len(images), *first.shape),
            dtype=first.dtype,
            device="cpu",
            pin_memory=self._device.type == "cuda",
            memory_format=torch.channels_last,
        )
        batch[0].copy_(first)
        for index, image in enumerate(images[1:], start=1):
            transformed = self.transform(image)
            if transformed.shape != first.shape or transformed.dtype != first.dtype:
                raise ValueError("timm transform returned an inconsistent batch shape")
            batch[index].copy_(transformed)
        return batch

    @torch.inference_mode()
    def encode_preprocessed(self, batch: torch.Tensor) -> torch.Tensor:
        if batch.device != self._device or batch.dtype != self._dtype:
            batch = batch.to(self._device, dtype=self._dtype, non_blocking=True)
        features = _extract_timm_features(self._forward(batch))
        if self._normalize:
            features = torch.nn.functional.normalize(features, dim=-1)
        return self._finalize_embeddings(features, batch.shape[0])

    @torch.inference_mode()
    def encode_batch(self, media: list[MediaInput]) -> torch.Tensor:
        return self.encode_preprocessed(self.preprocess(media))
