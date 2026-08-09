"""V-JEPA 2.1 encoder loaded via ``torch.hub``."""

from __future__ import annotations

import hashlib
import logging
import os
import re
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

import numpy as np
import torch
from PIL import Image

from ..config import EncoderConfig
from ..media import MediaInput, VideoFrames
from .base import BaseEncoder

logger = logging.getLogger(__name__)


def _clean_state_dict(
    sd: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    return {k.replace("module.", "").replace("backbone.", ""): v for k, v in sd.items()}


def _extract_hidden(x: Any) -> torch.Tensor:
    if isinstance(x, torch.Tensor):
        return x
    if isinstance(x, (list, tuple)) and x and isinstance(x[0], torch.Tensor):
        return x[0]
    if hasattr(x, "last_hidden_state"):
        return x.last_hidden_state
    raise TypeError(f"Cannot extract hidden tensor from {type(x)}")


def _image_to_video(image: Image.Image) -> torch.Tensor:
    """Create a one-frame ``T x C x H x W`` video for preprocessing."""
    arr = np.array(image, dtype=np.uint8)
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)


def _video_frames_to_tensor(video: VideoFrames) -> torch.Tensor:
    """Return sampled RGB frames as a zero-copy ``T x C x H x W`` tensor."""
    if len(video) == 0:
        raise ValueError("Cannot encode an empty or closed VideoFrames clip")
    return video._as_tensor()


def _media_to_video(value: MediaInput) -> torch.Tensor:
    if isinstance(value, Image.Image):
        return _image_to_video(value)
    if isinstance(value, VideoFrames):
        return _video_frames_to_tensor(value)
    raise TypeError(f"Unsupported media input: {type(value).__name__}")


def _versioned_checkpoint_name(url: str) -> str:
    parsed = urlparse(url)
    versions = parse_qs(parsed.query).get("versionId", [])
    if parsed.scheme != "https" or len(versions) != 1 or not versions[0]:
        raise ValueError(
            "torch_hub checkpoints require an HTTPS URL with one versionId"
        )
    filename = PurePosixPath(unquote(parsed.path)).name
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", filename):
        raise ValueError("torch_hub checkpoint URL must end in a safe filename")
    path = PurePosixPath(filename)
    version_digest = hashlib.sha256(versions[0].encode()).hexdigest()[:16]
    return f"{path.stem}-{version_digest}{path.suffix}"


class TorchHubEncoder(BaseEncoder):
    """V-JEPA 2.1 encoder for still images and sampled videos."""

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
        if local_files_only:
            raise ValueError(
                "local_files_only=True is unsupported for torch_hub GitHub loading"
            )

        self.model_id = config.model_id
        self.embed_dim = config.embed_dim
        self.num_tokens = config.num_tokens
        self.device = device
        self._frames = config.frames_per_clip
        self._device_type = torch.device(device).type
        self._input_dtype = dtype if self._device_type == "cuda" else torch.float32
        if not re.fullmatch(r"[^:]+:[0-9a-f]{40}", config.hub_repo):
            raise ValueError("torch_hub repo must end in an immutable 40-hex commit")
        checkpoint_name = _versioned_checkpoint_name(config.ckpt_url)

        hub_kw: dict[str, Any] = {
            "source": "github",
            "pretrained": False,
            "trust_repo": True,
            "skip_validation": True,
            "force_reload": force_download,
        }

        model = torch.hub.load(config.hub_repo, config.hub_name, **hub_kw)
        if isinstance(model, tuple):
            model = model[0]
        checkpoint_kw: dict[str, Any] = {}
        checkpoint_dir: Path | None = None
        if cache_dir is not None:
            checkpoint_dir = Path(cache_dir) / "checkpoints"
            checkpoint_dir.mkdir(parents=True, exist_ok=True)
            checkpoint_kw["model_dir"] = os.fspath(checkpoint_dir)
        elif force_download:
            checkpoint_dir = Path(torch.hub.get_dir()) / "checkpoints"
        if force_download and checkpoint_dir is not None:
            resolved_checkpoint_dir = checkpoint_dir.resolve()
            eviction_target = (checkpoint_dir / checkpoint_name).resolve()
            if not eviction_target.is_relative_to(resolved_checkpoint_dir):
                raise ValueError("checkpoint cache path escaped its directory")
            eviction_target.unlink(missing_ok=True)

        state = torch.hub.load_state_dict_from_url(
            config.ckpt_url,
            map_location="cpu",
            weights_only=True,
            file_name=checkpoint_name,
            **checkpoint_kw,
        )
        enc_sd = _clean_state_dict(state[config.encoder_key])
        msg = model.load_state_dict(enc_sd, strict=False)
        if msg.unexpected_keys:
            logger.info("torch_hub: unexpected keys %s", msg.unexpected_keys)

        # V-JEPA's RoPE path expects mixed precision through autocast. Casting
        # model parameters to half promotes Q/K back to float32 while V stays
        # half, which makes SDPA reject the forward pass.
        self.model = model.to(device=device).eval()

        self._hub_processor = torch.hub.load(
            config.hub_repo,
            "vjepa2_preprocessor",
            crop_size=config.resolution,
            **hub_kw,
        )

        eager_model = self.model
        self._compiled = False
        if compile_model:
            try:
                logger.info("Compiling model (first batch will be slow)...")
                self.model = torch.compile(eager_model, dynamic=True)
                self._warmup(config.resolution)
                self._compiled = True
            except Exception as exc:
                logger.warning("torch.compile failed, retrying eager: %s", exc)
                self.model = eager_model
                self._warmup(config.resolution)
        else:
            self._warmup(config.resolution)

    def _warmup(self, resolution: int) -> None:
        logger.info("Warming up torch_hub encoder...")
        dummy = [Image.new("RGB", (resolution, resolution))]
        with torch.inference_mode():
            self.encode_batch(dummy)
        if self._device_type == "cuda":
            torch.cuda.synchronize()
        logger.info("Warmup complete")

    def preprocess(self, media: list[MediaInput]) -> torch.Tensor:
        """Run the CPU processor on ordered TCHW clips and batch as BCTHW.

        Sampled videos keep every frame. Stills are processed once, then
        expanded along time after transfer to the model device.
        """
        videos = [_media_to_video(value) for value in media]
        temporal_sizes = {video.shape[0] for video in videos}
        if len(temporal_sizes) > 1:
            raise ValueError(
                "A video batch cannot mix incompatible temporal sizes: "
                f"{sorted(temporal_sizes)}"
            )

        clips = []
        for video in videos:
            processed = self._hub_processor(video)
            if isinstance(processed, (list, tuple)):
                processed = processed[0]
            if not isinstance(processed, torch.Tensor):
                processed = torch.as_tensor(processed)
            if processed.ndim == 4:
                if processed.shape[1] != video.shape[0]:
                    raise ValueError(
                        "TorchHub processor must return C x T x H x W with "
                        f"T={video.shape[0]}, got {tuple(processed.shape)}"
                    )
                processed = processed.unsqueeze(0)
            elif (
                processed.ndim != 5
                or processed.shape[0] != 1
                or processed.shape[2] != video.shape[0]
            ):
                raise ValueError(
                    "TorchHub processor must return C x T x H x W or "
                    f"1 x C x T x H x W, got {tuple(processed.shape)}"
                )
            clips.append(processed)
        if self._device_type != "cuda":
            return torch.cat(clips, dim=0)
        if any(clip.device.type == "cuda" for clip in clips):
            return torch.cat(
                [clip.to(self.device, non_blocking=True) for clip in clips]
            )

        # Concatenate straight into pinned storage, avoiding a pageable batch
        # allocation followed by a second full-batch copy in pin_memory().
        shape = (sum(clip.shape[0] for clip in clips), *clips[0].shape[1:])
        batch = torch.empty(
            shape,
            dtype=clips[0].dtype,
            device="cpu",
            pin_memory=True,
        )
        return torch.cat(clips, dim=0, out=batch)

    @torch.inference_mode()
    def encode_preprocessed(self, batch: torch.Tensor) -> torch.Tensor:
        """GPU: preprocessed batch tensor -> embeddings on CPU."""
        batch = batch.to(
            device=self.device,
            non_blocking=self._device_type == "cuda",
        )
        if batch.ndim == 5 and batch.shape[2] == 1 and self._frames != 1:
            batch = batch.expand(-1, -1, self._frames, -1, -1)
        with torch.autocast(
            device_type=self._device_type,
            dtype=self._input_dtype,
            enabled=self._device_type == "cuda",
        ):
            hidden = _extract_hidden(self.model(batch))
        return self._finalize_embeddings(hidden, batch.shape[0])

    @torch.inference_mode()
    def encode_batch(self, media: list[MediaInput]) -> torch.Tensor:
        return self.encode_preprocessed(self.preprocess(media))
