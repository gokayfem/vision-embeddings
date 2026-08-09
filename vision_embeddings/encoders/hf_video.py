"""HuggingFace video-model encoder (V-JEPA 2) for sampled videos and
stride-zero repeated-frame still-image clips."""

from __future__ import annotations

import logging
import os

import numpy as np
import torch
from PIL import Image

from ..config import EncoderConfig, _is_immutable_revision
from ..media import MediaInput, VideoFrames
from .base import BaseEncoder

logger = logging.getLogger(__name__)


def _image_to_video(image: Image.Image, frames: int) -> torch.Tensor:
    """PIL image -> ``T x C x H x W`` uint8 tensor (identical frames).

    Uses expand (stride-0 view) to avoid allocating ``frames`` copies.
    The processor handles the one writable spatial copy without mutating it.
    """
    arr = np.array(image, dtype=np.uint8)
    frame = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
    return frame.expand(frames, -1, -1, -1)


def _video_frames_to_tensor(video: VideoFrames) -> torch.Tensor:
    """Return sampled RGB frames as a zero-copy ``T x C x H x W`` tensor."""
    if len(video) == 0:
        raise ValueError("Cannot encode an empty or closed VideoFrames clip")
    return video._as_tensor()


def _media_to_video(value: MediaInput) -> torch.Tensor:
    if isinstance(value, Image.Image):
        # The real temporal expansion remains on-device after preprocessing.
        return _image_to_video(value, 1)
    if isinstance(value, VideoFrames):
        return _video_frames_to_tensor(value)
    raise TypeError(f"Unsupported media input: {type(value).__name__}")


def _validate_temporal_batch(media: list[MediaInput]) -> None:
    temporal_sizes: set[int] = set()
    for value in media:
        if isinstance(value, Image.Image):
            temporal_sizes.add(1)
        elif isinstance(value, VideoFrames):
            if len(value) == 0:
                raise ValueError("Cannot encode an empty or closed VideoFrames clip")
            temporal_sizes.add(len(value))
        else:
            raise TypeError(f"Unsupported media input: {type(value).__name__}")
    if len(temporal_sizes) > 1:
        raise ValueError(
            "A video batch cannot mix incompatible temporal sizes: "
            f"{sorted(temporal_sizes)}"
        )


class HFVideoEncoder(BaseEncoder):
    """V-JEPA 2 via HuggingFace for still images and sampled videos."""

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

        from transformers import AutoModel, AutoVideoProcessor

        self.model_id = config.model_id
        self.embed_dim = config.embed_dim
        self.num_tokens = config.num_tokens
        self.device = device
        self._device = torch.device(device)
        self._dtype = dtype if self._device.type != "cpu" else torch.float32
        self._frames = config.frames_per_clip

        if not _is_immutable_revision(config.revision):
            raise ValueError(
                "Hugging Face encoders require an immutable 40-hex model revision"
            )
        revision = config.revision or None
        code_revision = config.code_revision or revision
        self.processor = AutoVideoProcessor.from_pretrained(
            config.model_id,
            revision=revision,
            trust_remote_code=config.trust_remote_code,
            code_revision=code_revision,
            cache_dir=cache_dir,
            force_download=force_download,
            local_files_only=local_files_only,
            token=token,
        )
        self.model = (
            AutoModel.from_pretrained(
                config.model_id,
                revision=revision,
                trust_remote_code=config.trust_remote_code,
                code_revision=code_revision,
                dtype=self._dtype,
                cache_dir=cache_dir,
                force_download=force_download,
                local_files_only=local_files_only,
                token=token,
            )
            .to(self._device)
            .eval()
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
        logger.info("Warming up video encoder...")
        dummy = [Image.new("RGB", (resolution, resolution))]
        with torch.inference_mode():
            self.encode_batch(dummy)
        if self._device.type == "cuda":
            torch.cuda.synchronize(self._device)
        logger.info("Warmup complete")

    def preprocess(self, media: list[MediaInput]) -> dict[str, torch.Tensor]:
        """Convert media to ordered TCHW clips and run the CPU processor.

        Still images deliberately use a one-frame clip here. Their configured
        temporal expansion happens after transfer to the model device.
        """
        _validate_temporal_batch(media)
        videos = [_media_to_video(value) for value in media]
        inputs = self.processor(videos, return_tensors="pt")
        if self._device.type != "cpu":
            for key, value in inputs.items():
                if (
                    torch.is_tensor(value)
                    and value.device.type == "cpu"
                    and not value.is_pinned()
                ):
                    inputs[key] = value.pin_memory()
        return inputs

    @torch.inference_mode()
    def encode_preprocessed(self, inputs: dict[str, torch.Tensor]) -> torch.Tensor:
        """GPU: preprocessed inputs -> embeddings on CPU."""
        video_input_names = getattr(self.processor, "model_input_names", ())
        batch_size = next(
            value.shape[0] for value in inputs.values() if torch.is_tensor(value)
        )
        dev_inputs = {}
        for key, value in inputs.items():
            if not torch.is_tensor(value):
                dev_inputs[key] = value
                continue

            value = value.to(
                device=self._device,
                dtype=self._dtype if value.is_floating_point() else value.dtype,
                non_blocking=True,
            )
            if (
                key in video_input_names
                and value.ndim == 5
                and value.shape[1] == 1
                and self._frames != 1
            ):
                value = value.expand(-1, self._frames, -1, -1, -1)
            dev_inputs[key] = value

        if hasattr(self.model, "get_vision_features"):
            tokens = self.model.get_vision_features(**dev_inputs)
        else:
            tokens = self.model(**dev_inputs).last_hidden_state
        return self._finalize_embeddings(tokens, batch_size)

    @torch.inference_mode()
    def encode_batch(self, media: list[MediaInput]) -> torch.Tensor:
        return self.encode_preprocessed(self.preprocess(media))
