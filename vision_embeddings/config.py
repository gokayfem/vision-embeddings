"""Shared configuration dataclasses."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class EncoderConfig:
    """Immutable description of a vision / video encoder."""

    model_id: str
    embed_dim: int
    num_tokens: int
    resolution: int
    loader: str = "hf_vision"  # hf_vision | hf_video | torch_hub | qwen35
    frames_per_clip: int = 1
    hub_repo: str = ""
    hub_name: str = ""
    ckpt_url: str = ""
    encoder_key: str = ""
    revision: str = ""
    trust_remote_code: bool = False


@dataclass(frozen=True)
class DatasetConfig:
    """Immutable description of an image or video dataset on HuggingFace."""

    hf_id: str
    image_column: str
    split: str
    subset: str | None = None
    multi_image: bool = False
    revision: str = ""
    trust_remote_code: bool = False
    media_type: str = "image"
    video_column: str = ""

    def __post_init__(self) -> None:
        if self.media_type not in {"image", "video"}:
            raise ValueError("media_type must be image or video")
        if self.media_type == "video" and not self.video_column:
            raise ValueError("video_column is required when media_type is video")
