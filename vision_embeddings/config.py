"""Shared configuration dataclasses."""

from __future__ import annotations

import re
from dataclasses import dataclass

_IMMUTABLE_REVISION = re.compile(r"[0-9a-f]{40}")


def _is_immutable_revision(value: object) -> bool:
    return isinstance(value, str) and _IMMUTABLE_REVISION.fullmatch(value) is not None


@dataclass(frozen=True)
class EncoderConfig:
    """Immutable description of a vision / video encoder."""

    model_id: str
    embed_dim: int
    num_tokens: int
    resolution: int
    loader: str = "hf_vision"
    frames_per_clip: int = 1
    hub_repo: str = ""
    hub_name: str = ""
    ckpt_url: str = ""
    encoder_key: str = ""
    revision: str = ""
    trust_remote_code: bool = False
    code_revision: str = ""
    model_input_name: str = "pixel_values"
    output_field: str = "last_hidden_state"
    pooling: str = "none"
    normalize: bool = False
    force_square: bool = False
    model_dtype: str = ""
    autocast: bool = False

    def __post_init__(self) -> None:
        if not self.model_id or not self.loader:
            raise ValueError("model_id and loader are required")
        if (
            min(
                self.embed_dim,
                self.num_tokens,
                self.resolution,
                self.frames_per_clip,
            )
            <= 0
        ):
            raise ValueError("encoder dimensions and frame count must be positive")
        if self.pooling not in {"none", "cls", "mean"}:
            raise ValueError("pooling must be none, cls, or mean")
        if not self.model_input_name or not self.output_field:
            raise ValueError("model_input_name and output_field are required")
        if self.model_dtype not in {"", "float16", "bfloat16", "float32"}:
            raise ValueError("model_dtype must be float16, bfloat16, or float32")
        for revision in (self.revision, self.code_revision):
            if revision and not _is_immutable_revision(revision):
                raise ValueError("model revisions must be immutable 40-hex commits")
        if self.trust_remote_code and not (
            self.revision and (self.code_revision or self.revision)
        ):
            raise ValueError("trusted remote code requires immutable 40-hex revisions")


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
