"""Shared configuration dataclasses."""

from __future__ import annotations

import json
import os
import re
import tempfile
from dataclasses import dataclass, fields
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import ClassVar, get_type_hints

from .version import __version__

_IMMUTABLE_REVISION = re.compile(r"[0-9a-f]{40}")


def _is_immutable_revision(value: object) -> bool:
    return isinstance(value, str) and _IMMUTABLE_REVISION.fullmatch(value) is not None


def _atomic_write_text(path: Path, text: str) -> None:
    """Write UTF-8 text by replacing the destination from the same directory."""
    temporary_path: Path | None = None
    try:
        descriptor, temporary_name = tempfile.mkstemp(
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
        )
        temporary_path = Path(temporary_name)
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def _is_explicit_local_path(value: str | os.PathLike[str]) -> bool:
    if isinstance(value, os.PathLike):
        return True
    path = Path(value).expanduser()
    windows_path = PureWindowsPath(value)
    return (
        path.is_absolute()
        or bool(path.anchor)
        or bool(windows_path.anchor)
        or "\\" in value
        or path.suffix.lower() == ".json"
        or value.startswith(("./", "../", ".\\", "..\\", "~"))
    )


def _validate_subfolder(value: str) -> None:
    """Reject descriptor subfolders that can escape their source root."""
    if not isinstance(value, str):
        raise TypeError("subfolder must be a string")
    paths = (PurePosixPath(value), PureWindowsPath(value))
    if any(path.anchor or ".." in path.parts for path in paths):
        raise ValueError("subfolder must be a relative path without '..'")


@dataclass(frozen=True)
class EncoderConfig:
    """Immutable description of a vision / video encoder."""

    config_name: ClassVar[str] = "vision_encoder_config.json"
    config_version: ClassVar[int] = 1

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

    def to_dict(self) -> dict[str, object]:
        """Return the complete, versioned descriptor payload."""
        payload = {field.name: getattr(self, field.name) for field in fields(self)}
        return {"config_version": self.config_version, **payload}

    @classmethod
    def from_dict(cls, payload: object) -> EncoderConfig:
        """Construct a config from an exact versioned descriptor payload."""
        if not isinstance(payload, dict):
            raise ValueError("encoder config must be a JSON object")

        field_names = {field.name for field in fields(cls)}
        expected_names = field_names | {"config_version"}
        provided_names = set(payload)
        missing_names = expected_names - provided_names
        unknown_names = provided_names - expected_names
        if missing_names:
            missing = ", ".join(sorted(missing_names))
            raise ValueError(f"encoder config is missing fields: {missing}")
        if unknown_names:
            unknown = ", ".join(str(name) for name in sorted(unknown_names, key=str))
            raise ValueError(f"encoder config has unknown fields: {unknown}")

        version = payload["config_version"]
        if type(version) is not int or version != cls.config_version:
            raise ValueError(
                f"unsupported encoder config version: {version!r}; "
                f"expected {cls.config_version}"
            )

        type_hints = get_type_hints(cls)
        for name in sorted(field_names):
            value = payload[name]
            expected_type = type_hints[name]
            if type(value) is not expected_type:
                raise ValueError(
                    f"encoder config field {name!r} must be "
                    f"{expected_type.__name__}, got {type(value).__name__}"
                )

        return cls(**{name: payload[name] for name in field_names})

    def to_json_string(self) -> str:
        """Serialize this descriptor to canonical JSON."""
        return (
            json.dumps(
                self.to_dict(),
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
            )
            + "\n"
        )

    def to_json_file(self, json_file_path: str | os.PathLike[str]) -> None:
        """Atomically write this descriptor to a JSON file."""
        path = Path(json_file_path)
        _atomic_write_text(path, self.to_json_string())

    def save_pretrained(
        self,
        save_directory: str | os.PathLike[str],
    ) -> Path:
        """Save this descriptor under its canonical filename."""
        directory = Path(save_directory)
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / self.config_name
        self.to_json_file(path)
        return path

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: str | os.PathLike[str],
        *,
        config_revision: str | None = None,
        cache_dir: str | os.PathLike[str] | None = None,
        force_download: bool = False,
        local_files_only: bool = False,
        token: str | bool | None = None,
        subfolder: str = "",
        trust_remote_code: bool = False,
    ) -> EncoderConfig:
        """Load a descriptor from a file, directory, or Hub model repo."""
        _validate_subfolder(subfolder)
        source = Path(pretrained_model_name_or_path).expanduser()
        if source.is_file():
            path = source
        elif source.is_dir():
            source_root = source.resolve()
            path = (source / subfolder / cls.config_name).resolve()
            if not path.is_relative_to(source_root):
                raise ValueError("subfolder must stay inside the descriptor directory")
        elif _is_explicit_local_path(pretrained_model_name_or_path):
            raise FileNotFoundError(source)
        else:
            from huggingface_hub import hf_hub_download

            path = Path(
                hf_hub_download(
                    repo_id=str(pretrained_model_name_or_path),
                    filename=cls.config_name,
                    revision=config_revision,
                    cache_dir=cache_dir,
                    force_download=force_download,
                    local_files_only=local_files_only,
                    token=token,
                    subfolder=subfolder,
                    library_name="vision-embeddings",
                    library_version=__version__,
                )
            )

        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid encoder config JSON in {path}") from exc
        config = cls.from_dict(payload)
        if (
            config.trust_remote_code or config.loader == "torch_hub"
        ) and not trust_remote_code:
            raise ValueError(
                "encoder descriptor requires executing remote code; pass "
                "trust_remote_code=True only after auditing its pinned sources"
            )
        return config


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
