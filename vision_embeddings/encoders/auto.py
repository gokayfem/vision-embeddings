"""Automatic dispatch for configured vision and video encoders."""

from __future__ import annotations

import os

import torch

from ..config import EncoderConfig
from .base import BaseEncoder
from .defaults import DEFAULT_ENCODERS
from .hf_video import HFVideoEncoder
from .hf_vision import HFVisionEncoder
from .qwen35 import Qwen35Encoder
from .timm_vision import TimmVisionEncoder
from .torch_hub import TorchHubEncoder

_REGISTRY: dict[str, EncoderConfig] = {**DEFAULT_ENCODERS}

_LOADER_MAP: dict[str, type[BaseEncoder]] = {
    "hf_vision": HFVisionEncoder,
    "hf_video": HFVideoEncoder,
    "torch_hub": TorchHubEncoder,
    "qwen35": Qwen35Encoder,
    "timm": TimmVisionEncoder,
}


def _is_builtin_preset(name: str, config: EncoderConfig) -> bool:
    """Return whether a registry entry is the original package-owned preset."""
    return DEFAULT_ENCODERS.get(name) is config


def _requires_remote_code(config: EncoderConfig) -> bool:
    return config.trust_remote_code or config.loader == "torch_hub"


class AutoVisionEncoder:
    """Instantiate an encoder from a preset name or serialized config."""

    def __init__(self) -> None:
        raise OSError(
            "AutoVisionEncoder cannot be instantiated directly. Use "
            "AutoVisionEncoder.from_config() or "
            "AutoVisionEncoder.from_pretrained()."
        )

    @classmethod
    def register(
        cls,
        loader: str,
        encoder_class: type[BaseEncoder],
        exist_ok: bool = False,
    ) -> None:
        """Register an encoder class for a loader identifier."""
        if not isinstance(loader, str) or not loader:
            raise ValueError("loader must be a non-empty string")
        if not isinstance(encoder_class, type) or not issubclass(
            encoder_class, BaseEncoder
        ):
            raise TypeError("encoder_class must be a BaseEncoder subclass")
        if loader in _LOADER_MAP and not exist_ok:
            raise ValueError(f"Loader '{loader}' is already registered")
        _LOADER_MAP[loader] = encoder_class

    @classmethod
    def from_config(
        cls,
        config: EncoderConfig,
        *,
        device: str = "cuda",
        dtype: torch.dtype = torch.float16,
        compile_model: bool = False,
        use_dali: bool = False,
        trust_remote_code: bool = False,
        cache_dir: str | os.PathLike[str] | None = None,
        force_download: bool = False,
        local_files_only: bool = False,
        token: str | bool | None = None,
    ) -> BaseEncoder:
        """Instantiate the encoder selected by an immutable config."""
        encoder_class = _LOADER_MAP.get(config.loader)
        if encoder_class is None:
            raise ValueError(
                f"No loader for '{config.loader}'. "
                f"Available: {list(_LOADER_MAP.keys())}"
            )
        if _requires_remote_code(config) and not trust_remote_code:
            raise ValueError(
                "encoder config requires executing remote code; pass "
                "trust_remote_code=True only after auditing its pinned sources"
            )

        if torch.device(device).type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cudnn.benchmark = True
            torch.set_float32_matmul_precision("high")

        kwargs: dict[str, object] = {
            "device": device,
            "dtype": dtype,
            "compile_model": compile_model,
        }
        if cache_dir is not None:
            kwargs["cache_dir"] = cache_dir
        if force_download:
            kwargs["force_download"] = True
        if local_files_only:
            kwargs["local_files_only"] = True
        if token is not None:
            kwargs["token"] = token
        if use_dali and issubclass(encoder_class, HFVisionEncoder):
            kwargs["use_dali"] = True
        return encoder_class(config, **kwargs)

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
        device: str = "cuda",
        dtype: torch.dtype = torch.float16,
        compile_model: bool = False,
        use_dali: bool = False,
    ) -> BaseEncoder:
        """Instantiate a registered preset or load its config descriptor."""
        is_registered = (
            isinstance(pretrained_model_name_or_path, str)
            and pretrained_model_name_or_path in _REGISTRY
        )
        if is_registered:
            config = _REGISTRY[pretrained_model_name_or_path]
            trusted_preset = _is_builtin_preset(
                pretrained_model_name_or_path,
                config,
            )
        else:
            config = EncoderConfig.from_pretrained(
                pretrained_model_name_or_path,
                config_revision=config_revision,
                cache_dir=cache_dir,
                force_download=force_download,
                local_files_only=local_files_only,
                token=token,
                subfolder=subfolder,
                trust_remote_code=trust_remote_code,
            )
            trusted_preset = False
        return cls.from_config(
            config,
            device=device,
            dtype=dtype,
            compile_model=compile_model,
            use_dali=use_dali,
            trust_remote_code=trust_remote_code or trusted_preset,
            cache_dir=cache_dir,
            force_download=force_download,
            local_files_only=local_files_only,
            token=token,
        )
