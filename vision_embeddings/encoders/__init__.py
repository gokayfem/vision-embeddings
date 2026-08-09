"""Encoder subpackage — factory, registration, and built-in configs."""

from __future__ import annotations

import os

import torch

from ..config import EncoderConfig
from .auto import _REGISTRY, AutoVisionEncoder, _is_builtin_preset
from .base import BaseEncoder
from .hf_video import HFVideoEncoder
from .hf_vision import HFVisionEncoder
from .qwen35 import Qwen35Encoder
from .timm_vision import TimmVisionEncoder
from .torch_hub import TorchHubEncoder

__all__ = [
    "AutoVisionEncoder",
    "BaseEncoder",
    "HFVideoEncoder",
    "HFVisionEncoder",
    "Qwen35Encoder",
    "TimmVisionEncoder",
    "TorchHubEncoder",
    "create_encoder",
    "get_encoder_config",
    "list_encoders",
    "register_encoder",
]


def register_encoder(name: str, config: EncoderConfig) -> None:
    """Add a custom encoder to the global registry."""
    _REGISTRY[name] = config


def get_encoder_config(name: str) -> EncoderConfig:
    """Look up an encoder config by name."""
    if name not in _REGISTRY:
        raise ValueError(
            f"Unknown encoder '{name}'. Available: {list(_REGISTRY.keys())}"
        )
    return _REGISTRY[name]


def list_encoders() -> list[str]:
    """Return sorted list of all registered encoder names."""
    return sorted(_REGISTRY.keys())


def create_encoder(
    name: str,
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
    """Instantiate an encoder by registry name."""
    config = get_encoder_config(name)
    return AutoVisionEncoder.from_config(
        config,
        device=device,
        dtype=dtype,
        compile_model=compile_model,
        use_dali=use_dali,
        trust_remote_code=trust_remote_code or _is_builtin_preset(name, config),
        cache_dir=cache_dir,
        force_download=force_download,
        local_files_only=local_files_only,
        token=token,
    )
