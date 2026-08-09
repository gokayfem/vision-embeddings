"""Encoder subpackage — factory, registration, and built-in configs."""

from __future__ import annotations

import torch

from ..config import EncoderConfig
from .base import BaseEncoder
from .defaults import DEFAULT_ENCODERS
from .hf_video import HFVideoEncoder
from .hf_vision import HFVisionEncoder
from .qwen35 import Qwen35Encoder
from .timm_vision import TimmVisionEncoder
from .torch_hub import TorchHubEncoder

__all__ = [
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

_REGISTRY: dict[str, EncoderConfig] = {**DEFAULT_ENCODERS}

_LOADER_MAP: dict[str, type[BaseEncoder]] = {
    "hf_vision": HFVisionEncoder,
    "hf_video": HFVideoEncoder,
    "torch_hub": TorchHubEncoder,
    "qwen35": Qwen35Encoder,
    "timm": TimmVisionEncoder,
}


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
) -> BaseEncoder:
    """Instantiate an encoder by registry name."""
    config = get_encoder_config(name)
    cls = _LOADER_MAP.get(config.loader)
    if cls is None:
        raise ValueError(
            f"No loader for '{config.loader}'. Available: {list(_LOADER_MAP.keys())}"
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
    # Only HFVisionEncoder supports DALI
    if use_dali and cls is HFVisionEncoder:
        kwargs["use_dali"] = True
    return cls(config, **kwargs)
