"""vision_embeddings — extract, cache, and upload vision encoder embeddings.

>>> from vision_embeddings import create_encoder, process_dataset, get_dataset
>>> encoder = create_encoder("siglip2-so400m-384")
>>> process_dataset(encoder, get_dataset("textvqa"), ...)
"""

from importlib import import_module
from typing import Any

_EXPORTS = {
    "CAULDRON_SUBSETS": (".datasets", "CAULDRON_SUBSETS"),
    "BaseEncoder": (".encoders", "BaseEncoder"),
    "DatasetConfig": (".config", "DatasetConfig"),
    "EncoderConfig": (".config", "EncoderConfig"),
    "HFVideoEncoder": (".encoders", "HFVideoEncoder"),
    "HFVisionEncoder": (".encoders", "HFVisionEncoder"),
    "Qwen35Encoder": (".encoders", "Qwen35Encoder"),
    "TimmVisionEncoder": (".encoders", "TimmVisionEncoder"),
    "TorchHubEncoder": (".encoders", "TorchHubEncoder"),
    "create_encoder": (".encoders", "create_encoder"),
    "find_optimal_batch_size": (".auto_batch", "find_optimal_batch_size"),
    "get_dataset": (".datasets", "get_dataset"),
    "get_encoder_config": (".encoders", "get_encoder_config"),
    "list_datasets": (".datasets", "list_datasets"),
    "list_encoders": (".encoders", "list_encoders"),
    "process_dataset": (".pipeline", "process_dataset"),
    "register_dataset": (".datasets", "register_dataset"),
    "register_encoder": (".encoders", "register_encoder"),
}

__all__ = [
    "CAULDRON_SUBSETS",
    "BaseEncoder",
    "DatasetConfig",
    "EncoderConfig",
    "HFVideoEncoder",
    "HFVisionEncoder",
    "Qwen35Encoder",
    "TimmVisionEncoder",
    "TorchHubEncoder",
    "create_encoder",
    "find_optimal_batch_size",
    "get_dataset",
    "get_encoder_config",
    "list_datasets",
    "list_encoders",
    "process_dataset",
    "register_dataset",
    "register_encoder",
]


def __getattr__(name: str) -> Any:
    """Load public API modules only when their symbols are requested."""
    try:
        module_name, attribute = _EXPORTS[name]
    except KeyError as exc:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from exc
    value = getattr(import_module(module_name, __name__), attribute)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted((*globals(), *__all__))
