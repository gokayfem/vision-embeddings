"""vision_embeddings — extract, cache, and upload vision encoder embeddings.

>>> from vision_embeddings import AutoVisionEncoder, get_dataset, process_dataset
>>> encoder = AutoVisionEncoder.from_pretrained("siglip2-so400m-384")
>>> process_dataset(encoder, get_dataset("textvqa"), ...)
"""

from importlib import import_module
from typing import TYPE_CHECKING, Any

from .version import __version__ as __version__

if TYPE_CHECKING:
    from .auto_batch import find_optimal_batch_size as find_optimal_batch_size
    from .config import DatasetConfig as DatasetConfig
    from .config import EncoderConfig as EncoderConfig
    from .datasets import CAULDRON_SUBSETS as CAULDRON_SUBSETS
    from .datasets import get_dataset as get_dataset
    from .datasets import list_datasets as list_datasets
    from .datasets import register_dataset as register_dataset
    from .encoders import AutoVisionEncoder as AutoVisionEncoder
    from .encoders import BaseEncoder as BaseEncoder
    from .encoders import HFVideoEncoder as HFVideoEncoder
    from .encoders import HFVisionEncoder as HFVisionEncoder
    from .encoders import Qwen35Encoder as Qwen35Encoder
    from .encoders import TimmVisionEncoder as TimmVisionEncoder
    from .encoders import TorchHubEncoder as TorchHubEncoder
    from .encoders import create_encoder as create_encoder
    from .encoders import get_encoder_config as get_encoder_config
    from .encoders import list_encoders as list_encoders
    from .encoders import register_encoder as register_encoder
    from .pipeline import process_dataset as process_dataset

_EXPORTS = {
    "AutoVisionEncoder": (".encoders", "AutoVisionEncoder"),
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
    "AutoVisionEncoder",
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
    "__version__",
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
    return sorted({*globals(), *__all__})
