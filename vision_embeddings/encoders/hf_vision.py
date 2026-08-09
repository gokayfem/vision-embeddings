"""HuggingFace vision-model encoder (SigLIP2, CLIP, DINOv2, DINOv3, ...).

Inspired by production patterns from fal.ai's SigLIP2 endpoint:
- Explicit warmup to trigger CUDA/JIT/cudnn initialization before real work
- channels_last memory format for tensor-core efficiency
- Simple, direct preprocessing path
"""

from __future__ import annotations

import importlib.machinery
import logging
import os
import sys
import types
from collections.abc import Mapping
from typing import Any, cast

import torch
from PIL import Image

from ..config import EncoderConfig, _is_immutable_revision
from ..dali_preprocessor import DALIPreprocessor
from ..dali_preprocessor import is_available as _dali_available
from ..media import MediaInput, VideoFrames
from .base import BaseEncoder

logger = logging.getLogger(__name__)


def _require_still_images(media: list[MediaInput]) -> list[Image.Image]:
    for index, value in enumerate(media):
        if isinstance(value, VideoFrames):
            raise TypeError(
                "HFVisionEncoder accepts still images only; "
                f"received VideoFrames at batch index {index}"
            )
        if not isinstance(value, Image.Image):
            raise TypeError(
                "HFVisionEncoder accepts PIL images only; "
                f"received {type(value).__name__} at batch index {index}"
            )
    return cast(list[Image.Image], media)


# Combined checkpoints whose direct vision classes skip text-tower allocation.
_FULL_MODEL_TYPES: set[str] = {"siglip2"}

_VISION_ONLY_MAP: dict[str, str] = {
    "aimv2_vision_model": "Aimv2VisionModel",
    "clip": "CLIPVisionModel",
    "dinov2": "Dinov2Model",
    "siglip": "SiglipVisionModel",
}


def _extract_vision_output(
    output: Any,
    field: str,
    *,
    pooling: str,
    normalize: bool,
) -> torch.Tensor:
    """Normalize heterogeneous model outputs to ``[batch, tokens, dim]``."""
    hidden: object
    if isinstance(output, torch.Tensor):
        hidden = output
    elif isinstance(output, Mapping) and field in output:
        hidden = output[field]
    elif field and hasattr(output, field):
        hidden = getattr(output, field)
    elif isinstance(output, (tuple, list)) and output:
        hidden = output[0]
    else:
        raise TypeError(
            f"Cannot extract vision tensor field {field!r} from {type(output).__name__}"
        )
    if not isinstance(hidden, torch.Tensor):
        raise TypeError(
            f"Vision output field {field!r} is {type(hidden).__name__}, not a tensor"
        )
    if hidden.ndim == 2:
        hidden = hidden.unsqueeze(1)
    if hidden.ndim != 3:
        raise ValueError(
            "Vision output must have shape [batch, tokens, dim], "
            f"got {tuple(hidden.shape)}"
        )
    if pooling == "cls":
        hidden = hidden[:, :1]
    elif pooling == "mean":
        hidden = hidden.mean(dim=1, keepdim=True)
    elif pooling != "none":
        raise ValueError(f"Unknown vision pooling mode: {pooling}")
    if normalize:
        hidden = torch.nn.functional.normalize(hidden.float(), dim=-1)
    return hidden


def _ensure_flash_attn_importable() -> None:
    """Install a no-op ``flash_attn`` shim for optional custom imports."""
    try:
        import flash_attn  # noqa: F401

        return
    except ImportError:
        pass

    stub = types.ModuleType("flash_attn")
    stub.__path__ = []  # type: ignore[attr-defined]
    stub.__spec__ = importlib.machinery.ModuleSpec(
        "flash_attn",
        loader=None,
        is_package=True,
    )

    def _not_installed(*args: object, **kwargs: object) -> None:
        raise RuntimeError(
            "flash_attn is not installed — model should use eager attention"
        )

    stub.flash_attn_func = _not_installed  # type: ignore[attr-defined]
    stub.flash_attn_varlen_func = _not_installed  # type: ignore[attr-defined]
    sys.modules["flash_attn"] = stub

    iface = types.ModuleType("flash_attn.flash_attn_interface")
    iface.__spec__ = importlib.machinery.ModuleSpec(
        "flash_attn.flash_attn_interface",
        loader=None,
    )
    iface.flash_attn_func = _not_installed  # type: ignore[attr-defined]
    iface.flash_attn_varlen_func = _not_installed  # type: ignore[attr-defined]
    sys.modules["flash_attn.flash_attn_interface"] = iface

    bert = types.ModuleType("flash_attn.bert_padding")
    bert.__spec__ = importlib.machinery.ModuleSpec(
        "flash_attn.bert_padding",
        loader=None,
    )
    bert.pad_input = _not_installed  # type: ignore[attr-defined]
    bert.unpad_input = _not_installed  # type: ignore[attr-defined]
    bert.index_first_axis = _not_installed  # type: ignore[attr-defined]
    sys.modules["flash_attn.bert_padding"] = bert

    logger.info("Installed flash_attn stub — models will use eager attention")


def _ensure_clip_loss_importable() -> None:
    """Restore the CLIP loss symbol expected by pinned Jina CLIP code."""
    from transformers.models.clip import modeling_clip

    if hasattr(modeling_clip, "clip_loss"):
        return

    def clip_loss(similarity: torch.Tensor) -> torch.Tensor:
        caption_loss = modeling_clip.contrastive_loss(similarity)
        image_loss = modeling_clip.contrastive_loss(similarity.t())
        return (caption_loss + image_loss) / 2.0

    modeling_clip.clip_loss = clip_loss


def _load_auto_config(
    model_id: str,
    revision: str | None,
    trust_remote_code: bool,
    code_revision: str | None,
    cache_dir: str | os.PathLike[str] | None,
    force_download: bool,
    local_files_only: bool,
    token: str | bool | None,
) -> Any:
    from transformers import AutoConfig, PreTrainedConfig

    if not trust_remote_code:
        return AutoConfig.from_pretrained(
            model_id,
            revision=revision,
            cache_dir=cache_dir,
            force_download=force_download,
            local_files_only=local_files_only,
            token=token,
        )

    config_dict, _ = PreTrainedConfig.get_config_dict(
        model_id,
        revision=revision,
        cache_dir=cache_dir,
        force_download=force_download,
        local_files_only=local_files_only,
        token=token,
    )
    auto_map = config_dict.get("auto_map")
    reference = auto_map.get("AutoConfig") if isinstance(auto_map, Mapping) else None
    if not isinstance(reference, str) or "--" not in reference:
        return AutoConfig.from_pretrained(
            model_id,
            revision=revision,
            trust_remote_code=True,
            code_revision=code_revision,
            cache_dir=cache_dir,
            force_download=force_download,
            local_files_only=local_files_only,
            token=token,
        )

    # Transformers 5 validates remote config dataclasses strictly. The pinned
    # Nomic config serializes this integral dimension as 2048.0.
    n_inner = config_dict.get("n_inner")
    if isinstance(n_inner, float) and n_inner.is_integer():
        config_dict["n_inner"] = int(n_inner)

    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    config_class = get_class_from_dynamic_module(
        reference,
        model_id,
        revision=revision,
        code_revision=code_revision,
        cache_dir=cache_dir,
        force_download=force_download,
        local_files_only=local_files_only,
        token=token,
    )
    config = config_class.from_dict(config_dict)
    config.name_or_path = model_id
    return config


def _load_vision_model(
    model_id: str,
    dtype: torch.dtype,
    revision: str | None,
    trust_remote_code: bool,
    code_revision: str | None,
    cache_dir: str | os.PathLike[str] | None,
    force_download: bool,
    local_files_only: bool,
    token: str | bool | None,
) -> torch.nn.Module:
    from transformers import AutoModel

    config = _load_auto_config(
        model_id,
        revision,
        trust_remote_code,
        code_revision,
        cache_dir,
        force_download,
        local_files_only,
        token,
    )
    model_type = getattr(config, "model_type", "")
    if model_type == "jina_clip":
        _ensure_clip_loss_importable()
        config.vision_config.x_attention = False
        from transformers.dynamic_module_utils import get_class_from_dynamic_module

        cls = get_class_from_dynamic_module(
            ("jinaai/jina-clip-implementation--modeling_clip.JinaCLIPVisionModel"),
            model_id,
            revision=revision,
            code_revision=code_revision,
            cache_dir=cache_dir,
            force_download=force_download,
            local_files_only=local_files_only,
            token=token,
        )
        return cls.from_pretrained(
            model_id,
            config=config.vision_config,
            revision=revision,
            dtype=dtype,
            use_safetensors=True,
            cache_dir=cache_dir,
            force_download=force_download,
            local_files_only=local_files_only,
            token=token,
        )

    # Pure vision architectures — load directly, all keys match.
    if model_type in _VISION_ONLY_MAP:
        import transformers

        cls = getattr(transformers, _VISION_ONLY_MAP[model_type])
        return cls.from_pretrained(
            model_id,
            revision=revision,
            dtype=dtype,
            cache_dir=cache_dir,
            force_download=force_download,
            local_files_only=local_files_only,
            token=token,
        )

    # CLIP / SigLIP — load the *full* model (vision+text), then detach
    # the vision tower.  This way every key in the checkpoint is expected
    # and the "UNEXPECTED" report is silenced.
    if model_type in _FULL_MODEL_TYPES:
        full = AutoModel.from_pretrained(
            model_id,
            revision=revision,
            dtype=dtype,
            trust_remote_code=trust_remote_code,
            code_revision=code_revision,
            cache_dir=cache_dir,
            force_download=force_download,
            local_files_only=local_files_only,
            token=token,
        )
        return full.vision_model

    auto_map = getattr(config, "auto_map", {})
    auto_model_reference = (
        auto_map.get("AutoModel") if isinstance(auto_map, Mapping) else None
    )
    model_code_revision = (
        code_revision
        if isinstance(auto_model_reference, str) and "--" in auto_model_reference
        else revision
    )

    def _load_custom() -> torch.nn.Module:
        try:
            return AutoModel.from_pretrained(
                model_id,
                config=config,
                revision=revision,
                dtype=dtype,
                trust_remote_code=trust_remote_code,
                code_revision=model_code_revision,
                device_map=None,
                low_cpu_mem_usage=False,
                cache_dir=cache_dir,
                force_download=force_download,
                local_files_only=local_files_only,
                token=token,
            )
        except (ImportError, ModuleNotFoundError) as exc:
            if "flash_attn" not in str(exc):
                raise
            _ensure_flash_attn_importable()
            return AutoModel.from_pretrained(
                model_id,
                config=config,
                revision=revision,
                dtype=dtype,
                trust_remote_code=trust_remote_code,
                code_revision=model_code_revision,
                device_map=None,
                low_cpu_mem_usage=False,
                cache_dir=cache_dir,
                force_download=force_download,
                local_files_only=local_files_only,
                token=token,
            )

    try:
        full = _load_custom()
    except (RuntimeError, AttributeError) as exc:
        message = str(exc).lower()
        if "meta tensor" not in message and "all_tied_weights_keys" not in message:
            raise
        logger.info("Lazy-loading error — falling back to manual weight loading")
        full = _load_custom_model_manual(
            model_id,
            dtype,
            revision,
            trust_remote_code,
            model_code_revision,
            config,
            cache_dir,
            force_download,
            local_files_only,
            token,
        )

    return full.vision_model if hasattr(full, "vision_model") else full


def _load_custom_model_manual(
    model_id: str,
    dtype: torch.dtype,
    revision: str | None,
    trust_remote_code: bool,
    code_revision: str | None,
    config: Any,
    cache_dir: str | os.PathLike[str] | None,
    force_download: bool,
    local_files_only: bool,
    token: str | bool | None,
) -> torch.nn.Module:
    """Last-resort loader for custom models that break with lazy init."""
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file as load_safetensors
    from transformers import AutoModel

    with torch.device("cpu"):
        model = AutoModel.from_config(
            config,
            trust_remote_code=trust_remote_code,
            code_revision=code_revision,
            dtype=dtype,
        )

    # Load weights from safetensors (preferred) or pytorch bin.
    try:
        weight_path = hf_hub_download(
            model_id,
            "model.safetensors",
            revision=revision,
            cache_dir=cache_dir,
            force_download=force_download,
            local_files_only=local_files_only,
            token=token,
        )
        state_dict = load_safetensors(weight_path)
    except Exception:
        weight_path = hf_hub_download(
            model_id,
            "pytorch_model.bin",
            revision=revision,
            cache_dir=cache_dir,
            force_download=force_download,
            local_files_only=local_files_only,
            token=token,
        )
        state_dict = torch.load(weight_path, map_location="cpu", weights_only=True)

    incompatible = model.load_state_dict(state_dict, strict=False)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(
            "Manual custom-model load did not match the checkpoint: "
            f"missing={incompatible.missing_keys}, "
            f"unexpected={incompatible.unexpected_keys}"
        )
    return model.to(dtype=dtype)


class HFVisionEncoder(BaseEncoder):
    """Wraps any HuggingFace ``*VisionModel`` behind :meth:`encode_batch`.

    Performance features:
    - Explicit warmup to trigger CUDA kernels, JIT, and cudnn autotuning
    - channels_last memory format for tensor-core efficiency
    - Pinned memory + non-blocking H2D transfers
    - Optional DALI GPU preprocessing
    - Optional torch.compile with max-autotune
    """

    def __init__(
        self,
        config: EncoderConfig,
        device: str = "cuda",
        dtype: torch.dtype = torch.float16,
        compile_model: bool = False,
        use_dali: bool = False,
        cache_dir: str | os.PathLike[str] | None = None,
        force_download: bool = False,
        local_files_only: bool = False,
        token: str | bool | None = None,
    ) -> None:
        super().__init__(config)

        from transformers import AutoImageProcessor

        self.model_id = config.model_id
        self.embed_dim = config.embed_dim
        self.num_tokens = config.num_tokens
        self.device = device
        requested_device = torch.device(device)
        if requested_device.type == "cuda" and requested_device.index is None:
            requested_device = torch.device("cuda", torch.cuda.current_device())
        self._model_device = requested_device
        self.dtype = dtype if requested_device.type != "cpu" else torch.float32
        self._autocast = (
            config.autocast
            and requested_device.type == "cuda"
            and dtype in {torch.float16, torch.bfloat16}
        )
        self._model_dtype = (
            getattr(torch, config.model_dtype) if config.model_dtype else self.dtype
        )

        if not _is_immutable_revision(config.revision):
            raise ValueError(
                "Hugging Face encoders require an immutable 40-hex model revision"
            )
        revision = config.revision or None
        code_revision = config.code_revision or revision
        self.processor = AutoImageProcessor.from_pretrained(
            config.model_id,
            revision=revision,
            trust_remote_code=config.trust_remote_code,
            code_revision=code_revision,
            cache_dir=cache_dir,
            force_download=force_download,
            local_files_only=local_files_only,
            token=token,
        )
        self.model = _load_vision_model(
            config.model_id,
            self._model_dtype,
            revision,
            config.trust_remote_code,
            code_revision,
            cache_dir,
            force_download,
            local_files_only,
            token,
        )
        self._model_input_name = config.model_input_name
        self._output_field = config.output_field
        self._normalize = config.normalize
        self._pooling = config.pooling
        self._force_square = config.force_square
        self._resolution = config.resolution
        self.model = self.model.to(device).to(memory_format=torch.channels_last).eval()

        # DALI currently mirrors shortest-edge resize + square center crop.
        # Fall back rather than silently changing processors that stretch.
        self._dali: DALIPreprocessor | None = None
        proc_size = getattr(self.processor, "size", {})
        crop_size = getattr(self.processor, "crop_size", {})
        resize = proc_size.get("shortest_edge") if isinstance(proc_size, dict) else None
        crop = crop_size.get("height") if isinstance(crop_size, dict) else crop_size
        square_crop = isinstance(crop, int) and (
            not isinstance(crop_size, dict) or crop_size.get("width") == crop
        )
        dali_compatible = (
            isinstance(resize, int)
            and square_crop
            and getattr(self.processor, "do_center_crop", False)
        )
        if (
            use_dali
            and _dali_available()
            and self._model_device.type == "cuda"
            and dali_compatible
        ):
            proc_mean = getattr(self.processor, "image_mean", (0.485, 0.456, 0.406))
            proc_std = getattr(self.processor, "image_std", (0.229, 0.224, 0.225))
            self._dali = DALIPreprocessor(
                resize=resize,
                crop=crop,
                mean=tuple(proc_mean),
                std=tuple(proc_std),
                device_id=self._model_device.index or 0,
            )
            logger.info(
                "DALI GPU preprocessing enabled (resize=%d, crop=%d)", resize, crop
            )
        elif use_dali:
            logger.warning(
                "DALI unavailable or incompatible with this processor — "
                "using CPU preprocessing"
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
        """Run a dummy batch to trigger all lazy initialization."""
        logger.info("Warming up encoder...")
        dummy = [Image.new("RGB", (resolution, resolution))]
        with torch.inference_mode():
            self.encode_batch(dummy)
        if self._model_device.type == "cuda":
            torch.cuda.synchronize(self._model_device)
        logger.info("Warmup complete")

    def preprocess(self, media: list[MediaInput]) -> torch.Tensor:
        """Preprocess still images; sampled video clips are not supported.

        Uses DALI (GPU) if available, otherwise falls back to the HuggingFace
        image processor (CPU, pinned).
        """
        images = _require_still_images(media)
        if self._dali is not None:
            pv = self._dali(images)
            if not isinstance(pv, torch.Tensor):
                pv = torch.as_tensor(pv, device=self.device)
            if not pv.is_contiguous(memory_format=torch.channels_last):
                pv = pv.to(memory_format=torch.channels_last)
            return pv
        processor_kwargs: dict[str, object] = {}
        if getattr(self, "_force_square", False):
            processor_kwargs = {
                "size": {
                    "height": self._resolution,
                    "width": self._resolution,
                },
                "do_resize": True,
                "do_center_crop": False,
            }
        inputs = self.processor(
            images=images,
            return_tensors="pt",
            **processor_kwargs,
        )
        pv = inputs["pixel_values"]
        needs_channels_last = not pv.is_contiguous(memory_format=torch.channels_last)
        if self._model_device.type == "cpu":
            if needs_channels_last:
                pv = pv.to(memory_format=torch.channels_last)
        elif needs_channels_last:
            # Fuse the layout conversion and pinning into one host allocation
            # instead of copying once for each operation.
            pinned = torch.empty(
                pv.shape,
                dtype=pv.dtype,
                device="cpu",
                pin_memory=True,
                memory_format=torch.channels_last,
            )
            pinned.copy_(pv)
            pv = pinned
        elif not pv.is_pinned():
            pv = pv.pin_memory()
        return pv

    @torch.inference_mode()
    def encode_preprocessed(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """GPU: preprocessed pixel_values -> embeddings on CPU."""
        pv = pixel_values
        model_dtype = getattr(self, "_model_dtype", self.dtype)
        if pv.device != self._model_device or pv.dtype != model_dtype:
            pv = pv.to(
                self._model_device,
                dtype=model_dtype,
                non_blocking=True,
            )
        with torch.autocast(
            device_type=self._model_device.type,
            dtype=self.dtype,
            enabled=getattr(self, "_autocast", False),
        ):
            output = self.model(
                **{getattr(self, "_model_input_name", "pixel_values"): pv}
            )
        out = _extract_vision_output(
            output,
            getattr(self, "_output_field", "last_hidden_state"),
            normalize=getattr(self, "_normalize", False),
            pooling=getattr(self, "_pooling", "none"),
        )
        return self._finalize_embeddings(out, pixel_values.shape[0])

    @torch.inference_mode()
    def encode_batch(self, media: list[MediaInput]) -> torch.Tensor:
        return self.encode_preprocessed(self.preprocess(media))
