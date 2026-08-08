"""HuggingFace vision-model encoder (SigLIP2, CLIP, DINOv2, DINOv3, ...).

Inspired by production patterns from fal.ai's SigLIP2 endpoint:
- Explicit warmup to trigger CUDA/JIT/cudnn initialization before real work
- channels_last memory format for tensor-core efficiency
- Simple, direct preprocessing path
"""

from __future__ import annotations

import logging
import sys
import types
from typing import cast

import torch
from PIL import Image

from ..config import EncoderConfig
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


# Model types where we load the full model and extract .vision_model
# to avoid "UNEXPECTED key" warnings from loading a vision-only class
# against a checkpoint that contains both vision + text weights.
_FULL_MODEL_TYPES: set[str] = {"clip", "siglip", "siglip2"}

# Pure vision models — no text tower, safe to load directly.
_VISION_ONLY_MAP: dict[str, str] = {
    "dinov2": "Dinov2Model",
}


def _ensure_flash_attn_importable() -> None:
    """Install a no-op ``flash_attn`` shim so custom model files
    (e.g. InternViT) can be imported even when flash_attn is absent.

    The model will fall back to eager / sdpa attention at runtime.
    """
    try:
        import flash_attn  # noqa: F401

        return  # real package available, nothing to do
    except ImportError:
        pass

    stub = types.ModuleType("flash_attn")
    stub.__path__ = []  # type: ignore[attr-defined]

    def _not_installed(*args: object, **kwargs: object) -> None:
        raise RuntimeError(
            "flash_attn is not installed — model should use eager attention"
        )

    stub.flash_attn_func = _not_installed  # type: ignore[attr-defined]
    stub.flash_attn_varlen_func = _not_installed  # type: ignore[attr-defined]
    sys.modules["flash_attn"] = stub

    iface = types.ModuleType("flash_attn.flash_attn_interface")
    iface.flash_attn_func = _not_installed  # type: ignore[attr-defined]
    iface.flash_attn_varlen_func = _not_installed  # type: ignore[attr-defined]
    sys.modules["flash_attn.flash_attn_interface"] = iface

    bert = types.ModuleType("flash_attn.bert_padding")
    bert.pad_input = _not_installed  # type: ignore[attr-defined]
    bert.unpad_input = _not_installed  # type: ignore[attr-defined]
    bert.index_first_axis = _not_installed  # type: ignore[attr-defined]
    sys.modules["flash_attn.bert_padding"] = bert

    logger.info("Installed flash_attn stub — models will use eager attention")


def _load_vision_model(
    model_id: str,
    dtype: torch.dtype,
    revision: str | None,
    trust_remote_code: bool,
) -> torch.nn.Module:
    from transformers import AutoConfig, AutoModel

    config = AutoConfig.from_pretrained(
        model_id,
        revision=revision,
        trust_remote_code=trust_remote_code,
    )
    model_type = getattr(config, "model_type", "")

    # Pure vision architectures — load directly, all keys match.
    if model_type in _VISION_ONLY_MAP:
        import transformers

        cls = getattr(transformers, _VISION_ONLY_MAP[model_type])
        return cls.from_pretrained(model_id, revision=revision, dtype=dtype)

    # CLIP / SigLIP — load the *full* model (vision+text), then detach
    # the vision tower.  This way every key in the checkpoint is expected
    # and the "UNEXPECTED" report is silenced.
    if model_type in _FULL_MODEL_TYPES:
        full = AutoModel.from_pretrained(model_id, revision=revision, dtype=dtype)
        return full.vision_model

    # Models with custom code (InternViT, DINOv3, etc.)
    # Ensure flash_attn is importable so custom modeling files don't crash.
    _ensure_flash_attn_importable()

    try:
        full = AutoModel.from_pretrained(
            model_id,
            revision=revision,
            dtype=dtype,
            trust_remote_code=trust_remote_code,
            device_map=None,
            low_cpu_mem_usage=False,
        )
    except RuntimeError as exc:
        if "meta tensor" not in str(exc).lower():
            raise
        # Fallback: construct model from config on CPU, load state dict manually.
        logger.info("Meta-tensor error — falling back to manual weight loading")
        full = _load_custom_model_manual(model_id, dtype, revision, trust_remote_code)

    return full.vision_model if hasattr(full, "vision_model") else full


def _load_custom_model_manual(
    model_id: str,
    dtype: torch.dtype,
    revision: str | None,
    trust_remote_code: bool,
) -> torch.nn.Module:
    """Last-resort loader for custom models that break with lazy init."""
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file as load_safetensors
    from transformers import AutoConfig, AutoModel

    config = AutoConfig.from_pretrained(
        model_id,
        revision=revision,
        trust_remote_code=trust_remote_code,
    )

    # Instantiate with real CPU tensors — no meta device.
    with torch.device("cpu"):
        model = AutoModel.from_config(
            config,
            trust_remote_code=trust_remote_code,
            dtype=dtype,
        )

    # Load weights from safetensors (preferred) or pytorch bin.
    try:
        weight_path = hf_hub_download(model_id, "model.safetensors", revision=revision)
        state_dict = load_safetensors(weight_path)
    except Exception:
        weight_path = hf_hub_download(model_id, "pytorch_model.bin", revision=revision)
        state_dict = torch.load(weight_path, map_location="cpu", weights_only=True)

    model.load_state_dict(state_dict, strict=False)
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
        compile_model: bool = True,
        use_dali: bool = False,
    ) -> None:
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

        if config.trust_remote_code and not config.revision:
            raise ValueError("trust_remote_code requires an immutable model revision")
        revision = config.revision or None
        self.processor = AutoImageProcessor.from_pretrained(
            config.model_id,
            revision=revision,
            trust_remote_code=config.trust_remote_code,
        )
        self.model = _load_vision_model(
            config.model_id,
            self.dtype,
            revision,
            config.trust_remote_code,
        )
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
        if compile_model:
            try:
                logger.info("Compiling model (first batch will be slow)...")
                self.model = torch.compile(eager_model, dynamic=True)
                self._warmup(config.resolution)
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
        inputs = self.processor(images=images, return_tensors="pt")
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
        if pv.device != self._model_device or pv.dtype != self.dtype:
            pv = pv.to(self._model_device, dtype=self.dtype, non_blocking=True)
        out = self.model(pixel_values=pv).last_hidden_state
        if out.dtype != torch.float16:
            out = out.to(torch.float16)
        if out.device.type != "cpu":
            out = out.cpu()
        return out

    @torch.inference_mode()
    def encode_batch(self, media: list[MediaInput]) -> torch.Tensor:
        return self.encode_preprocessed(self.preprocess(media))
