"""Pipelined extraction: dataset -> encoder -> shards -> HF Hub.

Three-stage pipeline:
  Stage 1 (CPU thread) : preprocess next batch of images
  Stage 2 (GPU)        : encode the previous batch
  Stage 3 (BG thread)  : save + upload completed shards
Stages overlap in steady state, with bounded upload back-pressure.
"""

from __future__ import annotations

import json
import logging
import re
import time
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, replace
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as package_version
from pathlib import Path
from threading import Lock

import torch
from datasets import load_dataset
from huggingface_hub import HfApi
from PIL import Image
from tqdm.auto import tqdm

from .batch_upload import upload_config_and_readme, upload_shard_batched
from .config import DatasetConfig, EncoderConfig
from .encoders.base import BaseEncoder
from .media import MediaInput, prepare_media
from .version import __version__

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------
# Background uploader — never block the GPU on network I/O
# ------------------------------------------------------------------


class _BackgroundUploader:
    """Saves + uploads shards in a background thread using batched commits."""

    def __init__(
        self,
        api: HfApi,
        repo_id: str,
        delete_local: bool = True,
    ) -> None:
        self._api = api
        self._repo_id = repo_id
        self._delete = delete_local
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="upload")
        self._pending: Future | None = None
        self._lock = Lock()

    def submit(
        self,
        tensors: dict[str, torch.Tensor],
        metadata: list[dict],
        shard_idx: int,
        output_dir: Path,
    ) -> None:
        """Submit a shard for background save+upload. Back-pressure: blocks
        only if the previous upload hasn't finished yet."""
        self.wait()
        self._pending = self._pool.submit(
            upload_shard_batched,
            self._api,
            self._repo_id,
            tensors,
            metadata,
            shard_idx,
            output_dir,
            self._delete,
        )

    def wait(self) -> None:
        with self._lock:
            pending = self._pending
            self._pending = None
        if pending is not None:
            pending.result()

    def shutdown(self) -> None:
        try:
            self.wait()
        finally:
            self._pool.shutdown(wait=True)


# ------------------------------------------------------------------
# Parallel image preprocessing
# ------------------------------------------------------------------


def _prepare_image(img: Image.Image | None) -> Image.Image | None:
    prepared = prepare_media(img, "image", 1)
    if not isinstance(prepared, Image.Image):
        return None
    try:
        if min(prepared.size) < 10:
            if prepared is not img:
                prepared.close()
            return None
    except Exception:
        if prepared is not img:
            try:
                prepared.close()
            except Exception:
                pass
        return None
    return prepared


def _prepare_images_parallel(
    images: list[Image.Image | None],
    pool: ThreadPoolExecutor,
) -> list[Image.Image | None]:
    if len(images) < 2:
        return [_prepare_image(images[0])] if images else []
    return list(pool.map(_prepare_image, images))


def _prepare_media_parallel(
    values: list[object],
    config: DatasetConfig,
    target_frames: int,
    pool: ThreadPoolExecutor,
    video_backend: str,
    video_device: int | None,
) -> list[MediaInput | None]:
    if config.media_type == "image":
        return _prepare_images_parallel(values, pool)
    if len(values) < 2:
        return (
            [
                prepare_media(
                    values[0],
                    config.media_type,
                    target_frames,
                    video_backend=video_backend,
                    video_device=video_device,
                )
            ]
            if values
            else []
        )
    return list(
        pool.map(
            lambda value: prepare_media(
                value,
                config.media_type,
                target_frames,
                video_backend=video_backend,
                video_device=video_device,
            ),
            values,
        )
    )


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------


def _extract_images(
    sample: dict,
    config: DatasetConfig,
) -> list[object]:
    if config.image_column not in sample:
        raise KeyError(f"Dataset row is missing image column {config.image_column!r}")
    value = sample[config.image_column]
    if config.multi_image:
        if not isinstance(value, (list, tuple)):
            raise TypeError(
                f"Dataset column {config.image_column!r} must contain an image list"
            )
        return list(value)
    if isinstance(value, (list, tuple)):
        raise TypeError(
            f"Dataset column {config.image_column!r} must contain one image"
        )
    return [value]


def _extract_media(sample: dict, config: DatasetConfig) -> list[object]:
    if config.media_type == "video":
        if config.video_column not in sample:
            raise KeyError(
                f"Dataset row is missing video column {config.video_column!r}"
            )
        value = sample[config.video_column]
        if isinstance(value, (list, tuple)):
            raise TypeError(
                f"Dataset column {config.video_column!r} must contain one video"
            )
        return [value]
    return _extract_images(sample, config)


def _configure_dataset_stream(ds: object, config: DatasetConfig) -> object:
    """Select only the media column and defer typed media decoding to workers."""
    features = getattr(ds, "features", None)
    if features is None:
        return ds
    column = (
        config.video_column if config.media_type == "video" else config.image_column
    )
    if column not in features:
        raise KeyError(f"Dataset schema is missing media column {column!r}")

    from datasets import Image as DatasetImage
    from datasets import Value as DatasetValue

    feature = features[column]
    lazy_feature = None

    def supported_value(value: object) -> bool:
        return isinstance(value, DatasetValue) and value.dtype in {
            "string",
            "large_string",
            "binary",
            "large_binary",
        }

    if config.media_type == "image":
        if config.multi_image:
            nested = getattr(feature, "feature", None)
            if isinstance(nested, DatasetImage):
                lazy_feature = replace(feature, feature=replace(nested, decode=False))
            elif not supported_value(nested):
                raise TypeError(
                    f"Dataset column {column!r} must be a sequence of images, "
                    "paths, or encoded bytes"
                )
        elif isinstance(feature, DatasetImage):
            lazy_feature = replace(feature, decode=False)
        elif not supported_value(feature):
            raise TypeError(
                f"Dataset column {column!r} must contain images, paths, or encoded bytes"
            )
    else:
        try:
            from datasets import Video as DatasetVideo
        except ImportError:
            DatasetVideo = None
        if DatasetVideo is not None and isinstance(feature, DatasetVideo):
            lazy_feature = replace(feature, decode=False)

    selected = ds.select_columns([column])
    return (
        selected.cast_column(column, lazy_feature)
        if lazy_feature is not None
        else selected
    )


def _preprocess_safe(
    encoder: BaseEncoder,
    media: list[MediaInput],
) -> object:
    """CPU-only preprocessing — safe to run in a background thread."""
    try:
        return encoder.preprocess(media)
    except Exception as exc:
        logger.warning("Batch preprocess failed (%d items): %s", len(media), exc)
        return None


def _encode_preprocessed_safe(
    encoder: BaseEncoder,
    preprocessed: object,
    media: list[MediaInput],
    metadata: list[dict],
) -> tuple[torch.Tensor | None, list[dict]]:
    """GPU encoding with per-item fallback on failure."""
    if preprocessed is not None:
        try:
            return encoder.encode_preprocessed(preprocessed), metadata
        except Exception as exc:
            logger.warning(
                "Batch encode failed (%d items): %s — per-item fallback",
                len(media),
                exc,
            )
    embs, metas = [], []
    failures: list[tuple[dict, Exception]] = []
    for item, meta in zip(media, metadata):
        try:
            embs.append(encoder.encode_batch([item]))
            metas.append(meta)
        except Exception as exc:
            failures.append((meta, exc))
    if failures:
        failed_meta, exc = failures[0]
        raise RuntimeError(
            f"Encoder failed for {len(failures)} media item(s); "
            f"first position={failed_meta}"
        ) from exc
    if embs:
        return torch.cat(embs, dim=0), metas
    return None, []


def _encode_safe(
    encoder: BaseEncoder,
    media: list[MediaInput],
    metadata: list[dict],
) -> tuple[torch.Tensor | None, list[dict]]:
    """Synchronous encode (used for drain / fallback)."""
    try:
        return encoder.encode_batch(media), metadata
    except Exception as exc:
        logger.warning(
            "Batch failed (%d items): %s — per-item fallback", len(media), exc
        )
        embs, metas = [], []
        failures: list[tuple[dict, Exception]] = []
        for item, meta in zip(media, metadata):
            try:
                embs.append(encoder.encode_batch([item]))
                metas.append(meta)
            except Exception as item_exc:
                failures.append((meta, item_exc))
        if failures:
            failed_meta, item_exc = failures[0]
            raise RuntimeError(
                f"Encoder failed for {len(failures)} media item(s); "
                f"first position={failed_meta}"
            ) from item_exc
        if embs:
            return torch.cat(embs, dim=0), metas
        return None, []


def _encoder_runtime_contract(encoder: BaseEncoder) -> dict[str, object]:
    contract: dict[str, object] = {
        "implementation": (f"{type(encoder).__module__}.{type(encoder).__qualname__}"),
    }
    precision: dict[str, str] = {}
    for name in ("dtype", "_dtype", "_input_dtype", "_model_dtype"):
        value = getattr(encoder, name, None)
        if isinstance(value, torch.dtype):
            precision[name.removeprefix("_")] = str(value)
    contract["compiled"] = bool(getattr(encoder, "_compiled", False))
    if precision:
        contract["precision"] = precision
    libraries: dict[str, str] = {
        "torch": torch.__version__,
        "vision-embeddings": __version__,
    }
    distributions = [
        "transformers",
        "datasets",
        "torchvision",
        "Pillow",
        "timm",
        "av",
        "PyNvVideoCodec",
    ]
    if getattr(encoder, "_dali", False):
        distributions.extend(
            ("nvidia-dali", "nvidia-dali-cuda110", "nvidia-dali-cuda120")
        )
    for distribution in distributions:
        try:
            libraries[distribution] = package_version(distribution)
        except PackageNotFoundError:
            continue
    contract["libraries"] = libraries

    preprocessors: dict[str, str] = {}
    for name in (
        "processor",
        "image_processor",
        "video_processor",
        "transform",
        "_hub_processor",
    ):
        value = getattr(encoder, name, None)
        if value is not None:
            preprocessors[name.removeprefix("_")] = (
                f"{type(value).__module__}.{type(value).__qualname__}"
            )
    dali = getattr(encoder, "_dali", None)
    if dali is not None:
        preprocessors["backend"] = f"{type(dali).__module__}.{type(dali).__qualname__}"
    if preprocessors:
        contract["preprocessors"] = preprocessors
    return contract


def _resume_state(
    api: HfApi,
    repo_id: str,
    expected: dict[str, object] | None = None,
) -> tuple[int, int, int]:
    """Return paired-shard count, next source index, and saved row count."""
    files = set(api.list_repo_files(repo_id, repo_type="dataset"))
    shard_files: dict[int, set[str]] = {}
    shard_paths: dict[int, list[str]] = {}
    pattern = re.compile(r"^shards/shard_(\d{6,})\.(safetensors|json)$")
    for filename in files:
        match = pattern.fullmatch(filename)
        if match:
            index = int(match.group(1))
            shard_files.setdefault(index, set()).add(match.group(2))
            shard_paths.setdefault(index, []).append(filename)

    incomplete = sorted(
        index
        for index, extensions in shard_files.items()
        if extensions != {"safetensors", "json"}
    )
    if incomplete:
        orphan_paths = sorted(
            path for index in incomplete for path in shard_paths[index]
        )
        raise RuntimeError(
            f"Incomplete shard pair in {repo_id}; orphan remote paths: "
            f"{', '.join(orphan_paths)}. These paths must be removed before resume"
        )
    paired = {
        index
        for index, extensions in shard_files.items()
        if extensions == {"safetensors", "json"}
    }
    count = 0
    while count in paired:
        count += 1
    if any(index > count for index in shard_files):
        raise RuntimeError(
            f"Non-contiguous shard files in {repo_id}; refusing unsafe resume"
        )

    config: dict[str, object] | None = None
    if "config.json" in files:
        config_path = api.hf_hub_download(repo_id, "config.json", repo_type="dataset")
        config = json.loads(Path(config_path).read_text(encoding="utf-8"))
        if not isinstance(config, dict):
            raise RuntimeError(f"Invalid resume manifest in {repo_id}/config.json")
        if expected is not None:
            if config.get("resume_version", 0) < 3:
                raise RuntimeError(
                    f"Resume manifest for {repo_id} predates the complete "
                    "encoder contract; refusing unsafe resume"
                )
            mismatches = [
                key
                for key, value in expected.items()
                if key not in config or config[key] != value
            ]
            if mismatches:
                raise RuntimeError(
                    f"Resume contract mismatch for {repo_id}: {', '.join(mismatches)}"
                )
    if count == 0:
        if config is None:
            return 0, 0, 0
        manifest_shards = config.get("total_shards")
        manifest_cursor = config.get("next_global_idx")
        manifest_total = config.get("total_images")
        valid = (
            isinstance(manifest_shards, int)
            and not isinstance(manifest_shards, bool)
            and manifest_shards == 0
            and isinstance(manifest_cursor, int)
            and not isinstance(manifest_cursor, bool)
            and manifest_cursor >= 0
            and isinstance(manifest_total, int)
            and not isinstance(manifest_total, bool)
            and manifest_total == 0
        )
        if not valid:
            raise RuntimeError(
                f"Resume manifest counters disagree with shard metadata in {repo_id}"
            )
        return 0, manifest_cursor, 0

    if config is None and expected is not None:
        raise RuntimeError(
            f"Missing resume manifest for {repo_id}; refusing unsafe resume"
        )

    total_images = 0
    cursor = None
    for index in range(count):
        metadata_name = f"shards/shard_{index:06d}.json"
        metadata_path = api.hf_hub_download(
            repo_id,
            metadata_name,
            repo_type="dataset",
        )
        metadata = json.loads(Path(metadata_path).read_text(encoding="utf-8"))
        if not isinstance(metadata, list) or not metadata:
            raise RuntimeError(f"Invalid resume metadata in {repo_id}/{metadata_name}")
        total_images += len(metadata)
        for item in metadata:
            item_cursor = item.get("global_idx") if isinstance(item, dict) else None
            if (
                not isinstance(item_cursor, int)
                or isinstance(item_cursor, bool)
                or item_cursor < 0
                or (cursor is not None and item_cursor <= cursor)
            ):
                raise RuntimeError(
                    f"Invalid resume cursor in {repo_id}/{metadata_name}"
                )
            cursor = item_cursor
    metadata_cursor = cursor + 1
    if config is not None:
        manifest_shards = config.get("total_shards")
        valid_shards = (
            isinstance(manifest_shards, int)
            and not isinstance(manifest_shards, bool)
            and 0 <= manifest_shards <= count
        )
        if not valid_shards:
            raise RuntimeError(
                f"Resume manifest counters disagree with shard metadata in {repo_id}"
            )
        if manifest_shards == count:
            manifest_cursor = config.get("next_global_idx")
            manifest_total = config.get("total_images")
            valid_cursor = (
                isinstance(manifest_cursor, int)
                and not isinstance(manifest_cursor, bool)
                and manifest_cursor >= metadata_cursor
            )
            valid_total = (
                isinstance(manifest_total, int)
                and not isinstance(manifest_total, bool)
                and manifest_total == total_images
            )
            if not valid_cursor or not valid_total:
                raise RuntimeError(
                    f"Resume manifest counters disagree with shard metadata in {repo_id}"
                )
            return count, manifest_cursor, total_images
    return count, metadata_cursor, total_images


def _build_shard_tensors(
    emb: torch.Tensor,
    save_mode: str,
) -> dict[str, torch.Tensor]:
    tensors: dict[str, torch.Tensor] = {}
    if save_mode == "pooled":
        tensors["embeddings"] = emb.mean(dim=1) if emb.ndim == 3 else emb
    elif save_mode == "both":
        tensors["embeddings"] = emb
        tensors["pooled"] = emb.mean(dim=1) if emb.ndim == 3 else emb
    else:
        tensors["embeddings"] = emb
    return tensors


_MAX_SHARD_BYTES = 2 * 1024**3


def _bounded_shard_size(
    config: EncoderConfig,
    requested: int,
    save_mode: str,
) -> int:
    """Cap shard rows so one float16 safetensors payload stays near 2 GiB."""
    pooled_bytes = config.embed_dim * 2
    token_bytes = config.num_tokens * pooled_bytes
    row_bytes = pooled_bytes if save_mode == "pooled" else token_bytes
    if save_mode == "both":
        row_bytes += pooled_bytes
    if row_bytes <= 0:
        raise ValueError("Encoder dimensions must be positive")
    return min(requested, max(1, _MAX_SHARD_BYTES // row_bytes))


def _generate_readme(encoder_id: str, name: str, cfg: dict) -> str:
    seq, dim = cfg.get("seq_len", "?"), cfg.get("embed_dim", "?")
    mode = cfg.get("save_mode", "tokens")
    shape = f"[shard, {dim}]" if mode == "pooled" else f"[shard, {seq}, {dim}]"
    return (
        "---\nlicense: apache-2.0\ntags:\n- vision-embeddings\n"
        f"- {name}\n---\n\n"
        f"# Vision embeddings: {name}\n\n"
        f"Pre-computed embeddings via `{encoder_id}`.\n\n"
        f"| Field | Value |\n| --- | --- |\n"
        f"| Encoder | `{encoder_id}` |\n"
        f"| Dataset | `{cfg.get('dataset', '')}` |\n"
        f"| Subset | `{cfg.get('subset', 'N/A')}` |\n"
        f"| Saved embeddings | {cfg.get('total_images', 0)} |\n"
        f"| Shards | {cfg.get('total_shards', 0)} |\n"
        f"| Save mode | `{mode}` |\n"
        f"| Shape | `{shape}` |\n\n"
        "```python\n"
        "from safetensors.torch import load_file\n\n"
        'shard = load_file("shards/shard_000000.safetensors")\n'
        f'emb = shard["embeddings"]  # {shape}\n'
        "```\n"
    )


# ------------------------------------------------------------------
# Public API
# ------------------------------------------------------------------


def process_dataset(
    encoder: BaseEncoder,
    dataset_config: DatasetConfig,
    encoder_config: EncoderConfig,
    dataset_name: str,
    repo_id: str,
    output_dir: str = "/tmp/embedding_cache",
    shard_size: int = 1000,
    batch_size: int = 64,
    max_images: int = 0,
    save_mode: str = "tokens",
    hf_token: str | None = None,
    delete_local: bool = True,
    num_prep_workers: int = 4,
    video_backend: str = "pyav",
) -> None:
    """Stream a dataset, encode media items, shard, and upload to HF Hub.

    Three-stage pipeline:
      1. CPU thread preprocesses the next encoder batch
      2. GPU encodes the previous batch
      3. Background thread saves + uploads completed shards

    Resume-safe: detects existing shards in *repo_id* and skips ahead.
    """
    if shard_size <= 0:
        raise ValueError("shard_size must be positive")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if max_images < 0:
        raise ValueError("max_images cannot be negative")
    if num_prep_workers <= 0:
        raise ValueError("num_prep_workers must be positive")
    if save_mode not in {"tokens", "pooled", "both"}:
        raise ValueError("save_mode must be tokens, pooled, or both")
    if video_backend not in {"pyav", "nvdec"}:
        raise ValueError("video_backend must be pyav or nvdec")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", dataset_name):
        raise ValueError("dataset_name must be one safe path component")
    if not re.fullmatch(r"[0-9a-f]{40}", dataset_config.revision):
        raise ValueError("dataset revision must be an immutable 40-hex commit")
    encoder_device = torch.device(getattr(encoder, "device", "cpu"))
    video_device: int | None = None
    if encoder_device.type == "cuda":
        video_device = (
            encoder_device.index
            if encoder_device.index is not None
            else torch.cuda.current_device()
        )
    requested_shard_size = shard_size
    shard_size = _bounded_shard_size(encoder_config, shard_size, save_mode)
    if shard_size != requested_shard_size:
        logger.warning(
            "Capping shard_size from %d to %d to keep each shard near 2 GiB",
            requested_shard_size,
            shard_size,
        )
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")

    api = HfApi(token=hf_token)
    api.create_repo(repo_id, repo_type="dataset", exist_ok=True)

    media_column = (
        dataset_config.video_column
        if dataset_config.media_type == "video"
        else dataset_config.image_column
    )
    encoder_runtime = _encoder_runtime_contract(encoder)
    resume_contract = {
        "encoder": encoder.model_id,
        "dataset": dataset_config.hf_id,
        "encoder_revision": encoder_config.revision or None,
        "encoder_config": asdict(encoder_config),
        "encoder_runtime": encoder_runtime,
        "dataset_revision": dataset_config.revision or None,
        "subset": dataset_config.subset,
        "split": dataset_config.split,
        "media_type": dataset_config.media_type,
        "media_column": media_column,
        "video_backend": video_backend,
        "embed_dim": encoder_config.embed_dim,
        "seq_len": encoder_config.num_tokens,
        "save_mode": save_mode,
    }
    existing, skip_count, existing_images = _resume_state(
        api,
        repo_id,
        resume_contract,
    )
    if existing:
        print(f"Resuming {dataset_name}: {existing} shards, skipping {skip_count} imgs")

    ds = load_dataset(
        dataset_config.hf_id,
        name=dataset_config.subset,
        split=dataset_config.split,
        streaming=True,
        revision=dataset_config.revision or None,
        trust_remote_code=dataset_config.trust_remote_code,
        token=hf_token,
    )
    ds = _configure_dataset_stream(ds, dataset_config)

    out = Path(output_dir) / dataset_name
    out.mkdir(parents=True, exist_ok=True)

    uploader = _BackgroundUploader(api, repo_id, delete_local)
    prep_pool = ThreadPoolExecutor(
        max_workers=num_prep_workers,
        thread_name_prefix="prep",
    )
    # Single-thread pool for CPU preprocessing — overlaps with GPU encode
    prefetch_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="prefetch")

    shard_idx = existing
    img_buf: list[MediaInput] = []
    meta_buf: list[dict] = []
    # Ordered encoded batches; materialize each shard only when it is emitted.
    shard_chunks: deque[tuple[torch.Tensor, list[dict]]] = deque()
    shard_fill = 0
    global_idx = 0
    emitted_new = 0
    t0 = time.time()
    pbar = tqdm(desc=f"{dataset_name} [shard {shard_idx}]", unit="img")

    # Double-buffer state: previous batch being preprocessed on CPU
    prefetch_future: Future | None = None
    prefetch_images: list[MediaInput] = []
    prefetch_meta: list[dict] = []

    def _take_shard(count: int) -> tuple[torch.Tensor, list[dict]]:
        """Consume an ordered shard, concatenating its chunks at most once."""
        nonlocal shard_fill
        remaining = count
        tensor_parts: list[torch.Tensor] = []
        metadata: list[dict] = []

        while remaining:
            embs, metas = shard_chunks.popleft()
            take = min(remaining, embs.shape[0])
            if take == embs.shape[0]:
                tensor_parts.append(embs)
                metadata.extend(metas)
            else:
                tensor_parts.append(embs[:take])
                metadata.extend(metas[:take])
                shard_chunks.appendleft((embs[take:], metas[take:]))
            remaining -= take

        shard_fill -= count
        shard = (
            tensor_parts[0]
            if len(tensor_parts) == 1
            else torch.cat(tensor_parts, dim=0)
        )
        if not shard.is_contiguous():
            shard = shard.contiguous()
        return shard, metadata

    def _flush_shard_buf() -> None:
        """Emit all complete shards accumulated in the ordered chunk queue."""
        nonlocal shard_idx
        while shard_fill >= shard_size:
            emit_emb, emit_meta = _take_shard(shard_size)
            shard_tensors = _build_shard_tensors(emit_emb, save_mode)
            uploader.submit(shard_tensors, emit_meta, shard_idx, out)
            shard_idx += 1
            elapsed = time.time() - t0
            speed = emitted_new / max(elapsed, 1)
            pbar.set_description(
                f"{dataset_name} [shard {shard_idx}] {speed:.0f} img/s"
            )

    def _accumulate(embs: torch.Tensor, metas: list[dict]) -> None:
        """Append a batch, reducing pooled-only data before shard buffering."""
        nonlocal shard_fill
        chunk = embs.detach()
        if save_mode == "pooled" and chunk.ndim == 3:
            chunk = chunk.mean(dim=1)
        chunk = chunk.cpu()
        if not chunk.is_contiguous():
            chunk = chunk.contiguous()
        shard_chunks.append((chunk, metas))
        shard_fill += chunk.shape[0]

    def _consume_encoded(
        preprocessed: object,
        media: list[MediaInput],
        metadata: list[dict],
    ) -> None:
        nonlocal emitted_new
        embs, metas = _encode_preprocessed_safe(
            encoder,
            preprocessed,
            media,
            metadata,
        )
        if embs is None:
            return
        if not isinstance(embs, torch.Tensor) or embs.ndim < 1:
            raise TypeError("Encoder must return a batched tensor")
        if embs.shape[0] != len(metas):
            raise ValueError(
                "Encoder batch size does not match its source metadata: "
                f"{embs.shape[0]} != {len(metas)}"
            )
        if max_images:
            take = min(embs.shape[0], max_images - emitted_new)
            embs = embs[:take]
            metas = metas[:take]
        ok = embs.shape[0]
        if ok:
            _accumulate(embs, metas)
            emitted_new += ok
            pbar.update(ok)

    def _consume_direct(
        media: list[MediaInput],
        metadata: list[dict],
    ) -> None:
        """Synchronously process an output-capped batch without over-reading."""
        try:
            _consume_encoded(_preprocess_safe(encoder, media), media, metadata)
        finally:
            for item in media:
                item.close()

    def _consume_prefetch(
        future: Future,
        media: list[MediaInput],
        metadata: list[dict],
    ) -> None:
        """Encode one owned prefetch batch and always release its media."""
        try:
            _consume_encoded(future.result(), media, metadata)
        finally:
            for item in media:
                item.close()

    def _drain_prefetch() -> None:
        """Encode and release the in-flight prefetch batch."""
        nonlocal prefetch_future, prefetch_images, prefetch_meta
        if prefetch_future is None:
            return
        future = prefetch_future
        media = prefetch_images
        metadata = prefetch_meta
        prefetch_future = None
        prefetch_images = []
        prefetch_meta = []
        _consume_prefetch(future, media, metadata)

    def _rotate_prefetch(
        media: list[MediaInput],
        metadata: list[dict],
    ) -> None:
        """Own the next CPU batch before encoding the previous batch."""
        nonlocal prefetch_future, prefetch_images, prefetch_meta
        previous = (prefetch_future, prefetch_images, prefetch_meta)
        prefetch_future = prefetch_pool.submit(_preprocess_safe, encoder, media)
        prefetch_images = media
        prefetch_meta = metadata
        if previous[0] is not None:
            _consume_prefetch(*previous)

    try:
        for sample_idx, sample in enumerate(ds):
            if max_images and emitted_new >= max_images:
                break
            raw_media = _extract_media(sample, dataset_config)

            item_offset = 0
            if global_idx < skip_count:
                item_offset = min(skip_count - global_idx, len(raw_media))
                global_idx += item_offset
                raw_media = raw_media[item_offset:]
            candidate_offset = 0
            while candidate_offset < len(raw_media):
                chunk_size = len(raw_media) - candidate_offset
                if max_images:
                    remaining_outputs = max_images - emitted_new - len(img_buf)
                    if remaining_outputs <= 0:
                        break
                    chunk_size = min(chunk_size, remaining_outputs)
                raw_chunk = raw_media[candidate_offset : candidate_offset + chunk_size]
                prepared = _prepare_media_parallel(
                    raw_chunk,
                    dataset_config,
                    encoder_config.frames_per_clip,
                    prep_pool,
                    video_backend,
                    video_device,
                )

                for relative_idx, item in enumerate(prepared):
                    item_idx = item_offset + candidate_offset + relative_idx
                    if item is None:
                        global_idx += 1
                        continue

                    img_buf.append(item)
                    if dataset_config.media_type == "video":
                        metadata = {
                            "global_idx": global_idx,
                            "sample_idx": sample_idx,
                            "video_idx": item_idx,
                        }
                    else:
                        metadata = {
                            "global_idx": global_idx,
                            "sample_idx": sample_idx,
                            "image_idx": item_idx,
                        }
                    meta_buf.append(metadata)
                    global_idx += 1

                    if len(img_buf) >= batch_size or (
                        max_images and len(img_buf) >= max_images - emitted_new
                    ):
                        if max_images:
                            _consume_direct(img_buf, meta_buf)
                        else:
                            # Queue current CPU work first, then encode the previous
                            # batch while this batch is being preprocessed.
                            _rotate_prefetch(img_buf, meta_buf)
                        _flush_shard_buf()
                        img_buf, meta_buf = [], []

                candidate_offset += chunk_size
                if max_images and emitted_new >= max_images:
                    break
            if max_images and emitted_new >= max_images:
                break

        if global_idx < skip_count:
            raise RuntimeError(
                "Dataset ended before the persisted resume cursor; "
                "refusing to rewrite source state"
            )

        # A partial batch can preprocess while the last full batch encodes.
        if img_buf:
            if max_images:
                _consume_direct(img_buf, meta_buf)
            else:
                _rotate_prefetch(img_buf, meta_buf)
            img_buf, meta_buf = [], []

        # Drain the final in-flight batch, then emit every newly complete shard.
        _drain_prefetch()
        _flush_shard_buf()

        # Flush any partial shard.
        if shard_fill > 0:
            emit_emb, emit_meta = _take_shard(shard_fill)
            shard_tensors = _build_shard_tensors(emit_emb, save_mode)
            uploader.submit(shard_tensors, emit_meta, shard_idx, out)
            shard_idx += 1

    finally:
        try:
            uploader.shutdown()
        finally:
            try:
                prefetch_pool.shutdown(wait=True, cancel_futures=True)
            finally:
                prep_pool.shutdown(wait=True, cancel_futures=True)
                for image in [*prefetch_images, *img_buf]:
                    image.close()
                pbar.close()

    config_data = {
        "encoder": encoder.model_id,
        "dataset": dataset_config.hf_id,
        "encoder_revision": encoder_config.revision or None,
        "encoder_config": asdict(encoder_config),
        "encoder_runtime": encoder_runtime,
        "dataset_revision": dataset_config.revision or None,
        "subset": dataset_config.subset,
        "split": dataset_config.split,
        "media_type": dataset_config.media_type,
        "media_column": media_column,
        "video_backend": video_backend,
        "total_images": existing_images + emitted_new,
        "resume_version": 3,
        "next_global_idx": global_idx,
        "total_shards": shard_idx,
        "shard_size": shard_size,
        "embed_dim": encoder_config.embed_dim,
        "seq_len": encoder_config.num_tokens,
        "save_mode": save_mode,
    }
    cfg_path = out / "config.json"
    cfg_path.write_text(json.dumps(config_data, indent=2))
    readme = out / "README.md"
    readme.write_text(_generate_readme(encoder.model_id, dataset_name, config_data))
    upload_config_and_readme(api, repo_id, cfg_path, readme, delete_local)

    elapsed = time.time() - t0
    print(
        f"Done: {dataset_name} -> {repo_id}  "
        f"({shard_idx} shards, {existing_images + emitted_new} imgs, {elapsed:.0f}s)"
    )
