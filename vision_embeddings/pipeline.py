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
) -> list[Image.Image | None]:
    if config.multi_image:
        return list(sample.get(config.image_column) or [])
    return [sample.get(config.image_column)]


def _extract_media(sample: dict, config: DatasetConfig) -> list[object]:
    if config.media_type == "video":
        return [sample.get(config.video_column)]
    return _extract_images(sample, config)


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
    for item, meta in zip(media, metadata):
        try:
            embs.append(encoder.encode_batch([item]))
            metas.append(meta)
        except Exception:
            continue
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
        for item, meta in zip(media, metadata):
            try:
                embs.append(encoder.encode_batch([item]))
                metas.append(meta)
            except Exception:
                continue
        if embs:
            return torch.cat(embs, dim=0), metas
        return None, []


def _resume_state(
    api: HfApi,
    repo_id: str,
    expected: dict[str, object] | None = None,
) -> tuple[int, int]:
    """Return the contiguous paired-shard count and next source-image index."""
    files = set(api.list_repo_files(repo_id, repo_type="dataset"))
    shard_files: dict[int, set[str]] = {}
    pattern = re.compile(r"^shards/shard_(\d{6,})\.(safetensors|json)$")
    for filename in files:
        match = pattern.fullmatch(filename)
        if match:
            shard_files.setdefault(int(match.group(1)), set()).add(match.group(2))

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
    if count == 0:
        return 0, 0

    if "config.json" in files:
        config_path = api.hf_hub_download(repo_id, "config.json", repo_type="dataset")
        config = json.loads(Path(config_path).read_text(encoding="utf-8"))
        if expected is not None:
            strict_manifest = config.get("resume_version", 0) >= 1
            mismatches: list[str] = []
            for key, value in expected.items():
                if key in config:
                    if config[key] != value:
                        mismatches.append(key)
                elif key == "media_type":
                    # Manifests written before media ingestion were image-only.
                    if value != "image":
                        mismatches.append(key)
                elif (
                    key == "media_column"
                    and "media_type" not in config
                    and expected.get("media_type") == "image"
                ):
                    # Legacy image manifests did not persist their source column.
                    continue
                elif strict_manifest:
                    mismatches.append(key)
            if mismatches:
                raise RuntimeError(
                    f"Resume contract mismatch for {repo_id}: {', '.join(mismatches)}"
                )
        if config.get("total_shards") == count:
            cursor = config.get("next_global_idx", config.get("total_images"))
            if isinstance(cursor, int) and not isinstance(cursor, bool) and cursor >= 0:
                return count, cursor

    metadata_name = f"shards/shard_{count - 1:06d}.json"
    metadata_path = api.hf_hub_download(repo_id, metadata_name, repo_type="dataset")
    metadata = json.loads(Path(metadata_path).read_text(encoding="utf-8"))
    if not isinstance(metadata, list) or not metadata:
        raise RuntimeError(f"Invalid resume metadata in {repo_id}/{metadata_name}")
    cursor = metadata[-1].get("global_idx")
    if not isinstance(cursor, int) or isinstance(cursor, bool) or cursor < 0:
        raise RuntimeError(f"Invalid resume cursor in {repo_id}/{metadata_name}")
    return count, cursor + 1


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
        f"| Source image positions | {cfg.get('total_images', 0)} |\n"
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
    if dataset_config.trust_remote_code and not dataset_config.revision:
        raise ValueError("trust_remote_code requires an immutable dataset revision")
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
    resume_contract = {
        "encoder": encoder.model_id,
        "dataset": dataset_config.hf_id,
        "encoder_revision": encoder_config.revision or None,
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
    existing, skip_count = _resume_state(api, repo_id, resume_contract)
    if existing:
        print(f"Resuming {dataset_name}: {existing} shards, skipping {skip_count} imgs")

    ds = load_dataset(
        dataset_config.hf_id,
        name=dataset_config.subset,
        split=dataset_config.split,
        streaming=True,
        revision=dataset_config.revision or None,
        trust_remote_code=dataset_config.trust_remote_code,
    )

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
            speed = (global_idx - skip_count) / max(elapsed, 1)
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

    def _consume_prefetch(
        future: Future,
        media: list[MediaInput],
        metadata: list[dict],
    ) -> None:
        """Encode one owned prefetch batch and always release its media."""
        try:
            preprocessed = future.result()
            embs, metas = _encode_preprocessed_safe(
                encoder,
                preprocessed,
                media,
                metadata,
            )
            ok = embs.shape[0] if embs is not None else 0
            if embs is not None:
                _accumulate(embs, metas)
            pbar.update(ok)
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
            if max_images and (global_idx - skip_count) >= max_images:
                break
            try:
                raw_media = _extract_media(sample, dataset_config)
            except Exception:
                continue

            item_offset = 0
            if global_idx < skip_count:
                item_offset = min(skip_count - global_idx, len(raw_media))
                global_idx += item_offset
                raw_media = raw_media[item_offset:]
            if max_images:
                remaining = max_images - (global_idx - skip_count)
                raw_media = raw_media[:remaining]
            if not raw_media:
                continue

            prepared = _prepare_media_parallel(
                raw_media,
                dataset_config,
                encoder_config.frames_per_clip,
                prep_pool,
                video_backend,
                video_device,
            )

            for relative_idx, item in enumerate(prepared):
                item_idx = item_offset + relative_idx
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

                if len(img_buf) >= batch_size:
                    # Queue current CPU work first, then encode the previous
                    # batch while this batch is being preprocessed.
                    _rotate_prefetch(img_buf, meta_buf)
                    _flush_shard_buf()
                    img_buf, meta_buf = [], []

                if max_images and (global_idx - skip_count) >= max_images:
                    break
            if max_images and (global_idx - skip_count) >= max_images:
                break

        # A partial batch can preprocess while the last full batch encodes.
        if img_buf:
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
        "dataset_revision": dataset_config.revision or None,
        "subset": dataset_config.subset,
        "split": dataset_config.split,
        "media_type": dataset_config.media_type,
        "media_column": media_column,
        "total_images": global_idx,
        "resume_version": 1,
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
        f"({shard_idx} shards, {global_idx} imgs, {elapsed:.0f}s)"
    )
