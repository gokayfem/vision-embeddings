"""Benchmark any registered encoder on real media in an isolated cache process.

The parent process owns a temporary cache root, launches one child run, waits for
all model memory maps to close, then deletes and verifies the root. Reports
contain measurements and source identities, never media payloads.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import hmac
import io
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import uuid
from collections.abc import Iterable, Mapping
from itertools import islice
from pathlib import Path, PurePosixPath
from typing import Any, BinaryIO

_REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(_REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPOSITORY_ROOT))

_SCHEMA_VERSION = 2
_CHILD_ENV = "VISION_EMBEDDINGS_MODEL_LAB_CHILD"
_RUN_ID_ENV = "VISION_EMBEDDINGS_MODEL_LAB_RUN_ID"

_PIPELINE_CHECK_DATASET_ID = "local/vision-embeddings-pipeline-check"
_PIPELINE_CHECK_REVISION = "0" * 40


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Benchmark one encoder on a tiny real-media sample"
    )
    parser.add_argument("--encoder", required=True)
    parser.add_argument("--media", action="append", default=[], type=Path)
    parser.add_argument("--dataset")
    parser.add_argument("--dataset-config")
    parser.add_argument("--dataset-revision")
    parser.add_argument("--split", default="train")
    parser.add_argument("--column", default="image")
    parser.add_argument("--media-type", choices=("image", "video"), default="image")
    parser.add_argument("--dataset-preset")
    parser.add_argument("--samples", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=0)
    parser.add_argument("--frames", type=int, default=0)
    parser.add_argument("--video-backend", choices=("pyav", "nvdec"), default="pyav")
    parser.add_argument("--video-device", type=int)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--dtype", choices=("float16", "bfloat16", "float32"), default="float16"
    )
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--no-batch-check", action="store_true")
    parser.add_argument(
        "--pipeline-check",
        action="store_true",
        help=(
            "exercise process_dataset against a temporary local sink after "
            "encoder measurements"
        ),
    )
    parser.add_argument(
        "--pipeline-check-mode",
        choices=("single", "resume"),
        default="single",
        help="single uninterrupted pass or interrupted/resumed qualification",
    )
    parser.add_argument(
        "--pipeline-shard-size",
        type=int,
        default=8,
        help="rows per local qualification shard (default: 8)",
    )
    parser.add_argument(
        "--output", type=Path, default=Path("benchmarks/results/model-lab.json")
    )
    parser.add_argument(
        "--_child-run-id",
        dest="_child_run_id",
        default="",
        help=argparse.SUPPRESS,
    )
    return parser


def _validate_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    source_count = sum(
        (bool(args.media), bool(args.dataset), bool(args.dataset_preset))
    )
    if source_count != 1:
        parser.error("choose exactly one media source")
    if args.dataset and not re.fullmatch(r"[0-9a-f]{40}", args.dataset_revision or ""):
        parser.error("--dataset-revision must be an immutable 40-hex commit")
    if args.samples < 1 or args.rounds < 1 or args.warmup < 0:
        parser.error("samples and rounds must be positive; warmup cannot be negative")
    if args.batch_size < 0 or args.frames < 0:
        parser.error("batch-size and frames cannot be negative")
    if args.pipeline_shard_size < 1:
        parser.error("--pipeline-shard-size must be positive")


def _cache_environment(root: Path, run_id: str) -> dict[str, str]:
    env = os.environ.copy()
    cache = root / "cache"
    temp = root / "temp"
    temp.mkdir(parents=True)
    from huggingface_hub import get_token

    token = get_token()
    values = {
        _CHILD_ENV: "1",
        _RUN_ID_ENV: run_id,
        "HF_HOME": str(cache / "huggingface"),
        "HF_MODULES_CACHE": str(cache / "huggingface" / "modules"),
        "HF_HUB_CACHE": str(cache / "huggingface" / "hub"),
        "HUGGINGFACE_HUB_CACHE": str(cache / "huggingface" / "hub"),
        "TRANSFORMERS_CACHE": str(cache / "huggingface" / "transformers"),
        "HF_DATASETS_CACHE": str(cache / "huggingface" / "datasets"),
        "HF_ASSETS_CACHE": str(cache / "huggingface" / "assets"),
        "HF_XET_CACHE": str(cache / "huggingface" / "xet"),
        "HF_HUB_DISABLE_SYMLINKS_WARNING": "1",
        "TORCH_HOME": str(cache / "torch"),
        "TORCH_EXTENSIONS_DIR": str(cache / "torch" / "extensions"),
        "TORCHINDUCTOR_CACHE_DIR": str(cache / "torch" / "inductor"),
        "TRITON_CACHE_DIR": str(cache / "triton"),
        "CUDA_CACHE_PATH": str(cache / "cuda"),
        "XDG_CACHE_HOME": str(cache),
        "TMP": str(temp),
        "TEMP": str(temp),
        "TMPDIR": str(temp),
    }
    if token:
        values["HF_TOKEN"] = token
    env.update(values)
    return env


def _atomic_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f"{path.suffix}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temporary.replace(path)


def _mark_cache_deleted(output: Path, run_id: str) -> None:
    if not output.is_file():
        return
    payload = json.loads(output.read_text(encoding="utf-8"))
    for run in payload.get("runs", []):
        if isinstance(run, dict) and run.get("run_id") == run_id:
            run["cache_deleted"] = True
            _atomic_json(output, payload)
            return


def _run_isolated(args: argparse.Namespace) -> int:
    root = Path(tempfile.mkdtemp(prefix="vision-embeddings-model-lab-"))
    run_id = uuid.uuid4().hex
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        *sys.argv[1:],
        "--_child-run-id",
        run_id,
    ]
    try:
        completed = subprocess.run(command, env=_cache_environment(root, run_id))
    finally:
        shutil.rmtree(root, ignore_errors=False)
    if root.exists():
        raise RuntimeError(f"isolated cache was not deleted: {root}")
    _mark_cache_deleted(args.output.resolve(), run_id)
    print(f"isolated_cache_deleted=true run_id={run_id}")
    return completed.returncode


def _dataset_values(args: argparse.Namespace) -> Iterable[object]:
    from datasets import Image as HFImage
    from datasets import load_dataset

    kwargs: dict[str, object] = {
        "split": args.split,
        "streaming": True,
        "revision": args.dataset_revision,
    }
    if args.dataset_config:
        kwargs["name"] = args.dataset_config
    dataset = load_dataset(args.dataset, **kwargs)
    dataset = dataset.select_columns([args.column])
    if args.media_type == "image":
        dataset = dataset.cast_column(args.column, HFImage(decode=False))
    elif args.media_type == "video":
        try:
            from datasets import Video as HFVideo

            dataset = dataset.cast_column(args.column, HFVideo(decode=False))
        except (ImportError, TypeError, ValueError):
            pass
    for index, sample in enumerate(islice(dataset, args.samples)):
        if args.column not in sample:
            raise KeyError(f"column {args.column!r} missing from sample {index}")
        yield sample[args.column]


def _image_from_value(value: object) -> Any:
    from PIL import Image

    if isinstance(value, Image.Image):
        return value.copy().convert("RGB")
    if isinstance(value, Mapping):
        raw_bytes = value.get("bytes")
        raw_path = value.get("path")
        value = raw_bytes if raw_bytes is not None else raw_path
    if isinstance(value, (bytes, bytearray, memoryview)):
        with Image.open(io.BytesIO(bytes(value))) as image:
            return image.convert("RGB")
    if isinstance(value, (str, os.PathLike)):
        with Image.open(value) as image:
            return image.convert("RGB")
    raise TypeError(f"unsupported image value: {type(value).__name__}")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _source_record(
    args: argparse.Namespace,
    raw_values: list[object],
) -> dict[str, object]:
    if args.dataset:
        return {
            "kind": "huggingface_stream",
            "dataset_id": args.dataset,
            "config": args.dataset_config,
            "revision": args.dataset_revision,
            "split": args.split,
            "column": args.column,
        }
    return {
        "kind": "local",
        "files": [
            {
                "name": path.name,
                "bytes": path.stat().st_size,
                "modified_ns": path.stat().st_mtime_ns,
                "sha256": _sha256_file(path),
            }
            for path in raw_values
        ],
    }


def _read_commit_input(source: str | os.PathLike[str] | BinaryIO) -> bytes:
    if isinstance(source, (str, os.PathLike)):
        return Path(source).read_bytes()
    position: int | None = None
    try:
        position = source.tell()
        source.seek(0)
    except (AttributeError, OSError):
        position = None
    payload = source.read()
    if position is not None:
        try:
            source.seek(position)
        except (AttributeError, OSError):
            pass
    if not isinstance(payload, (bytes, bytearray, memoryview)):
        raise TypeError("local sink commit input must be binary")
    return bytes(payload)


class _LocalHfApiSink:
    """Minimal HfApi-compatible commit sink backed by a temporary directory."""

    def __init__(self, root: Path) -> None:
        root.mkdir(parents=True)
        self.root = root.resolve()
        self.commits: list[tuple[str, ...]] = []
        self.upload_file_calls = 0
        self.commit_seconds = 0.0
        self.commit_bytes = 0

    def _destination(self, path_in_repo: str) -> Path:
        relative = PurePosixPath(path_in_repo)
        if (
            relative.is_absolute()
            or ".." in relative.parts
            or "\\" in path_in_repo
            or ":" in path_in_repo
        ):
            raise ValueError("local sink path must stay inside its repository")
        destination = self.root.joinpath(*relative.parts).resolve()
        if not destination.is_relative_to(self.root):
            raise ValueError("local sink path must stay inside its repository")
        return destination

    def create_repo(self, repo_id: str, **kwargs: object) -> None:
        if kwargs.get("repo_type") != "dataset" or not repo_id:
            raise ValueError("pipeline check only supports a local dataset repository")

    def list_repo_files(self, repo_id: str, **kwargs: object) -> list[str]:
        if kwargs.get("repo_type") != "dataset" or not repo_id:
            raise ValueError("invalid local repository listing")
        return sorted(
            path.relative_to(self.root).as_posix()
            for path in self.root.rglob("*")
            if path.is_file()
        )

    def hf_hub_download(
        self,
        repo_id: str,
        filename: str,
        **kwargs: object,
    ) -> str:
        if kwargs.get("repo_type") != "dataset" or not repo_id:
            raise ValueError("invalid local repository download")
        path = self._destination(filename)
        if not path.is_file():
            raise FileNotFoundError(filename)
        return str(path)

    def create_commit(
        self,
        *,
        repo_id: str,
        repo_type: str,
        operations: Iterable[object],
        commit_message: str,
        **kwargs: object,
    ) -> dict[str, str]:
        if repo_type != "dataset" or not repo_id or not commit_message:
            raise ValueError("invalid local commit")
        started = time.perf_counter()
        snapshots: list[tuple[str, bytes]] = []
        for operation in operations:
            path_in_repo = getattr(operation, "path_in_repo", None)
            source = getattr(operation, "path_or_fileobj", None)
            if not isinstance(path_in_repo, str) or source is None:
                raise TypeError("unsupported local commit operation")
            snapshots.append((path_in_repo, _read_commit_input(source)))
        if not snapshots:
            raise ValueError("local commits cannot be empty")

        for path_in_repo, payload in snapshots:
            destination = self._destination(path_in_repo)
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary = destination.with_suffix(
                f"{destination.suffix}.{os.getpid()}.tmp"
            )
            temporary.write_bytes(payload)
            temporary.replace(destination)
        self.commits.append(tuple(path for path, _ in snapshots))
        self.commit_seconds += time.perf_counter() - started
        self.commit_bytes += sum(len(payload) for _, payload in snapshots)
        return {"commit_message": commit_message}

    def upload_file(self, **kwargs: object) -> None:
        self.upload_file_calls += 1
        raise AssertionError("pipeline check forbids per-file or network upload")


def _validate_pipeline_artifacts(
    sink: _LocalHfApiSink,
    working: Path,
    *,
    expected_rows: int,
    encoder_config: Any,
) -> dict[str, object]:
    from safetensors import safe_open

    manifest_path = sink.root / "config.json"
    readme_path = sink.root / "README.md"
    if not manifest_path.is_file() or not readme_path.is_file():
        raise RuntimeError("pipeline check did not generate its manifest pair")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise RuntimeError("pipeline check manifest is not an object")

    shard_count = manifest.get("total_shards")
    if not isinstance(shard_count, int) or isinstance(shard_count, bool):
        raise RuntimeError("pipeline check manifest has an invalid shard count")
    expected_commits: list[set[str]] = []
    global_indices: list[int] = []
    sample_indices: list[int] = []
    item_indices: list[int] = []
    serialized_bytes = 0
    tensor_rows = 0
    metadata_rows = 0
    for shard_idx in range(shard_count):
        base = f"shard_{shard_idx:06d}"
        tensor_name = f"shards/{base}.safetensors"
        metadata_name = f"shards/{base}.json"
        expected_commits.append({tensor_name, metadata_name})
        tensor_path = sink.root / tensor_name
        metadata_path = sink.root / metadata_name
        if not tensor_path.is_file() or not metadata_path.is_file():
            raise RuntimeError("pipeline check found an incomplete shard pair")
        serialized_bytes += tensor_path.stat().st_size + metadata_path.stat().st_size

        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if not isinstance(metadata, list) or not metadata:
            raise RuntimeError("pipeline check found invalid shard metadata")
        metadata_rows += len(metadata)
        for row in metadata:
            if not isinstance(row, dict):
                raise RuntimeError("pipeline check metadata row is not an object")
            index = row.get("global_idx")
            sample_index = row.get("sample_idx")
            item_index = row.get("image_idx", row.get("video_idx"))
            if any(
                not isinstance(value, int) or isinstance(value, bool)
                for value in (index, sample_index, item_index)
            ):
                raise RuntimeError("pipeline check metadata cursor is invalid")
            global_indices.append(index)
            sample_indices.append(sample_index)
            item_indices.append(item_index)

        with safe_open(str(tensor_path), framework="pt", device="cpu") as tensors:
            if set(tensors.keys()) != {"embeddings"}:
                raise RuntimeError("pipeline check safetensors keys are invalid")
            shape = tuple(tensors.get_slice("embeddings").get_shape())
        if shape != (
            len(metadata),
            encoder_config.num_tokens,
            encoder_config.embed_dim,
        ):
            raise RuntimeError("pipeline check tensor shape disagrees with metadata")
        tensor_rows += shape[0]

    shard_commits = [
        set(commit)
        for commit in sink.commits
        if any(path.startswith("shards/") for path in commit)
    ]
    if shard_commits != expected_commits:
        raise RuntimeError("pipeline check shard pairs were not committed atomically")
    if not sink.commits or set(sink.commits[-1]) != {"config.json", "README.md"}:
        raise RuntimeError("pipeline check manifest pair was not committed atomically")
    if sink.upload_file_calls:
        raise RuntimeError("pipeline check attempted a per-file upload")
    if (
        global_indices != list(range(expected_rows))
        or sample_indices != list(range(expected_rows))
        or item_indices != [0] * expected_rows
    ):
        raise RuntimeError("pipeline check metadata is not globally ordered")
    if tensor_rows != expected_rows or metadata_rows != expected_rows:
        raise RuntimeError("pipeline check saved row count is not exact")
    if (
        manifest.get("total_images") != expected_rows
        or manifest.get("next_global_idx") != expected_rows
        or manifest.get("total_shards") != len(expected_commits)
    ):
        raise RuntimeError("pipeline check manifest counters are inconsistent")
    if manifest.get("dataset") != _PIPELINE_CHECK_DATASET_ID:
        raise RuntimeError("pipeline check manifest lost its local dataset identity")
    if serialized_bytes <= 0:
        raise RuntimeError("pipeline check produced no serialized shard bytes")
    if any(path.is_file() for path in working.rglob("*")):
        raise RuntimeError("pipeline check did not delete local staging files")

    return {
        "shard_count": shard_count,
        "serialized_bytes": serialized_bytes,
        "total_images": manifest["total_images"],
        "next_global_idx": manifest["next_global_idx"],
        "saved_rows": metadata_rows,
        "invariants": {
            "atomic_shard_commits": True,
            "paired_shard_files": True,
            "ordered_metadata": True,
            "manifest_counters": True,
            "safetensors_shapes": True,
            "exact_saved_rows": True,
            "local_staging_deleted": True,
        },
        "local_commit_count": len(sink.commits),
        "local_commit_seconds": sink.commit_seconds,
        "local_commit_bytes": sink.commit_bytes,
    }


def _run_pipeline_check(
    encoder: Any,
    media: list[object],
    encoder_config: Any,
    args: argparse.Namespace,
) -> dict[str, object]:
    resume_mode = args.pipeline_check_mode == "resume"
    if resume_mode and len(media) < 2:
        raise ValueError("resume pipeline check requires at least two media items")
    from threading import Lock

    from PIL import Image

    from vision_embeddings import pipeline
    from vision_embeddings.config import DatasetConfig
    from vision_embeddings.media import VideoFrames

    media_by_id = {id(item): item for item in media}
    column = "qualification_media"
    dataset_config = DatasetConfig(
        hf_id=_PIPELINE_CHECK_DATASET_ID,
        image_column=column,
        split="qualification",
        subset="pinned-local-stream",
        revision=_PIPELINE_CHECK_REVISION,
        media_type=args.media_type,
        video_column=column if args.media_type == "video" else "",
    )
    rows = [{column: item} for item in media]

    def local_load_dataset(
        dataset_id: str, **kwargs: object
    ) -> list[dict[str, object]]:
        expected = {
            "name": dataset_config.subset,
            "split": dataset_config.split,
            "streaming": True,
            "revision": dataset_config.revision,
            "trust_remote_code": False,
            "token": None,
        }
        if dataset_id != dataset_config.hf_id or kwargs != expected:
            raise RuntimeError("pipeline check received an unexpected stream identity")
        return rows

    original_hf_api = pipeline.HfApi
    original_load_dataset = pipeline.load_dataset
    original_prepare_media = pipeline.prepare_media
    original_preprocess_safe = pipeline._preprocess_safe
    original_encode_preprocessed_safe = pipeline._encode_preprocessed_safe
    original_upload_shard = pipeline.upload_shard_batched
    original_upload_manifest = pipeline.upload_config_and_readme

    def local_prepare_media(
        value: object,
        media_type: str,
        target_frames: int,
        **kwargs: object,
    ) -> object:
        materialized = media_by_id.get(id(value))
        if materialized is not value or media_type != dataset_config.media_type:
            raise RuntimeError("pipeline check attempted to replace its real media")
        if isinstance(materialized, Image.Image):
            return materialized.copy()
        if isinstance(materialized, VideoFrames):
            return VideoFrames(frames=[frame.copy() for frame in materialized.frames])
        raise TypeError(
            f"pipeline check cannot clone {type(materialized).__name__} media"
        )

    stage_lock = Lock()
    stage_seconds = {
        "preprocess": 0.0,
        "encode": 0.0,
        "shard_persist": 0.0,
        "manifest_persist": 0.0,
    }
    stage_calls = dict.fromkeys(stage_seconds, 0)

    def measure_stage(name: str, callback: Any, *values: object, **kwargs: object):
        started = time.perf_counter()
        try:
            return callback(*values, **kwargs)
        finally:
            duration = time.perf_counter() - started
            with stage_lock:
                stage_seconds[name] += duration
                stage_calls[name] += 1

    def timed_preprocess(*values: object, **kwargs: object):
        return measure_stage("preprocess", original_preprocess_safe, *values, **kwargs)

    def timed_encode(*values: object, **kwargs: object):
        return measure_stage(
            "encode", original_encode_preprocessed_safe, *values, **kwargs
        )

    def timed_upload_shard(*values: object, **kwargs: object):
        return measure_stage("shard_persist", original_upload_shard, *values, **kwargs)

    def timed_upload_manifest(*values: object, **kwargs: object):
        return measure_stage(
            "manifest_persist", original_upload_manifest, *values, **kwargs
        )

    scorecard: dict[str, object] | None = None
    pipeline_batch_size = args.batch_size or min(32, len(media))
    resume_boundary = max(1, len(media) // 2) if resume_mode else None
    run_limits = (resume_boundary, 0) if resume_boundary is not None else (0,)
    root = Path(tempfile.mkdtemp(prefix="vision-embeddings-pipeline-check-"))
    try:
        sink = _LocalHfApiSink(root / "sink")
        working = root / "working"
        pipeline.HfApi = lambda token=None: sink
        pipeline.load_dataset = local_load_dataset
        pipeline.prepare_media = local_prepare_media
        pipeline._preprocess_safe = timed_preprocess
        pipeline._encode_preprocessed_safe = timed_encode
        pipeline.upload_shard_batched = timed_upload_shard
        pipeline.upload_config_and_readme = timed_upload_manifest
        started = time.perf_counter()
        for max_images in run_limits:
            pipeline.process_dataset(
                encoder,
                dataset_config,
                encoder_config,
                dataset_name="pipeline-check",
                repo_id="local/pipeline-check",
                output_dir=str(working),
                shard_size=args.pipeline_shard_size,
                batch_size=pipeline_batch_size,
                max_images=max_images,
                save_mode="tokens",
                delete_local=True,
                num_prep_workers=max(1, min(2, len(media))),
                video_backend=args.video_backend,
            )
        elapsed = time.perf_counter() - started
        scorecard = _validate_pipeline_artifacts(
            sink,
            working,
            expected_rows=len(media),
            encoder_config=encoder_config,
        )
        scorecard.update(
            {
                "contract_status": "passed",
                "mode": args.pipeline_check_mode,
                "elapsed_seconds": elapsed,
                "pipeline_runs": len(run_limits),
                "resume_boundary": resume_boundary,
                "items_per_second": len(media) / max(elapsed, 1e-12),
                "batch_size": pipeline_batch_size,
                "shard_size": args.pipeline_shard_size,
                "stages": {
                    name: {"calls": stage_calls[name], "seconds": stage_seconds[name]}
                    for name in stage_seconds
                },
            }
        )
    finally:
        pipeline.HfApi = original_hf_api
        pipeline.load_dataset = original_load_dataset
        pipeline.prepare_media = original_prepare_media
        pipeline._preprocess_safe = original_preprocess_safe
        pipeline._encode_preprocessed_safe = original_encode_preprocessed_safe
        pipeline.upload_shard_batched = original_upload_shard
        pipeline.upload_config_and_readme = original_upload_manifest
        shutil.rmtree(root, ignore_errors=False)

    if root.exists():
        raise RuntimeError("pipeline check workspace was not deleted")
    if scorecard is None:
        raise RuntimeError("pipeline check did not produce a scorecard")
    invariants = scorecard["invariants"]
    if not isinstance(invariants, dict):
        raise RuntimeError("pipeline check produced invalid invariants")
    invariants["qualification_workspace_deleted"] = True
    if resume_mode:
        invariants["resumed_without_duplicates"] = True
    return scorecard


def _sync(torch: Any, device: Any) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _measure(
    callback: Any,
    *,
    rounds: int,
    torch: Any,
    device: Any,
) -> tuple[float, object]:
    timings: list[float] = []
    result: object = None
    for _ in range(rounds):
        started = time.perf_counter()
        result = callback()
        _sync(torch, device)
        timings.append(time.perf_counter() - started)
    return statistics.median(timings), result


def _validate_embedding(output: Any, encoder: Any, batch_size: int, torch: Any) -> None:
    expected = (batch_size, encoder.num_tokens, encoder.embed_dim)
    if not isinstance(output, torch.Tensor):
        raise TypeError(f"encoder returned {type(output).__name__}, not Tensor")
    if tuple(output.shape) != expected:
        raise ValueError(f"embedding shape {tuple(output.shape)} != {expected}")
    if output.device.type != "cpu" or output.dtype != torch.float16:
        raise ValueError(
            f"embedding must be CPU float16, got {output.device} {output.dtype}"
        )
    if not torch.isfinite(output).all():
        raise ValueError("embedding contains NaN or infinity")
    if output.numel() > 1 and float(output.float().var()) == 0.0:
        raise ValueError("embedding is constant")


def _validate_batch_consistency(
    encoder: Any,
    media: list[object],
    output: Any,
    torch: Any,
) -> tuple[float, float, float]:
    max_abs_values: list[float] = []
    cosine_values: list[float] = []
    relative_l2_values: list[float] = []
    for index, item in enumerate(media):
        single = encoder.encode_batch([item])
        _validate_embedding(single, encoder, 1, torch)
        expected = single.float().flatten(1)
        actual = output[index : index + 1].float().flatten(1)
        difference = expected - actual
        max_abs_values.append(float(difference.abs().max().item()))
        cosine_values.append(
            float(
                torch.nn.functional.cosine_similarity(
                    expected,
                    actual,
                )
                .min()
                .item()
            )
        )
        relative_l2_values.append(
            float((difference.norm() / expected.norm().clamp_min(1e-12)).item())
        )
    max_abs = max(max_abs_values)
    cosine = min(cosine_values)
    relative_l2 = max(relative_l2_values)
    if relative_l2 > 0.05 or cosine < 0.999:
        raise ValueError(
            "single-item and batched embeddings diverge: "
            f"relative_l2={relative_l2:.6f}, "
            f"cosine={cosine:.6f}"
        )
    return max_abs, cosine, relative_l2


def _persist_result(path: Path, result: dict[str, object]) -> None:
    if path.is_file():
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("schema_version") != _SCHEMA_VERSION:
            raise ValueError(f"cannot append incompatible report: {path}")
    else:
        payload = {"schema_version": _SCHEMA_VERSION, "runs": []}
    payload["runs"].append(result)
    _atomic_json(path, payload)


def _run_child(args: argparse.Namespace) -> int:
    import torch

    from vision_embeddings import create_encoder, get_dataset, get_encoder_config
    from vision_embeddings.media import prepare_media

    if args.dataset_preset:
        dataset_config = get_dataset(args.dataset_preset)
        args.dataset = dataset_config.hf_id
        args.dataset_config = dataset_config.subset
        args.dataset_revision = dataset_config.revision
        args.split = dataset_config.split
        args.media_type = dataset_config.media_type
        args.column = (
            dataset_config.video_column
            if dataset_config.media_type == "video"
            else dataset_config.image_column
        )

    config = get_encoder_config(args.encoder)
    frames = args.frames or config.frames_per_clip
    dtype = getattr(torch, args.dtype)
    device = torch.device(args.device)
    video_device = args.video_device
    if args.video_backend == "nvdec" and video_device is None:
        if device.type != "cuda":
            raise ValueError("NVDEC requires a CUDA benchmark device")
        video_device = (
            device.index if device.index is not None else torch.cuda.current_device()
        )

    raw_values = (
        list(args.media[: args.samples]) if args.media else list(_dataset_values(args))
    )
    if args.batch_size:
        raw_values = raw_values[: args.batch_size]
    if not raw_values:
        raise RuntimeError("source yielded no media")

    media: list[object] = []
    encoder: Any = None
    try:
        for value in raw_values:
            if args.media_type == "image":
                media.append(_image_from_value(value))
            else:
                prepared = prepare_media(
                    value,
                    "video",
                    frames,
                    video_backend=args.video_backend,
                    video_device=video_device,
                )
                if prepared is None:
                    description = (
                        {
                            key: (
                                f"{type(item).__name__}[{len(item)}]"
                                if isinstance(item, (bytes, bytearray, memoryview))
                                else repr(item)[:160]
                            )
                            for key, item in value.items()
                        }
                        if isinstance(value, dict)
                        else f"{type(value).__module__}.{type(value).__qualname__}"
                    )
                    raise RuntimeError(
                        f"video decoder returned no frames for {description}"
                    )
                media.append(prepared)
        load_started = time.perf_counter()
        encoder = create_encoder(
            args.encoder,
            device=str(device),
            dtype=dtype,
            compile_model=not args.no_compile,
        )
        _sync(torch, device)
        load_seconds = time.perf_counter() - load_started

        preprocess_seconds, prepared = _measure(
            lambda: encoder.preprocess(media),
            rounds=args.rounds,
            torch=torch,
            device=device,
        )
        for _ in range(args.warmup):
            encoder.encode_preprocessed(prepared)
        _sync(torch, device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        encode_seconds, output = _measure(
            lambda: encoder.encode_preprocessed(prepared),
            rounds=args.rounds,
            torch=torch,
            device=device,
        )
        _validate_embedding(output, encoder, len(media), torch)

        batch_check_max_abs = None
        batch_check_cosine = None
        batch_check_relative_l2 = None
        if len(media) > 1 and not args.no_batch_check:
            (
                batch_check_max_abs,
                batch_check_cosine,
                batch_check_relative_l2,
            ) = _validate_batch_consistency(encoder, media, output, torch)
        peak_vram_mib = (
            torch.cuda.max_memory_allocated(device) / (1024 * 1024)
            if device.type == "cuda"
            else 0.0
        )

        pipeline_check = None
        if args.pipeline_check:
            pipeline_check = _run_pipeline_check(encoder, media, config, args)

        loader_identity = {
            key: value
            for key in ("hub_repo", "hub_name", "ckpt_url")
            if (value := getattr(config, key))
        }
        norms = output.float().norm(dim=-1)
        result: dict[str, object] = {
            "run_id": os.environ[_RUN_ID_ENV],
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "encoder": args.encoder,
            "model_id": config.model_id,
            "revision": config.revision,
            "code_revision": config.code_revision or None,
            "loader": config.loader,
            "loader_identity": loader_identity or None,
            "media_type": args.media_type,
            "source": _source_record(args, raw_values),
            "samples": len(media),
            "frames_per_clip": frames if args.media_type == "video" else None,
            "video_backend": (
                args.video_backend if args.media_type == "video" else None
            ),
            "video_device": video_device if args.media_type == "video" else None,
            "device": str(device),
            "dtype": args.dtype,
            "compile_model": not args.no_compile,
            "compile_effective": bool(getattr(encoder, "_compiled", False)),
            "rounds": args.rounds,
            "warmup": args.warmup,
            "model_load_seconds": load_seconds,
            "preprocess_median_seconds": preprocess_seconds,
            "encode_median_seconds": encode_seconds,
            "steady_state_items_per_second": len(media)
            / (preprocess_seconds + encode_seconds),
            "encode_items_per_second": len(media) / encode_seconds,
            "embedding_shape": list(output.shape),
            "embedding_dtype": str(output.dtype),
            "embedding_device": str(output.device),
            "embedding_norm_min": float(norms.min()),
            "embedding_norm_max": float(norms.max()),
            "batch_check_max_abs": batch_check_max_abs,
            "batch_check_cosine": batch_check_cosine,
            "batch_check_relative_l2": batch_check_relative_l2,
            "peak_vram_mib": peak_vram_mib,
            "cache_policy": "isolated-parent-owned-delete-after-run",
            "cache_deleted": False,
        }
        if pipeline_check is not None:
            result["pipeline_check"] = pipeline_check
        _persist_result(args.output.resolve(), result)
        print(json.dumps(result, indent=2))
        return 0
    finally:
        for item in media:
            close = getattr(item, "close", None)
            if close is not None:
                close()
        encoder = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _is_isolated_child(args: argparse.Namespace) -> bool:
    run_id = os.environ.get(_RUN_ID_ENV, "")
    return (
        os.environ.get(_CHILD_ENV) == "1"
        and bool(run_id)
        and hmac.compare_digest(args._child_run_id, run_id)
    )


def main() -> int:
    parser = _parser()
    args = parser.parse_args()
    _validate_args(parser, args)
    if _is_isolated_child(args):
        return _run_child(args)
    return _run_isolated(args)


if __name__ == "__main__":
    raise SystemExit(main())
