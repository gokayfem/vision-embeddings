#!/usr/bin/env python3
"""Bounded validation of real image and video decoding.

The runner accepts local directories, Hugging Face streaming datasets, and
loose video files in Hub dataset repositories. It writes one JSON record after
every attempted sample and resumes from that file by default. It never creates
synthetic substitutes and has no upload path.
"""

from __future__ import annotations

import argparse
import ctypes
import fnmatch
import hashlib
import hmac
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from itertools import islice
from pathlib import Path

_REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(_REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPOSITORY_ROOT))

from PIL import Image  # noqa: E402

from vision_embeddings.media import VideoFrames, prepare_media  # noqa: E402

SCHEMA_VERSION = 2
SMALL_ENCODED_BYTES_MAX = 1 * 1024 * 1024
SHORT_VIDEO_SECONDS_MAX = 10.0
USUAL_ASPECT_RATIO_MIN = 0.5
USUAL_ASPECT_RATIO_MAX = 2.0
_CACHE_CHILD_ENV = "VISION_EMBEDDINGS_REAL_MEDIA_CHILD"
_CACHE_RUN_ID_ENV = "VISION_EMBEDDINGS_REAL_MEDIA_RUN_ID"

IMAGE_SUFFIXES = frozenset(
    {".avif", ".bmp", ".gif", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
)
VIDEO_SUFFIXES = frozenset(
    {".avi", ".m4v", ".mkv", ".mov", ".mp4", ".mpeg", ".mpg", ".ts", ".webm"}
)


@dataclass(frozen=True, slots=True)
class Candidate:
    sample_id: str
    origin: str
    media_type: str
    source: str
    value: object


def classify_sample(
    *,
    encoded_bytes: int | None,
    width: int | None,
    height: int | None,
    duration_seconds: float | None,
    media_type: str,
) -> dict[str, object]:
    """Classify only from values recorded in the sample inventory.

    Boundary values belong to the ordinary/smaller bucket: one MiB is small,
    ten seconds is short, and aspect ratios exactly 1:2 or 2:1 are usual.
    """
    if media_type not in {"image", "video"}:
        raise ValueError(f"unsupported media type: {media_type}")

    size = "unknown"
    if encoded_bytes is not None:
        size = "small" if encoded_bytes <= SMALL_ENCODED_BYTES_MAX else "large"

    aspect_ratio = None
    unusual_aspect = None
    if width is not None and height is not None and width > 0 and height > 0:
        aspect_ratio = width / height
        unusual_aspect = not (
            USUAL_ASPECT_RATIO_MIN <= aspect_ratio <= USUAL_ASPECT_RATIO_MAX
        )

    length = None
    if media_type == "video":
        if duration_seconds is None:
            length = "unknown"
        else:
            length = "short" if duration_seconds <= SHORT_VIDEO_SECONDS_MAX else "long"

    return {
        "size": size,
        "length": length,
        "unusual_aspect": unusual_aspect,
        "aspect_ratio": aspect_ratio,
    }


def build_summary(
    samples: Sequence[Mapping[str, object]], requested_categories: Sequence[str]
) -> dict[str, object]:
    """Build the stable aggregate portion of the output schema."""
    by_media_type: dict[str, dict[str, int]] = {
        "image": {"attempted": 0, "successful": 0, "failed": 0},
        "video": {"attempted": 0, "successful": 0, "failed": 0},
    }
    classifications = {
        "small": 0,
        "large": 0,
        "unknown_size": 0,
        "short": 0,
        "long": 0,
        "unknown_duration": 0,
        "usual_aspect": 0,
        "unusual_aspect": 0,
        "unknown_aspect": 0,
    }

    for sample in samples:
        media_type = str(sample.get("media_type", ""))
        if media_type not in by_media_type:
            continue
        bucket = by_media_type[media_type]
        bucket["attempted"] += 1
        success = sample.get("success") is True
        bucket["successful" if success else "failed"] += 1
        if not success:
            continue

        classification = sample.get("classification")
        if not isinstance(classification, Mapping):
            continue
        size = classification.get("size")
        classifications[
            str(size) if size in {"small", "large"} else "unknown_size"
        ] += 1
        unusual = classification.get("unusual_aspect")
        if unusual is True:
            classifications["unusual_aspect"] += 1
        elif unusual is False:
            classifications["usual_aspect"] += 1
        else:
            classifications["unknown_aspect"] += 1
        if media_type == "video":
            length = classification.get("length")
            classifications[
                str(length) if length in {"short", "long"} else "unknown_duration"
            ] += 1

    requested = sorted(set(requested_categories))
    zero_success = [
        category
        for category in requested
        if by_media_type.get(category, {}).get("successful", 0) == 0
    ]
    attempted = sum(bucket["attempted"] for bucket in by_media_type.values())
    successful = sum(bucket["successful"] for bucket in by_media_type.values())
    return {
        "attempted": attempted,
        "successful": successful,
        "failed": attempted - successful,
        "by_media_type": by_media_type,
        "classifications": classifications,
        "requested_categories": requested,
        "zero_success_categories": zero_success,
    }


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _atomic_write_json(path: Path, payload: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    os.replace(temporary, path)


def _load_report(path: Path, resume: bool) -> dict[str, object] | None:
    if not resume or not path.is_file():
        return None
    with path.open("r", encoding="utf-8") as stream:
        report = json.load(stream)
    if report.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(
            f"cannot resume {path}: schema version is not {SCHEMA_VERSION}"
        )
    if not isinstance(report.get("samples"), list):
        raise ValueError(f"cannot resume {path}: samples must be a list")
    return report


def _path_media_type(path: Path) -> str | None:
    suffix = path.suffix.lower()
    if suffix in IMAGE_SUFFIXES:
        return "image"
    if suffix in VIDEO_SUFFIXES:
        return "video"
    return None


def _local_candidates(directories: Sequence[Path]) -> list[Candidate]:
    paths: dict[str, Path] = {}
    for directory in directories:
        if not directory.is_dir():
            continue
        for path in directory.rglob("*"):
            if path.is_file() and _path_media_type(path) is not None:
                resolved = path.resolve()
                paths[os.path.normcase(str(resolved))] = resolved

    candidates: list[Candidate] = []
    for normalized in sorted(paths):
        path = paths[normalized]
        media_type = _path_media_type(path)
        if media_type is None:
            continue
        source = path.as_posix()
        candidates.append(
            Candidate(
                sample_id=f"local:{media_type}:{source}",
                origin="local",
                media_type=media_type,
                source=source,
                value=path,
            )
        )
    return candidates


def _local_manifest(candidates: Sequence[Candidate]) -> dict[str, object]:
    digest = hashlib.sha256()
    for candidate in candidates:
        path = Path(candidate.source)
        digest.update(candidate.source.encode("utf-8"))
        digest.update(b"\0")
        with path.open("rb") as source:
            while chunk := source.read(1024 * 1024):
                digest.update(chunk)
        digest.update(b"\n")
    return {
        "origin": "local_manifest",
        "files": len(candidates),
        "sha256": digest.hexdigest(),
    }


def _hf_candidates(
    *,
    dataset_id: str,
    config: str | None,
    revision: str | None,
    split: str,
    column: str,
    media_type: str,
    limit: int,
) -> Iterator[Candidate]:
    # Keeping this import inside the HF-only path guarantees that local mode
    # cannot initialize a dataset client or perform network access.
    from datasets import Image as HFImage
    from datasets import load_dataset

    kwargs: dict[str, object] = {"split": split, "streaming": True}
    if config:
        kwargs["name"] = config
    if revision:
        kwargs["revision"] = revision
    dataset = load_dataset(dataset_id, **kwargs)
    if media_type == "image":
        dataset = dataset.cast_column(column, HFImage(decode=False))
    else:
        # Video exists only in newer datasets releases. When unavailable, the
        # streaming value is left in the dataset's native bytes/path form.
        try:
            from datasets import Video as HFVideo

            dataset = dataset.cast_column(column, HFVideo(decode=False))
        except (ImportError, TypeError, ValueError):
            pass

    revision_token = revision or ""
    config_token = config or ""
    for index, sample in enumerate(islice(dataset, limit)):
        if column not in sample:
            raise KeyError(f"column {column!r} is missing from sample {index}")
        yield Candidate(
            sample_id=(
                f"hf:{media_type}:{dataset_id}:{revision_token}:{config_token}:"
                f"{split}:{column}:{index}"
            ),
            origin="huggingface",
            media_type=media_type,
            source=(
                f"hf://{dataset_id}@{revision_token}/{config_token}/"
                f"{split}/{column}/{index}"
            ),
            value=sample[column],
        )


def _hf_repo_video_candidates(
    *,
    repo_id: str,
    revision: str,
    pattern: str,
    extensions: Sequence[str],
    limit: int,
) -> Iterator[Candidate]:
    """Download at most ``limit`` smallest matching loose videos, never archives."""
    from huggingface_hub import HfApi, hf_hub_download

    allowed = {
        extension.lower() if extension.startswith(".") else f".{extension.lower()}"
        for extension in extensions
    }
    entries = HfApi().list_repo_tree(
        repo_id=repo_id,
        repo_type="dataset",
        revision=revision,
        recursive=True,
        expand=True,
    )
    matching: list[tuple[int, str]] = []
    for entry in entries:
        name = getattr(entry, "path", None)
        if not isinstance(name, str):
            continue
        if Path(name).suffix.lower() not in allowed or not fnmatch.fnmatch(
            name, pattern
        ):
            continue
        size = getattr(entry, "size", None)
        matching.append(
            (size if isinstance(size, int) and size >= 0 else sys.maxsize, name)
        )

    # Size-first selection prevents a large repository member from defeating a
    # small sample cap. The filename tie-breaker makes the choice reproducible.
    selected = [name for _, name in sorted(matching)[:limit]]

    def download(name: str) -> str:
        return hf_hub_download(
            repo_id=repo_id,
            filename=name,
            repo_type="dataset",
            revision=revision,
        )

    workers = min(8, len(selected))
    if workers == 0:
        return
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="hf-video") as pool:
        local_paths = pool.map(download, selected)
        for name, local_path in zip(selected, local_paths):
            yield Candidate(
                sample_id=f"hf-repo:video:{repo_id}:{revision}:{name}",
                origin="huggingface_repo",
                media_type="video",
                source=f"hf://datasets/{repo_id}@{revision}/{name}",
                value=Path(local_path),
            )


def _mapping_payload(value: object) -> object:
    if isinstance(value, Mapping):
        if value.get("bytes") is not None:
            return value["bytes"]
        if value.get("path") is not None:
            return value["path"]
    return value


def _encoded_size(value: object) -> int | None:
    payload = _mapping_payload(value)
    if isinstance(payload, (bytes, bytearray, memoryview)):
        return len(payload)
    if isinstance(payload, (str, os.PathLike)):
        try:
            return Path(payload).stat().st_size
        except OSError:
            return None
    if isinstance(payload, Image.Image):
        filename = getattr(payload, "filename", None)
        if filename:
            try:
                return Path(filename).stat().st_size
            except OSError:
                pass
    return None


def _open_image(value: object) -> tuple[Image.Image, object | None]:
    payload = _mapping_payload(value)
    if isinstance(payload, Image.Image):
        copied = payload.copy()
        copied.format = payload.format
        return copied, None
    if isinstance(payload, (bytes, bytearray, memoryview)):
        owner = io.BytesIO(bytes(payload))
        return Image.open(owner), owner
    if isinstance(payload, (str, os.PathLike)):
        return Image.open(payload), None
    raise TypeError(f"unsupported image value: {type(payload).__name__}")


def _animated_duration_seconds(image: Image.Image, frame_count: int) -> float | None:
    if frame_count <= 1:
        return None
    milliseconds = 0.0
    try:
        for index in range(frame_count):
            image.seek(index)
            milliseconds += float(image.info.get("duration", 0.0))
        image.seek(0)
    except (EOFError, OSError, TypeError, ValueError):
        return None
    return milliseconds / 1000.0 if milliseconds > 0 else None


def _decode_image(value: object) -> dict[str, object]:
    image, owner = _open_image(value)
    prepared: Image.Image | None = None
    try:
        source_format = image.format
        frame_count = int(getattr(image, "n_frames", 1) or 1)
        duration = _animated_duration_seconds(image, frame_count)
        image.load()
        width, height = image.size
        prepared_value = prepare_media(image, "image", 1)
        if not isinstance(prepared_value, Image.Image):
            raise ValueError("image decoder returned no image")
        prepared = prepared_value
        return {
            "source_format": source_format,
            "width": width,
            "height": height,
            "duration_seconds": duration,
            "frame_count": frame_count,
            "sampled_frame_count": 1,
        }
    finally:
        if prepared is not None and prepared is not image:
            prepared.close()
        image.close()
        if owner is not None:
            owner.close()


def _av_input(value: object) -> object:
    payload = _mapping_payload(value)
    if isinstance(payload, (bytes, bytearray, memoryview)):
        return io.BytesIO(bytes(payload))
    return payload


def _decode_video(value: object, target_frames: int) -> dict[str, object]:
    import av

    av_value = _av_input(value)
    container = av.open(av_value)
    try:
        if not container.streams.video:
            raise ValueError("container has no video stream")
        stream = container.streams.video[0]
        width = int(stream.width) if stream.width else None
        height = int(stream.height) if stream.height else None
        frame_count = int(stream.frames) if stream.frames else None
        duration = None
        if stream.duration is not None and stream.time_base is not None:
            duration = float(stream.duration * stream.time_base)
        elif container.duration is not None:
            duration = float(container.duration / av.time_base)
        source_format = container.format.name if container.format is not None else None
    finally:
        container.close()
        if isinstance(av_value, io.BytesIO):
            av_value.close()

    prepared = prepare_media(value, "video", target_frames)
    if not isinstance(prepared, VideoFrames) or len(prepared) == 0:
        if isinstance(prepared, VideoFrames):
            prepared.close()
        raise ValueError("video decoder returned no frames")
    try:
        if width is None or height is None:
            width, height = prepared.frames[0].size
        sampled_frame_count = len(prepared)
    finally:
        prepared.close()

    return {
        "source_format": source_format,
        "width": width,
        "height": height,
        "duration_seconds": duration,
        "frame_count": frame_count,
        "sampled_frame_count": sampled_frame_count,
    }


def _peak_rss_bytes() -> int | None:
    if sys.platform == "win32":

        class ProcessMemoryCounters(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong),
                ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(counters)
        try:
            handle = ctypes.windll.kernel32.GetCurrentProcess()
            ok = ctypes.windll.psapi.GetProcessMemoryInfo(
                handle, ctypes.byref(counters), counters.cb
            )
            return int(counters.PeakWorkingSetSize) if ok else None
        except (AttributeError, OSError):
            return None

    try:
        import resource

        peak = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        return peak if sys.platform == "darwin" else peak * 1024
    except (ImportError, OSError, ValueError):
        return None


def _start_vram_measurement() -> object | None:
    try:
        import torch

        if not torch.cuda.is_available():
            return None
        torch.cuda.reset_peak_memory_stats()
        return torch
    except (ImportError, RuntimeError):
        return None


def _finish_vram_measurement(probe: object | None) -> int | None:
    if probe is None:
        return None
    try:
        return int(probe.cuda.max_memory_allocated())
    except RuntimeError:
        return None


def _format_from_source(source: str) -> str | None:
    suffix = Path(source).suffix.lower().lstrip(".")
    aliases = {"jpg": "jpeg", "tif": "tiff"}
    return aliases.get(suffix, suffix).upper() if suffix else None


def decode_candidate(candidate: Candidate, target_frames: int) -> dict[str, object]:
    encoded_bytes = _encoded_size(candidate.value)
    record: dict[str, object] = {
        "id": candidate.sample_id,
        "origin": candidate.origin,
        "media_type": candidate.media_type,
        "source": candidate.source,
        "source_format": _format_from_source(candidate.source),
        "encoded_bytes": encoded_bytes,
        "width": None,
        "height": None,
        "aspect_ratio": None,
        "duration_seconds": None,
        "frame_count": None,
        "sampled_frame_count": None,
        "decode_latency_ms": None,
        "success": False,
        "error": None,
        "peak_rss_bytes": None,
        "peak_vram_bytes": None,
        "classification": classify_sample(
            encoded_bytes=encoded_bytes,
            width=None,
            height=None,
            duration_seconds=None,
            media_type=candidate.media_type,
        ),
    }

    probe = _start_vram_measurement()
    started = time.perf_counter()
    try:
        details = (
            _decode_image(candidate.value)
            if candidate.media_type == "image"
            else _decode_video(candidate.value, target_frames)
        )
        record.update(details)
        width = record["width"]
        height = record["height"]
        duration = record["duration_seconds"]
        classification = classify_sample(
            encoded_bytes=encoded_bytes,
            width=int(width) if width is not None else None,
            height=int(height) if height is not None else None,
            duration_seconds=float(duration) if duration is not None else None,
            media_type=candidate.media_type,
        )
        record["classification"] = classification
        record["aspect_ratio"] = classification["aspect_ratio"]
        record["success"] = True
    except Exception as exc:
        record["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        record["decode_latency_ms"] = (time.perf_counter() - started) * 1000.0
        record["peak_rss_bytes"] = _peak_rss_bytes()
        record["peak_vram_bytes"] = _finish_vram_measurement(probe)
    return record


def _source_failure_candidate(
    *,
    source_id: str,
    config: str | None,
    revision: str | None,
    split: str,
    column: str,
    media_type: str,
) -> Candidate:
    token = f"{source_id}:{revision or ''}:{config or ''}:{split}:{column}"
    digest = hashlib.sha256(token.encode("utf-8")).hexdigest()[:16]
    return Candidate(
        sample_id=f"hf-source:{media_type}:{digest}",
        origin="huggingface",
        media_type=media_type,
        source=(f"hf://{source_id}@{revision or ''}/{config or ''}/{split}/{column}"),
        value=None,
    )


def _source_failure_record(candidate: Candidate, exc: Exception) -> dict[str, object]:
    return {
        "id": candidate.sample_id,
        "origin": candidate.origin,
        "media_type": candidate.media_type,
        "source": candidate.source,
        "source_format": None,
        "encoded_bytes": None,
        "width": None,
        "height": None,
        "aspect_ratio": None,
        "duration_seconds": None,
        "frame_count": None,
        "sampled_frame_count": None,
        "decode_latency_ms": 0.0,
        "success": False,
        "error": f"{type(exc).__name__}: {exc}",
        "peak_rss_bytes": _peak_rss_bytes(),
        "peak_vram_bytes": None,
        "classification": classify_sample(
            encoded_bytes=None,
            width=None,
            height=None,
            duration_seconds=None,
            media_type=candidate.media_type,
        ),
    }


def create_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Validate real local or Hugging Face streaming media. Results stay "
            "local; this command never uploads."
        )
    )
    parser.add_argument("--local-dir", action="append", default=[], type=Path)
    parser.add_argument("--image-dataset", help="Hugging Face image dataset ID")
    parser.add_argument("--image-config", help="Hugging Face image dataset config")
    parser.add_argument("--image-split", default="train")
    parser.add_argument("--image-revision")
    parser.add_argument("--image-column", default="image")
    parser.add_argument("--video-dataset", help="Hugging Face video dataset ID")
    parser.add_argument("--video-config", help="Hugging Face video dataset config")
    parser.add_argument("--video-split", default="train")
    parser.add_argument("--video-revision")
    parser.add_argument("--video-column", default="video")
    parser.add_argument(
        "--hf-video-repo",
        help="Hub dataset repo containing loose video files (archives are ignored)",
    )
    parser.add_argument("--hf-video-revision")
    parser.add_argument("--hf-video-glob", default="*")
    parser.add_argument(
        "--hf-video-extensions",
        default=".avi,.m4v,.mkv,.mov,.mp4,.mpeg,.mpg,.ts,.webm",
        help="comma-separated loose video extensions",
    )
    parser.add_argument("--max-images", type=int, default=1000)
    parser.add_argument("--max-videos", type=int, default=100)
    parser.add_argument("--target-frames", type=int, default=16)
    parser.add_argument(
        "--output", type=Path, default=Path("real_media_validation.json")
    )
    parser.add_argument(
        "--no-resume", action="store_true", help="discard an existing output report"
    )
    parser.add_argument(
        "--require-category",
        action="append",
        choices=("image", "video"),
        default=[],
        help="fail if this media category has no successful samples",
    )
    parser.add_argument(
        "--no-upload",
        action="store_true",
        default=True,
        help="explicitly document the invariant that results are never uploaded",
    )
    parser.add_argument("--_cache-run-id", default="", help=argparse.SUPPRESS)
    return parser


def _validate_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if args.max_images < 0 or args.max_videos < 0:
        parser.error("sample caps must be non-negative")
    if args.target_frames <= 0:
        parser.error("--target-frames must be positive")
    if args.image_dataset and not args.image_revision:
        parser.error("--image-revision is required with --image-dataset")
    if args.video_dataset and not args.video_revision:
        parser.error("--video-revision is required with --video-dataset")
    if args.hf_video_repo and not args.hf_video_revision:
        parser.error("--hf-video-revision is required with --hf-video-repo")
    revisions = (
        args.image_revision,
        args.video_revision,
        args.hf_video_revision,
    )
    if any(value and not re.fullmatch(r"[0-9a-f]{40}", value) for value in revisions):
        parser.error("remote revisions must be immutable 40-hex commits")
    if (
        not args.local_dir
        and not args.image_dataset
        and not args.video_dataset
        and not args.hf_video_repo
    ):
        parser.error(
            "provide --local-dir, --image-dataset, --video-dataset, or --hf-video-repo"
        )


def _settings(args: argparse.Namespace) -> dict[str, object]:
    remote = bool(args.image_dataset or args.video_dataset or args.hf_video_repo)
    return {
        "max_images": args.max_images,
        "max_videos": args.max_videos,
        "target_frames": args.target_frames,
        "resume": not args.no_resume,
        "upload_enabled": False,
        "cache_policy": (
            "isolated-parent-owned-delete-after-run" if remote else "no-remote-cache"
        ),
        "classification_thresholds": {
            "small_encoded_bytes_max": SMALL_ENCODED_BYTES_MAX,
            "short_video_seconds_max": SHORT_VIDEO_SECONDS_MAX,
            "usual_aspect_ratio_min": USUAL_ASPECT_RATIO_MIN,
            "usual_aspect_ratio_max": USUAL_ASPECT_RATIO_MAX,
        },
    }


def run_validation(args: argparse.Namespace) -> tuple[dict[str, object], int]:
    settings = _settings(args)
    existing = _load_report(args.output, not args.no_resume)
    if existing is None:
        report: dict[str, object] = {
            "schema_version": SCHEMA_VERSION,
            "created_at": _utc_now(),
            "completed_at": None,
            "settings": settings,
            "cache_deleted": not bool(
                args.image_dataset or args.video_dataset or args.hf_video_repo
            ),
            "sources": [],
            "samples": [],
            "summary": {},
        }
    else:
        report = existing
        report["completed_at"] = None
        report["cache_deleted"] = False

    local_candidates = _local_candidates(args.local_dir)
    sources: list[dict[str, object]] = [
        {"origin": "local", "directory": str(path.resolve())}
        for path in sorted(args.local_dir)
    ]
    if args.local_dir:
        sources.append(_local_manifest(local_candidates))
    if args.image_dataset:
        sources.append(
            {
                "origin": "huggingface",
                "media_type": "image",
                "dataset_id": args.image_dataset,
                "config": args.image_config,
                "revision": args.image_revision,
                "split": args.image_split,
                "column": args.image_column,
                "streaming": True,
            }
        )
    if args.video_dataset:
        sources.append(
            {
                "origin": "huggingface",
                "media_type": "video",
                "dataset_id": args.video_dataset,
                "config": args.video_config,
                "split": args.video_split,
                "revision": args.video_revision,
                "column": args.video_column,
                "streaming": True,
            }
        )
    if args.hf_video_repo:
        sources.append(
            {
                "origin": "huggingface_repo",
                "media_type": "video",
                "repo_id": args.hf_video_repo,
                "revision": args.hf_video_revision,
                "glob": args.hf_video_glob,
                "extensions": args.hf_video_extensions,
                "loose_files_only": True,
                "selection": "smallest_first",
            }
        )
    if existing is not None:
        if report.get("settings") != settings:
            raise ValueError(f"cannot resume {args.output}: benchmark settings changed")
        if report.get("sources") != sources:
            raise ValueError(f"cannot resume {args.output}: source identity changed")
    report["settings"] = settings
    report["sources"] = sources

    samples = report["samples"]
    if not isinstance(samples, list):
        raise ValueError("report samples must be a list")
    completed_ids = {
        str(sample["id"])
        for sample in samples
        if isinstance(sample, Mapping) and "id" in sample
    }
    requested_categories = set(args.require_category)
    if args.image_dataset:
        requested_categories.add("image")
    if args.video_dataset or args.hf_video_repo:
        requested_categories.add("video")

    selected = {"image": 0, "video": 0}
    caps = {"image": args.max_images, "video": args.max_videos}

    def persist() -> None:
        report["summary"] = build_summary(samples, sorted(requested_categories))
        _atomic_write_json(args.output, report)

    for candidate in local_candidates:
        media_type = candidate.media_type
        requested_categories.add(media_type)
        if selected[media_type] >= caps[media_type]:
            continue
        selected[media_type] += 1
        if candidate.sample_id in completed_ids:
            continue
        samples.append(decode_candidate(candidate, args.target_frames))
        completed_ids.add(candidate.sample_id)
        persist()

    hf_specs = (
        (
            "image",
            args.image_dataset,
            args.image_config,
            args.image_revision,
            args.image_split,
            args.image_column,
        ),
        (
            "video",
            args.video_dataset,
            args.video_config,
            args.video_revision,
            args.video_split,
            args.video_column,
        ),
    )
    for media_type, dataset_id, config, revision, split, column in hf_specs:
        if not dataset_id:
            continue
        remaining = caps[media_type] - selected[media_type]
        if remaining <= 0:
            continue
        try:
            for candidate in _hf_candidates(
                dataset_id=dataset_id,
                config=config,
                revision=revision,
                split=split,
                column=column,
                media_type=media_type,
                limit=remaining,
            ):
                selected[media_type] += 1
                if candidate.sample_id in completed_ids:
                    continue
                samples.append(decode_candidate(candidate, args.target_frames))
                completed_ids.add(candidate.sample_id)
                persist()
        except Exception as exc:
            if selected[media_type] < caps[media_type]:
                selected[media_type] += 1
                failure = _source_failure_candidate(
                    source_id=dataset_id,
                    config=config,
                    revision=revision,
                    split=split,
                    column=column,
                    media_type=media_type,
                )
                if failure.sample_id not in completed_ids:
                    samples.append(_source_failure_record(failure, exc))
                    completed_ids.add(failure.sample_id)
                    persist()

    if args.hf_video_repo and selected["video"] < caps["video"]:
        remaining = caps["video"] - selected["video"]
        try:
            extensions = [
                item.strip()
                for item in args.hf_video_extensions.split(",")
                if item.strip()
            ]
            for candidate in _hf_repo_video_candidates(
                repo_id=args.hf_video_repo,
                revision=args.hf_video_revision,
                pattern=args.hf_video_glob,
                extensions=extensions,
                limit=remaining,
            ):
                selected["video"] += 1
                if candidate.sample_id in completed_ids:
                    continue
                samples.append(decode_candidate(candidate, args.target_frames))
                completed_ids.add(candidate.sample_id)
                persist()
        except Exception as exc:
            if selected["video"] < caps["video"]:
                selected["video"] += 1
                failure = _source_failure_candidate(
                    source_id=args.hf_video_repo,
                    config=None,
                    revision=args.hf_video_revision,
                    split="loose-files",
                    column=args.hf_video_glob,
                    media_type="video",
                )
                if failure.sample_id not in completed_ids:
                    samples.append(_source_failure_record(failure, exc))
                    completed_ids.add(failure.sample_id)
                    persist()

    report["completed_at"] = _utc_now()
    report["summary"] = build_summary(samples, sorted(requested_categories))
    _atomic_write_json(args.output, report)
    summary = report["summary"]
    zero_success = summary["zero_success_categories"]
    return report, 1 if zero_success or summary["successful"] == 0 else 0


def _run_in_cache_sandbox(
    args: argparse.Namespace,
    argv: Sequence[str],
) -> int:
    root = Path(tempfile.mkdtemp(prefix="vision-embeddings-media-lab-"))
    cache = root / "cache"
    temporary = root / "temp"
    temporary.mkdir(parents=True)
    run_id = uuid.uuid4().hex
    env = os.environ.copy()
    env.update(
        {
            _CACHE_CHILD_ENV: "1",
            _CACHE_RUN_ID_ENV: run_id,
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
            "TMP": str(temporary),
            "TEMP": str(temporary),
            "TMPDIR": str(temporary),
        }
    )
    try:
        completed = subprocess.run(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                *argv,
                "--_cache-run-id",
                run_id,
            ],
            env=env,
        )
    finally:
        shutil.rmtree(root, ignore_errors=False)
    if root.exists():
        raise RuntimeError(f"isolated cache was not deleted: {root}")
    if args.output.is_file():
        report = json.loads(args.output.read_text(encoding="utf-8"))
        report["cache_deleted"] = True
        _atomic_write_json(args.output, report)
    print("isolated_cache_deleted=true")
    return completed.returncode


def main(argv: Sequence[str] | None = None) -> int:
    raw_args = list(argv) if argv is not None else sys.argv[1:]
    parser = create_parser()
    args = parser.parse_args(raw_args)
    _validate_args(parser, args)
    remote = bool(args.image_dataset or args.video_dataset or args.hf_video_repo)
    child_run_id = os.environ.get(_CACHE_RUN_ID_ENV, "")
    authenticated_child = (
        os.environ.get(_CACHE_CHILD_ENV) == "1"
        and bool(child_run_id)
        and hmac.compare_digest(args._cache_run_id, child_run_id)
    )
    if remote and not authenticated_child:
        return _run_in_cache_sandbox(args, raw_args)
    report, exit_code = run_validation(args)
    summary = report["summary"]
    print(
        json.dumps(
            {
                "output": str(args.output),
                "attempted": summary["attempted"],
                "successful": summary["successful"],
                "failed": summary["failed"],
                "zero_success_categories": summary["zero_success_categories"],
                "upload_enabled": False,
            },
            sort_keys=True,
        )
    )
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
