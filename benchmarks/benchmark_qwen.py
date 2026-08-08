"""Rapid stage-level benchmark for Qwen3.5 image and video embeddings."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from collections.abc import Callable
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vision_embeddings import create_encoder
from vision_embeddings.media import MediaInput, prepare_media


def _sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _measure(function: Callable[[], object], rounds: int) -> tuple[float, object]:
    timings: list[float] = []
    result: object = None
    for _ in range(rounds):
        _sync()
        started = time.perf_counter()
        result = function()
        _sync()
        timings.append(time.perf_counter() - started)
    return statistics.median(timings), result


def _load_batch(
    paths: list[str],
    media_type: str,
    frames: int,
    video_backend: str = "pyav",
    video_device: int | None = 0,
) -> list[MediaInput]:
    batch: list[MediaInput] = []
    try:
        for path in paths:
            item = prepare_media(
                path,
                media_type,
                frames,
                video_backend=video_backend,
                video_device=video_device,
            )
            if item is None:
                raise RuntimeError(f"Could not decode {media_type}: {path}")
            batch.append(item)
        return batch
    except Exception:
        for item in batch:
            close = getattr(item, "close", None)
            if close is not None:
                close()
        raise


def _close_batch(batch: list[MediaInput]) -> None:
    for item in batch:
        close = getattr(item, "close", None)
        if close is not None:
            close()


def _benchmark(
    *,
    media_type: str,
    paths: list[str],
    encoder_name: str,
    frames: int,
    device: str,
    dtype: torch.dtype,
    rounds: int,
    warmup: int,
    compile_model: bool,
    video_backend: str = "pyav",
) -> dict[str, object]:
    benchmark_device = torch.device(device)
    video_device: int | None = None
    if benchmark_device.type == "cuda":
        video_device = (
            benchmark_device.index
            if benchmark_device.index is not None
            else torch.cuda.current_device()
        )
    decode_seconds, batch_obj = _measure(
        lambda: _load_batch(
            paths,
            media_type,
            frames,
            video_backend,
            video_device,
        ),
        1,
    )
    batch = batch_obj
    if not isinstance(batch, list):
        raise TypeError("Media loader did not return a batch")

    load_started = time.perf_counter()
    encoder = create_encoder(
        encoder_name,
        device=device,
        dtype=dtype,
        compile_model=compile_model,
    )
    load_seconds = time.perf_counter() - load_started

    try:
        for _ in range(warmup):
            prepared = encoder.preprocess(batch)
            encoder.encode_preprocessed(prepared)
        _sync()

        preprocess_seconds, prepared = _measure(
            lambda: encoder.preprocess(batch),
            rounds,
        )
        if device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats(torch.device(device))
        encode_seconds, embeddings = _measure(
            lambda: encoder.encode_preprocessed(prepared),
            rounds,
        )
        if not isinstance(embeddings, torch.Tensor):
            raise TypeError("Encoder did not return a tensor")

        return {
            "media_type": media_type,
            "encoder": encoder_name,
            "batch_size": len(batch),
            "frames_per_video": frames if media_type == "video" else None,
            "video_backend": video_backend if media_type == "video" else None,
            "model_load_seconds": load_seconds,
            "decode_seconds": decode_seconds,
            "preprocess_median_seconds": preprocess_seconds,
            "encode_median_seconds": encode_seconds,
            "steady_state_items_per_second": len(batch)
            / (preprocess_seconds + encode_seconds),
            "embedding_shape": list(embeddings.shape),
            "peak_vram_mib": (
                torch.cuda.max_memory_allocated(torch.device(device)) / 1048576
                if device.startswith("cuda")
                else 0.0
            ),
        }
    finally:
        _close_batch(batch)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", action="append", default=[])
    parser.add_argument("--video", action="append", default=[])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=["float16", "bfloat16"], default="float16")
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--video-frames", type=int, default=64)
    parser.add_argument(
        "--video-backend",
        choices=["pyav", "nvdec"],
        default="pyav",
    )
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not args.image and not args.video:
        parser.error("provide at least one --image or --video")
    if args.rounds <= 0 or args.warmup < 0 or args.video_frames <= 0:
        parser.error("rounds/video-frames must be positive and warmup non-negative")

    dtype = torch.float16 if args.dtype == "float16" else torch.bfloat16
    results: list[dict[str, object]] = []
    if args.image:
        results.append(
            _benchmark(
                media_type="image",
                paths=args.image,
                encoder_name="qwen3.5-0.8b-image-256",
                frames=1,
                device=args.device,
                dtype=dtype,
                rounds=args.rounds,
                warmup=args.warmup,
                compile_model=args.compile,
            )
        )
    if args.video:
        results.append(
            _benchmark(
                media_type="video",
                paths=args.video,
                encoder_name="qwen3.5-0.8b-video-128x64",
                frames=args.video_frames,
                device=args.device,
                dtype=dtype,
                rounds=args.rounds,
                warmup=args.warmup,
                compile_model=args.compile,
                video_backend=args.video_backend,
            )
        )

    payload = {"results": results}
    text = json.dumps(payload, indent=2)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
