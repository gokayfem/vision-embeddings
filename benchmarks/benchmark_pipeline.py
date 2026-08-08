#!/usr/bin/env python3
"""Dependency-free, offline microbenchmarks for the extraction pipeline.

The fake components deliberately perform no file, network, CUDA, or model work.
They exercise the pipeline's scheduling shapes while keeping the workload small
and reproducible enough for local before/after comparisons.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
import zlib
from collections import deque
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass

_UINT32_MASK = (1 << 32) - 1


@dataclass(frozen=True, slots=True)
class FakeImage:
    """Small Pillow-like image used without importing Pillow."""

    index: int
    width: int = 224
    height: int = 224
    token: int = 0x9E3779B9

    @property
    def size(self) -> tuple[int, int]:
        return self.width, self.height

    def convert(self, mode: str) -> FakeImage:
        if mode != "RGB":
            raise ValueError(f"unsupported fake image mode: {mode}")
        # A fixed amount of deterministic work keeps preparation observable
        # without trying to imitate a particular image decoder.
        state = self.token ^ self.index
        for _ in range(8):
            state = (state * 1_664_525 + 1_013_904_223) & _UINT32_MASK
        return FakeImage(self.index, self.width, self.height, state)


class FakeDataset(Sequence[dict[str, FakeImage]]):
    """Stable in-memory dataset with the subset of the dataset API we need."""

    def __init__(self, image_count: int) -> None:
        self._samples = tuple(
            {"image": FakeImage(index, token=0x9E3779B9 ^ index)}
            for index in range(image_count)
        )

    def __getitem__(self, index: int) -> dict[str, FakeImage]:
        return self._samples[index]

    def __len__(self) -> int:
        return len(self._samples)

    def batches(self, batch_size: int) -> Iterable[list[FakeImage]]:
        images = [sample["image"] for sample in self._samples]
        for start in range(0, len(images), batch_size):
            yield images[start : start + batch_size]


@dataclass(frozen=True, slots=True)
class FakePreprocessedBatch:
    image_count: int
    checksum: int


class FakeEncoder:
    """CPU fake preprocessor plus sleeping fake GPU encoder.

    ``preprocess`` does deterministic integer work on the calling thread.
    ``encode_preprocessed`` sleeps, which models a host thread waiting for a
    GPU operation while allowing the prefetch thread to run concurrently.
    """

    def __init__(
        self,
        preprocess_work_per_image: int,
        encode_seconds_per_batch: float,
        embedding_bytes_per_image: int,
        max_batch_size: int,
    ) -> None:
        self.preprocess_work_per_image = preprocess_work_per_image
        self.encode_seconds_per_batch = encode_seconds_per_batch
        self.embedding_bytes_per_image = embedding_bytes_per_image
        self.cpu_stage_seconds = 0.0
        self.gpu_stage_seconds = 0.0
        self._sink = 0

        template_size = embedding_bytes_per_image * max_batch_size
        self._embedding_template = bytearray([0xA5]) * template_size
        # Break up the repeated pattern so accidental zero/copy shortcuts are
        # not representative of the source buffer.
        for offset in range(0, template_size, max(embedding_bytes_per_image, 1)):
            self._embedding_template[offset] = (
                offset // embedding_bytes_per_image
            ) & 0xFF

    def reset_stage_timings(self) -> None:
        self.cpu_stage_seconds = 0.0
        self.gpu_stage_seconds = 0.0

    def preprocess(self, images: list[FakeImage]) -> FakePreprocessedBatch:
        started = time.perf_counter()
        state = 0x811C9DC5
        for image in images:
            state ^= image.token ^ image.index
            for _ in range(self.preprocess_work_per_image):
                state = (state * 1_664_525 + 1_013_904_223) & _UINT32_MASK
        result = FakePreprocessedBatch(len(images), state)
        self.cpu_stage_seconds += time.perf_counter() - started
        return result

    def encode_preprocessed(self, batch: FakePreprocessedBatch) -> int:
        started = time.perf_counter()
        if self.encode_seconds_per_batch:
            time.sleep(self.encode_seconds_per_batch)
        self._sink ^= batch.checksum
        self.gpu_stage_seconds += time.perf_counter() - started
        return batch.image_count

    def fake_embedding_batch(self, image_count: int) -> memoryview:
        byte_count = image_count * self.embedding_bytes_per_image
        return memoryview(self._embedding_template)[:byte_count]


class FakeAPI:
    """Offline sink that observes a shard without adding another copy."""

    def __init__(self) -> None:
        self.images_received = 0
        self.bytes_received = 0
        self._last_payload: memoryview | bytearray = bytearray()
        self._sink = 0

    def upload_shard(self, payload: memoryview | bytearray, image_count: int) -> None:
        self._last_payload = payload
        self.images_received += image_count
        self.bytes_received += len(payload)
        if payload:
            self._sink ^= payload[0] ^ payload[-1]


def _prepare_image(image: FakeImage) -> FakeImage | None:
    rgb = image.convert("RGB")
    return rgb if min(rgb.size) >= 10 else None


def _prepare_images_dispatch(
    images: list[FakeImage], pool: ThreadPoolExecutor
) -> list[FakeImage | None]:
    """Match the pipeline's direct fast path for a single image."""
    if len(images) < 2:
        return [_prepare_image(images[0])] if images else []
    return list(pool.map(_prepare_image, images))


def _prepare_images_always_threaded(
    images: list[FakeImage], pool: ThreadPoolExecutor
) -> list[FakeImage | None]:
    """Comparison case showing the cost of dispatching one executor task."""
    return list(pool.map(_prepare_image, images))


def _time_rounds(
    operation: Callable[[], None], warmup_rounds: int, measured_rounds: int
) -> list[float]:
    for _ in range(warmup_rounds):
        operation()

    samples: list[float] = []
    for _ in range(measured_rounds):
        started = time.perf_counter()
        operation()
        samples.append(time.perf_counter() - started)
    return samples


def _summary(seconds: list[float], image_count: int) -> dict[str, float | int]:
    rates = [image_count / elapsed for elapsed in seconds]
    return {
        "rounds": len(seconds),
        "images_per_round": image_count,
        "median_seconds": statistics.median(seconds),
        "median_images_per_second": statistics.median(rates),
        "min_seconds": min(seconds),
        "max_seconds": max(seconds),
    }


def benchmark_single_image_dispatch(
    dataset: FakeDataset,
    rounds: int,
    warmup_rounds: int,
    repeats: int,
    workers: int,
) -> dict[str, object]:
    image_count = len(dataset) * repeats

    def run(
        strategy: Callable[
            [list[FakeImage], ThreadPoolExecutor], list[FakeImage | None]
        ],
    ) -> None:
        prepared_count = 0
        for _ in range(repeats):
            for sample in dataset:
                prepared_count += strategy([sample["image"]], pool)[0] is not None
        if prepared_count != image_count:
            raise RuntimeError("fake preparation dropped an image")

    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="prepare") as pool:
        direct_seconds = _time_rounds(
            lambda: run(_prepare_images_dispatch), warmup_rounds, rounds
        )
        threaded_seconds = _time_rounds(
            lambda: run(_prepare_images_always_threaded), warmup_rounds, rounds
        )

    direct_median = statistics.median(direct_seconds)
    threaded_median = statistics.median(threaded_seconds)
    return {
        "direct_single_image_fast_path": _summary(direct_seconds, image_count),
        "always_executor_dispatch": _summary(threaded_seconds, image_count),
        "dispatch_avoidance_speedup": threaded_median / direct_median,
    }


def _run_sequential(
    encoder: FakeEncoder, batches: list[list[FakeImage]]
) -> tuple[float, float, float]:
    encoder.reset_stage_timings()
    started = time.perf_counter()
    for images in batches:
        prepared = encoder.preprocess(images)
        encoder.encode_preprocessed(prepared)
    wall_seconds = time.perf_counter() - started
    return wall_seconds, encoder.cpu_stage_seconds, encoder.gpu_stage_seconds


def _run_overlapped(
    encoder: FakeEncoder,
    batches: list[list[FakeImage]],
    pool: ThreadPoolExecutor,
) -> tuple[float, float, float]:
    encoder.reset_stage_timings()
    previous: Future[FakePreprocessedBatch] | None = None
    started = time.perf_counter()

    for images in batches:
        current = pool.submit(encoder.preprocess, images)
        if previous is not None:
            encoder.encode_preprocessed(previous.result())
        previous = current

    if previous is not None:
        encoder.encode_preprocessed(previous.result())

    wall_seconds = time.perf_counter() - started
    return wall_seconds, encoder.cpu_stage_seconds, encoder.gpu_stage_seconds


def _overlap_efficiency(
    wall_seconds: float, cpu_seconds: float, gpu_seconds: float
) -> float:
    """Fraction of the theoretically hideable stage time that was hidden."""
    hideable = min(cpu_seconds, gpu_seconds)
    if hideable <= 0.0:
        return 0.0
    hidden = cpu_seconds + gpu_seconds - wall_seconds
    return min(1.0, max(0.0, hidden / hideable))


def benchmark_preprocess_encode_overlap(
    dataset: FakeDataset,
    encoder: FakeEncoder,
    batch_size: int,
    rounds: int,
    warmup_rounds: int,
) -> dict[str, object]:
    batches = list(dataset.batches(batch_size))
    sequential_seconds: list[float] = []
    overlapped_seconds: list[float] = []
    cpu_stage_seconds: list[float] = []
    gpu_stage_seconds: list[float] = []
    efficiencies: list[float] = []

    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="preprocess") as pool:
        for round_index in range(warmup_rounds + rounds):
            sequential = _run_sequential(encoder, batches)
            overlapped = _run_overlapped(encoder, batches, pool)
            if round_index < warmup_rounds:
                continue

            sequential_seconds.append(sequential[0])
            overlapped_seconds.append(overlapped[0])
            cpu_stage_seconds.append(overlapped[1])
            gpu_stage_seconds.append(overlapped[2])
            efficiencies.append(_overlap_efficiency(*overlapped))

    sequential_median = statistics.median(sequential_seconds)
    overlapped_median = statistics.median(overlapped_seconds)
    return {
        "batch_count": len(batches),
        "sequential": _summary(sequential_seconds, len(dataset)),
        "overlapped": _summary(overlapped_seconds, len(dataset)),
        "median_cpu_preprocess_seconds": statistics.median(cpu_stage_seconds),
        "median_gpu_encode_seconds": statistics.median(gpu_stage_seconds),
        "median_overlap_efficiency": statistics.median(efficiencies),
        "median_speedup": sequential_median / overlapped_median,
    }


def _old_preallocated_copy_clone(
    encoder: FakeEncoder,
    api: FakeAPI,
    image_count: int,
    batch_size: int,
    shard_size: int,
) -> dict[str, int]:
    """Model the old batch-copy, shard-clone, and remainder-shift path."""
    bytes_per_image = encoder.embedding_bytes_per_image
    buffer = bytearray((shard_size + batch_size) * bytes_per_image)
    buffer_view = memoryview(buffer)
    fill = 0
    copied_bytes = 0
    emitted_shards = 0

    encoded = 0
    while encoded < image_count:
        batch_images = min(batch_size, image_count - encoded)
        source = encoder.fake_embedding_batch(batch_images)
        start = fill * bytes_per_image
        end = start + len(source)
        buffer_view[start:end] = source
        copied_bytes += len(source)
        fill += batch_images
        encoded += batch_images

        while fill >= shard_size:
            shard_bytes = shard_size * bytes_per_image
            emitted = bytearray(buffer_view[:shard_bytes])
            copied_bytes += shard_bytes
            api.upload_shard(emitted, shard_size)
            emitted_shards += 1

            leftover = fill - shard_size
            if leftover:
                leftover_bytes = leftover * bytes_per_image
                source_start = shard_size * bytes_per_image
                buffer_view[:leftover_bytes] = buffer_view[
                    source_start : source_start + leftover_bytes
                ]
                copied_bytes += leftover_bytes
            fill = leftover

    if fill:
        final_bytes = fill * bytes_per_image
        emitted = bytearray(buffer_view[:final_bytes])
        copied_bytes += final_bytes
        api.upload_shard(emitted, fill)
        emitted_shards += 1

    return {
        "copied_bytes": copied_bytes,
        "concat_shards": 0,
        "zero_copy_shards": 0,
        "emitted_shards": emitted_shards,
    }


def _take_ordered_shard(
    chunks: deque[tuple[memoryview | bytearray, int]],
    image_count: int,
    bytes_per_image: int,
) -> tuple[memoryview | bytearray, int, bool]:
    remaining = image_count
    parts: list[memoryview] = []
    while remaining:
        payload, payload_images = chunks.popleft()
        payload_view = memoryview(payload)
        take = min(remaining, payload_images)
        take_bytes = take * bytes_per_image
        parts.append(payload_view[:take_bytes])
        if take < payload_images:
            chunks.appendleft((payload_view[take_bytes:], payload_images - take))
        remaining -= take

    if len(parts) == 1:
        return parts[0], 0, True

    materialized = bytearray(image_count * bytes_per_image)
    destination = memoryview(materialized)
    offset = 0
    for part in parts:
        destination[offset : offset + len(part)] = part
        offset += len(part)
    return materialized, len(materialized), False


def _ordered_chunk_queue(
    encoder: FakeEncoder,
    api: FakeAPI,
    image_count: int,
    batch_size: int,
    shard_size: int,
) -> dict[str, int]:
    """Model the current queue: one concat when needed, otherwise zero-copy."""
    bytes_per_image = encoder.embedding_bytes_per_image
    chunks: deque[tuple[memoryview | bytearray, int]] = deque()
    fill = 0
    copied_bytes = 0
    concat_shards = 0
    zero_copy_shards = 0
    emitted_shards = 0

    encoded = 0
    while encoded < image_count:
        batch_images = min(batch_size, image_count - encoded)
        chunks.append((encoder.fake_embedding_batch(batch_images), batch_images))
        fill += batch_images
        encoded += batch_images

        while fill >= shard_size:
            emitted, copied, zero_copy = _take_ordered_shard(
                chunks, shard_size, bytes_per_image
            )
            api.upload_shard(emitted, shard_size)
            fill -= shard_size
            copied_bytes += copied
            concat_shards += not zero_copy
            zero_copy_shards += zero_copy
            emitted_shards += 1

    if fill:
        emitted, copied, zero_copy = _take_ordered_shard(chunks, fill, bytes_per_image)
        api.upload_shard(emitted, fill)
        copied_bytes += copied
        concat_shards += not zero_copy
        zero_copy_shards += zero_copy
        emitted_shards += 1

    return {
        "copied_bytes": copied_bytes,
        "concat_shards": concat_shards,
        "zero_copy_shards": zero_copy_shards,
        "emitted_shards": emitted_shards,
    }


def _benchmark_copy_strategy(
    operation: Callable[[FakeAPI], dict[str, int]],
    image_count: int,
    logical_bytes: int,
    rounds: int,
    warmup_rounds: int,
) -> dict[str, float | int]:
    last_stats: dict[str, int] = {}

    def run() -> None:
        nonlocal last_stats
        api = FakeAPI()
        last_stats = operation(api)
        if api.images_received != image_count:
            raise RuntimeError("fake API received the wrong image count")

    seconds = _time_rounds(run, warmup_rounds, rounds)
    result = _summary(seconds, image_count)
    result.update(last_stats)
    result["logical_bytes_per_round"] = logical_bytes
    result["median_logical_gib_per_second"] = statistics.median(
        logical_bytes / elapsed / (1024**3) for elapsed in seconds
    )
    return result


def benchmark_shard_copy(
    encoder: FakeEncoder,
    image_count: int,
    batch_size: int,
    shard_size: int,
    rounds: int,
    warmup_rounds: int,
    repeats: int,
) -> dict[str, object]:
    images_per_round = image_count * repeats
    logical_bytes = images_per_round * encoder.embedding_bytes_per_image

    def repeated(
        strategy: Callable[[FakeEncoder, FakeAPI, int, int, int], dict[str, int]],
        configured_shard_size: int,
    ) -> Callable[[FakeAPI], dict[str, int]]:
        def operation(api: FakeAPI) -> dict[str, int]:
            totals = {
                "copied_bytes": 0,
                "concat_shards": 0,
                "zero_copy_shards": 0,
                "emitted_shards": 0,
            }
            for _ in range(repeats):
                stats = strategy(
                    encoder,
                    api,
                    image_count,
                    batch_size,
                    configured_shard_size,
                )
                for key in totals:
                    totals[key] += stats[key]
            return totals

        return operation

    old = _benchmark_copy_strategy(
        repeated(_old_preallocated_copy_clone, shard_size),
        images_per_round,
        logical_bytes,
        rounds,
        warmup_rounds,
    )
    queued = _benchmark_copy_strategy(
        repeated(_ordered_chunk_queue, shard_size),
        images_per_round,
        logical_bytes,
        rounds,
        warmup_rounds,
    )
    aligned = _benchmark_copy_strategy(
        repeated(_ordered_chunk_queue, batch_size),
        images_per_round,
        logical_bytes,
        rounds,
        warmup_rounds,
    )
    return {
        "old_preallocated_copy_and_clone": old,
        "ordered_chunk_queue": queued,
        "ordered_chunk_queue_aligned_zero_copy": aligned,
        "queue_speedup": (old["median_seconds"] / queued["median_seconds"]),
        "aligned_zero_copy_speedup": (
            old["median_seconds"] / aligned["median_seconds"]
        ),
    }


def _fake_pool_tokens(
    tokens: memoryview,
    image_count: int,
    token_count: int,
    bytes_per_embedding: int,
) -> bytearray:
    """Scan every fake token and produce one fixed-size pooled vector."""
    token_image_bytes = token_count * bytes_per_embedding
    pooled = bytearray(image_count * bytes_per_embedding)
    for image_index in range(image_count):
        token_start = image_index * token_image_bytes
        checksum = zlib.crc32(tokens[token_start : token_start + token_image_bytes])
        pooled_start = image_index * bytes_per_embedding
        marker = checksum.to_bytes(4, "little")
        pooled[pooled_start : pooled_start + min(4, bytes_per_embedding)] = marker[
            :bytes_per_embedding
        ]
    return pooled


def _run_pooling_path(
    source_template: memoryview,
    api: FakeAPI,
    image_count: int,
    batch_size: int,
    shard_size: int,
    token_count: int,
    bytes_per_embedding: int,
    early_reduction: bool,
) -> dict[str, int]:
    chunk_bytes_per_image = (
        bytes_per_embedding if early_reduction else token_count * bytes_per_embedding
    )
    chunks: deque[tuple[memoryview | bytearray, int]] = deque()
    fill = 0
    buffered_bytes = 0
    peak_live_payload_bytes = 0
    materialized_bytes = 0

    encoded = 0
    while encoded < image_count:
        batch_images = min(batch_size, image_count - encoded)
        token_bytes = batch_images * token_count * bytes_per_embedding
        token_batch = source_template[:token_bytes]
        if early_reduction:
            pooled = _fake_pool_tokens(
                token_batch, batch_images, token_count, bytes_per_embedding
            )
            peak_live_payload_bytes = max(
                peak_live_payload_bytes,
                buffered_bytes + token_bytes + len(pooled),
            )
            chunk: memoryview | bytearray = pooled
        else:
            chunk = token_batch

        chunks.append((chunk, batch_images))
        fill += batch_images
        buffered_bytes += len(chunk)
        peak_live_payload_bytes = max(peak_live_payload_bytes, buffered_bytes)
        encoded += batch_images

        while fill >= shard_size:
            buffered_before_take = buffered_bytes
            emitted, copied, _ = _take_ordered_shard(
                chunks, shard_size, chunk_bytes_per_image
            )
            emitted_bytes = shard_size * chunk_bytes_per_image
            if copied:
                peak_live_payload_bytes = max(
                    peak_live_payload_bytes,
                    buffered_before_take + len(emitted),
                )
            buffered_bytes -= emitted_bytes
            materialized_bytes += copied
            if early_reduction:
                pooled_payload = emitted
            else:
                pooled_payload = _fake_pool_tokens(
                    memoryview(emitted),
                    shard_size,
                    token_count,
                    bytes_per_embedding,
                )
                peak_live_payload_bytes = max(
                    peak_live_payload_bytes,
                    buffered_bytes + len(emitted) + len(pooled_payload),
                )
            api.upload_shard(pooled_payload, shard_size)
            fill -= shard_size

    if fill:
        buffered_before_take = buffered_bytes
        emitted, copied, _ = _take_ordered_shard(chunks, fill, chunk_bytes_per_image)
        if copied:
            peak_live_payload_bytes = max(
                peak_live_payload_bytes,
                buffered_before_take + len(emitted),
            )
        materialized_bytes += copied
        buffered_bytes -= fill * chunk_bytes_per_image
        if early_reduction:
            pooled_payload = emitted
        else:
            pooled_payload = _fake_pool_tokens(
                memoryview(emitted), fill, token_count, bytes_per_embedding
            )
            peak_live_payload_bytes = max(
                peak_live_payload_bytes,
                buffered_bytes + len(emitted) + len(pooled_payload),
            )
        api.upload_shard(pooled_payload, fill)

    return {
        "peak_live_payload_bytes": peak_live_payload_bytes,
        "materialized_bytes": materialized_bytes,
    }


def benchmark_token_to_pooled_reduction(
    image_count: int,
    batch_size: int,
    shard_size: int,
    token_count: int,
    bytes_per_embedding: int,
    rounds: int,
    warmup_rounds: int,
) -> dict[str, object]:
    template_bytes = batch_size * token_count * bytes_per_embedding
    template = bytearray([0x5A]) * template_bytes
    source_template = memoryview(template)
    logical_token_bytes = image_count * token_count * bytes_per_embedding

    def strategy(early_reduction: bool) -> Callable[[FakeAPI], dict[str, int]]:
        return lambda api: _run_pooling_path(
            source_template,
            api,
            image_count,
            batch_size,
            shard_size,
            token_count,
            bytes_per_embedding,
            early_reduction,
        )

    late = _benchmark_copy_strategy(
        strategy(False),
        image_count,
        logical_token_bytes,
        rounds,
        warmup_rounds,
    )
    early = _benchmark_copy_strategy(
        strategy(True),
        image_count,
        logical_token_bytes,
        rounds,
        warmup_rounds,
    )
    return {
        "late_reduction_after_shard_materialization": late,
        "early_reduction_before_shard_buffering": early,
        "median_speedup": late["median_seconds"] / early["median_seconds"],
        "modeled_peak_memory_reduction": (
            late["peak_live_payload_bytes"] / early["peak_live_payload_bytes"]
        ),
    }


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return parsed


def _non_negative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be zero or greater")
    return parsed


def _non_negative_float(value: str) -> float:
    parsed = float(value)
    if parsed < 0.0:
        raise argparse.ArgumentTypeError("must be zero or greater")
    return parsed


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run deterministic, offline pipeline scheduling benchmarks."
    )
    parser.add_argument("--rounds", type=_positive_int, default=5)
    parser.add_argument("--warmup-rounds", type=_non_negative_int, default=1)
    parser.add_argument("--images", type=_positive_int, default=512)
    parser.add_argument("--batch-size", type=_positive_int, default=32)
    parser.add_argument("--shard-size", type=_positive_int, default=128)
    parser.add_argument("--embedding-bytes", type=_positive_int, default=4096)
    parser.add_argument(
        "--token-count",
        type=_positive_int,
        default=16,
        help="tokens per image in the token-to-pooled benchmark",
    )
    parser.add_argument("--preprocess-work", type=_non_negative_int, default=2500)
    parser.add_argument(
        "--encode-ms",
        type=_non_negative_float,
        default=3.0,
        help="fake GPU encode latency per batch in milliseconds",
    )
    parser.add_argument("--dispatch-repeats", type=_positive_int, default=4)
    parser.add_argument("--copy-repeats", type=_positive_int, default=8)
    parser.add_argument(
        "--prepare-workers",
        type=_positive_int,
        default=min(4, os.cpu_count() or 1),
    )
    parser.add_argument("--json", action="store_true", help="emit JSON only")
    return parser.parse_args()


def _print_summary(results: dict[str, object]) -> None:
    config = results["config"]
    preparation = results["single_image_preparation_dispatch"]
    overlap = results["cpu_preprocess_gpu_encode_overlap"]
    shard = results["shard_copy_throughput"]
    pooling = results["token_to_pooled_early_reduction"]

    print("Offline pipeline benchmark")
    print(
        "  "
        f"rounds={config['rounds']} warmups={config['warmup_rounds']} "
        f"images={config['images']} batch={config['batch_size']} "
        f"shard={config['shard_size']}"
    )
    print("\nSingle-image preparation dispatch")
    for label, key in (
        ("direct fast path", "direct_single_image_fast_path"),
        ("executor dispatch", "always_executor_dispatch"),
    ):
        item = preparation[key]
        print(
            f"  {label:18s} median={item['median_seconds']:.6f}s  "
            f"{item['median_images_per_second']:,.0f} images/s"
        )
    print(
        f"  dispatch avoidance speedup={preparation['dispatch_avoidance_speedup']:.2f}x"
    )

    print("\nCPU-preprocess / GPU-encode overlap")
    for label in ("sequential", "overlapped"):
        item = overlap[label]
        print(
            f"  {label:18s} median={item['median_seconds']:.6f}s  "
            f"{item['median_images_per_second']:,.0f} images/s"
        )
    print(
        "  "
        f"CPU median={overlap['median_cpu_preprocess_seconds']:.6f}s  "
        f"GPU median={overlap['median_gpu_encode_seconds']:.6f}s  "
        f"overlap efficiency={overlap['median_overlap_efficiency']:.1%}  "
        f"speedup={overlap['median_speedup']:.2f}x"
    )

    print("\nShard-copy throughput")
    for label, key in (
        ("old copy + clone", "old_preallocated_copy_and_clone"),
        ("ordered chunks", "ordered_chunk_queue"),
        ("aligned zero-copy", "ordered_chunk_queue_aligned_zero_copy"),
    ):
        item = shard[key]
        print(
            f"  {label:18s} median={item['median_seconds']:.6f}s  "
            f"{item['median_images_per_second']:,.0f} images/s  "
            f"copied={item['copied_bytes'] / (1024**2):,.1f} MiB  "
            f"concat/zero={item['concat_shards']}/{item['zero_copy_shards']}"
        )
    print(
        "  "
        f"queue speedup={shard['queue_speedup']:.2f}x  "
        f"aligned speedup={shard['aligned_zero_copy_speedup']:.2f}x"
    )

    print("\nToken-to-pooled early reduction")
    for label, key in (
        ("late reduction", "late_reduction_after_shard_materialization"),
        ("early reduction", "early_reduction_before_shard_buffering"),
    ):
        item = pooling[key]
        print(
            f"  {label:18s} median={item['median_seconds']:.6f}s  "
            f"{item['median_images_per_second']:,.0f} images/s  "
            f"peak payload={item['peak_live_payload_bytes'] / (1024**2):,.1f} MiB"
        )
    print(
        "  "
        f"speedup={pooling['median_speedup']:.2f}x  "
        f"modeled peak-memory reduction="
        f"{pooling['modeled_peak_memory_reduction']:.2f}x"
    )


def main() -> None:
    args = _parse_args()
    dataset = FakeDataset(args.images)
    encoder = FakeEncoder(
        preprocess_work_per_image=args.preprocess_work,
        encode_seconds_per_batch=args.encode_ms / 1000.0,
        embedding_bytes_per_image=args.embedding_bytes,
        max_batch_size=args.batch_size,
    )

    results: dict[str, object] = {
        "config": {
            "rounds": args.rounds,
            "warmup_rounds": args.warmup_rounds,
            "images": args.images,
            "batch_size": args.batch_size,
            "shard_size": args.shard_size,
            "embedding_bytes": args.embedding_bytes,
            "token_count": args.token_count,
            "preprocess_work": args.preprocess_work,
            "encode_ms": args.encode_ms,
            "dispatch_repeats": args.dispatch_repeats,
            "copy_repeats": args.copy_repeats,
            "prepare_workers": args.prepare_workers,
        },
        "single_image_preparation_dispatch": benchmark_single_image_dispatch(
            dataset,
            args.rounds,
            args.warmup_rounds,
            args.dispatch_repeats,
            args.prepare_workers,
        ),
        "cpu_preprocess_gpu_encode_overlap": benchmark_preprocess_encode_overlap(
            dataset,
            encoder,
            args.batch_size,
            args.rounds,
            args.warmup_rounds,
        ),
        "shard_copy_throughput": benchmark_shard_copy(
            encoder,
            args.images,
            args.batch_size,
            args.shard_size,
            args.rounds,
            args.warmup_rounds,
            args.copy_repeats,
        ),
        "token_to_pooled_early_reduction": benchmark_token_to_pooled_reduction(
            args.images,
            args.batch_size,
            args.shard_size,
            args.token_count,
            args.embedding_bytes,
            args.rounds,
            args.warmup_rounds,
        ),
    }

    if args.json:
        print(json.dumps(results, indent=2, sort_keys=True))
    else:
        _print_summary(results)


if __name__ == "__main__":
    main()
