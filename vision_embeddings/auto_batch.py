"""Auto batch-size tuning — find the largest batch that fits in VRAM.

Uses exponential bracketing followed by binary search with the actual model
and image resolution. Avoids OOM during the long extraction run.
"""

from __future__ import annotations

import gc
import logging
import math

import torch
from PIL import Image

from .encoders.base import BaseEncoder
from .media import MediaInput, VideoFrames

logger = logging.getLogger(__name__)

# absolute bounds
_MIN_BATCH = 1
_MAX_PROBE = 512


def find_optimal_batch_size(
    encoder: BaseEncoder,
    resolution: int = 384,
    max_batch: int = _MAX_PROBE,
    frames_per_clip: int = 1,
    headroom: float = 0.9,
) -> int:
    """Find the largest fitting batch size and reserve GPU-memory headroom.

    Parameters
    ----------
    encoder
        An instantiated encoder (model already on GPU).
    resolution
        Spatial edge length to probe with.
    frames_per_clip
        Build video probes with this many frames when greater than one.
    max_batch
        Upper bound to search. Will be clamped by VRAM.
    headroom
        Fraction of the largest fitting batch to use (0.9 = leave 10% headroom).

    Returns
    -------
    int
        Recommended batch size.
    """
    if not torch.cuda.is_available():
        return max_batch
    if isinstance(headroom, (str, bytes, bool)):
        raise ValueError("headroom must be a finite number in the interval (0, 1]")
    try:
        normalized_headroom = float(headroom)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(
            "headroom must be a finite number in the interval (0, 1]"
        ) from exc
    if not math.isfinite(normalized_headroom) or not 0.0 < normalized_headroom <= 1.0:
        raise ValueError("headroom must be a finite number in the interval (0, 1]")

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    image = Image.new("RGB", (resolution, resolution), color=(128, 128, 128))
    dummy: MediaInput
    if frames_per_clip > 1:
        dummy = VideoFrames([image.copy() for _ in range(frames_per_clip)])
        image.close()
    else:
        dummy = image

    try:
        # Grow from cheap probes until the first failure, then search only the
        # resulting bracket. This avoids starting with an unnecessarily large
        # allocation while retaining logarithmic convergence.
        probe = _MIN_BATCH
        best = _MIN_BATCH
        first_failure: int | None = None

        while probe <= max_batch:
            if not _try_batch(encoder, dummy, probe):
                first_failure = probe
                break
            best = probe
            if probe == max_batch:
                break
            probe = min(max_batch, probe * 2)

        if first_failure == _MIN_BATCH:
            raise torch.cuda.OutOfMemoryError(
                "Encoder cannot fit a batch of one item on the selected device"
            )

        if first_failure is not None and first_failure > _MIN_BATCH:
            lo, hi = best + 1, first_failure - 1
            while lo <= hi:
                mid = (lo + hi) // 2
                if _try_batch(encoder, dummy, mid):
                    best = mid
                    lo = mid + 1
                else:
                    hi = mid - 1
        # Scale down from the observed maximum to reserve runtime headroom.
        safe = max(1, int(best * normalized_headroom))
        logger.info(
            "Auto batch size: probed max=%d, with %.0f%% headroom -> %d",
            best,
            normalized_headroom * 100,
            safe,
        )
        return safe
    finally:
        close = getattr(dummy, "close", None)
        if close is not None:
            close()


def _try_batch(encoder: BaseEncoder, dummy: MediaInput, size: int) -> bool:
    """Try encoding a batch of *size* dummy media items. Return True if it fits."""
    batch: list[MediaInput] | None = None
    output: torch.Tensor | None = None
    failed = False

    torch.cuda.empty_cache()
    try:
        batch = [dummy] * size
        output = encoder.encode_batch(batch)
        torch.cuda.synchronize()
    except torch.cuda.OutOfMemoryError:
        failed = True
    finally:
        # Drop probe-owned storage before cleaning the allocator so the next
        # attempt cannot inherit tensors retained by this frame.
        del output
        batch = None
        if failed:
            # A failed forward's traceback may keep tensor cycles alive after
            # the exception is handled. Collect before clearing CUDA's cache.
            gc.collect()
        torch.cuda.empty_cache()

    return not failed
