from __future__ import annotations

import gc
import weakref
from types import SimpleNamespace

import pytest
import torch

from vision_embeddings import auto_batch


class _ProbeOutput:
    pass


def _fake_cuda(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    events: list[str] = []
    monkeypatch.setattr(auto_batch.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        auto_batch.torch.cuda, "empty_cache", lambda: events.append("empty_cache")
    )
    monkeypatch.setattr(
        auto_batch.torch.cuda,
        "reset_peak_memory_stats",
        lambda: events.append("reset_peak_memory_stats"),
    )
    monkeypatch.setattr(
        auto_batch.torch.cuda, "synchronize", lambda: events.append("synchronize")
    )
    monkeypatch.setattr(auto_batch.Image, "new", lambda *args, **kwargs: object())
    return events


@pytest.mark.parametrize("largest_fitting", [1, 9, 17])
def test_search_finds_inclusive_boundaries_without_cuda(
    monkeypatch: pytest.MonkeyPatch, largest_fitting: int
) -> None:
    events = _fake_cuda(monkeypatch)
    probed: list[int] = []

    def encode_batch(batch: list[object]) -> _ProbeOutput:
        size = len(batch)
        probed.append(size)
        if size > largest_fitting:
            raise torch.cuda.OutOfMemoryError("synthetic OOM")
        return _ProbeOutput()

    encoder = SimpleNamespace(encode_batch=encode_batch)

    result = auto_batch.find_optimal_batch_size(
        encoder, resolution=2, max_batch=17, headroom=1.0
    )

    assert result == largest_fitting
    assert largest_fitting in probed
    assert probed[0] == 1
    assert all(1 <= size <= 17 for size in probed)
    assert events.count("reset_peak_memory_stats") == 1


def test_oom_probe_failures_reduce_the_observable_batch_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fake_cuda(monkeypatch)
    attempted: list[int] = []

    def encode_batch(batch: list[object]) -> _ProbeOutput:
        size = len(batch)
        attempted.append(size)
        if size > 6:
            raise torch.cuda.OutOfMemoryError("synthetic failure")
        return _ProbeOutput()

    result = auto_batch.find_optimal_batch_size(
        SimpleNamespace(encode_batch=encode_batch),
        resolution=2,
        max_batch=12,
        headroom=1.0,
    )

    assert result == 6
    assert any(size > 6 for size in attempted)
    assert 6 in attempted


def test_batch_one_oom_is_not_reported_as_a_valid_size(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fake_cuda(monkeypatch)

    def encode_batch(batch: list[object]) -> None:
        raise torch.cuda.OutOfMemoryError("synthetic OOM")

    with pytest.raises(torch.cuda.OutOfMemoryError, match="batch of one"):
        auto_batch.find_optimal_batch_size(
            SimpleNamespace(encode_batch=encode_batch),
            resolution=2,
            max_batch=8,
        )


@pytest.mark.parametrize(
    ("headroom", "expected"),
    [(1.0, 10), (0.65, 6), (0.01, 1)],
)
def test_headroom_scales_the_largest_fitting_batch_and_keeps_one(
    monkeypatch: pytest.MonkeyPatch, headroom: float, expected: int
) -> None:
    _fake_cuda(monkeypatch)

    def encode_batch(batch: list[object]) -> _ProbeOutput:
        if len(batch) > 10:
            raise torch.cuda.OutOfMemoryError("synthetic OOM")
        return _ProbeOutput()

    result = auto_batch.find_optimal_batch_size(
        SimpleNamespace(encode_batch=encode_batch),
        resolution=2,
        max_batch=16,
        headroom=headroom,
    )

    assert result == expected


@pytest.mark.parametrize(
    "headroom",
    [0.0, -0.1, 1.01, float("nan"), float("inf"), "0.5", b"0.5", True, None],
)
def test_invalid_gpu_headroom_fails_before_probing(
    monkeypatch: pytest.MonkeyPatch, headroom: object
) -> None:
    events = _fake_cuda(monkeypatch)

    with pytest.raises(ValueError, match="headroom"):
        auto_batch.find_optimal_batch_size(
            SimpleNamespace(encode_batch=lambda batch: _ProbeOutput()),
            max_batch=8,
            headroom=headroom,
        )

    assert events == []


def test_successful_probe_releases_encoder_output(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events = _fake_cuda(monkeypatch)
    output_ref: weakref.ReferenceType[_ProbeOutput] | None = None

    def encode_batch(batch: list[object]) -> _ProbeOutput:
        nonlocal output_ref
        output = _ProbeOutput()
        output_ref = weakref.ref(output)
        return output

    assert auto_batch._try_batch(
        SimpleNamespace(encode_batch=encode_batch), object(), 3
    )
    gc.collect()

    assert output_ref is not None
    assert output_ref() is None
    assert events.count("synchronize") == 1
    assert events.count("empty_cache") == 2


def test_failed_probe_cleans_cache_without_synchronizing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events = _fake_cuda(monkeypatch)

    def encode_batch(batch: list[object]) -> None:
        raise torch.cuda.OutOfMemoryError("synthetic OOM")

    assert not auto_batch._try_batch(
        SimpleNamespace(encode_batch=encode_batch), object(), 3
    )
    assert "synchronize" not in events
    assert events.count("empty_cache") >= 2


def test_non_oom_probe_failure_propagates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events = _fake_cuda(monkeypatch)

    def encode_batch(batch: list[object]) -> None:
        raise RuntimeError("model contract failure")

    with pytest.raises(RuntimeError, match="model contract"):
        auto_batch._try_batch(
            SimpleNamespace(encode_batch=encode_batch),
            object(),
            3,
        )

    assert "synchronize" not in events
    assert events.count("empty_cache") >= 2


def test_video_probe_uses_requested_temporal_length(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(auto_batch.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(auto_batch.torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(
        auto_batch.torch.cuda,
        "reset_peak_memory_stats",
        lambda: None,
    )
    observed = []

    def try_batch(encoder, dummy, size):
        observed.append(dummy)
        assert isinstance(dummy, auto_batch.VideoFrames)
        assert len(dummy) == 3
        return True

    monkeypatch.setattr(auto_batch, "_try_batch", try_batch)

    result = auto_batch.find_optimal_batch_size(
        SimpleNamespace(),
        resolution=2,
        frames_per_clip=3,
        max_batch=1,
        headroom=1.0,
    )

    assert result == 1
    assert observed[0].closed


def test_cpu_returns_requested_limit_without_touching_cuda_or_encoder(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(auto_batch.torch.cuda, "is_available", lambda: False)

    def unexpected(*args: object, **kwargs: object) -> None:
        pytest.fail("CPU path touched CUDA probing state")

    monkeypatch.setattr(auto_batch.torch.cuda, "empty_cache", unexpected)
    monkeypatch.setattr(auto_batch.torch.cuda, "reset_peak_memory_stats", unexpected)
    monkeypatch.setattr(auto_batch.torch.cuda, "synchronize", unexpected)
    monkeypatch.setattr(auto_batch.Image, "new", unexpected)

    encoder = SimpleNamespace(encode_batch=unexpected)

    assert auto_batch.find_optimal_batch_size(encoder, max_batch=23) == 23
