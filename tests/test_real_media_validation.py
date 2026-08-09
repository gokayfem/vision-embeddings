from __future__ import annotations

import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest
from PIL import Image

_SCRIPT = Path(__file__).parents[1] / "benchmarks" / "validate_real_media.py"
_SPEC = importlib.util.spec_from_file_location(
    "_validate_real_media_benchmark", _SCRIPT
)
assert _SPEC is not None and _SPEC.loader is not None
validation = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = validation
_SPEC.loader.exec_module(validation)


def _args(*values: str):
    parser = validation.create_parser()
    args = parser.parse_args(values)
    validation._validate_args(parser, args)
    return args


def _write_png(path: Path, size: tuple[int, int] = (32, 24)) -> None:
    Image.new("RGB", size, (17, 83, 149)).save(path, format="PNG")


def test_cli_defaults_are_bounded_and_never_upload() -> None:
    args = _args("--local-dir", ".")

    assert args.max_images == 1000
    assert args.max_videos == 100
    assert validation._settings(args)["upload_enabled"] is False
    assert not any(
        action.dest == "upload" for action in validation.create_parser()._actions
    )


def test_classification_boundaries() -> None:
    at_boundaries = validation.classify_sample(
        encoded_bytes=validation.SMALL_ENCODED_BYTES_MAX,
        width=200,
        height=100,
        duration_seconds=validation.SHORT_VIDEO_SECONDS_MAX,
        media_type="video",
    )
    assert at_boundaries == {
        "size": "small",
        "length": "short",
        "unusual_aspect": False,
        "aspect_ratio": 2.0,
    }

    over_boundaries = validation.classify_sample(
        encoded_bytes=validation.SMALL_ENCODED_BYTES_MAX + 1,
        width=201,
        height=100,
        duration_seconds=validation.SHORT_VIDEO_SECONDS_MAX + 0.001,
        media_type="video",
    )
    assert over_boundaries == {
        "size": "large",
        "length": "long",
        "unusual_aspect": True,
        "aspect_ratio": 2.01,
    }

    lower_aspect_boundary = validation.classify_sample(
        encoded_bytes=None,
        width=1,
        height=2,
        duration_seconds=None,
        media_type="image",
    )
    assert lower_aspect_boundary["size"] == "unknown"
    assert lower_aspect_boundary["length"] is None
    assert lower_aspect_boundary["unusual_aspect"] is False

    below_aspect_boundary = validation.classify_sample(
        encoded_bytes=0,
        width=49,
        height=100,
        duration_seconds=None,
        media_type="image",
    )
    assert below_aspect_boundary["unusual_aspect"] is True


def test_summary_and_json_schema_are_stable() -> None:
    samples = [
        {
            "id": "one",
            "media_type": "image",
            "success": True,
            "classification": {
                "size": "small",
                "length": None,
                "unusual_aspect": False,
                "aspect_ratio": 1.0,
            },
        },
        {
            "id": "two",
            "media_type": "video",
            "success": True,
            "classification": {
                "size": "large",
                "length": "long",
                "unusual_aspect": True,
                "aspect_ratio": 3.0,
            },
        },
        {
            "id": "three",
            "media_type": "video",
            "success": False,
            "classification": {
                "size": "unknown",
                "length": "unknown",
                "unusual_aspect": None,
                "aspect_ratio": None,
            },
        },
    ]

    summary = validation.build_summary(samples, ["video", "image"])
    assert summary == {
        "attempted": 3,
        "successful": 2,
        "failed": 1,
        "by_media_type": {
            "image": {"attempted": 1, "successful": 1, "failed": 0},
            "video": {"attempted": 2, "successful": 1, "failed": 1},
        },
        "classifications": {
            "small": 1,
            "large": 1,
            "unknown_size": 0,
            "short": 0,
            "long": 1,
            "unknown_duration": 0,
            "usual_aspect": 1,
            "unusual_aspect": 1,
            "unknown_aspect": 0,
        },
        "requested_categories": ["image", "video"],
        "zero_success_categories": [],
    }
    payload = {
        "schema_version": validation.SCHEMA_VERSION,
        "created_at": "2026-01-01T00:00:00+00:00",
        "completed_at": "2026-01-01T00:00:01+00:00",
        "settings": {"upload_enabled": False},
        "sources": [],
        "samples": samples,
        "summary": summary,
    }
    assert json.loads(json.dumps(payload, allow_nan=False)) == payload


def test_local_caps_and_resume_do_not_repeat_samples(
    tmp_path: Path, monkeypatch
) -> None:
    for name in ("c.png", "a.png", "b.png"):
        _write_png(tmp_path / name)
    output = tmp_path / "report.json"
    monkeypatch.setattr(validation, "_start_vram_measurement", lambda: None)

    args = _args(
        "--local-dir",
        str(tmp_path),
        "--max-images",
        "2",
        "--max-videos",
        "0",
        "--output",
        str(output),
    )
    first, first_exit = validation.run_validation(args)
    second, second_exit = validation.run_validation(args)

    assert first_exit == second_exit == 0
    assert len(first["samples"]) == len(second["samples"]) == 2
    assert [Path(sample["source"]).name for sample in first["samples"]] == [
        "a.png",
        "b.png",
    ]
    assert first["summary"]["by_media_type"]["image"] == {
        "attempted": 2,
        "successful": 2,
        "failed": 0,
    }
    assert json.loads(output.read_text(encoding="utf-8"))["settings"]["max_images"] == 2


def test_resume_rejects_changed_local_source_identity(tmp_path: Path) -> None:
    image_path = tmp_path / "sample.png"
    Image.new("RGB", (2, 2), "red").save(image_path)
    output = tmp_path / "report.json"
    args = _args("--local-dir", str(tmp_path), "--output", str(output))
    validation.run_validation(args)

    Image.new("RGB", (3, 2), "blue").save(image_path)

    with pytest.raises(ValueError, match="source identity changed"):
        validation.run_validation(args)


def test_remote_cache_sandbox_deletes_root_after_child_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "isolated"
    root.mkdir()
    args = _args(
        "--image-dataset",
        "owner/images",
        "--image-revision",
        "a" * 40,
        "--output",
        str(tmp_path / "report.json"),
    )

    monkeypatch.setattr(validation.tempfile, "mkdtemp", lambda **_: str(root))

    def fail_child(command, *, env):
        assert command[0] == sys.executable
        assert Path(env["HF_HOME"]).is_relative_to(root)
        assert Path(env["HF_MODULES_CACHE"]).is_relative_to(root)
        assert Path(env["HF_DATASETS_CACHE"]).is_relative_to(root)
        return types.SimpleNamespace(returncode=7)

    monkeypatch.setattr(validation.subprocess, "run", fail_child)

    exit_code = validation._run_in_cache_sandbox(args, ["--help"])

    assert exit_code == 7
    assert not root.exists()


def test_corrupt_file_is_reported_and_requested_category_fails(
    tmp_path: Path, monkeypatch
) -> None:
    corrupt = tmp_path / "broken.jpg"
    corrupt.write_bytes(b"this is not a jpeg")
    output = tmp_path / "report.json"
    monkeypatch.setattr(validation, "_start_vram_measurement", lambda: None)

    exit_code = validation.main(["--local-dir", str(tmp_path), "--output", str(output)])
    report = json.loads(output.read_text(encoding="utf-8"))

    assert exit_code == 1
    assert report["summary"]["zero_success_categories"] == ["image"]
    assert len(report["samples"]) == 1
    sample = report["samples"][0]
    assert sample["success"] is False
    assert sample["encoded_bytes"] == corrupt.stat().st_size
    assert sample["source_format"] == "JPEG"
    assert sample["decode_latency_ms"] >= 0
    assert isinstance(sample["error"], str) and sample["error"]


def test_local_mode_is_sorted_and_never_touches_network(
    tmp_path: Path, monkeypatch
) -> None:
    _write_png(tmp_path / "z.png")
    _write_png(tmp_path / "a.png")
    output = tmp_path / "report.json"
    monkeypatch.setattr(validation, "_start_vram_measurement", lambda: None)
    monkeypatch.setattr(
        validation,
        "_hf_candidates",
        lambda **kwargs: (_ for _ in ()).throw(AssertionError("network dataset used")),
    )
    monkeypatch.setattr(
        validation,
        "_hf_repo_video_candidates",
        lambda **kwargs: (_ for _ in ()).throw(AssertionError("Hub API used")),
    )

    report, exit_code = validation.run_validation(
        _args("--local-dir", str(tmp_path), "--output", str(output))
    )

    assert exit_code == 0
    assert [Path(sample["source"]).name for sample in report["samples"]] == [
        "a.png",
        "z.png",
    ]
    assert all(sample["origin"] == "local" for sample in report["samples"])
    assert report["settings"]["upload_enabled"] is False


def test_streaming_dataset_revision_is_loaded_and_recorded(monkeypatch) -> None:
    observed: dict[str, object] = {}

    class FakeImageFeature:
        def __init__(self, *, decode: bool) -> None:
            assert decode is False

    class FakeDataset:
        def cast_column(self, column: str, feature: object):
            assert column == "pixels"
            assert isinstance(feature, FakeImageFeature)
            return self

        def __iter__(self):
            yield {"pixels": {"bytes": b"real encoded bytes", "path": None}}

    def fake_load_dataset(dataset_id: str, **kwargs):
        observed["dataset_id"] = dataset_id
        observed["kwargs"] = kwargs
        return FakeDataset()

    fake_datasets = types.ModuleType("datasets")
    fake_datasets.Image = FakeImageFeature
    fake_datasets.load_dataset = fake_load_dataset
    monkeypatch.setitem(sys.modules, "datasets", fake_datasets)

    candidates = list(
        validation._hf_candidates(
            dataset_id="owner/images",
            config="english",
            revision="abc123",
            split="validation",
            column="pixels",
            media_type="image",
            limit=1,
        )
    )

    assert observed == {
        "dataset_id": "owner/images",
        "kwargs": {
            "split": "validation",
            "streaming": True,
            "name": "english",
            "revision": "abc123",
        },
    }
    assert len(candidates) == 1
    assert ":abc123:english:validation:pixels:0" in candidates[0].sample_id
    assert candidates[0].source == (
        "hf://owner/images@abc123/english/validation/pixels/0"
    )


def test_loose_hub_videos_are_smallest_first_and_strictly_capped(
    tmp_path: Path, monkeypatch
) -> None:
    class Entry:
        def __init__(self, path: str, size: int) -> None:
            self.path = path
            self.size = size

    entries = [
        Entry("archive/videos.tar", 1),
        Entry("clips/huge.mp4", 2_000_000_000),
        Entry("clips/medium.mp4", 200),
        Entry("clips/small.mp4", 20),
        Entry("clips/readme.txt", 2),
    ]
    downloaded: list[str] = []

    class FakeApi:
        def list_repo_tree(self, **kwargs):
            assert kwargs["recursive"] is True
            assert kwargs["expand"] is True
            return entries

    def fake_download(**kwargs):
        downloaded.append(kwargs["filename"])
        path = tmp_path / Path(kwargs["filename"]).name
        path.write_bytes(b"x")
        return str(path)

    fake_hub = types.ModuleType("huggingface_hub")
    fake_hub.HfApi = FakeApi
    fake_hub.hf_hub_download = fake_download
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub)

    candidates = list(
        validation._hf_repo_video_candidates(
            repo_id="owner/repo",
            revision="commit",
            pattern="clips/*",
            extensions=[".mp4"],
            limit=2,
        )
    )

    assert set(downloaded) == {"clips/small.mp4", "clips/medium.mp4"}
    assert [candidate.source.rsplit("/", 1)[-1] for candidate in candidates] == [
        "small.mp4",
        "medium.mp4",
    ]


@pytest.mark.parametrize(
    ("source_flag", "revision_flag"),
    [
        ("--image-dataset", "--image-revision"),
        ("--video-dataset", "--video-revision"),
        ("--hf-video-repo", "--hf-video-revision"),
    ],
)
def test_hugging_face_sources_require_immutable_revisions(
    source_flag: str,
    revision_flag: str,
) -> None:
    parser = validation.create_parser()
    args = parser.parse_args([source_flag, "owner/media"])

    with pytest.raises(SystemExit) as exc_info:
        validation._validate_args(parser, args)

    assert exc_info.value.code == 2
    assert getattr(args, revision_flag.removeprefix("--").replace("-", "_")) is None


@pytest.mark.parametrize(
    ("source_flag", "revision_flag"),
    [
        ("--image-dataset", "--image-revision"),
        ("--video-dataset", "--video-revision"),
        ("--hf-video-repo", "--hf-video-revision"),
    ],
)
def test_hugging_face_sources_reject_mutable_revisions(
    source_flag: str,
    revision_flag: str,
) -> None:
    parser = validation.create_parser()
    args = parser.parse_args([source_flag, "owner/media", revision_flag, "main"])

    with pytest.raises(SystemExit) as exc_info:
        validation._validate_args(parser, args)

    assert exc_info.value.code == 2


def test_local_manifest_hashes_content_not_only_file_metadata(tmp_path: Path) -> None:
    path = tmp_path / "same.png"
    path.write_bytes(b"first")
    candidate = validation.Candidate(
        sample_id="local:image:same",
        origin="local",
        media_type="image",
        source=path.as_posix(),
        value=path,
    )
    timestamp = 1_700_000_000_000_000_000
    path.touch()
    import os

    os.utime(path, ns=(timestamp, timestamp))
    first = validation._local_manifest([candidate])

    path.write_bytes(b"other")
    os.utime(path, ns=(timestamp, timestamp))
    second = validation._local_manifest([candidate])

    assert path.stat().st_size == 5
    assert first["sha256"] != second["sha256"]


def test_bare_child_environment_marker_cannot_bypass_sandbox(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[list[str]] = []
    monkeypatch.setenv(validation._CACHE_CHILD_ENV, "1")
    monkeypatch.delenv(validation._CACHE_RUN_ID_ENV, raising=False)
    monkeypatch.setattr(
        validation,
        "_run_in_cache_sandbox",
        lambda args, argv: calls.append(list(argv)) or 7,
    )

    result = validation.main(
        [
            "--image-dataset",
            "owner/images",
            "--image-revision",
            "a" * 40,
        ]
    )

    assert result == 7
    assert calls
