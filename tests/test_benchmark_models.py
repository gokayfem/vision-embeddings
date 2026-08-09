from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).parents[1] / "benchmarks" / "benchmark_models.py"
_SPEC = importlib.util.spec_from_file_location("_benchmark_models", _SCRIPT)
assert _SPEC is not None and _SPEC.loader is not None
benchmark = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = benchmark
_SPEC.loader.exec_module(benchmark)


def _args(*values: str):
    parser = benchmark._parser()
    args = parser.parse_args(values)
    benchmark._validate_args(parser, args)
    return args


def test_pipeline_check_is_opt_in() -> None:
    default = _args(
        "--encoder",
        "dinov2-small",
        "--dataset-preset",
        "probe-beans",
    )
    enabled = _args(
        "--encoder",
        "dinov2-small",
        "--dataset-preset",
        "probe-beans",
        "--pipeline-check",
    )

    assert default.pipeline_check is False
    assert enabled.pipeline_check is True
    assert default.pipeline_check_mode == "single"
    assert enabled.pipeline_check_mode == "single"
    resumed = _args(
        "--encoder",
        "dinov2-small",
        "--dataset-preset",
        "probe-beans",
        "--pipeline-check",
        "--pipeline-check-mode",
        "resume",
    )
    assert resumed.pipeline_check_mode == "resume"


def test_pipeline_check_requires_two_selected_media_items() -> None:
    with pytest.raises(ValueError, match="at least two media items"):
        benchmark._run_pipeline_check(
            encoder=None,
            media=[object()],
            encoder_config=None,
            args=types.SimpleNamespace(pipeline_check_mode="resume"),
        )


def test_pipeline_check_is_additive_to_existing_report_schema(tmp_path: Path) -> None:
    output = tmp_path / "model-lab.json"
    benchmark._persist_result(output, {"run_id": "default"})
    benchmark._persist_result(
        output,
        {
            "run_id": "qualified",
            "pipeline_check": {"contract_status": "passed"},
        },
    )

    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["schema_version"] == 2
    assert "pipeline_check" not in report["runs"][0]
    assert report["runs"][1]["pipeline_check"] == {"contract_status": "passed"}


def test_dataset_preset_needs_no_duplicate_revision() -> None:
    args = _args("--encoder", "dinov2-small", "--dataset-preset", "probe-beans")

    assert args.dataset_preset == "probe-beans"
    assert args.dataset_revision is None


def test_model_lab_rejects_mixed_source_selectors(tmp_path: Path) -> None:
    media = tmp_path / "image.png"
    media.touch()

    with pytest.raises(SystemExit):
        _args(
            "--encoder",
            "dinov2-small",
            "--media",
            str(media),
            "--dataset-preset",
            "probe-beans",
        )


def test_model_lab_rejects_mutable_dataset_revision() -> None:
    with pytest.raises(SystemExit):
        _args(
            "--encoder",
            "dinov2-small",
            "--dataset",
            "owner/data",
            "--dataset-revision",
            "main",
        )


def test_batch_check_validates_every_output_row() -> None:
    import torch

    class PositionEncoder:
        num_tokens = 1
        embed_dim = 2

        def encode_batch(self, values):
            value = float(values[0])
            return torch.tensor([[[value, value + 1]]], dtype=torch.float16)

    encoder = PositionEncoder()
    repeated_first_row = encoder.encode_batch([1]).expand(2, -1, -1).clone()

    with pytest.raises(ValueError, match="batched embeddings diverge"):
        benchmark._validate_batch_consistency(
            encoder,
            [1, 2],
            repeated_first_row,
            torch,
        )


def test_local_source_record_uses_the_selected_batch(tmp_path: Path) -> None:
    first = tmp_path / "first.png"
    second = tmp_path / "second.png"
    first.write_bytes(b"a")
    second.write_bytes(b"bb")
    args = _args(
        "--encoder",
        "dinov2-small",
        "--media",
        str(first),
        "--media",
        str(second),
        "--batch-size",
        "1",
    )

    source = benchmark._source_record(args, [first])

    assert source["files"] == [
        {
            "name": "first.png",
            "sha256": hashlib.sha256(b"a").hexdigest(),
            "bytes": 1,
            "modified_ns": first.stat().st_mtime_ns,
        }
    ]


def test_model_lab_parent_deletes_cache_and_marks_result(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "isolated"
    root.mkdir()
    output = tmp_path / "result.json"
    args = _args(
        "--encoder",
        "dinov2-small",
        "--dataset-preset",
        "probe-beans",
        "--output",
        str(output),
    )
    monkeypatch.setattr(benchmark.tempfile, "mkdtemp", lambda **_: str(root))
    monkeypatch.setattr(
        benchmark.sys,
        "argv",
        [str(_SCRIPT), "--encoder", "dinov2-small"],
    )

    def child(command, *, env):
        assert command[0] == sys.executable
        assert command[-2:] == [
            "--_child-run-id",
            env[benchmark._RUN_ID_ENV],
        ]
        for key in (
            "HF_HOME",
            "HF_MODULES_CACHE",
            "HF_HUB_CACHE",
            "HF_DATASETS_CACHE",
            "HF_ASSETS_CACHE",
            "HF_XET_CACHE",
            "TORCH_HOME",
            "TORCH_EXTENSIONS_DIR",
            "TORCHINDUCTOR_CACHE_DIR",
            "TRITON_CACHE_DIR",
            "CUDA_CACHE_PATH",
            "XDG_CACHE_HOME",
        ):
            assert Path(env[key]).is_relative_to(root)
        output.write_text(
            json.dumps(
                {
                    "schema_version": benchmark._SCHEMA_VERSION,
                    "runs": [
                        {"run_id": env[benchmark._RUN_ID_ENV], "cache_deleted": False}
                    ],
                }
            ),
            encoding="utf-8",
        )
        return types.SimpleNamespace(returncode=0)

    monkeypatch.setattr(benchmark.subprocess, "run", child)

    exit_code = benchmark._run_isolated(args)

    assert exit_code == 0
    assert not root.exists()
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["runs"][0]["cache_deleted"] is True


def test_child_dispatch_requires_matching_parent_nonce(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    args = _args("--encoder", "dinov2-small", "--dataset-preset", "probe-beans")
    monkeypatch.setenv(benchmark._CHILD_ENV, "1")
    monkeypatch.setenv(benchmark._RUN_ID_ENV, "parent-nonce")

    assert not benchmark._is_isolated_child(args)
    args._child_run_id = "wrong"
    assert not benchmark._is_isolated_child(args)
    args._child_run_id = "parent-nonce"
    assert benchmark._is_isolated_child(args)


def test_cache_environment_forwards_parent_login_token(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "get_token", lambda: "private-token")

    env = benchmark._cache_environment(tmp_path, "run-id")

    assert env["HF_TOKEN"] == "private-token"


@pytest.mark.parametrize(
    "path_in_repo",
    ("../escape", "/escape", "C:/escape", r"C:\escape", r"nested\escape"),
)
def test_local_sink_rejects_paths_outside_its_repository(
    tmp_path: Path, path_in_repo: str
) -> None:
    sink = benchmark._LocalHfApiSink(tmp_path / "sink")

    with pytest.raises(ValueError, match="stay inside"):
        sink._destination(path_in_repo)


def test_pipeline_check_uses_real_pipeline_with_local_sink(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import torch
    from PIL import Image

    from vision_embeddings import pipeline
    from vision_embeddings.config import EncoderConfig

    class FakeEncoder:
        model_id = "qualification-fake"
        device = "cpu"
        num_tokens = 2
        embed_dim = 3

        def preprocess(self, values):
            rows = [
                torch.full(
                    (self.num_tokens, self.embed_dim),
                    float(index + 1),
                    dtype=torch.float16,
                )
                for index, _ in enumerate(values)
            ]
            return torch.stack(rows)

        def encode_preprocessed(self, prepared):
            return prepared.clone()

        def encode_batch(self, values):
            return self.encode_preprocessed(self.preprocess(values))

    encoder_config = EncoderConfig(
        model_id="qualification-fake",
        embed_dim=3,
        num_tokens=2,
        resolution=16,
    )
    media = [
        Image.new("RGB", (16, 16), color=(index, index + 1, index + 2))
        for index in range(3)
    ]
    args = types.SimpleNamespace(
        media_type="image",
        video_backend="pyav",
        batch_size=2,
        pipeline_shard_size=2,
        pipeline_check_mode="resume",
    )
    qualification_root = tmp_path / "qualification"

    def local_workspace(**kwargs):
        assert kwargs["prefix"] == "vision-embeddings-pipeline-check-"
        qualification_root.mkdir()
        return str(qualification_root)

    original_hf_api = pipeline.HfApi
    original_load_dataset = pipeline.load_dataset
    original_prepare_media = pipeline.prepare_media
    original_preprocess_safe = pipeline._preprocess_safe
    original_encode_preprocessed_safe = pipeline._encode_preprocessed_safe
    original_upload_shard = pipeline.upload_shard_batched
    original_upload_manifest = pipeline.upload_config_and_readme
    monkeypatch.setattr(benchmark.tempfile, "mkdtemp", local_workspace)

    scorecard = benchmark._run_pipeline_check(
        FakeEncoder(),
        media,
        encoder_config,
        args,
    )

    assert scorecard["contract_status"] == "passed"
    assert scorecard["mode"] == "resume"
    assert scorecard["shard_count"] == 2
    assert scorecard["serialized_bytes"] > 0
    assert scorecard["local_commit_count"] == 4
    assert scorecard["local_commit_seconds"] >= 0
    assert scorecard["local_commit_bytes"] > scorecard["serialized_bytes"]
    assert scorecard["total_images"] == 3
    assert scorecard["next_global_idx"] == 3
    assert scorecard["saved_rows"] == 3
    assert scorecard["pipeline_runs"] == 2
    assert scorecard["resume_boundary"] == 1
    assert scorecard["stages"].keys() == {
        "preprocess",
        "encode",
        "shard_persist",
        "manifest_persist",
    }
    assert {name: stage["calls"] for name, stage in scorecard["stages"].items()} == {
        "preprocess": 2,
        "encode": 2,
        "shard_persist": 2,
        "manifest_persist": 2,
    }
    assert all(stage["seconds"] >= 0 for stage in scorecard["stages"].values())
    assert all(scorecard["invariants"].values())
    assert set(scorecard) == {
        "contract_status",
        "batch_size",
        "elapsed_seconds",
        "invariants",
        "local_commit_bytes",
        "local_commit_count",
        "local_commit_seconds",
        "mode",
        "items_per_second",
        "next_global_idx",
        "saved_rows",
        "pipeline_runs",
        "serialized_bytes",
        "shard_size",
        "resume_boundary",
        "shard_count",
        "stages",
        "total_images",
    }
    assert not qualification_root.exists()
    assert pipeline.HfApi is original_hf_api
    assert pipeline.load_dataset is original_load_dataset
    assert pipeline.prepare_media is original_prepare_media
    assert pipeline._preprocess_safe is original_preprocess_safe
    assert pipeline._encode_preprocessed_safe is original_encode_preprocessed_safe
    assert pipeline.upload_shard_batched is original_upload_shard
    assert pipeline.upload_config_and_readme is original_upload_manifest

    args.pipeline_check_mode = "single"
    single_scorecard = benchmark._run_pipeline_check(
        FakeEncoder(),
        media,
        encoder_config,
        args,
    )

    assert single_scorecard["mode"] == "single"
    assert single_scorecard["pipeline_runs"] == 1
    assert single_scorecard["resume_boundary"] is None
    assert single_scorecard["local_commit_count"] == 3
    assert "resumed_without_duplicates" not in single_scorecard["invariants"]
    assert {
        name: stage["calls"] for name, stage in single_scorecard["stages"].items()
    } == {
        "preprocess": 2,
        "encode": 2,
        "shard_persist": 2,
        "manifest_persist": 1,
    }
    assert not qualification_root.exists()
    assert pipeline.HfApi is original_hf_api
    assert pipeline.load_dataset is original_load_dataset
    assert pipeline.prepare_media is original_prepare_media
