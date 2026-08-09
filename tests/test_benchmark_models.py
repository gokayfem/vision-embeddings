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
