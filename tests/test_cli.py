from __future__ import annotations

import sys
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from vision_embeddings import __main__ as cli


def _set_argv(monkeypatch: pytest.MonkeyPatch, *arguments: str) -> None:
    monkeypatch.setattr(sys, "argv", ["vision-embeddings", *arguments])


def _fail_encoder_construction(*args: object, **kwargs: object) -> None:
    pytest.fail("create_encoder must not be called")


def test_list_datasets_is_standalone_and_does_not_construct_encoder(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(cli, "list_encoders", lambda: ["test-encoder"])
    monkeypatch.setattr(cli, "list_datasets", lambda: ["alpha", "beta"])
    monkeypatch.setattr(cli, "create_encoder", _fail_encoder_construction)
    _set_argv(monkeypatch, "--list-datasets")

    cli.main()

    assert capsys.readouterr().out.splitlines() == ["alpha", "beta"]


def test_list_encoders_is_standalone_and_does_not_construct_encoder(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    configs = {
        "encoder-a": SimpleNamespace(model_id="models/a", loader="transformers"),
        "encoder-b": SimpleNamespace(model_id="models/b", loader="torch_hub"),
    }
    monkeypatch.setattr(cli, "list_encoders", lambda: list(configs))
    monkeypatch.setattr(cli, "get_encoder_config", configs.__getitem__)
    monkeypatch.setattr(cli, "create_encoder", _fail_encoder_construction)
    _set_argv(monkeypatch, "--list-encoders")

    cli.main()

    output = capsys.readouterr().out
    assert "encoder-a" in output and "models/a" in output and "transformers" in output
    assert "encoder-b" in output and "models/b" in output and "torch_hub" in output


@pytest.mark.parametrize(
    ("option", "value"),
    [
        ("--batch-size", "-1"),
        ("--shard-size", "0"),
        ("--max-images", "-1"),
        ("--workers", "0"),
    ],
)
def test_invalid_numeric_arguments_fail_before_encoder_construction(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    option: str,
    value: str,
) -> None:
    monkeypatch.setattr(cli, "list_encoders", lambda: ["test-encoder"])
    monkeypatch.setattr(cli, "create_encoder", _fail_encoder_construction)
    _set_argv(
        monkeypatch,
        "--encoder",
        "test-encoder",
        "--datasets",
        "sample",
        "--hf-org",
        "acme",
        option,
        value,
    )

    with pytest.raises(SystemExit) as exc_info:
        cli.main()

    assert exc_info.value.code == 2
    assert option in capsys.readouterr().err


@pytest.mark.parametrize(
    ("selector", "expected"),
    [
        ("all", ["registered-b", "registered-a"]),
        ("cauldron_all", ["the_cauldron__chart", "the_cauldron__table"]),
        (
            "standard",
            ["textvqa", "gqa", "a_okvqa", "vqav2", "coco", "okvqa", "visual_genome"],
        ),
        (" custom-a, custom-b ", ["custom-a", "custom-b"]),
    ],
)
def test_dataset_selectors_expand_to_expected_processing_order(
    monkeypatch: pytest.MonkeyPatch, selector: str, expected: list[str]
) -> None:
    encoder = object()
    encoder_config = SimpleNamespace(
        model_id="models/test", loader="transformers", resolution=32
    )
    looked_up: list[str] = []
    processed: list[str] = []

    monkeypatch.setattr(cli, "list_encoders", lambda: ["test-encoder"])
    monkeypatch.setattr(cli, "list_datasets", lambda: ["registered-b", "registered-a"])
    monkeypatch.setattr(cli, "CAULDRON_SUBSETS", ["chart", "table"])
    monkeypatch.setattr(cli, "get_encoder_config", lambda name: encoder_config)
    monkeypatch.setattr(cli, "create_encoder", lambda *args, **kwargs: encoder)

    def get_dataset(name: str) -> object:
        looked_up.append(name)
        return SimpleNamespace(name=name)

    def process_dataset(**kwargs: Any) -> None:
        processed.append(kwargs["dataset_name"])

    monkeypatch.setattr(cli, "get_dataset", get_dataset)
    monkeypatch.setattr(cli, "process_dataset", process_dataset)
    _set_argv(
        monkeypatch,
        "--encoder",
        "test-encoder",
        "--datasets",
        selector,
        "--hf-org",
        "acme",
        "--batch-size",
        "2",
    )

    cli.main()

    assert looked_up == expected
    assert processed == expected


@pytest.mark.parametrize(
    ("dtype_name", "expected_dtype"),
    [("float16", torch.float16), ("bfloat16", torch.bfloat16)],
)
def test_encoder_and_process_dataset_receive_cli_values(
    monkeypatch: pytest.MonkeyPatch,
    dtype_name: str,
    expected_dtype: torch.dtype,
) -> None:
    encoder = object()
    dataset_config = object()
    encoder_config = SimpleNamespace(
        model_id="models/test", loader="transformers", resolution=32
    )
    create_calls: list[tuple[tuple[object, ...], dict[str, object]]] = []
    process_calls: list[dict[str, object]] = []

    monkeypatch.setattr(cli, "list_encoders", lambda: ["test-encoder"])
    monkeypatch.setattr(cli, "get_encoder_config", lambda name: encoder_config)
    monkeypatch.setattr(cli, "get_dataset", lambda name: dataset_config)

    def create_encoder(*args: object, **kwargs: object) -> object:
        create_calls.append((args, kwargs))
        return encoder

    def process_dataset(
        *,
        encoder: object,
        dataset_config: object,
        encoder_config: object,
        dataset_name: str,
        repo_id: str,
        output_dir: str,
        shard_size: int,
        batch_size: int,
        max_images: int,
        save_mode: str,
        hf_token: str | None,
        delete_local: bool,
        num_prep_workers: int,
        video_backend: str,
    ) -> None:
        process_calls.append(
            {
                "encoder": encoder,
                "dataset_config": dataset_config,
                "encoder_config": encoder_config,
                "dataset_name": dataset_name,
                "repo_id": repo_id,
                "output_dir": output_dir,
                "shard_size": shard_size,
                "batch_size": batch_size,
                "max_images": max_images,
                "save_mode": save_mode,
                "hf_token": hf_token,
                "delete_local": delete_local,
                "num_prep_workers": num_prep_workers,
                "video_backend": video_backend,
            }
        )

    monkeypatch.setattr(cli, "create_encoder", create_encoder)
    monkeypatch.setattr(cli, "process_dataset", process_dataset)
    monkeypatch.setenv("HF_TOKEN", "secret")
    _set_argv(
        monkeypatch,
        "--encoder",
        "test-encoder",
        "--datasets",
        "sample",
        "--hf-org",
        "acme",
        "--batch-size",
        "7",
        "--shard-size",
        "11",
        "--max-images",
        "13",
        "--workers",
        "3",
        "--save-mode",
        "both",
        "--output-dir",
        "/cache",
        "--device",
        "cuda:1",
        "--dtype",
        dtype_name,
        "--compile",
        "--use-dali",
        "--video-backend",
        "nvdec",
    )

    cli.main()

    assert create_calls == [
        (
            ("test-encoder",),
            {
                "device": "cuda:1",
                "dtype": expected_dtype,
                "compile_model": True,
                "use_dali": True,
            },
        )
    ]
    assert process_calls == [
        {
            "encoder": encoder,
            "dataset_config": dataset_config,
            "encoder_config": encoder_config,
            "dataset_name": "sample",
            "repo_id": "acme/test-encoder-sample",
            "output_dir": "/cache",
            "shard_size": 11,
            "batch_size": 7,
            "max_images": 13,
            "save_mode": "both",
            "hf_token": "secret",
            "delete_local": True,
            "num_prep_workers": 3,
            "video_backend": "nvdec",
        }
    ]


def test_processing_failure_returns_nonzero_exit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = SimpleNamespace(
        model_id="offline/model",
        loader="hf_vision",
        resolution=32,
    )
    monkeypatch.setattr(cli, "list_encoders", lambda: ["test-encoder"])
    monkeypatch.setattr(cli, "get_encoder_config", lambda name: config)
    monkeypatch.setattr(cli, "create_encoder", lambda *args, **kwargs: object())
    monkeypatch.setattr(cli, "get_dataset", lambda name: object())

    def fail_processing(**kwargs: object) -> None:
        raise RuntimeError("upload failed")

    monkeypatch.setattr(cli, "process_dataset", fail_processing)
    _set_argv(
        monkeypatch,
        "--encoder",
        "test-encoder",
        "--datasets",
        "sample",
        "--hf-org",
        "acme",
        "--batch-size",
        "1",
    )

    with pytest.raises(SystemExit) as exc_info:
        cli.main()

    assert exc_info.value.code == 1


def test_version_is_standalone_and_does_not_load_encoder_registry(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def fail_registry_lookup() -> list[str]:
        pytest.fail("list_encoders must not be called")

    monkeypatch.setattr(cli, "list_encoders", fail_registry_lookup)
    _set_argv(monkeypatch, "--version")

    with pytest.raises(SystemExit) as exc_info:
        cli.main()

    assert exc_info.value.code == 0
    assert capsys.readouterr().out == "vision-embeddings 0.1.0\n"
