from __future__ import annotations

import json
from dataclasses import FrozenInstanceError, fields
from pathlib import Path

import huggingface_hub
import pytest

import vision_embeddings.config as config_module
from vision_embeddings.config import DatasetConfig, EncoderConfig
from vision_embeddings.version import __version__


def _config() -> EncoderConfig:
    return EncoderConfig(
        model_id="org/visión-model",
        embed_dim=768,
        num_tokens=257,
        resolution=224,
        loader="hf_video",
        frames_per_clip=8,
        hub_repo="org/assets",
        hub_name="checkpoint.pt",
        ckpt_url="https://example.test/checkpoint.pt",
        encoder_key="encoder.module",
        revision="a" * 40,
        trust_remote_code=True,
        code_revision="b" * 40,
        model_input_name="video_values",
        output_field="hidden_states",
        pooling="mean",
        normalize=True,
        force_square=True,
        model_dtype="bfloat16",
        autocast=True,
    )


def test_encoder_config_canonical_json_bytes() -> None:
    expected = """{
  "autocast": true,
  "ckpt_url": "https://example.test/checkpoint.pt",
  "code_revision": "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
  "config_version": 1,
  "embed_dim": 768,
  "encoder_key": "encoder.module",
  "force_square": true,
  "frames_per_clip": 8,
  "hub_name": "checkpoint.pt",
  "hub_repo": "org/assets",
  "loader": "hf_video",
  "model_dtype": "bfloat16",
  "model_id": "org/visión-model",
  "model_input_name": "video_values",
  "normalize": true,
  "num_tokens": 257,
  "output_field": "hidden_states",
  "pooling": "mean",
  "resolution": 224,
  "revision": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
  "trust_remote_code": true
}
"""

    assert _config().to_json_string().encode("utf-8") == expected.encode("utf-8")


def test_encoder_config_json_file_uses_atomic_replace(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "descriptor.json"
    replacements: list[tuple[object, object]] = []
    replace = config_module.os.replace

    def record_replace(source: object, destination: object) -> None:
        replacements.append((source, destination))
        replace(source, destination)

    monkeypatch.setattr(config_module.os, "replace", record_replace)
    _config().to_json_file(path)

    assert path.read_bytes() == _config().to_json_string().encode("utf-8")
    assert len(replacements) == 1
    temporary_path, destination = replacements[0]
    assert destination == path
    assert not Path(temporary_path).exists()


def test_encoder_config_round_trip_preserves_every_field_and_frozen_behavior(
    tmp_path: Path,
) -> None:
    original = _config()
    saved_path = original.save_pretrained(tmp_path / "descriptor")

    assert saved_path == tmp_path / "descriptor" / EncoderConfig.config_name
    assert EncoderConfig.from_pretrained(saved_path, trust_remote_code=True) == original
    assert (
        EncoderConfig.from_pretrained(saved_path.parent, trust_remote_code=True)
        == original
    )
    assert len(fields(original)) == 20
    with pytest.raises(FrozenInstanceError):
        original.model_id = "changed"  # type: ignore[misc]


def test_encoder_config_requires_consent_for_executable_descriptors(
    tmp_path: Path,
) -> None:
    configs = [
        _config(),
        EncoderConfig(
            model_id="owner/torch-hub-model",
            embed_dim=8,
            num_tokens=4,
            resolution=32,
            loader="torch_hub",
        ),
    ]

    for index, config in enumerate(configs):
        directory = tmp_path / str(index)
        config.save_pretrained(directory)
        with pytest.raises(ValueError, match="trust_remote_code=True"):
            EncoderConfig.from_pretrained(directory)
        assert (
            EncoderConfig.from_pretrained(directory, trust_remote_code=True) == config
        )


def test_encoder_config_from_dict_rejects_non_objects() -> None:
    for payload in (None, [], "config", 1):
        with pytest.raises(ValueError, match="JSON object"):
            EncoderConfig.from_dict(payload)


def test_encoder_config_from_dict_rejects_missing_and_unknown_fields() -> None:
    missing = _config().to_dict()
    del missing["model_id"]
    with pytest.raises(ValueError, match="missing fields: model_id"):
        EncoderConfig.from_dict(missing)

    unknown = _config().to_dict()
    unknown["extra"] = True
    with pytest.raises(ValueError, match="unknown fields: extra"):
        EncoderConfig.from_dict(unknown)


@pytest.mark.parametrize("version", [0, 2, "1", True, None])
def test_encoder_config_from_dict_rejects_wrong_versions(version: object) -> None:
    payload = _config().to_dict()
    payload["config_version"] = version

    with pytest.raises(ValueError, match="unsupported encoder config version"):
        EncoderConfig.from_dict(payload)


@pytest.mark.parametrize(
    ("name", "wrong_value"),
    [
        ("model_id", 1),
        ("embed_dim", True),
        ("num_tokens", True),
        ("resolution", True),
        ("loader", 1),
        ("frames_per_clip", True),
        ("hub_repo", 1),
        ("hub_name", 1),
        ("ckpt_url", 1),
        ("encoder_key", 1),
        ("revision", 1),
        ("trust_remote_code", 1),
        ("code_revision", 1),
        ("model_input_name", 1),
        ("output_field", 1),
        ("pooling", 1),
        ("normalize", 1),
        ("force_square", 1),
        ("model_dtype", 1),
        ("autocast", 1),
    ],
)
def test_encoder_config_from_dict_requires_exact_field_types(
    name: str,
    wrong_value: object,
) -> None:
    payload = _config().to_dict()
    payload[name] = wrong_value

    with pytest.raises(ValueError, match=rf"field '{name}' must be"):
        EncoderConfig.from_dict(payload)


def test_encoder_config_from_pretrained_reports_missing_local_filename(
    tmp_path: Path,
) -> None:
    directory = tmp_path / "descriptor"
    directory.mkdir()

    with pytest.raises(FileNotFoundError):
        EncoderConfig.from_pretrained(directory)
    with pytest.raises(FileNotFoundError):
        EncoderConfig.from_pretrained(tmp_path / "missing.json")


@pytest.mark.parametrize(
    "source",
    [
        "C:vision_embeddings_definitely_missing_descriptor",
        "\\vision_embeddings_definitely_missing_descriptor",
        "nested\\vision_embeddings_definitely_missing_descriptor",
    ],
)
def test_encoder_config_treats_windows_paths_as_local(
    source: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_hub_lookup(**kwargs: object) -> str:
        raise AssertionError(f"local path reached Hub lookup: {kwargs}")

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fail_hub_lookup)

    with pytest.raises(FileNotFoundError):
        EncoderConfig.from_pretrained(source)


def test_encoder_config_from_pretrained_reads_direct_noncanonical_file(
    tmp_path: Path,
) -> None:
    path = tmp_path / "custom-name.json"
    path.write_text(_config().to_json_string(), encoding="utf-8")

    assert EncoderConfig.from_pretrained(path, trust_remote_code=True) == _config()


def test_encoder_config_from_pretrained_reads_local_subfolder(tmp_path: Path) -> None:
    directory = tmp_path / "descriptor"
    _config().save_pretrained(directory / "nested")

    assert (
        EncoderConfig.from_pretrained(
            directory,
            subfolder="nested",
            trust_remote_code=True,
        )
        == _config()
    )


@pytest.mark.parametrize(
    "subfolder",
    [
        "../outside",
        "..\\outside",
        "/absolute",
        "\\absolute",
        "C:\\absolute",
        "C:drive-relative",
    ],
)
def test_encoder_config_rejects_escaping_subfolders(
    subfolder: str,
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match="subfolder"):
        EncoderConfig.from_pretrained(tmp_path, subfolder=subfolder)


def test_encoder_config_from_pretrained_forwards_hub_download_arguments(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    descriptor = tmp_path / EncoderConfig.config_name
    descriptor.write_text(_config().to_json_string(), encoding="utf-8")
    calls: list[dict[str, object]] = []

    def download(**kwargs: object) -> str:
        calls.append(kwargs)
        return str(descriptor)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    loaded = EncoderConfig.from_pretrained(
        "org/descriptor",
        config_revision="c" * 40,
        cache_dir=tmp_path / "cache",
        force_download=True,
        local_files_only=True,
        token="secret",
        subfolder="configs",
        trust_remote_code=True,
    )

    assert loaded == _config()
    assert loaded.revision == "a" * 40
    assert calls == [
        {
            "repo_id": "org/descriptor",
            "filename": EncoderConfig.config_name,
            "revision": "c" * 40,
            "cache_dir": tmp_path / "cache",
            "force_download": True,
            "local_files_only": True,
            "token": "secret",
            "subfolder": "configs",
            "library_name": "vision-embeddings",
            "library_version": __version__,
        }
    ]


def test_dataset_config_has_no_serialization_surface() -> None:
    assert not hasattr(DatasetConfig, "to_dict")
    assert not hasattr(DatasetConfig, "from_pretrained")


def test_saved_encoder_config_contains_exact_schema(tmp_path: Path) -> None:
    path = _config().save_pretrained(tmp_path)
    payload = json.loads(path.read_text(encoding="utf-8"))

    assert set(payload) == {field.name for field in fields(EncoderConfig)} | {
        "config_version"
    }
