from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import pytest
import torch
from PIL import Image

from vision_embeddings import pipeline
from vision_embeddings.config import DatasetConfig, EncoderConfig
from vision_embeddings.version import __version__


@dataclass
class _UploadedShard:
    index: int
    tensors: dict[str, torch.Tensor]
    metadata: list[dict]


class _FakeApi:
    def __init__(self, remote_root: Path, files: list[str] | None = None) -> None:
        self.remote_root = remote_root
        self.files = set(files or [])
        self.remote_json: dict[str, Any] = {}
        self.uploaded: list[_UploadedShard] = []
        self.created: list[tuple[str, str, bool]] = []

    def create_repo(self, repo_id: str, *, repo_type: str, exist_ok: bool) -> None:
        self.created.append((repo_id, repo_type, exist_ok))

    def list_repo_files(self, repo_id: str, *, repo_type: str) -> list[str]:
        assert repo_id == "owner/fake-embeddings"
        assert repo_type == "dataset"
        return sorted(self.files)

    def hf_hub_download(
        self,
        repo_id: str | None = None,
        filename: str | None = None,
        **kwargs: Any,
    ) -> str:
        filename = filename or kwargs.get("filename")
        if filename is None or filename not in self.remote_json:
            raise FileNotFoundError(filename)
        path = self.remote_root / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.remote_json[filename]), encoding="utf-8")
        return str(path)

    def seed_shard(self, index: int, values: list[int]) -> None:
        stem = f"shards/shard_{index:06d}"
        self.files.update({f"{stem}.safetensors", f"{stem}.json"})
        self.remote_json[f"{stem}.json"] = [
            {"global_idx": value, "sample_idx": value, "image_idx": 0}
            for value in values
        ]

    def seed_config(
        self,
        *,
        total_images: int,
        shard_size: int,
        media_column: str = "image",
        next_global_idx: int | None = None,
    ) -> None:
        encoder_config = EncoderConfig(
            model_id="fake/position-encoder",
            embed_dim=1,
            num_tokens=1,
            resolution=12,
        )
        self.files.add("config.json")
        self.remote_json["config.json"] = {
            "encoder": "fake/position-encoder",
            "dataset": "fake/source",
            "encoder_revision": None,
            "encoder_config": asdict(encoder_config),
            "encoder_runtime": pipeline._encoder_runtime_contract(_FakeEncoder()),
            "dataset_revision": "c" * 40,
            "subset": None,
            "split": "train",
            "media_type": "image",
            "media_column": media_column,
            "video_backend": "pyav",
            "embed_dim": 1,
            "seq_len": 1,
            "save_mode": "tokens",
            "resume_version": 3,
            "next_global_idx": (
                total_images if next_global_idx is None else next_global_idx
            ),
            "total_images": total_images,
            "total_shards": len(
                [name for name in self.files if name.endswith(".safetensors")]
            ),
            "shard_size": shard_size,
        }


class _CaptureUploader:
    def __init__(self, api: _FakeApi, repo_id: str, delete_local: bool = True) -> None:
        self.api = api
        self.repo_id = repo_id

    def submit(
        self,
        tensors: dict[str, torch.Tensor],
        metadata: list[dict],
        shard_idx: int,
        output_dir: Path,
    ) -> None:
        self.api.uploaded.append(
            _UploadedShard(
                index=shard_idx,
                tensors={key: value.clone() for key, value in tensors.items()},
                metadata=[dict(item) for item in metadata],
            )
        )
        stem = f"shards/shard_{shard_idx:06d}"
        self.api.files.update({f"{stem}.safetensors", f"{stem}.json"})
        self.api.remote_json[f"{stem}.json"] = [dict(item) for item in metadata]

    def shutdown(self) -> None:
        pass


class _FakeEncoder:
    model_id = "fake/position-encoder"
    embed_dim = 1
    num_tokens = 1

    @staticmethod
    def _values(images: list[Image.Image]) -> list[int]:
        return [int(image.getpixel((0, 0))[0]) for image in images]

    def preprocess(self, images: list[Image.Image]) -> list[int]:
        return self._values(images)

    def encode_preprocessed(self, values: list[int]) -> torch.Tensor:
        return torch.tensor(values, dtype=torch.float16).reshape(-1, 1, 1)

    def encode_batch(self, images: list[Image.Image]) -> torch.Tensor:
        return self.encode_preprocessed(self._values(images))


class _SilentProgress:
    def update(self, amount: int) -> None:
        pass

    def set_description(self, description: str) -> None:
        pass

    def close(self) -> None:
        pass


def _image(value: int, *, valid: bool = True) -> Image.Image:
    side = 12 if valid else 9
    return Image.new("RGB", (side, side), (value, 0, 0))


def _run(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    api: _FakeApi,
    samples: list[dict],
    *,
    multi_image: bool = False,
    shard_size: int = 2,
    batch_size: int = 2,
    max_images: int = 0,
) -> list[_UploadedShard]:
    monkeypatch.setattr(pipeline, "HfApi", lambda *args, **kwargs: api)
    monkeypatch.setattr(pipeline, "load_dataset", lambda *args, **kwargs: samples)
    monkeypatch.setattr(pipeline, "_BackgroundUploader", _CaptureUploader)
    monkeypatch.setattr(pipeline, "tqdm", lambda **kwargs: _SilentProgress())
    monkeypatch.setattr(
        pipeline, "upload_config_and_readme", lambda *args, **kwargs: None
    )
    # A resume implementation may use either the HfApi method or the public
    # huggingface_hub helper to read persisted config/metadata.
    monkeypatch.setattr(pipeline, "hf_hub_download", api.hf_hub_download, raising=False)

    pipeline.process_dataset(
        encoder=_FakeEncoder(),
        dataset_config=DatasetConfig(
            hf_id="fake/source",
            image_column="images" if multi_image else "image",
            split="train",
            multi_image=multi_image,
            revision="c" * 40,
        ),
        encoder_config=EncoderConfig(
            model_id="fake/position-encoder",
            embed_dim=1,
            num_tokens=1,
            resolution=12,
        ),
        dataset_name="fake-dataset",
        repo_id="owner/fake-embeddings",
        output_dir=str(tmp_path / "output"),
        shard_size=shard_size,
        batch_size=batch_size,
        max_images=max_images,
        delete_local=False,
        num_prep_workers=1,
    )
    return api.uploaded


def _single_image_samples(values: range | list[int]) -> list[dict]:
    return [{"image": _image(value)} for value in values]


def _uploaded_values(shards: list[_UploadedShard]) -> list[int]:
    return [
        int(value)
        for shard in shards
        for value in shard.tensors["embeddings"].reshape(-1).tolist()
    ]


def _uploaded_metadata(shards: list[_UploadedShard]) -> list[dict]:
    return [item for shard in shards for item in shard.metadata]


@pytest.mark.parametrize(
    ("files", "expected"),
    [
        ([], 0),
        (
            [
                "shards/shard_000000.json",
                "shards/shard_000000.safetensors",
            ],
            1,
        ),
        (
            [
                "README.md",
                "shards/shard_000001.json",
                "shards/shard_000001.safetensors",
                "shards/shard_000000.json",
                "shards/shard_000000.safetensors",
            ],
            2,
        ),
    ],
    ids=["empty", "zero", "unordered-contiguous"],
)
def test_existing_shard_discovery_counts_only_the_contiguous_paired_prefix(
    tmp_path: Path, files: list[str], expected: int
) -> None:
    api = _FakeApi(tmp_path, files)
    for index in range(expected):
        api.remote_json[f"shards/shard_{index:06d}.json"] = [
            {"global_idx": index, "sample_idx": index, "image_idx": 0}
        ]

    assert pipeline._resume_state(api, "owner/fake-embeddings") == (
        expected,
        expected,
        expected,
    )


@pytest.mark.parametrize(
    ("files", "orphan_path"),
    [
        (
            [
                "shards/shard_000000.json",
                "shards/shard_000000.safetensors",
                "shards/shard_000001.safetensors",
            ],
            "shards/shard_000001.safetensors",
        ),
        (
            [
                "shards/shard_000000.json",
                "shards/shard_000000.safetensors",
                "shards/shard_000001.json",
                "shards/shard_000002.json",
                "shards/shard_000002.safetensors",
            ],
            "shards/shard_000001.json",
        ),
    ],
    ids=["trailing", "interior"],
)
def test_existing_shard_discovery_reports_orphan_path_and_remediation(
    tmp_path: Path,
    files: list[str],
    orphan_path: str,
) -> None:
    api = _FakeApi(tmp_path, files)

    with pytest.raises(RuntimeError) as error:
        pipeline._resume_state(api, "owner/fake-embeddings")

    assert (
        f"Incomplete shard pair in owner/fake-embeddings; "
        f"orphan remote paths: {orphan_path}."
    ) in str(error.value)
    assert "must be removed before resume" in str(error.value)


def test_discovery_recognizes_a_seven_digit_shard_index(tmp_path: Path) -> None:
    api = _FakeApi(
        tmp_path,
        [
            "shards/shard_1000000.json",
            "shards/shard_1000000.safetensors",
        ],
    )

    with pytest.raises(RuntimeError, match="Non-contiguous shard files"):
        pipeline._resume_state(api, "owner/fake-embeddings")


def test_zero_shard_manifest_still_validates_resume_contract(tmp_path: Path) -> None:
    api = _FakeApi(tmp_path)
    api.seed_config(total_images=0, shard_size=2)
    api.remote_json["config.json"]["encoder"] = "old/model"

    with pytest.raises(RuntimeError, match="Resume contract mismatch.*encoder"):
        pipeline._resume_state(
            api,
            "owner/fake-embeddings",
            {"encoder": "new/model"},
        )


def test_resume_rejects_manifest_row_count_drift(tmp_path: Path) -> None:
    api = _FakeApi(tmp_path)
    api.seed_shard(0, [0, 1])
    api.seed_config(total_images=3, shard_size=2, next_global_idx=2)

    with pytest.raises(RuntimeError, match="counters disagree"):
        pipeline._resume_state(api, "owner/fake-embeddings")


def test_resume_rejects_non_monotonic_metadata_positions(tmp_path: Path) -> None:
    api = _FakeApi(tmp_path)
    api.seed_shard(0, [1, 0])
    api.seed_config(total_images=2, shard_size=2, next_global_idx=2)

    with pytest.raises(RuntimeError, match="Invalid resume cursor"):
        pipeline._resume_state(api, "owner/fake-embeddings")


def test_contiguous_resume_uploads_only_remaining_data_in_source_order(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    api = _FakeApi(tmp_path)
    api.seed_shard(0, [0, 1])
    api.seed_shard(1, [2, 3])
    api.seed_config(total_images=4, shard_size=2)

    uploaded = _run(
        monkeypatch, tmp_path, api, _single_image_samples(range(7)), shard_size=2
    )

    assert [shard.index for shard in uploaded] == [2, 3]
    assert _uploaded_values(uploaded) == [4, 5, 6]
    assert _uploaded_metadata(uploaded) == [
        {"global_idx": 4, "sample_idx": 4, "image_idx": 0},
        {"global_idx": 5, "sample_idx": 5, "image_idx": 0},
        {"global_idx": 6, "sample_idx": 6, "image_idx": 0},
    ]


def test_gap_refuses_to_overwrite_a_noncontiguous_remote_tail(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    api = _FakeApi(tmp_path)
    api.seed_shard(0, [0, 1])
    api.seed_shard(2, [99, 100])

    with pytest.raises(RuntimeError, match="Non-contiguous shard files"):
        _run(
            monkeypatch,
            tmp_path,
            api,
            _single_image_samples(range(5)),
            shard_size=2,
        )

    assert api.uploaded == []


def test_invalid_source_position_remains_a_hole_when_resuming(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    api = _FakeApi(tmp_path)
    api.seed_shard(0, [0])
    api.seed_config(total_images=1, shard_size=2)
    samples = [
        {"image": _image(10)},
        {"image": _image(11, valid=False)},
        {"image": _image(12)},
        {"image": _image(13)},
    ]

    uploaded = _run(monkeypatch, tmp_path, api, samples, shard_size=2)

    assert _uploaded_values(uploaded) == [12, 13]
    assert _uploaded_metadata(uploaded) == [
        {"global_idx": 2, "sample_idx": 2, "image_idx": 0},
        {"global_idx": 3, "sample_idx": 3, "image_idx": 0},
    ]


def test_matching_config_cursor_skips_trailing_invalid_source_positions(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    api = _FakeApi(tmp_path)
    api.seed_shard(0, [0])
    api.seed_config(total_images=1, shard_size=3, next_global_idx=3)
    samples = [
        {"image": _image(10)},
        {"image": _image(11, valid=False)},
        {"image": _image(12, valid=False)},
        {"image": _image(13)},
    ]

    uploaded = _run(
        monkeypatch,
        tmp_path,
        api,
        samples,
        shard_size=3,
        max_images=1,
    )

    assert [shard.index for shard in uploaded] == [1]
    assert _uploaded_values(uploaded) == [13]
    assert _uploaded_metadata(uploaded) == [
        {"global_idx": 3, "sample_idx": 3, "image_idx": 0}
    ]


def test_max_images_counts_successful_outputs_not_invalid_candidates(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    api = _FakeApi(tmp_path)
    samples = [
        {"image": _image(10, valid=False)},
        {"image": _image(11)},
        {"image": _image(12)},
    ]

    uploaded = _run(
        monkeypatch,
        tmp_path,
        api,
        samples,
        max_images=1,
    )

    assert _uploaded_values(uploaded) == [11]
    manifest = json.loads(
        (tmp_path / "output" / "fake-dataset" / "config.json").read_text()
    )
    assert manifest["total_images"] == 1
    assert manifest["next_global_idx"] == 2


def test_partial_final_shard_is_uploaded_with_matching_metadata_order(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    api = _FakeApi(tmp_path)

    uploaded = _run(
        monkeypatch, tmp_path, api, _single_image_samples(range(5)), shard_size=3
    )

    assert [shard.index for shard in uploaded] == [0, 1]
    assert [len(shard.metadata) for shard in uploaded] == [3, 2]
    assert _uploaded_values(uploaded) == [0, 1, 2, 3, 4]
    assert [item["global_idx"] for item in _uploaded_metadata(uploaded)] == list(
        range(5)
    )


def test_multi_image_samples_keep_sample_and_image_order_across_shards(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    api = _FakeApi(tmp_path)
    samples = [
        {"images": [_image(10), _image(11), _image(12)]},
        {"images": [_image(20), _image(21)]},
    ]

    uploaded = _run(monkeypatch, tmp_path, api, samples, multi_image=True, shard_size=2)

    assert [shard.index for shard in uploaded] == [0, 1, 2]
    assert _uploaded_values(uploaded) == [10, 11, 12, 20, 21]
    assert _uploaded_metadata(uploaded) == [
        {"global_idx": 0, "sample_idx": 0, "image_idx": 0},
        {"global_idx": 1, "sample_idx": 0, "image_idx": 1},
        {"global_idx": 2, "sample_idx": 0, "image_idx": 2},
        {"global_idx": 3, "sample_idx": 1, "image_idx": 0},
        {"global_idx": 4, "sample_idx": 1, "image_idx": 1},
    ]


def test_max_images_applies_to_new_images_after_resume(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    api = _FakeApi(tmp_path)
    api.seed_shard(0, [0, 1])
    api.seed_config(total_images=2, shard_size=2)

    uploaded = _run(
        monkeypatch,
        tmp_path,
        api,
        _single_image_samples(range(8)),
        shard_size=2,
        max_images=3,
    )

    assert [shard.index for shard in uploaded] == [1, 2]
    assert _uploaded_values(uploaded) == [2, 3, 4]
    assert [item["global_idx"] for item in _uploaded_metadata(uploaded)] == [2, 3, 4]


def test_none_in_multi_image_sample_preserves_source_positions(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    api = _FakeApi(tmp_path)
    samples = [{"images": [_image(10), None, _image(12)]}]

    uploaded = _run(monkeypatch, tmp_path, api, samples, multi_image=True, shard_size=3)

    assert _uploaded_values(uploaded) == [10, 12]
    assert _uploaded_metadata(uploaded) == [
        {"global_idx": 0, "sample_idx": 0, "image_idx": 0},
        {"global_idx": 2, "sample_idx": 0, "image_idx": 2},
    ]


def test_resume_rejects_an_incompatible_existing_manifest(tmp_path: Path) -> None:
    api = _FakeApi(tmp_path)
    api.seed_shard(0, [0])
    api.seed_config(total_images=1, shard_size=1)
    api.remote_json["config.json"]["encoder"] = "old/model"

    with pytest.raises(RuntimeError, match="Resume contract mismatch.*encoder"):
        pipeline._resume_state(
            api,
            "owner/fake-embeddings",
            {"encoder": "new/model"},
        )


def test_resume_rejects_manifest_without_complete_encoder_contract(
    tmp_path: Path,
) -> None:
    api = _FakeApi(tmp_path)
    api.seed_shard(0, [0])
    api.seed_config(total_images=1, shard_size=1)
    api.remote_json["config.json"]["resume_version"] = 1

    with pytest.raises(RuntimeError, match="predates the complete encoder contract"):
        pipeline._resume_state(
            api,
            "owner/fake-embeddings",
            {"encoder": "fake/position-encoder"},
        )


def test_resume_rejects_image_video_manifest_mismatch(tmp_path: Path) -> None:
    api = _FakeApi(tmp_path)
    api.seed_shard(0, [0])
    api.seed_config(total_images=1, shard_size=1)
    api.remote_json["config.json"].update(
        {
            "resume_version": 3,
            "media_type": "video",
            "media_column": "clip",
        }
    )

    with pytest.raises(
        RuntimeError,
        match=r"Resume contract mismatch.*media_type.*media_column",
    ):
        pipeline._resume_state(
            api,
            "owner/fake-embeddings",
            {"media_type": "image", "media_column": "image"},
        )


def test_final_manifest_persists_image_media_contract(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    api = _FakeApi(tmp_path)

    _run(monkeypatch, tmp_path, api, _single_image_samples([1]))

    manifest = json.loads(
        (tmp_path / "output" / "fake-dataset" / "config.json").read_text()
    )
    assert manifest["media_type"] == "image"
    assert manifest["media_column"] == "image"
    assert manifest["video_backend"] == "pyav"
    assert manifest["encoder_config"]["resolution"] == 12
    assert manifest["encoder_config"]["frames_per_clip"] == 1
    assert manifest["encoder_runtime"]["implementation"].endswith("._FakeEncoder")
    assert manifest["encoder_runtime"]["compiled"] is False
    assert manifest["encoder_runtime"]["libraries"]["vision-embeddings"] == __version__


def test_resume_rejects_encoder_alias_with_different_preprocessing(
    tmp_path: Path,
) -> None:
    api = _FakeApi(tmp_path)
    api.seed_shard(0, [0])
    api.seed_config(total_images=1, shard_size=1)
    api.remote_json["config.json"].update(
        {
            "resume_version": 3,
            "encoder_config": {"resolution": 256, "frames_per_clip": 1},
        }
    )

    with pytest.raises(RuntimeError, match="encoder_config"):
        pipeline._resume_state(
            api,
            "owner/fake-embeddings",
            {"encoder_config": {"resolution": 128, "frames_per_clip": 64}},
        )


def test_resume_after_partial_final_shard_does_not_drop_source_positions(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    api = _FakeApi(tmp_path)
    api.seed_shard(0, [0, 1])
    api.seed_config(total_images=2, shard_size=3)

    uploaded = _run(
        monkeypatch, tmp_path, api, _single_image_samples(range(5)), shard_size=3
    )

    assert [shard.index for shard in uploaded] == [1]
    assert _uploaded_values(uploaded) == [2, 3, 4]
    assert [0, 1] + _uploaded_values(uploaded) == list(range(5))
    assert [item["global_idx"] for item in _uploaded_metadata(uploaded)] == [2, 3, 4]


def test_resume_with_changed_shard_size_uses_persisted_source_count(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    api = _FakeApi(tmp_path)
    api.seed_shard(0, [0, 1])
    api.seed_shard(1, [2, 3])
    api.seed_config(total_images=4, shard_size=2)

    uploaded = _run(
        monkeypatch, tmp_path, api, _single_image_samples(range(8)), shard_size=3
    )

    assert [shard.index for shard in uploaded] == [2, 3]
    assert _uploaded_values(uploaded) == [4, 5, 6, 7]
    assert [0, 1, 2, 3] + _uploaded_values(uploaded) == list(range(8))
    assert [item["global_idx"] for item in _uploaded_metadata(uploaded)] == [
        4,
        5,
        6,
        7,
    ]
