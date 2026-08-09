from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor as RealThreadPoolExecutor
from pathlib import Path
from threading import Event, Lock

import pytest
import torch
from PIL import Image

from vision_embeddings import pipeline
from vision_embeddings.config import DatasetConfig, EncoderConfig


class _OfflineApi:
    def __init__(self, token: str | None = None) -> None:
        self.token = token

    def create_repo(self, *args: object, **kwargs: object) -> None:
        return None

    def list_repo_files(self, *args: object, **kwargs: object) -> list[str]:
        return []


class _Progress:
    def update(self, count: int) -> None:
        return None

    def set_description(self, description: str) -> None:
        return None

    def close(self) -> None:
        return None


class _PreparedImage:
    def __init__(self, value: int) -> None:
        self.value = value

    def close(self) -> None:
        return None


class _BrokenImage:
    def convert(self, mode: str) -> Image.Image:
        raise OSError("corrupt image")


def _image_value(image: object) -> int:
    value = getattr(image, "value", None)
    if value is not None:
        return int(value)
    return int(image.getpixel((0, 0))[0])  # type: ignore[union-attr]


def _tokens(values: list[int]) -> torch.Tensor:
    base = torch.tensor(values, dtype=torch.float16).view(-1, 1, 1)
    offsets = torch.tensor([[[0, 1], [2, 3]]], dtype=torch.float16)
    return base + offsets


class _Encoder:
    model_id = "offline/test-encoder"

    def __init__(self) -> None:
        self.preprocess_calls: list[list[int]] = []

    def preprocess(self, images: list[object]) -> list[int]:
        values = [_image_value(image) for image in images]
        self.preprocess_calls.append(values)
        return values

    def encode_preprocessed(self, values: list[int]) -> torch.Tensor:
        return _tokens(values)

    def encode_batch(self, images: list[object]) -> torch.Tensor:
        return _tokens([_image_value(image) for image in images])


def _capture_uploads(records: list[tuple[int, dict[str, torch.Tensor], list[dict]]]):
    lock = Lock()

    def upload(
        api: object,
        repo_id: str,
        tensors: dict[str, torch.Tensor],
        metadata: list[dict],
        shard_idx: int,
        output_dir: Path,
        delete_local: bool,
    ) -> None:
        snapshot = (
            shard_idx,
            {key: tensor.clone() for key, tensor in tensors.items()},
            [dict(item) for item in metadata],
        )
        with lock:
            records.append(snapshot)

    return upload


def _install_offline_boundaries(
    monkeypatch: pytest.MonkeyPatch,
    dataset: list[dict],
    records: list[tuple[int, dict[str, torch.Tensor], list[dict]]],
    expected_hf_token: str | None = None,
) -> None:
    monkeypatch.setattr(pipeline, "HfApi", _OfflineApi)

    def load_offline_dataset(*args: object, **kwargs: object):
        assert kwargs["token"] == expected_hf_token
        return iter(dataset)

    monkeypatch.setattr(pipeline, "load_dataset", load_offline_dataset)
    monkeypatch.setattr(pipeline, "tqdm", lambda *args, **kwargs: _Progress())
    monkeypatch.setattr(pipeline, "upload_shard_batched", _capture_uploads(records))
    monkeypatch.setattr(
        pipeline,
        "upload_config_and_readme",
        lambda *args, **kwargs: None,
    )


def _process(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    dataset: list[dict],
    encoder: _Encoder,
    records: list[tuple[int, dict[str, torch.Tensor], list[dict]]],
    *,
    dataset_config: DatasetConfig | None = None,
    shard_size: int,
    batch_size: int,
    save_mode: str = "tokens",
    max_images: int = 0,
    frames_per_clip: int = 1,
    video_backend: str = "pyav",
    hf_token: str | None = None,
) -> None:
    _install_offline_boundaries(
        monkeypatch,
        dataset,
        records,
        expected_hf_token=hf_token,
    )
    pipeline.process_dataset(
        encoder=encoder,  # type: ignore[arg-type]
        dataset_config=dataset_config
        or DatasetConfig(
            hf_id="offline/dataset",
            image_column="image",
            split="train",
            revision="c" * 40,
        ),
        encoder_config=EncoderConfig(
            model_id=encoder.model_id,
            embed_dim=2,
            num_tokens=2,
            resolution=12,
            frames_per_clip=frames_per_clip,
        ),
        dataset_name="contract-test",
        repo_id="offline/output",
        output_dir=str(tmp_path),
        shard_size=shard_size,
        batch_size=batch_size,
        save_mode=save_mode,
        max_images=max_images,
        num_prep_workers=2,
        video_backend=video_backend,
        hf_token=hf_token,
    )


def test_hf_token_authenticates_the_streamed_input_dataset(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _process(
        monkeypatch,
        tmp_path,
        [{"image": Image.new("RGB", (12, 12), color=1)}],
        _Encoder(),
        [],
        shard_size=1,
        batch_size=1,
        hf_token="private-dataset-token",
    )


def test_next_preprocess_is_submitted_before_previous_batch_is_drained(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    second_submit = Event()
    first_preprocess_started = Event()
    overlap_observed: list[bool] = []

    class GatedEncoder(_Encoder):
        def preprocess(self, images: list[object]) -> list[int]:
            if not first_preprocess_started.is_set():
                first_preprocess_started.set()
                overlap_observed.append(second_submit.wait(timeout=1.0))
            return super().preprocess(images)

    class GatedPrefetchExecutor:
        def __init__(self) -> None:
            self.submissions = 0
            self.executor = RealThreadPoolExecutor(max_workers=1)

        def submit(self, function, *args, **kwargs):
            self.submissions += 1
            if self.submissions == 2:
                second_submit.set()
            return self.executor.submit(function, *args, **kwargs)

        def shutdown(self, wait: bool = True, cancel_futures: bool = False) -> None:
            self.executor.shutdown(wait=wait, cancel_futures=cancel_futures)

    gated_executor = GatedPrefetchExecutor()

    def executor_factory(*args, **kwargs):
        if kwargs.get("thread_name_prefix") == "prefetch":
            return gated_executor
        return RealThreadPoolExecutor(*args, **kwargs)

    monkeypatch.setattr(pipeline, "ThreadPoolExecutor", executor_factory)
    monkeypatch.setattr(
        pipeline,
        "_prepare_images_parallel",
        lambda images, pool: images,
    )
    records: list[tuple[int, dict[str, torch.Tensor], list[dict]]] = []
    dataset = [{"image": _PreparedImage(i)} for i in range(4)]

    _process(
        monkeypatch,
        tmp_path,
        dataset,
        GatedEncoder(),
        records,
        shard_size=8,
        batch_size=2,
    )

    assert first_preprocess_started.is_set()
    assert overlap_observed == [True], (
        "the first batch was drained before the second preprocessing job was submitted"
    )


def test_uneven_batches_emit_ordered_full_and_partial_shards_with_metadata(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(
        pipeline,
        "_prepare_images_parallel",
        lambda images, pool: images,
    )
    grouped_values = [[10, 11], [12], [13, 14, 15], [16]]
    dataset = [
        {"images": [_PreparedImage(value) for value in values]}
        for values in grouped_values
    ]
    records: list[tuple[int, dict[str, torch.Tensor], list[dict]]] = []

    _process(
        monkeypatch,
        tmp_path,
        dataset,
        _Encoder(),
        records,
        dataset_config=DatasetConfig(
            hf_id="offline/dataset",
            image_column="images",
            split="train",
            revision="c" * 40,
            multi_image=True,
        ),
        shard_size=4,
        batch_size=3,
    )

    assert [index for index, _, _ in records] == [0, 1]
    assert [tensors["embeddings"].shape[0] for _, tensors, _ in records] == [4, 3]
    emitted_values = torch.cat(
        [tensors["embeddings"][:, 0, 0] for _, tensors, _ in records]
    ).tolist()
    assert emitted_values == [10, 11, 12, 13, 14, 15, 16]
    metadata = [item for _, _, shard_metadata in records for item in shard_metadata]
    assert metadata == [
        {"global_idx": 0, "sample_idx": 0, "image_idx": 0},
        {"global_idx": 1, "sample_idx": 0, "image_idx": 1},
        {"global_idx": 2, "sample_idx": 1, "image_idx": 0},
        {"global_idx": 3, "sample_idx": 2, "image_idx": 0},
        {"global_idx": 4, "sample_idx": 2, "image_idx": 1},
        {"global_idx": 5, "sample_idx": 2, "image_idx": 2},
        {"global_idx": 6, "sample_idx": 3, "image_idx": 0},
    ]


def test_final_drain_splits_1024_embeddings_into_full_then_partial_shard(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(
        pipeline,
        "_prepare_images_parallel",
        lambda images, pool: images,
    )
    dataset = [{"image": _PreparedImage(i)} for i in range(1024)]
    records: list[tuple[int, dict[str, torch.Tensor], list[dict]]] = []

    _process(
        monkeypatch,
        tmp_path,
        dataset,
        _Encoder(),
        records,
        shard_size=1000,
        batch_size=1024,
    )

    sizes = [tensors["embeddings"].shape[0] for _, tensors, _ in records]
    assert sizes == [1000, 24]
    assert all(size == 1000 for size in sizes[:-1])
    assert [index for index, _, _ in records] == [0, 1]
    assert [
        item["global_idx"]
        for _, _, shard_metadata in records
        for item in shard_metadata
    ] == list(range(1024))


def test_build_shard_tensors_preserves_2d_and_pools_3d_float16() -> None:
    pooled_input = torch.arange(12, dtype=torch.float16).reshape(3, 4)
    pooled_only = pipeline._build_shard_tensors(pooled_input, "pooled")
    assert set(pooled_only) == {"embeddings"}
    torch.testing.assert_close(pooled_only["embeddings"], pooled_input)
    assert pooled_only["embeddings"].dtype == torch.float16

    tokens = _tokens([4, 8])
    expected_mean = tokens.mean(dim=1)
    both = pipeline._build_shard_tensors(tokens, "both")
    assert set(both) == {"embeddings", "pooled"}
    torch.testing.assert_close(both["embeddings"], tokens)
    torch.testing.assert_close(both["pooled"], expected_mean)
    assert both["pooled"].dtype == torch.float16


@pytest.mark.parametrize(
    ("save_mode", "expected_keys"),
    [
        ("pooled", {"embeddings"}),
        ("both", {"embeddings", "pooled"}),
    ],
)
def test_pooled_save_modes_have_exact_keys_and_mean_values(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    save_mode: str,
    expected_keys: set[str],
) -> None:
    dataset = [{"image": Image.new("RGB", (12, 12), (value, 0, 0))} for value in (4, 8)]
    records: list[tuple[int, dict[str, torch.Tensor], list[dict]]] = []

    _process(
        monkeypatch,
        tmp_path,
        dataset,
        _Encoder(),
        records,
        shard_size=8,
        batch_size=2,
        save_mode=save_mode,
    )

    assert len(records) == 1
    tensors = records[0][1]
    assert set(tensors) == expected_keys
    expected_tokens = _tokens([4, 8])
    expected_pooled = expected_tokens.mean(dim=1)
    if save_mode == "pooled":
        torch.testing.assert_close(tensors["embeddings"], expected_pooled)
    else:
        torch.testing.assert_close(tensors["embeddings"], expected_tokens)
        torch.testing.assert_close(tensors["pooled"], expected_pooled)


def test_noncontiguous_encoded_chunks_cross_shard_boundaries_in_order(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    def noncontiguous_tokens(values: list[int]) -> torch.Tensor:
        base = torch.tensor(values, dtype=torch.float16).view(-1, 1, 1)
        contiguous = base + torch.arange(6, dtype=torch.float16).reshape(1, 3, 2)
        result = contiguous.transpose(1, 2)
        assert not result.is_contiguous()
        return result

    class NonContiguousEncoder(_Encoder):
        def encode_preprocessed(self, values: list[int]) -> torch.Tensor:
            return noncontiguous_tokens(values)

    monkeypatch.setattr(
        pipeline,
        "_prepare_images_parallel",
        lambda images, pool: images,
    )
    dataset = [{"image": _PreparedImage(i)} for i in range(5)]
    records: list[tuple[int, dict[str, torch.Tensor], list[dict]]] = []

    _process(
        monkeypatch,
        tmp_path,
        dataset,
        NonContiguousEncoder(),
        records,
        shard_size=4,
        batch_size=3,
    )

    assert [tensors["embeddings"].shape[0] for _, tensors, _ in records] == [4, 1]
    actual = torch.cat([tensors["embeddings"] for _, tensors, _ in records])
    torch.testing.assert_close(actual, noncontiguous_tokens(list(range(5))))


def test_invalid_images_are_skipped_without_reordering_valid_metadata(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    dataset = [
        {"image": _BrokenImage()},
        {"image": Image.new("RGB", (9, 12), (6, 0, 0))},
        {"image": Image.new("RGB", (12, 12), (7, 0, 0))},
        {"image": Image.new("RGB", (12, 12), (8, 0, 0))},
    ]
    encoder = _Encoder()
    records: list[tuple[int, dict[str, torch.Tensor], list[dict]]] = []

    _process(
        monkeypatch,
        tmp_path,
        dataset,
        encoder,
        records,
        shard_size=8,
        batch_size=2,
    )

    assert encoder.preprocess_calls == [[7, 8]]
    assert len(records) == 1
    assert records[0][1]["embeddings"][:, 0, 0].tolist() == [7, 8]
    assert records[0][2] == [
        {"global_idx": 2, "sample_idx": 2, "image_idx": 0},
        {"global_idx": 3, "sample_idx": 3, "image_idx": 0},
    ]


def test_generated_readme_labels_saved_rows_not_source_positions() -> None:
    readme = pipeline._generate_readme(
        "owner/model",
        "dataset",
        {
            "dataset": "owner/source",
            "total_images": 2,
            "total_shards": 1,
        },
    )

    assert "| Saved embeddings | 2 |" in readme
    assert "Source image positions" not in readme


def test_multi_image_output_cap_continues_after_invalid_candidates(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    images = [
        _BrokenImage(),
        Image.new("RGB", (12, 12), (6, 0, 0)),
        Image.new("RGB", (12, 12), (7, 0, 0)),
    ]
    records: list[tuple[int, dict[str, torch.Tensor], list[dict]]] = []

    _process(
        monkeypatch,
        tmp_path,
        [{"image": images}],
        _Encoder(),
        records,
        dataset_config=DatasetConfig(
            hf_id="offline/dataset",
            image_column="image",
            split="train",
            multi_image=True,
            revision="c" * 40,
        ),
        shard_size=8,
        batch_size=2,
        max_images=2,
    )

    assert records[0][1]["embeddings"][:, 0, 0].tolist() == [6, 7]
    assert records[0][2] == [
        {"global_idx": 1, "sample_idx": 0, "image_idx": 1},
        {"global_idx": 2, "sample_idx": 0, "image_idx": 2},
    ]


def test_background_uploader_propagates_worker_errors(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    upload_started = Event()

    def failing_upload(*args, **kwargs) -> None:
        upload_started.set()
        raise RuntimeError("upload rejected")

    monkeypatch.setattr(pipeline, "upload_shard_batched", failing_upload)
    uploader = pipeline._BackgroundUploader(_OfflineApi(), "offline/output")
    uploader.submit(
        {"embeddings": torch.zeros((1, 2, 2), dtype=torch.float16)},
        [{"global_idx": 0}],
        0,
        tmp_path,
    )

    try:
        with pytest.raises(RuntimeError, match="upload rejected"):
            uploader.shutdown()
        assert upload_started.is_set()
    finally:
        uploader._pool.shutdown(wait=True)


def test_shard_rows_are_bounded_by_float16_payload_size() -> None:
    config = EncoderConfig(
        model_id="offline/video",
        embed_dim=1408,
        num_tokens=18432,
        resolution=384,
    )

    assert pipeline._bounded_shard_size(config, 1000, "tokens") == 41
    assert pipeline._bounded_shard_size(config, 1000, "pooled") == 1000


def test_encoder_item_failure_aborts_instead_of_persisting_a_hole(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    class FailingEncoder(_Encoder):
        def encode_preprocessed(self, values: list[int]) -> torch.Tensor:
            raise RuntimeError("batch rejected")

        def encode_batch(self, images: list[object]) -> torch.Tensor:
            values = [_image_value(image) for image in images]
            if 2 in values:
                raise RuntimeError("item rejected")
            return _tokens(values)

    images = [Image.new("RGB", (12, 12), color=(value, 0, 0)) for value in (1, 2)]
    records: list[tuple[int, dict[str, torch.Tensor], list[dict]]] = []
    try:
        with pytest.raises(RuntimeError, match="Encoder failed.*global_idx.*1"):
            _process(
                monkeypatch,
                tmp_path,
                [{"image": image} for image in images],
                FailingEncoder(),
                records,
                shard_size=2,
                batch_size=2,
            )
    finally:
        for image in images:
            image.close()

    assert records == []


def test_encoder_batch_cardinality_must_match_source_metadata(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    class TruncatingEncoder(_Encoder):
        def encode_preprocessed(self, values: list[int]) -> torch.Tensor:
            return _tokens(values[:1])

    images = [Image.new("RGB", (12, 12), color=(value, 0, 0)) for value in (1, 2)]
    records: list[tuple[int, dict[str, torch.Tensor], list[dict]]] = []
    try:
        with pytest.raises(ValueError, match="batch size.*metadata"):
            _process(
                monkeypatch,
                tmp_path,
                [{"image": image} for image in images],
                TruncatingEncoder(),
                records,
                shard_size=2,
                batch_size=2,
            )
    finally:
        for image in images:
            image.close()

    assert records == []


def test_video_items_use_video_column_cap_positions_and_close_prepared_media(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    class PreparedVideo:
        def __init__(self, value: int) -> None:
            self.value = value
            self.close_calls = 0

        def close(self) -> None:
            self.close_calls += 1

    prepared_videos: list[PreparedVideo] = []
    preparation_calls: list[tuple[object, str, int, str, int | None]] = []

    def prepare(
        value: object,
        media_type: str,
        target_frames: int,
        *,
        video_backend: str,
        video_device: int | None,
    ):
        preparation_calls.append(
            (value, media_type, target_frames, video_backend, video_device)
        )
        if value is None:
            return None
        video = PreparedVideo(int(value))
        prepared_videos.append(video)
        return video

    monkeypatch.setattr(pipeline, "prepare_media", prepare)
    records: list[tuple[int, dict[str, torch.Tensor], list[dict]]] = []
    encoder = _Encoder()
    dataset = [
        {"image": _PreparedImage(90), "clip": 10},
        {"image": _PreparedImage(91), "clip": None},
        {"image": _PreparedImage(92), "clip": 12},
        {"image": _PreparedImage(93), "clip": 13},
    ]

    _process(
        monkeypatch,
        tmp_path,
        dataset,
        encoder,
        records,
        dataset_config=DatasetConfig(
            hf_id="offline/videos",
            image_column="image",
            split="train",
            media_type="video",
            revision="c" * 40,
            video_column="clip",
        ),
        shard_size=8,
        batch_size=2,
        max_images=3,
        frames_per_clip=4,
        video_backend="nvdec",
    )

    assert preparation_calls == [
        (10, "video", 4, "nvdec", None),
        (None, "video", 4, "nvdec", None),
        (12, "video", 4, "nvdec", None),
        (13, "video", 4, "nvdec", None),
    ]
    assert encoder.preprocess_calls == [[10, 12], [13]]
    assert records[0][2] == [
        {"global_idx": 0, "sample_idx": 0, "video_idx": 0},
        {"global_idx": 2, "sample_idx": 2, "video_idx": 0},
        {"global_idx": 3, "sample_idx": 3, "video_idx": 0},
    ]
    assert [video.close_calls for video in prepared_videos] == [1, 1, 1]


class _SchemaStream:
    def __init__(self, features) -> None:
        self.features = features
        self.selected: list[str] | None = None
        self.casted = None

    def select_columns(self, columns):
        self.selected = list(columns)
        return self

    def cast_column(self, column, feature):
        self.casted = (column, feature)
        return self


@pytest.mark.parametrize("multi_image", [False, True], ids=["scalar", "sequence"])
def test_dataset_stream_selects_only_media_and_disables_eager_decode(
    multi_image: bool,
) -> None:
    from datasets import Features
    from datasets import Image as DatasetImage
    from datasets import Sequence as DatasetSequence

    image_feature = DatasetImage()
    feature = DatasetSequence(feature=image_feature) if multi_image else image_feature
    stream = _SchemaStream(Features({"image": feature, "unused_image": DatasetImage()}))
    config = DatasetConfig(
        hf_id="offline/dataset",
        image_column="image",
        split="train",
        multi_image=multi_image,
        revision="c" * 40,
    )

    configured = pipeline._configure_dataset_stream(stream, config)

    assert configured is stream
    assert stream.selected == ["image"]
    assert stream.casted is not None
    _, lazy_feature = stream.casted
    lazy_image = lazy_feature.feature if multi_image else lazy_feature
    assert lazy_image.decode is False


@pytest.mark.parametrize(
    ("multi_image", "dtype"),
    [(False, "string"), (True, "binary")],
    ids=["scalar-path", "sequence-bytes"],
)
def test_dataset_stream_accepts_lazy_path_and_byte_columns(
    multi_image: bool,
    dtype: str,
) -> None:
    from datasets import Features, Value
    from datasets import Sequence as DatasetSequence

    value = Value(dtype)
    feature = DatasetSequence(feature=value) if multi_image else value
    stream = _SchemaStream(Features({"image": feature}))
    config = DatasetConfig(
        hf_id="offline/dataset",
        image_column="image",
        split="train",
        multi_image=multi_image,
        revision="c" * 40,
    )

    configured = pipeline._configure_dataset_stream(stream, config)

    assert configured is stream
    assert stream.selected == ["image"]
    assert stream.casted is None


@pytest.mark.parametrize(
    ("shape", "multi_image", "message"),
    [
        ("missing", False, "missing image column"),
        ("scalar", True, "image list"),
        ("list", False, "one image"),
    ],
)
def test_dataset_rows_reject_missing_or_incompatible_media_shapes(
    shape: str,
    multi_image: bool,
    message: str,
) -> None:
    config = DatasetConfig(
        hf_id="offline/dataset",
        image_column="image",
        split="train",
        multi_image=multi_image,
    )
    image = Image.new("RGB", (12, 12))
    sample = (
        {} if shape == "missing" else {"image": [image] if shape == "list" else image}
    )

    try:
        with pytest.raises((KeyError, TypeError), match=message):
            pipeline._extract_media(sample, config)
    finally:
        image.close()
