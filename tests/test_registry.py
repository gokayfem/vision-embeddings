from __future__ import annotations

import inspect
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest
import torch

import vision_embeddings.datasets as datasets_module
import vision_embeddings.encoders as encoders_module
import vision_embeddings.encoders.auto as auto_module
from vision_embeddings import (
    CAULDRON_SUBSETS,
    DatasetConfig,
    EncoderConfig,
    HFVideoEncoder,
    HFVisionEncoder,
    Qwen35Encoder,
    TorchHubEncoder,
    create_encoder,
    get_dataset,
    get_encoder_config,
    list_datasets,
    list_encoders,
    register_dataset,
    register_encoder,
)
from vision_embeddings.encoders import (
    AutoVisionEncoder,
    BaseEncoder,
    TimmVisionEncoder,
)


@pytest.fixture(autouse=True)
def restore_registries() -> None:
    """Keep registration tests isolated from each other and the test process."""
    encoder_registry = dict(encoders_module._REGISTRY)
    loader_registry = dict(auto_module._LOADER_MAP)
    dataset_registry = dict(datasets_module._REGISTRY)
    try:
        yield
    finally:
        encoders_module._REGISTRY.clear()
        encoders_module._REGISTRY.update(encoder_registry)
        auto_module._LOADER_MAP.clear()
        auto_module._LOADER_MAP.update(loader_registry)
        datasets_module._REGISTRY.clear()
        datasets_module._REGISTRY.update(dataset_registry)


def test_lists_all_builtin_encoders_in_sorted_order() -> None:
    assert list_encoders() == sorted(
        [
            "aimv2-large-224",
            "c-radio-v4-so400m-512",
            "clip-vit-l-336",
            "dinov2-base",
            "dinov2-large",
            "dinov2-small",
            "dinov3-vitb16",
            "dinov3-convnext-base-224",
            "internvit-300m-448",
            "eva02-base-224",
            "jina-clip-v2",
            "nomic-embed-vision-v1.5",
            "qwen3.5-0.8b-image-256",
            "qwen3.5-0.8b-video-128x64",
            "radio-v2.5-l-512",
            "siglip-so400m-384",
            "siglip2-base-256",
            "siglip2-so400m-384",
            "vjepa2-vitg-256",
            "vjepa2-vitg-384",
            "vjepa2-vith-256",
            "vjepa2-vitl-256",
            "vjepa2.1-vitG-384",
            "vjepa2.1-vitb-384",
            "vjepa2.1-vitg-384",
            "vjepa2.1-vitl-384",
        ]
    )


@pytest.mark.parametrize(
    "name",
    [
        "vjepa2-vitl-256",
        "vjepa2-vith-256",
        "vjepa2-vitg-256",
        "vjepa2-vitg-384",
        "vjepa2.1-vitb-384",
        "vjepa2.1-vitl-384",
        "vjepa2.1-vitg-384",
        "vjepa2.1-vitG-384",
    ],
)
def test_video_configs_report_temporal_and_spatial_tokens(name: str) -> None:
    config = get_encoder_config(name)

    expected = (config.frames_per_clip // 2) * (config.resolution // 16) ** 2
    assert config.num_tokens == expected


@pytest.mark.parametrize("name", ["dinov2-base", "dinov2-large"])
def test_dinov2_configs_match_checkpoint_processor_shape(name: str) -> None:
    config = get_encoder_config(name)

    assert config.resolution == 224
    assert config.num_tokens == (config.resolution // 14) ** 2 + 1


@pytest.mark.parametrize(
    "name",
    ["qwen3.5-0.8b-image-256", "qwen3.5-0.8b-video-128x64"],
)
def test_qwen_configs_record_mean_pooling(name: str) -> None:
    assert get_encoder_config(name).pooling == "mean"


@pytest.mark.parametrize(
    "name",
    [
        "vjepa2.1-vitb-384",
        "vjepa2.1-vitl-384",
        "vjepa2.1-vitg-384",
        "vjepa2.1-vitG-384",
    ],
)
def test_vjepa21_configs_pin_code_and_checkpoint_objects(name: str) -> None:
    config = get_encoder_config(name)

    assert len(config.hub_repo.rsplit(":", 1)[-1]) == 40
    assert "?versionId=" in config.ckpt_url


def test_top_level_api_exports_qwen_encoder() -> None:
    from vision_embeddings.encoders import Qwen35Encoder as PackageQwen35Encoder

    assert Qwen35Encoder is PackageQwen35Encoder


def test_lists_all_builtin_datasets_in_sorted_order() -> None:
    standalone = {
        "a_okvqa",
        "coco",
        "gqa",
        "okvqa",
        "probe-beans",
        "probe-chartqa",
        "probe-cifar10",
        "probe-coco-caption2017",
        "probe-egolife-video",
        "probe-eurosat-rgb",
        "probe-funsd",
        "probe-long-video",
        "probe-path-vqa",
        "probe-short-video",
        "textvqa",
        "visual_genome",
        "vqav2",
    }
    cauldron = {f"the_cauldron__{subset}" for subset in CAULDRON_SUBSETS}

    assert list_datasets() == sorted(standalone | cauldron)


@pytest.mark.parametrize(
    ("name", "hf_id", "subset", "split"),
    [
        ("textvqa", "lmms-lab-encoder/textvqa", None, "train"),
        ("gqa", "lmms-lab-encoder/GQA", "train_all_images", "train"),
        ("a_okvqa", "HuggingFaceM4/A-OKVQA", None, "train"),
        ("vqav2", "lmms-lab/VQAv2", None, "validation"),
        ("coco", "detection-datasets/coco", None, "train"),
        ("okvqa", "lmms-lab-encoder/OK-VQA", None, "val2014"),
        ("visual_genome", "ljnlonoljpiljm/visual_genome", None, "train"),
    ],
)
def test_builtin_datasets_use_streamable_pinned_sources(
    name: str,
    hf_id: str,
    subset: str | None,
    split: str,
) -> None:
    config = get_dataset(name)

    assert (config.hf_id, config.subset, config.split) == (hf_id, subset, split)
    assert len(config.revision) == 40
    assert config.trust_remote_code is False


def test_registers_and_returns_custom_frozen_configs() -> None:
    encoder_config = EncoderConfig(
        model_id="local/test-model",
        embed_dim=32,
        num_tokens=17,
        resolution=64,
    )
    dataset_config = DatasetConfig(
        hf_id="local/test-dataset",
        image_column="picture",
        split="validation",
        subset="sample",
        multi_image=True,
    )

    register_encoder("custom-encoder", encoder_config)
    register_dataset("custom-dataset", dataset_config)

    assert get_encoder_config("custom-encoder") is encoder_config
    assert get_dataset("custom-dataset") is dataset_config
    assert "custom-encoder" in list_encoders()
    assert "custom-dataset" in list_datasets()
    with pytest.raises(FrozenInstanceError):
        encoder_config.model_id = "changed"  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        dataset_config.hf_id = "changed"  # type: ignore[misc]


def test_dataset_config_validates_video_media_contract() -> None:
    image = DatasetConfig(
        hf_id="local/images",
        image_column="image",
        split="train",
    )
    video = DatasetConfig(
        hf_id="local/videos",
        image_column="",
        split="train",
        media_type="video",
        video_column="video",
    )

    assert (image.media_type, image.video_column) == ("image", "")
    assert (video.media_type, video.video_column) == ("video", "video")
    with pytest.raises(ValueError, match="media_type"):
        DatasetConfig(
            hf_id="local/invalid",
            image_column="image",
            split="train",
            media_type="audio",
        )
    with pytest.raises(ValueError, match="video_column"):
        DatasetConfig(
            hf_id="local/videos",
            image_column="",
            split="train",
            media_type="video",
        )


def test_encoder_config_rejects_unsafe_or_impossible_contracts() -> None:
    base = {
        "model_id": "owner/model",
        "embed_dim": 8,
        "num_tokens": 4,
        "resolution": 32,
    }

    with pytest.raises(ValueError, match="positive"):
        EncoderConfig(**{**base, "num_tokens": 0})
    with pytest.raises(ValueError, match="pooling"):
        EncoderConfig(**base, pooling="pooler")
    with pytest.raises(ValueError, match="immutable 40-hex"):
        EncoderConfig(**base, trust_remote_code=True, revision="main")
    with pytest.raises(ValueError, match="model revisions"):
        EncoderConfig(**base, revision="main")
    with pytest.raises(ValueError, match="model revisions"):
        EncoderConfig(**base, code_revision="main")
    with pytest.raises(ValueError, match="model_dtype"):
        EncoderConfig(**base, model_dtype="float64")


@pytest.mark.parametrize(
    "encoder_type",
    [
        HFVisionEncoder,
        HFVideoEncoder,
        TorchHubEncoder,
        Qwen35Encoder,
        TimmVisionEncoder,
    ],
)
def test_compile_model_is_opt_in_for_every_public_encoder(
    encoder_type: type[BaseEncoder],
) -> None:
    assert inspect.signature(encoder_type).parameters["compile_model"].default is False


@pytest.mark.parametrize(
    ("loader", "expected_type", "expects_dali"),
    [
        ("hf_vision", HFVisionEncoder, True),
        ("hf_video", HFVideoEncoder, False),
        ("torch_hub", TorchHubEncoder, False),
        ("qwen35", Qwen35Encoder, False),
        ("timm", TimmVisionEncoder, False),
    ],
)
def test_factory_dispatches_loader_and_only_applies_dali_to_vision(
    monkeypatch: pytest.MonkeyPatch,
    loader: str,
    expected_type: type,
    expects_dali: bool,
) -> None:
    calls: list[tuple[type, EncoderConfig, dict[str, object]]] = []

    def record_init(instance: object, config: EncoderConfig, **kwargs: object) -> None:
        calls.append((type(instance), config, kwargs))
        BaseEncoder.__init__(instance, config)  # type: ignore[arg-type]

    for encoder_type in (
        HFVisionEncoder,
        HFVideoEncoder,
        TorchHubEncoder,
        Qwen35Encoder,
        TimmVisionEncoder,
    ):
        monkeypatch.setattr(encoder_type, "__init__", record_init)

    config = EncoderConfig(
        model_id=f"local/{loader}",
        embed_dim=8,
        num_tokens=4,
        resolution=32,
        loader=loader,
    )
    register_encoder("factory-test", config)

    encoder = create_encoder(
        "factory-test",
        device="cpu",
        dtype=torch.float32,
        compile_model=True,
        use_dali=True,
        trust_remote_code=loader == "torch_hub",
    )

    assert isinstance(encoder, expected_type)
    assert encoder.config is config
    assert calls == [
        (
            expected_type,
            config,
            {
                "device": "cpu",
                "dtype": torch.float32,
                "compile_model": True,
                **({"use_dali": True} if expects_dali else {}),
            },
        )
    ]


def test_factory_omits_disabled_dali_argument(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, object]] = []

    def record_init(instance: object, config: EncoderConfig, **kwargs: object) -> None:
        calls.append(kwargs)

    for encoder_type in (
        HFVisionEncoder,
        HFVideoEncoder,
        TorchHubEncoder,
        Qwen35Encoder,
        TimmVisionEncoder,
    ):
        monkeypatch.setattr(encoder_type, "__init__", record_init)
    config = EncoderConfig(
        model_id="local/vision",
        embed_dim=8,
        num_tokens=4,
        resolution=32,
    )
    register_encoder("vision-without-dali", config)

    create_encoder("vision-without-dali", device="cpu", use_dali=False)

    assert calls == [
        {
            "device": "cpu",
            "dtype": torch.float16,
            "compile_model": False,
        }
    ]


@pytest.mark.parametrize(
    ("lookup", "kind"),
    [
        (get_encoder_config, "encoder"),
        (get_dataset, "dataset"),
        (create_encoder, "encoder"),
    ],
)
def test_unknown_names_raise_public_value_error(lookup: object, kind: str) -> None:
    unknown = "definitely-not-registered"

    with pytest.raises(ValueError) as exc_info:
        lookup(unknown)  # type: ignore[operator]

    message = str(exc_info.value)
    assert f"Unknown {kind} '{unknown}'" in message
    assert "Available:" in message


def test_factory_rejects_config_with_unknown_loader() -> None:
    config = EncoderConfig(
        model_id="local/unsupported",
        embed_dim=8,
        num_tokens=4,
        resolution=32,
        loader="unsupported-loader",
    )
    register_encoder("unsupported-encoder", config)

    with pytest.raises(ValueError) as exc_info:
        create_encoder("unsupported-encoder", device="cpu")

    message = str(exc_info.value)
    assert "No loader for 'unsupported-loader'" in message
    assert "hf_vision" in message
    assert "hf_video" in message
    assert "torch_hub" in message


class _CustomEncoder(BaseEncoder):
    def __init__(self, config: EncoderConfig, **kwargs: object) -> None:
        super().__init__(config)
        self.kwargs = kwargs

    def encode_batch(self, media: list[object]) -> torch.Tensor:
        raise NotImplementedError


def _custom_config(loader: str) -> EncoderConfig:
    return EncoderConfig(
        model_id=f"local/{loader}",
        embed_dim=8,
        num_tokens=4,
        resolution=32,
        loader=loader,
    )


class _CustomHFVisionEncoder(HFVisionEncoder):
    def __init__(self, config: EncoderConfig, **kwargs: object) -> None:
        BaseEncoder.__init__(self, config)
        self.kwargs = kwargs


def test_auto_from_pretrained_round_trips_a_local_descriptor(
    tmp_path: Path,
) -> None:
    config = _custom_config("local-descriptor-loader")
    AutoVisionEncoder.register("local-descriptor-loader", _CustomEncoder)
    saved_path = config.save_pretrained(tmp_path)

    encoder = AutoVisionEncoder.from_pretrained(tmp_path, device="cpu")

    assert saved_path == tmp_path / EncoderConfig.config_name
    assert type(encoder) is _CustomEncoder
    assert encoder.config == config
    assert encoder.config is not config
    assert encoder.kwargs == {
        "device": "cpu",
        "dtype": torch.float16,
        "compile_model": False,
    }


def test_auto_passes_dali_to_registered_hf_vision_subclasses() -> None:
    config = _custom_config("custom-hf-vision")
    AutoVisionEncoder.register("custom-hf-vision", _CustomHFVisionEncoder)

    encoder = AutoVisionEncoder.from_config(config, device="cpu", use_dali=True)

    assert type(encoder) is _CustomHFVisionEncoder
    assert encoder.kwargs == {
        "device": "cpu",
        "dtype": torch.float16,
        "compile_model": False,
        "use_dali": True,
    }


def test_auto_encoder_is_not_directly_instantiable() -> None:
    with pytest.raises(EnvironmentError, match="cannot be instantiated"):
        AutoVisionEncoder()


def test_auto_register_rejects_duplicate_loader_unless_allowed() -> None:
    AutoVisionEncoder.register("custom-loader", _CustomEncoder)

    with pytest.raises(ValueError, match="already registered"):
        AutoVisionEncoder.register("custom-loader", _CustomEncoder)

    AutoVisionEncoder.register("custom-loader", _CustomEncoder, exist_ok=True)
    encoder = AutoVisionEncoder.from_config(
        _custom_config("custom-loader"),
        device="cpu",
    )
    assert type(encoder) is _CustomEncoder


def test_custom_registry_remote_code_requires_explicit_consent() -> None:
    config = EncoderConfig(
        model_id="owner/custom-remote-code",
        embed_dim=8,
        num_tokens=4,
        resolution=32,
        loader="custom-loader",
        revision="a" * 40,
        trust_remote_code=True,
        code_revision="b" * 40,
    )
    AutoVisionEncoder.register("custom-loader", _CustomEncoder)
    register_encoder("custom-executable", config)

    with pytest.raises(ValueError, match="trust_remote_code=True"):
        AutoVisionEncoder.from_pretrained("custom-executable", device="cpu")
    with pytest.raises(ValueError, match="trust_remote_code=True"):
        create_encoder("custom-executable", device="cpu")

    auto_encoder = AutoVisionEncoder.from_pretrained(
        "custom-executable",
        device="cpu",
        trust_remote_code=True,
    )
    factory_encoder = create_encoder(
        "custom-executable",
        device="cpu",
        trust_remote_code=True,
    )

    assert type(auto_encoder) is _CustomEncoder
    assert type(factory_encoder) is _CustomEncoder


def test_original_builtin_presets_retain_package_owned_remote_code_consent() -> None:
    AutoVisionEncoder.register("hf_vision", _CustomEncoder, exist_ok=True)

    auto_encoder = AutoVisionEncoder.from_pretrained(
        "nomic-embed-vision-v1.5",
        device="cpu",
    )
    factory_encoder = create_encoder(
        "nomic-embed-vision-v1.5",
        device="cpu",
    )

    assert type(auto_encoder) is _CustomEncoder
    assert type(factory_encoder) is _CustomEncoder


def test_auto_rejects_torch_hub_config_without_explicit_consent() -> None:
    with pytest.raises(ValueError, match="trust_remote_code=True"):
        AutoVisionEncoder.from_config(
            _custom_config("torch_hub"),
            device="cpu",
        )


def test_auto_pretrained_exact_registry_key_wins_without_descriptor_lookup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _custom_config("custom-loader")
    AutoVisionEncoder.register("custom-loader", _CustomEncoder)
    register_encoder("exact-preset", config)

    def fail_descriptor_lookup(
        cls: type[EncoderConfig], *args: object, **kwargs: object
    ):
        raise AssertionError("registered presets must not load a descriptor")

    monkeypatch.setattr(
        EncoderConfig,
        "from_pretrained",
        classmethod(fail_descriptor_lookup),
    )

    encoder = AutoVisionEncoder.from_pretrained(
        "exact-preset",
        config_revision="descriptor-branch",
        device="cpu",
        dtype=torch.float32,
        compile_model=True,
    )

    assert type(encoder) is _CustomEncoder
    assert encoder.config is config
    assert encoder.kwargs == {
        "device": "cpu",
        "dtype": torch.float32,
        "compile_model": True,
    }


def test_auto_pretrained_forwards_descriptor_and_model_load_options(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: object,
) -> None:
    config = _custom_config("custom-loader")
    AutoVisionEncoder.register("custom-loader", _CustomEncoder)
    calls: list[tuple[object, dict[str, object]]] = []

    def load_descriptor(
        cls: type[EncoderConfig],
        source: object,
        **kwargs: object,
    ) -> EncoderConfig:
        calls.append((source, kwargs))
        return config

    monkeypatch.setattr(
        EncoderConfig,
        "from_pretrained",
        classmethod(load_descriptor),
    )

    local_encoder = AutoVisionEncoder.from_pretrained(tmp_path, device="cpu")
    hub_encoder = AutoVisionEncoder.from_pretrained(
        "owner/descriptor",
        config_revision="descriptor-branch",
        cache_dir=tmp_path,
        force_download=True,
        local_files_only=True,
        token="token",
        subfolder="nested",
        trust_remote_code=True,
        device="cpu",
        dtype=torch.float32,
        compile_model=True,
        use_dali=True,
    )

    assert local_encoder.config is config
    assert hub_encoder.config is config
    assert calls == [
        (
            tmp_path,
            {
                "config_revision": None,
                "cache_dir": None,
                "force_download": False,
                "local_files_only": False,
                "token": None,
                "subfolder": "",
                "trust_remote_code": False,
            },
        ),
        (
            "owner/descriptor",
            {
                "config_revision": "descriptor-branch",
                "cache_dir": tmp_path,
                "force_download": True,
                "local_files_only": True,
                "token": "token",
                "subfolder": "nested",
                "trust_remote_code": True,
            },
        ),
    ]
    assert hub_encoder.kwargs == {
        "device": "cpu",
        "dtype": torch.float32,
        "compile_model": True,
        "cache_dir": tmp_path,
        "force_download": True,
        "local_files_only": True,
        "token": "token",
    }
