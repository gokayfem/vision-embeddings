from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from vision_embeddings.config import EncoderConfig
from vision_embeddings.encoders.base import BaseEncoder
from vision_embeddings.encoders.hf_video import (
    HFVideoEncoder,
)
from vision_embeddings.encoders.hf_video import (
    _image_to_video as hf_image_to_video,
)
from vision_embeddings.encoders.hf_vision import (
    HFVisionEncoder,
    _extract_vision_output,
    _load_auto_config,
    _load_custom_model_manual,
    _load_vision_model,
)
from vision_embeddings.encoders.qwen35 import (
    Qwen35Encoder,
    _bucket_patches,
    _UniformSDPAAttention,
)
from vision_embeddings.encoders.timm_vision import TimmVisionEncoder
from vision_embeddings.encoders.torch_hub import (
    TorchHubEncoder,
    _clean_state_dict,
    _extract_hidden,
    _versioned_checkpoint_name,
)
from vision_embeddings.encoders.torch_hub import (
    _image_to_video as hub_image_to_video,
)
from vision_embeddings.media import VideoFrames


def test_torch_hub_checkpoint_cache_is_namespaced_by_immutable_version() -> None:
    first = _versioned_checkpoint_name(
        "https://models.example/encoder.pt?versionId=immutable-a"
    )
    second = _versioned_checkpoint_name(
        "https://models.example/encoder.pt?versionId=immutable-b"
    )

    assert first.endswith(".pt")
    assert first != second
    with pytest.raises(ValueError, match="versionId"):
        _versioned_checkpoint_name("https://models.example/encoder.pt")


@pytest.mark.parametrize(
    "url",
    [
        "https://models.example/C:%5Coutside.pt?versionId=immutable",
        "https://models.example/..%5Coutside.pt?versionId=immutable",
        "https://models.example/%5C%5Cserver%5Cshare.pt?versionId=immutable",
        "https://models.example/safe%3Aoutside.pt?versionId=immutable",
    ],
)
def test_torch_hub_checkpoint_name_rejects_windows_path_syntax(url: str) -> None:
    with pytest.raises(ValueError, match="safe filename"):
        _versioned_checkpoint_name(url)


def test_final_embedding_contract_rejects_non_finite_values() -> None:
    encoder = SimpleNamespace(num_tokens=1, embed_dim=2)
    output = torch.tensor([[[1.0, float("nan")]]])

    with pytest.raises(ValueError, match="non-finite"):
        BaseEncoder._finalize_embeddings(encoder, output, batch_size=1)


def test_timm_preprocess_fills_the_final_batch_layout_directly() -> None:
    encoder = TimmVisionEncoder.__new__(TimmVisionEncoder)
    encoder._device = torch.device("cpu")
    encoder.transform = lambda image: torch.full(
        (3, 2, 2),
        float(image.getpixel((0, 0))[0]),
    )
    images = [Image.new("RGB", (2, 2), color=(value, 0, 0)) for value in (3, 7)]

    try:
        batch = encoder.preprocess(images)
    finally:
        for image in images:
            image.close()

    assert batch.shape == (2, 3, 2, 2)
    assert batch.is_contiguous(memory_format=torch.channels_last)
    assert torch.equal(batch[:, 0, 0, 0], torch.tensor([3.0, 7.0]))


def test_timm_encoder_forwards_hugging_face_download_options(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    import huggingface_hub
    import timm
    import timm.data

    class Model:
        def to(self, *args, **kwargs):
            return self

        def eval(self):
            return self

        def forward_features(self, batch: torch.Tensor) -> torch.Tensor:
            return batch

    download_calls = []
    create_model_calls = []

    def download(*args, **kwargs):
        download_calls.append((args, kwargs))
        return "checkpoint.safetensors"

    def create_model(*args, **kwargs):
        create_model_calls.append((args, kwargs))
        return Model()

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    monkeypatch.setattr(timm, "create_model", create_model)
    monkeypatch.setattr(timm.data, "resolve_model_data_config", lambda model: {})
    monkeypatch.setattr(
        timm.data,
        "create_transform",
        lambda **kwargs: "transform",
    )
    monkeypatch.setattr(
        TimmVisionEncoder,
        "_warmup",
        lambda self, resolution: None,
    )
    config = EncoderConfig(
        model_id="owner/timm",
        embed_dim=4,
        num_tokens=1,
        resolution=4,
        loader="timm",
        hub_name="fake_model",
        revision="a" * 40,
    )
    cache_dir = tmp_path / "hub-cache"

    encoder = TimmVisionEncoder(
        config,
        device="cpu",
        cache_dir=cache_dir,
        force_download=True,
        local_files_only=True,
        token="secret-token",
    )

    assert encoder.transform == "transform"
    assert download_calls == [
        (
            ("owner/timm", "model.safetensors"),
            {
                "revision": "a" * 40,
                "cache_dir": cache_dir,
                "force_download": True,
                "local_files_only": True,
                "token": "secret-token",
            },
        )
    ]
    assert create_model_calls == [
        (
            ("fake_model",),
            {
                "pretrained": False,
                "checkpoint_path": "checkpoint.safetensors",
                "num_classes": 0,
            },
        )
    ]


def test_qwen_encoder_rejects_incompatible_pooling_before_loading() -> None:
    with pytest.raises(ValueError, match="pooling='mean'"):
        Qwen35Encoder(SimpleNamespace(pooling="none"), device="cpu")


def test_qwen_encoder_requires_a_pinned_model_revision() -> None:
    config = EncoderConfig(
        model_id="owner/qwen",
        embed_dim=4,
        num_tokens=1,
        resolution=16,
        loader="qwen35",
        pooling="mean",
    )

    encoder = Qwen35Encoder.__new__(Qwen35Encoder)
    with pytest.raises(ValueError, match="immutable 40-hex"):
        encoder.__init__(config, device="cpu")
    assert encoder.config is config


def test_qwen_load_options_reach_all_hf_acquisitions(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    import transformers

    calls: dict[str, tuple[str, dict[str, object]]] = {}

    def processor_loader(name: str):
        class Processor:
            @classmethod
            def from_pretrained(cls, model_id: str, **kwargs):
                calls[name] = (model_id, kwargs)
                return cls()

        return Processor

    vision_config = SimpleNamespace(
        num_position_embeddings=256,
        spatial_merge_size=2,
    )

    class Config:
        @classmethod
        def from_pretrained(cls, model_id: str, **kwargs):
            calls["config"] = (model_id, kwargs)
            return SimpleNamespace(vision_config=vision_config)

    class VisionModel:
        blocks: tuple[object, ...] = ()

        @classmethod
        def from_pretrained(cls, model_id: str, **kwargs):
            calls["model"] = (model_id, kwargs)
            return cls()

        def to(self, _device):
            return self

        def eval(self):
            return self

    image_processor = processor_loader("image_processor")
    video_processor = processor_loader("video_processor")
    monkeypatch.setattr(
        transformers.AutoImageProcessor,
        "from_pretrained",
        image_processor.from_pretrained,
    )
    monkeypatch.setattr(
        transformers.AutoVideoProcessor,
        "from_pretrained",
        video_processor.from_pretrained,
    )
    monkeypatch.setattr(
        transformers.Qwen3_5Config,
        "from_pretrained",
        Config.from_pretrained,
    )
    monkeypatch.setattr(
        transformers.Qwen3_5VisionModel,
        "from_pretrained",
        VisionModel.from_pretrained,
    )
    monkeypatch.setattr(Qwen35Encoder, "_warmup", lambda self: None)

    config = EncoderConfig(
        model_id="owner/qwen",
        embed_dim=4,
        num_tokens=1,
        resolution=16,
        loader="qwen35",
        pooling="mean",
        revision="a" * 40,
    )
    cache_dir = tmp_path / "models"
    shared_options = {
        "cache_dir": cache_dir,
        "force_download": True,
        "local_files_only": True,
        "token": "private-token",
    }

    Qwen35Encoder(
        config,
        device="cpu",
        cache_dir=cache_dir,
        force_download=True,
        local_files_only=True,
        token="private-token",
    )

    assert set(calls) == {
        "image_processor",
        "video_processor",
        "config",
        "model",
    }
    for model_id, kwargs in calls.values():
        assert model_id == config.model_id
        assert {name: kwargs[name] for name in shared_options} == shared_options
    assert "private-token" not in caplog.text


def test_torch_hub_encoder_requires_a_pinned_code_revision() -> None:
    config = EncoderConfig(
        model_id="owner/model",
        embed_dim=4,
        num_tokens=1,
        resolution=16,
        loader="torch_hub",
        frames_per_clip=1,
        hub_repo="owner/repo:main",
        hub_name="model",
        ckpt_url=(
            "https://example.test/model.pt"
            "?versionId=0123456789abcdef0123456789abcdef01234567"
        ),
    )

    encoder = TorchHubEncoder.__new__(TorchHubEncoder)
    with pytest.raises(ValueError, match="immutable 40-hex"):
        encoder.__init__(config, device="cpu")
    assert encoder.config is config


def _torch_hub_load_config() -> EncoderConfig:
    return EncoderConfig(
        model_id="owner/model",
        embed_dim=4,
        num_tokens=1,
        resolution=16,
        loader="torch_hub",
        frames_per_clip=1,
        hub_repo=f"owner/repo:{'a' * 40}",
        hub_name="model",
        ckpt_url="https://example.test/model.pt?versionId=immutable-checkpoint",
        encoder_key="encoder",
    )


def _record_torch_hub_loads(monkeypatch: pytest.MonkeyPatch):
    class Model:
        def load_state_dict(self, state, strict):
            assert state == {}
            assert strict is False
            return SimpleNamespace(unexpected_keys=[])

        def to(self, *, device):
            assert device == "cpu"
            return self

        def eval(self):
            return self

    hub_calls = []
    checkpoint_calls = []

    def load(*args, **kwargs):
        hub_calls.append((args, kwargs))
        return Model() if args[1] == "model" else object()

    def load_checkpoint(*args, **kwargs):
        checkpoint_calls.append((args, kwargs))
        return {"encoder": {}}

    monkeypatch.setattr(torch.hub, "load", load)
    monkeypatch.setattr(torch.hub, "load_state_dict_from_url", load_checkpoint)
    monkeypatch.setattr(TorchHubEncoder, "_warmup", lambda self, resolution: None)
    return hub_calls, checkpoint_calls


def test_torch_hub_offline_mode_does_not_access_hub(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    hub_calls = []

    def record_hub_access(*args, **kwargs):
        hub_calls.append((args, kwargs))

    monkeypatch.setattr(torch.hub, "load", record_hub_access)
    monkeypatch.setattr(torch.hub, "load_state_dict_from_url", record_hub_access)

    with pytest.raises(ValueError, match="local_files_only=True"):
        TorchHubEncoder(
            _torch_hub_load_config(),
            device="cpu",
            local_files_only=True,
        )

    assert hub_calls == []


def test_torch_hub_forwards_reload_and_checkpoint_cache_options(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    hub_calls, checkpoint_calls = _record_torch_hub_loads(monkeypatch)
    cache_dir = tmp_path / "hub-cache"
    checkpoint_name = _versioned_checkpoint_name(
        "https://example.test/model.pt?versionId=immutable-checkpoint"
    )
    stale_checkpoint = cache_dir / "checkpoints" / checkpoint_name
    stale_checkpoint.parent.mkdir(parents=True)
    stale_checkpoint.write_bytes(b"stale")

    TorchHubEncoder(
        _torch_hub_load_config(),
        device="cpu",
        cache_dir=cache_dir,
        force_download=True,
        token="private-token",
    )

    assert len(hub_calls) == 2
    assert all(kwargs["force_reload"] is True for _, kwargs in hub_calls)
    assert all("token" not in kwargs for _, kwargs in hub_calls)
    assert checkpoint_calls == [
        (
            ("https://example.test/model.pt?versionId=immutable-checkpoint",),
            {
                "map_location": "cpu",
                "weights_only": True,
                "file_name": _versioned_checkpoint_name(
                    "https://example.test/model.pt?versionId=immutable-checkpoint"
                ),
                "model_dir": str(cache_dir / "checkpoints"),
            },
        )
    ]
    assert (cache_dir / "checkpoints").is_dir()
    assert not stale_checkpoint.exists()
    assert "private-token" not in caplog.text


def test_torch_hub_default_cache_behavior_is_unchanged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    hub_calls, checkpoint_calls = _record_torch_hub_loads(monkeypatch)

    TorchHubEncoder(_torch_hub_load_config(), device="cpu")

    assert len(hub_calls) == 2
    assert all(kwargs["force_reload"] is False for _, kwargs in hub_calls)
    assert "model_dir" not in checkpoint_calls[0][1]


def test_hf_vision_encoder_exposes_config_before_checkpoint_validation() -> None:
    config = EncoderConfig(
        model_id="owner/vision",
        embed_dim=4,
        num_tokens=1,
        resolution=16,
    )

    encoder = HFVisionEncoder.__new__(HFVisionEncoder)
    with pytest.raises(ValueError, match="immutable 40-hex"):
        encoder.__init__(config, device="cpu")
    assert encoder.config is config


def test_hf_vision_constructor_forwards_shared_load_options(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    import transformers

    import vision_embeddings.encoders.hf_vision as hf_vision

    processor_calls: list[tuple[tuple[object, ...], dict[str, object]]] = []
    model_calls: list[tuple[object, ...]] = []

    class Model:
        def to(self, *args, **kwargs):
            return self

        def eval(self):
            return self

    def load_processor(*args, **kwargs):
        processor_calls.append((args, kwargs))
        return SimpleNamespace()

    def load_model(*args):
        model_calls.append(args)
        return Model()

    monkeypatch.setattr(
        transformers.AutoImageProcessor,
        "from_pretrained",
        load_processor,
    )
    monkeypatch.setattr(hf_vision, "_load_vision_model", load_model)
    monkeypatch.setattr(HFVisionEncoder, "_warmup", lambda self, resolution: None)

    config = EncoderConfig(
        model_id="owner/vision",
        embed_dim=4,
        num_tokens=1,
        resolution=16,
        revision="a" * 40,
        code_revision="b" * 40,
        trust_remote_code=True,
    )
    cache_dir = tmp_path / "hf-cache"

    HFVisionEncoder(
        config,
        device="cpu",
        cache_dir=cache_dir,
        force_download=True,
        local_files_only=True,
        token="secret-token",
    )

    assert processor_calls == [
        (
            ("owner/vision",),
            {
                "revision": "a" * 40,
                "trust_remote_code": True,
                "code_revision": "b" * 40,
                "cache_dir": cache_dir,
                "force_download": True,
                "local_files_only": True,
                "token": "secret-token",
            },
        )
    ]
    assert model_calls == [
        (
            "owner/vision",
            torch.float32,
            "a" * 40,
            True,
            "b" * 40,
            cache_dir,
            True,
            True,
            "secret-token",
        )
    ]


def test_timm_lazy_compile_failure_restores_eager_forward(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import huggingface_hub
    import timm
    import timm.data

    class Model:
        def to(self, *args, **kwargs):
            return self

        def eval(self):
            return self

        def forward_features(self, batch: torch.Tensor) -> torch.Tensor:
            return torch.zeros((batch.shape[0], 1, 4), dtype=torch.float32)

    model = Model()
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda *a, **k: "model")
    monkeypatch.setattr(timm, "create_model", lambda *a, **k: model)
    monkeypatch.setattr(timm.data, "resolve_model_data_config", lambda model: {})
    monkeypatch.setattr(
        timm.data,
        "create_transform",
        lambda **kwargs: lambda image: torch.zeros((3, 4, 4)),
    )

    def compile_forward(eager, *, dynamic):
        assert dynamic is True

        def fail(batch):
            raise RuntimeError("synthetic lazy compile failure")

        return fail

    monkeypatch.setattr(torch, "compile", compile_forward)
    config = EncoderConfig(
        model_id="owner/timm",
        embed_dim=4,
        num_tokens=1,
        resolution=4,
        loader="timm",
        hub_name="fake_model",
        revision="a" * 40,
    )

    encoder = TimmVisionEncoder(config, device="cpu", compile_model=True)
    assert encoder.config is config

    assert encoder._compiled is False
    assert encoder._forward == model.forward_features


def test_hf_image_to_video_broadcasts_frames_without_copying():
    pixels = np.arange(2 * 3 * 3, dtype=np.uint8).reshape(2, 3, 3)
    image = Image.fromarray(pixels, mode="RGB")

    video = hf_image_to_video(image, frames=4)

    assert video.shape == (4, 3, 2, 3)
    assert video.dtype == torch.uint8
    assert video.stride(0) == 0
    assert video[0].data_ptr() == video[-1].data_ptr()
    expected = torch.from_numpy(pixels).permute(2, 0, 1)
    assert torch.equal(video[0], expected)
    assert torch.equal(video[-1], expected)


def test_torch_hub_image_preparation_uses_one_tchw_frame():
    pixels = np.arange(2 * 3 * 3, dtype=np.uint8).reshape(2, 3, 3)
    image = Image.fromarray(pixels, mode="RGB")

    video = hub_image_to_video(image)

    assert video.shape == (1, 3, 2, 3)
    assert video.dtype == torch.uint8
    assert torch.equal(video[0], torch.from_numpy(pixels).permute(2, 0, 1))


@pytest.mark.parametrize(
    "container",
    [
        lambda hidden: hidden,
        lambda hidden: (hidden, "auxiliary"),
        lambda hidden: [hidden, "auxiliary"],
        lambda hidden: SimpleNamespace(last_hidden_state=hidden),
    ],
    ids=["tensor", "tuple", "list", "model-output"],
)
def test_extract_hidden_accepts_supported_model_outputs(container):
    hidden = torch.randn(2, 3, 4)

    assert _extract_hidden(container(hidden)) is hidden


@pytest.mark.parametrize("output", [object(), (), [object()]])
def test_extract_hidden_rejects_outputs_without_a_hidden_tensor(output):
    with pytest.raises(TypeError, match="Cannot extract hidden tensor"):
        _extract_hidden(output)


def test_clean_state_dict_removes_checkpoint_wrapper_prefixes():
    encoder_weight = torch.randn(2, 2)
    encoder_bias = torch.randn(2)
    state = {
        "module.backbone.layer.weight": encoder_weight,
        "backbone.layer.bias": encoder_bias,
        "head.weight": torch.randn(2, 2),
    }

    cleaned = _clean_state_dict(state)

    assert set(cleaned) == {"layer.weight", "layer.bias", "head.weight"}
    assert cleaned["layer.weight"] is encoder_weight
    assert cleaned["layer.bias"] is encoder_bias
    assert cleaned["head.weight"] is state["head.weight"]
    assert set(state) == {
        "module.backbone.layer.weight",
        "backbone.layer.bias",
        "head.weight",
    }


class _RecordingImageProcessor:
    def __init__(self, pixel_values: torch.Tensor) -> None:
        self.pixel_values = pixel_values
        self.images = None

    def __call__(self, *, images, return_tensors):
        self.images = images
        assert return_tensors == "pt"
        return {"pixel_values": self.pixel_values}


@pytest.mark.parametrize("already_channels_last", [False, True])
def test_hf_vision_preprocess_returns_channels_last_without_unneeded_copy(
    already_channels_last,
):
    pixels = torch.randn(2, 3, 4, 5)
    if already_channels_last:
        pixels = pixels.contiguous(memory_format=torch.channels_last)
    images = [Image.new("RGB", (5, 4)), Image.new("RGB", (5, 4))]
    processor = _RecordingImageProcessor(pixels)
    encoder = HFVisionEncoder.__new__(HFVisionEncoder)
    encoder._dali = None
    encoder.processor = processor
    encoder.device = "cpu"
    encoder._model_device = torch.device("cpu")

    prepared = encoder.preprocess(images)

    assert processor.images is images
    assert prepared.is_contiguous(memory_format=torch.channels_last)
    assert torch.equal(prepared, pixels)
    assert (prepared is pixels) is already_channels_last


class _RecordingVisionModel(torch.nn.Module):
    def __init__(self, output: torch.Tensor, dtype: torch.dtype) -> None:
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.empty(0, dtype=dtype))
        self.output = output
        self.pixel_values = None

    def forward(self, *, pixel_values):
        self.pixel_values = pixel_values
        return SimpleNamespace(last_hidden_state=self.output)


@pytest.mark.parametrize(
    ("input_dtype", "same_input"),
    [(torch.float32, True), (torch.float64, False)],
    ids=["already-matching", "dtype-conversion"],
)
def test_hf_vision_encode_converts_only_when_required(input_dtype, same_input):
    output = torch.randn(2, 3, 4, dtype=torch.float16)
    model = _RecordingVisionModel(output, dtype=torch.float32)
    encoder = HFVisionEncoder.__new__(HFVisionEncoder)
    encoder.model = model
    encoder.device = "cpu"
    encoder._model_device = torch.device("cpu")
    encoder.dtype = torch.float32
    pixel_values = torch.randn(2, 3, 4, 5, dtype=input_dtype)

    encoded = encoder.encode_preprocessed(pixel_values)

    assert model.pixel_values.dtype == torch.float32
    assert (model.pixel_values is pixel_values) is same_input
    assert encoded is output
    assert encoded.device.type == "cpu"
    assert encoded.dtype == torch.float16


@pytest.mark.parametrize("output_dtype", [torch.float16, torch.float32])
def test_hf_vision_encode_guarantees_cpu_float16_output(output_dtype):
    output = torch.randn(2, 3, 4, dtype=output_dtype)
    model = _RecordingVisionModel(output, dtype=torch.float32)
    encoder = HFVisionEncoder.__new__(HFVisionEncoder)
    encoder.model = model
    encoder.device = "cpu"
    encoder._model_device = torch.device("cpu")
    encoder.dtype = torch.float32

    encoded = encoder.encode_preprocessed(torch.randn(2, 3, 4, 5))

    assert encoded.device.type == "cpu"
    assert encoded.dtype == torch.float16
    assert torch.equal(encoded, output.to(torch.float16))
    assert (encoded is output) is (output_dtype == torch.float16)


@pytest.mark.parametrize("pooling", ["cls", "mean"])
def test_hf_vision_output_pooling_normalizes_in_float32(pooling: str) -> None:
    hidden = torch.arange(2 * 3 * 4, dtype=torch.float16).reshape(2, 3, 4) + 1

    actual = _extract_vision_output(
        {"last_hidden_state": hidden},
        "last_hidden_state",
        pooling=pooling,
        normalize=True,
    )
    selected = hidden[:, :1] if pooling == "cls" else hidden.mean(dim=1, keepdim=True)
    expected = torch.nn.functional.normalize(selected.float(), dim=-1)

    assert actual.dtype == torch.float32
    torch.testing.assert_close(actual, expected)


def test_hf_vision_output_rejects_unknown_pooling() -> None:
    with pytest.raises(ValueError, match="Unknown vision pooling mode"):
        _extract_vision_output(
            torch.ones(1, 2, 3),
            "last_hidden_state",
            pooling="invalid",
            normalize=False,
        )


def test_remote_config_loader_repairs_integral_n_inner_and_forwards_load_options(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    import transformers
    from transformers import dynamic_module_utils

    captured: dict[str, object] = {}
    config_fetches: list[tuple[tuple[object, ...], dict[str, object]]] = []
    class_fetches: list[tuple[tuple[object, ...], dict[str, object]]] = []

    class Config:
        @classmethod
        def from_dict(cls, values):
            captured.update(values)
            return SimpleNamespace(name_or_path=None)

    def get_config_dict(*args, **kwargs):
        config_fetches.append((args, kwargs))
        return (
            {
                "auto_map": {
                    "AutoConfig": "owner/config-code--configuration.CustomConfig"
                },
                "n_inner": 2048.0,
            },
            {},
        )

    def get_config_class(*args, **kwargs):
        class_fetches.append((args, kwargs))
        return Config

    monkeypatch.setattr(
        transformers.PreTrainedConfig,
        "get_config_dict",
        get_config_dict,
    )
    monkeypatch.setattr(
        dynamic_module_utils,
        "get_class_from_dynamic_module",
        get_config_class,
    )
    cache_dir = tmp_path / "hf-cache"

    config = _load_auto_config(
        "owner/model",
        "a" * 40,
        trust_remote_code=True,
        code_revision="b" * 40,
        cache_dir=cache_dir,
        force_download=True,
        local_files_only=True,
        token="secret-token",
    )

    shared = {
        "cache_dir": cache_dir,
        "force_download": True,
        "local_files_only": True,
        "token": "secret-token",
    }
    assert config_fetches == [(("owner/model",), {"revision": "a" * 40, **shared})]
    assert class_fetches == [
        (
            (
                "owner/config-code--configuration.CustomConfig",
                "owner/model",
            ),
            {
                "revision": "a" * 40,
                "code_revision": "b" * 40,
                **shared,
            },
        )
    ]
    assert captured["n_inner"] == 2048
    assert isinstance(captured["n_inner"], int)
    assert config.name_or_path == "owner/model"


def test_vision_model_class_forwards_shared_load_options(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    import transformers

    import vision_embeddings.encoders.hf_vision as hf_vision

    config_calls: list[tuple[object, ...]] = []
    model_calls: list[tuple[tuple[object, ...], dict[str, object]]] = []
    expected_model = object()

    def load_config(*args):
        config_calls.append(args)
        return SimpleNamespace(model_type="dinov2")

    def load_model(*args, **kwargs):
        model_calls.append((args, kwargs))
        return expected_model

    monkeypatch.setattr(hf_vision, "_load_auto_config", load_config)
    monkeypatch.setattr(transformers.Dinov2Model, "from_pretrained", load_model)
    cache_dir = tmp_path / "hf-cache"

    model = _load_vision_model(
        "owner/model",
        torch.float16,
        "a" * 40,
        trust_remote_code=False,
        code_revision="b" * 40,
        cache_dir=cache_dir,
        force_download=True,
        local_files_only=True,
        token="secret-token",
    )

    assert model is expected_model
    assert config_calls == [
        (
            "owner/model",
            "a" * 40,
            False,
            "b" * 40,
            cache_dir,
            True,
            True,
            "secret-token",
        )
    ]
    assert model_calls == [
        (
            ("owner/model",),
            {
                "revision": "a" * 40,
                "dtype": torch.float16,
                "cache_dir": cache_dir,
                "force_download": True,
                "local_files_only": True,
                "token": "secret-token",
            },
        )
    ]


def test_manual_custom_loader_forwards_options_to_both_weight_fallbacks(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    import huggingface_hub
    import safetensors.torch
    import transformers

    captured: dict[str, object] = {}
    download_calls: list[tuple[tuple[object, ...], dict[str, object]]] = []

    class Model:
        def load_state_dict(self, state_dict, *, strict):
            assert state_dict == {}
            assert strict is False
            return SimpleNamespace(missing_keys=[], unexpected_keys=[])

        def to(self, *, dtype):
            assert dtype is torch.float16
            return self

    def from_config(config, **kwargs):
        captured.update(kwargs)
        return Model()

    def download(*args, **kwargs):
        download_calls.append((args, kwargs))
        return str(args[1])

    monkeypatch.setattr(transformers.AutoModel, "from_config", from_config)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    monkeypatch.setattr(
        safetensors.torch,
        "load_file",
        lambda path: (_ for _ in ()).throw(OSError("invalid safetensors")),
    )
    monkeypatch.setattr(torch, "load", lambda *args, **kwargs: {})
    cache_dir = tmp_path / "hf-cache"

    model = _load_custom_model_manual(
        "owner/model",
        torch.float16,
        "a" * 40,
        trust_remote_code=True,
        code_revision="b" * 40,
        config=SimpleNamespace(),
        cache_dir=cache_dir,
        force_download=True,
        local_files_only=True,
        token="secret-token",
    )

    shared = {
        "revision": "a" * 40,
        "cache_dir": cache_dir,
        "force_download": True,
        "local_files_only": True,
        "token": "secret-token",
    }
    assert isinstance(model, Model)
    assert captured == {
        "trust_remote_code": True,
        "code_revision": "b" * 40,
        "dtype": torch.float16,
    }
    assert download_calls == [
        (("owner/model", "model.safetensors"), shared),
        (("owner/model", "pytorch_model.bin"), shared),
    ]


class _RecordingVideoProcessor:
    model_input_names = ("pixel_values_videos",)

    def __init__(self) -> None:
        self.videos = None
        self.result = {"pixel_values_videos": torch.randn(2, 3)}

    def __call__(self, videos, *, return_tensors):
        self.videos = videos
        assert return_tensors == "pt"
        return self.result


@pytest.mark.parametrize(
    ("constructor_kwargs", "expected_load_options"),
    [
        (
            {},
            {
                "cache_dir": None,
                "force_download": False,
                "local_files_only": False,
                "token": None,
            },
        ),
        (
            {
                "cache_dir": "video-cache",
                "force_download": True,
                "local_files_only": True,
                "token": "hf_token",
            },
            {
                "cache_dir": "video-cache",
                "force_download": True,
                "local_files_only": True,
                "token": "hf_token",
            },
        ),
    ],
)
def test_hf_video_loader_forwards_code_revision_and_load_options(
    monkeypatch: pytest.MonkeyPatch,
    constructor_kwargs: dict[str, object],
    expected_load_options: dict[str, object],
) -> None:
    import transformers

    captured: list[dict[str, object]] = []

    class Model:
        def to(self, device):
            return self

        def eval(self):
            return self

    monkeypatch.setattr(
        transformers.AutoVideoProcessor,
        "from_pretrained",
        lambda *args, **kwargs: captured.append(kwargs) or SimpleNamespace(),
    )
    monkeypatch.setattr(
        transformers.AutoModel,
        "from_pretrained",
        lambda *args, **kwargs: captured.append(kwargs) or Model(),
    )
    monkeypatch.setattr(HFVideoEncoder, "_warmup", lambda *args: None)
    config = EncoderConfig(
        model_id="owner/video-model",
        embed_dim=4,
        num_tokens=5,
        resolution=16,
        loader="hf_video",
        revision="a" * 40,
        trust_remote_code=True,
        code_revision="b" * 40,
    )

    encoder = HFVideoEncoder(
        config,
        device="cpu",
        compile_model=False,
        **constructor_kwargs,
    )

    assert len(captured) == 2
    assert all(call["code_revision"] == "b" * 40 for call in captured)
    assert all(
        {name: call[name] for name in expected_load_options} == expected_load_options
        for call in captured
    )
    assert encoder.config is config


def test_hf_video_preprocess_keeps_safe_cpu_processor_outputs():
    images = [Image.new("RGB", (3, 2), color=(index, 2, 3)) for index in range(2)]
    processor = _RecordingVideoProcessor()
    encoder = HFVideoEncoder.__new__(HFVideoEncoder)
    encoder.processor = processor
    encoder.device = "cpu"
    encoder._device = torch.device("cpu")
    encoder._frames = 3

    prepared = encoder.preprocess(images)

    assert prepared is processor.result
    assert len(processor.videos) == len(images)
    assert all(video.shape == (1, 3, 2, 3) for video in processor.videos)


class _RecordingVideoModel:
    def __init__(self, output: torch.Tensor) -> None:
        self.output = output
        self.inputs = None

    def get_vision_features(self, **inputs):
        self.inputs = inputs
        return self.output


@pytest.mark.parametrize(
    ("input_dtype", "shares_input_storage"),
    [(torch.float32, True), (torch.float64, False)],
    ids=["already-matching", "dtype-conversion"],
)
def test_hf_video_encode_expands_only_the_temporal_view(
    input_dtype,
    shares_input_storage,
):
    video = torch.randn(2, 1, 3, 2, 2, dtype=input_dtype)
    attention_mask = torch.ones(2, 1, dtype=torch.int64)
    output = torch.randn(2, 5, 4, dtype=torch.float16)
    model = _RecordingVideoModel(output)
    encoder = HFVideoEncoder.__new__(HFVideoEncoder)
    encoder._device = torch.device("cpu")
    encoder._dtype = torch.float32
    encoder._frames = 4
    encoder.processor = _RecordingVideoProcessor()
    encoder.model = model

    encoded = encoder.encode_preprocessed(
        {"pixel_values_videos": video, "attention_mask": attention_mask}
    )

    expanded = model.inputs["pixel_values_videos"]
    assert expanded.shape == (2, 4, 3, 2, 2)
    assert expanded.dtype == torch.float32
    assert expanded.stride(1) == 0
    assert (expanded.data_ptr() == video.data_ptr()) is shares_input_storage
    materialized = video.to(torch.float32).repeat(1, 4, 1, 1, 1)
    assert torch.equal(expanded, materialized)
    assert model.inputs["attention_mask"] is attention_mask
    assert encoded is output
    assert encoded.device.type == "cpu"
    assert encoded.dtype == torch.float16


class _HubProcessor:
    def __init__(self, kind: str, processed: torch.Tensor) -> None:
        self.kind = kind
        self.processed = processed

    def __call__(self, video):
        assert video.shape == (1, 3, 2, 2)
        if self.kind == "tensor":
            return self.processed
        if self.kind == "tuple":
            return (self.processed, "auxiliary")
        return self.processed.numpy()


@pytest.mark.parametrize("processor_result", ["tensor", "tuple", "array"])
def test_torch_hub_preprocess_safely_normalizes_processor_outputs(processor_result):
    processed = torch.arange(3 * 1 * 2 * 2, dtype=torch.float32).reshape(3, 1, 2, 2)
    encoder = TorchHubEncoder.__new__(TorchHubEncoder)
    encoder._frames = 2
    encoder.device = "cpu"
    encoder._device_type = "cpu"
    encoder._hub_processor = _HubProcessor(processor_result, processed)
    images = [Image.new("RGB", (2, 2)), Image.new("RGB", (2, 2))]

    batch = encoder.preprocess(images)

    assert batch.shape == (2, 3, 1, 2, 2)
    assert batch.dtype == processed.dtype
    assert torch.equal(batch[0], processed)
    assert torch.equal(batch[1], processed)


def test_torch_hub_encode_expands_singleton_time_on_device() -> None:
    class RecordingModel:
        def __call__(self, batch):
            self.batch = batch
            return torch.ones(batch.shape[0], 3, 4)

    batch = torch.arange(2 * 3 * 1 * 2 * 2, dtype=torch.float32).reshape(2, 3, 1, 2, 2)
    encoder = TorchHubEncoder.__new__(TorchHubEncoder)
    encoder.device = "cpu"
    encoder._device_type = "cpu"
    encoder._input_dtype = torch.float32
    encoder._frames = 4
    encoder.model = RecordingModel()

    encoded = encoder.encode_preprocessed(batch)

    expanded = encoder.model.batch
    assert expanded.shape == (2, 3, 4, 2, 2)
    assert expanded.stride(2) == 0
    assert torch.equal(expanded, batch.repeat(1, 1, 4, 1, 1))
    assert encoded.device.type == "cpu"
    assert encoded.dtype == torch.float16


def _distinct_video(*red_values: int) -> VideoFrames:
    return VideoFrames(
        [Image.new("RGB", (2, 2), color=(red, 2, 3)) for red in red_values]
    )


class _PassthroughHFVideoProcessor:
    model_input_names = ("pixel_values_videos",)

    def __init__(self) -> None:
        self.videos = None

    def __call__(self, videos, *, return_tensors):
        self.videos = videos
        assert return_tensors == "pt"
        return {"pixel_values_videos": torch.stack(videos)}


def test_hf_video_uses_every_sampled_frame_in_order_as_tchw():
    clip = _distinct_video(3, 17, 41)
    processor = _PassthroughHFVideoProcessor()
    output = torch.ones(1, 5, 4, dtype=torch.float16)
    model = _RecordingVideoModel(output)
    encoder = HFVideoEncoder.__new__(HFVideoEncoder)
    encoder._device = torch.device("cpu")
    encoder._dtype = torch.float32
    encoder._frames = 3
    encoder.processor = processor
    encoder.model = model

    try:
        encoded = encoder.encode_batch([clip])
    finally:
        clip.close()

    received = processor.videos[0]
    assert received.shape == (3, 3, 2, 2)
    assert received.dtype == torch.uint8
    assert torch.equal(
        received[:, 0, 0, 0],
        torch.tensor([3, 17, 41], dtype=torch.uint8),
    )
    model_video = model.inputs["pixel_values_videos"]
    assert model_video.shape == (1, 3, 3, 2, 2)
    assert torch.equal(
        model_video[0, :, 0, 0, 0],
        torch.tensor([3, 17, 41], dtype=torch.float32),
    )
    assert encoded is output


class _RecordingTemporalHubProcessor:
    def __init__(self) -> None:
        self.videos = []

    def __call__(self, video):
        self.videos.append(video.clone())
        return video.permute(1, 0, 2, 3).to(torch.float32)


def test_torch_hub_uses_every_sampled_frame_in_order_as_tchw_and_bcthw():
    class RecordingModel:
        def __call__(self, batch):
            self.batch = batch
            return torch.ones(batch.shape[0], 3, 4)

    clip = _distinct_video(5, 23, 61)
    processor = _RecordingTemporalHubProcessor()
    encoder = TorchHubEncoder.__new__(TorchHubEncoder)
    encoder.device = "cpu"
    encoder._device_type = "cpu"
    encoder._input_dtype = torch.float32
    encoder._frames = 3
    encoder._hub_processor = processor
    encoder.model = RecordingModel()

    try:
        encoded = encoder.encode_batch([clip])
    finally:
        clip.close()

    received = processor.videos[0]
    assert received.shape == (3, 3, 2, 2)
    assert received.dtype == torch.uint8
    assert torch.equal(
        received[:, 0, 0, 0],
        torch.tensor([5, 23, 61], dtype=torch.uint8),
    )
    assert encoder.model.batch.shape == (1, 3, 3, 2, 2)
    assert torch.equal(
        encoder.model.batch[0, 0, :, 0, 0],
        torch.tensor([5, 23, 61], dtype=torch.float32),
    )
    assert encoded.dtype == torch.float16


@pytest.mark.parametrize("encoder_kind", ["hf-video", "torch-hub"])
def test_video_preprocessors_reject_mixed_temporal_sizes(encoder_kind):
    clip = _distinct_video(7, 19)
    image = Image.new("RGB", (2, 2))
    if encoder_kind == "hf-video":
        encoder = HFVideoEncoder.__new__(HFVideoEncoder)
        encoder._device = torch.device("cpu")
        encoder.processor = _PassthroughHFVideoProcessor()
    else:
        encoder = TorchHubEncoder.__new__(TorchHubEncoder)
        encoder._device_type = "cpu"
        encoder._hub_processor = _RecordingTemporalHubProcessor()

    try:
        with pytest.raises(ValueError, match="incompatible temporal sizes"):
            encoder.preprocess([image, clip])
    finally:
        image.close()
        clip.close()


def test_hf_vision_rejects_sampled_video_clips():
    clip = _distinct_video(11, 29)
    encoder = HFVisionEncoder.__new__(HFVisionEncoder)

    try:
        with pytest.raises(
            TypeError,
            match="HFVisionEncoder accepts still images only.*VideoFrames",
        ):
            encoder.encode_batch([clip])
    finally:
        clip.close()


def test_qwen_patch_buckets_separate_spatial_grids_with_equal_total_patches():
    patches = torch.arange(72, dtype=torch.float32).reshape(12, 6)
    grids = torch.tensor([[1, 2, 2], [2, 1, 2], [1, 2, 2]])

    groups = _bucket_patches(patches, grids, torch.device("cpu"))

    assert [
        (group.attention_seqlen, group.sample_lengths, group.indices)
        for group in groups
    ] == [
        (4, [4, 4], [0, 2]),
        (2, [4], [1]),
    ]
    assert torch.equal(
        groups[0].pixel_values,
        torch.cat((patches[:4], patches[8:])),
    )
    assert torch.equal(groups[0].grid_thw, grids[[0, 2]])
    assert torch.equal(groups[1].pixel_values, patches[4:8])


def test_qwen_uniform_sdpa_matches_temporal_frame_segments():
    from transformers.models.qwen3_5.modeling_qwen3_5 import (
        Qwen3_5VisionAttention,
    )

    torch.manual_seed(7)
    config = SimpleNamespace(
        hidden_size=8,
        num_heads=2,
        _attn_implementation="sdpa",
    )
    inner = Qwen3_5VisionAttention(config).eval()
    optimized = _UniformSDPAAttention(inner).eval()
    hidden = torch.randn(6, 8)
    cu_seqlens = torch.tensor([0, 3, 6], dtype=torch.int32)
    position_embeddings = (
        torch.randn(6, 4).cos(),
        torch.randn(6, 4).sin(),
    )

    expected = inner(
        hidden,
        cu_seqlens=cu_seqlens,
        position_embeddings=position_embeddings,
    )
    actual = optimized(
        hidden,
        cu_seqlens=cu_seqlens,
        position_embeddings=position_embeddings,
        uniform_seqlen=3,
    )

    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
