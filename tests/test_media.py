from __future__ import annotations

from io import BytesIO
from pathlib import Path

import av
import pytest
from PIL import Image, features

import vision_embeddings.media as media_module
from vision_embeddings.media import VideoFrames, prepare_media


def _image_bytes(format_name: str) -> bytes:
    image = Image.new("RGBA", (7, 5), (180, 60, 25, 128))
    output = BytesIO()
    save_image = image
    if format_name in {"JPEG", "GIF"}:
        save_image = image.convert("RGB")
    try:
        save_image.save(output, format=format_name)
    except OSError as exc:
        pytest.skip(f"Pillow {format_name} support is unavailable: {exc}")
    finally:
        if save_image is not image:
            save_image.close()
        image.close()
    return output.getvalue()


def _encode_video(path: Path, format_name: str, codec: str, levels: list[int]) -> bytes:
    try:
        with av.open(str(path), mode="w", format=format_name) as container:
            stream = container.add_stream(codec, rate=12)
            stream.width = 16
            stream.height = 16
            stream.pix_fmt = "yuv420p"
            for level in levels:
                image = Image.new("RGB", (16, 16), (level, level, level))
                try:
                    frame = av.VideoFrame.from_image(image)
                    for packet in stream.encode(frame):
                        container.mux(packet)
                finally:
                    image.close()
            for packet in stream.encode():
                container.mux(packet)
    except (av.error.FFmpegError, ValueError) as exc:
        pytest.skip(f"{codec} encoder for {format_name} is unavailable: {exc}")
    return path.read_bytes()


def _zero_video_frame_container(path: Path) -> bytes:
    try:
        with av.open(str(path), mode="w", format="wav") as container:
            stream = container.add_stream("pcm_s16le", rate=8_000)
            frame = av.AudioFrame(format="s16", layout="mono", samples=800)
            frame.sample_rate = 8_000
            frame.planes[0].update(bytes(frame.planes[0].buffer_size))
            for packet in stream.encode(frame):
                container.mux(packet)
            for packet in stream.encode():
                container.mux(packet)
    except (av.error.FFmpegError, ValueError) as exc:
        pytest.skip(f"audio-only container cannot be encoded locally: {exc}")
    return path.read_bytes()


def _levels(video: VideoFrames) -> list[int]:
    return [frame.getpixel((0, 0))[0] for frame in video.frames]


@pytest.mark.parametrize("format_name", ["JPEG", "PNG", "WEBP", "GIF"])
def test_prepare_image_decodes_common_formats_from_bytes(format_name):
    if format_name == "WEBP" and not features.check("webp"):
        pytest.skip("Pillow WEBP support is unavailable")

    prepared = prepare_media(_image_bytes(format_name), "image", target_frames=8)

    assert isinstance(prepared, Image.Image)
    try:
        assert prepared.mode == "RGB"
        assert prepared.size == (7, 5)
        prepared.load()
    finally:
        prepared.close()


def test_prepare_image_supports_paths_and_path_or_bytes_mappings(tmp_path):
    data = _image_bytes("PNG")
    path = tmp_path / "sample.png"
    path.write_bytes(data)

    values = [
        path,
        str(path),
        {"path": path},
        {"bytes": data},
        {"path": path, "bytes": data},
    ]
    prepared = [prepare_media(value, "image", target_frames=1) for value in values]

    assert all(isinstance(image, Image.Image) for image in prepared)
    try:
        assert [image.mode for image in prepared] == ["RGB"] * len(values)
        assert [image.size for image in prepared] == [(7, 5)] * len(values)
    finally:
        for image in prepared:
            image.close()


def test_prepare_image_preserves_rgb_pil_identity_and_converts_other_modes():
    rgb = Image.new("RGB", (3, 2), "red")
    grayscale = Image.new("L", (3, 2), 81)

    same = prepare_media(rgb, "image", target_frames=1)
    converted = prepare_media(grayscale, "image", target_frames=1)

    assert same is rgb
    assert isinstance(converted, Image.Image)
    assert converted.mode == "RGB"
    assert converted.getpixel((0, 0)) == (81, 81, 81)
    converted.close()
    grayscale.close()
    rgb.close()


@pytest.mark.parametrize(
    "value",
    [None, b"not an image", {"bytes": b"broken"}, {}, "definitely-missing.png"],
)
def test_prepare_image_rejects_missing_and_corrupt_inputs(value):
    assert prepare_media(value, "image", target_frames=1) is None


def test_direct_long_video_uniformly_samples_full_duration_in_order():
    source = [Image.new("L", (2, 2), level) for level in range(0, 90, 10)]
    try:
        prepared = prepare_media(source, "video", target_frames=4)
    finally:
        for frame in source:
            frame.close()

    assert isinstance(prepared, VideoFrames)
    try:
        assert len(prepared) == 4
        assert _levels(prepared) == [0, 30, 50, 80]
        assert all(frame.mode == "RGB" for frame in prepared)
    finally:
        prepared.close()


def test_direct_short_video_repeats_nearest_frames_as_independent_images():
    source = [
        Image.new("RGB", (2, 2), (10, 0, 0)),
        Image.new("RGB", (2, 2), (90, 0, 0)),
    ]
    try:
        prepared = prepare_media(source, "video", target_frames=5)
    finally:
        for frame in source:
            frame.close()

    assert isinstance(prepared, VideoFrames)
    try:
        assert _levels(prepared) == [10, 10, 90, 90, 90]
        assert len({id(frame) for frame in prepared}) == 5
    finally:
        prepared.close()


@pytest.mark.parametrize(
    ("format_name", "codec", "suffix"),
    [("mp4", "mpeg4", ".mp4"), ("webm", "libvpx", ".webm")],
)
def test_encoded_video_decodes_from_path_and_memory(
    tmp_path, format_name, codec, suffix
):
    levels = [16, 48, 80, 112, 144, 176, 208]
    path = tmp_path / f"clip{suffix}"
    data = _encode_video(path, format_name, codec, levels)

    values = [path, data, BytesIO(data), {"path": path}, {"bytes": data}]
    prepared_values = [
        prepare_media(value, "video", target_frames=4) for value in values
    ]

    assert all(isinstance(video, VideoFrames) for video in prepared_values)
    try:
        for video in prepared_values:
            assert len(video) == 4
            assert all(frame.mode == "RGB" for frame in video)
            assert all(frame.size == (16, 16) for frame in video)
            sampled = _levels(video)
            assert sampled == sorted(sampled)
            assert sampled[0] < 35
            assert sampled[-1] > 185
    finally:
        for video in prepared_values:
            video.close()


def test_hf_dataset_image_uri_downloads_the_pinned_file(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import huggingface_hub

    path = tmp_path / "image.png"
    Image.new("RGB", (12, 12), color=(17, 23, 31)).save(path)
    calls: list[tuple[str, str, str, str]] = []

    def download(repo_id, filename, *, repo_type, revision):
        calls.append((repo_id, filename, repo_type, revision))
        return str(path)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    prepared = prepare_media(
        {
            "path": (
                "hf://datasets/owner/images@"
                "0123456789abcdef0123456789abcdef01234567/files/sample.png"
            ),
            "bytes": None,
        },
        "image",
        target_frames=1,
    )

    assert isinstance(prepared, Image.Image)
    try:
        assert prepared.getpixel((0, 0)) == (17, 23, 31)
        assert calls == [
            (
                "owner/images",
                "files/sample.png",
                "dataset",
                "0123456789abcdef0123456789abcdef01234567",
            )
        ]
    finally:
        prepared.close()


def test_hf_dataset_uri_rejects_mutable_revision() -> None:
    with pytest.raises(
        media_module.MediaMaterializationError,
        match="immutable 40-hex",
    ):
        media_module._resolve_hf_dataset_uri(
            "hf://datasets/owner/images@main/files/sample.png"
        )


def test_hf_dataset_video_uri_downloads_the_pinned_file(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import huggingface_hub

    path = tmp_path / "clip.mp4"
    _encode_video(path, "mp4", "mpeg4", [20, 80, 140, 200])
    calls: list[tuple[str, str, str, str]] = []

    def download(repo_id, filename, *, repo_type, revision):
        calls.append((repo_id, filename, repo_type, revision))
        return str(path)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    prepared = prepare_media(
        {
            "path": (
                "hf://datasets/owner/videos@"
                "0123456789abcdef0123456789abcdef01234567/clips/sample.mp4"
            ),
            "bytes": None,
        },
        "video",
        target_frames=3,
    )

    assert isinstance(prepared, VideoFrames)
    try:
        assert len(prepared) == 3
        assert calls == [
            (
                "owner/videos",
                "clips/sample.mp4",
                "dataset",
                "0123456789abcdef0123456789abcdef01234567",
            )
        ]
    finally:
        prepared.close()


def test_hf_dataset_video_download_failure_aborts_the_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import huggingface_hub

    def fail(*args, **kwargs):
        raise OSError("network unavailable")

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fail)

    with pytest.raises(
        media_module.MediaMaterializationError,
        match="Could not materialize pinned dataset media",
    ):
        prepare_media(
            {
                "path": (
                    "hf://datasets/owner/videos@"
                    "0123456789abcdef0123456789abcdef01234567/clips/sample.mp4"
                ),
                "bytes": None,
            },
            "video",
            target_frames=3,
        )


def test_file_like_video_is_not_closed_or_repositioned(tmp_path):
    path = tmp_path / "clip.mp4"
    data = _encode_video(path, "mp4", "mpeg4", [20, 80, 140, 200])
    stream = BytesIO(data)
    stream.seek(3)

    prepared = prepare_media(stream, "video", target_frames=2)

    assert isinstance(prepared, VideoFrames)
    assert not stream.closed
    assert stream.tell() == 3
    prepared.close()
    stream.close()


def test_decoded_frames_survive_decoder_and_container_closure(tmp_path):
    path = tmp_path / "owned.mp4"
    _encode_video(path, "mp4", "mpeg4", [20, 100, 180])

    prepared = prepare_media(path, "video", target_frames=5)

    assert isinstance(prepared, VideoFrames)
    try:
        assert len(prepared) == 5
        assert _levels(prepared)[0] < _levels(prepared)[-1]
    finally:
        prepared.close()


def test_known_frame_count_video_opens_container_once(
    monkeypatch,
    tmp_path,
):
    path = tmp_path / "single-open.mp4"
    _encode_video(path, "mp4", "mpeg4", [20, 100, 180])
    original = media_module._open_video
    opened = 0

    def count_open(source):
        nonlocal opened
        opened += 1
        return original(source)

    monkeypatch.setattr(media_module, "_open_video", count_open)
    prepared = prepare_media(path, "video", target_frames=5)

    assert isinstance(prepared, VideoFrames)
    prepared.close()
    assert opened == 1


def test_video_rejects_corrupt_missing_empty_and_invalid_target(tmp_path):
    corrupt = tmp_path / "corrupt.mp4"
    corrupt.write_bytes(b"not a media container")
    missing = tmp_path / "missing.mp4"
    zero_frame_data = _zero_video_frame_container(tmp_path / "audio-only.wav")

    assert prepare_media(corrupt, "video", target_frames=4) is None
    assert prepare_media(missing, "video", target_frames=4) is None
    assert prepare_media(b"broken", "video", target_frames=4) is None
    assert prepare_media(zero_frame_data, "video", target_frames=4) is None
    assert prepare_media([], "video", target_frames=4) is None
    frame = Image.new("RGB", (1, 1))
    try:
        assert prepare_media([frame], "video", target_frames=0) is None
    finally:
        frame.close()


def test_video_frames_cleanup_is_idempotent():
    owned = [Image.new("RGB", (2, 2), "red"), Image.new("RGB", (2, 2), "blue")]
    video = VideoFrames(owned)

    video.close()
    video.close()

    assert video.closed
    assert len(video) == 0
    assert video.frames == []
    for image in owned:
        with pytest.raises(ValueError):
            image.getpixel((0, 0))


def test_nvdec_failure_falls_back_to_pyav(monkeypatch, tmp_path):
    path = tmp_path / "fallback.mp4"
    _encode_video(path, "mp4", "mpeg4", [20, 100, 180])

    def fail_nvdec(source, target_frames, gpu_id):
        raise RuntimeError("unsupported codec")

    monkeypatch.setattr(
        media_module,
        "_decode_sampled_video_nvdec",
        fail_nvdec,
    )
    prepared = prepare_media(
        path,
        "video",
        target_frames=5,
        video_backend="nvdec",
    )

    assert isinstance(prepared, VideoFrames)
    try:
        assert prepared._as_tensor().device.type == "cpu"
    finally:
        prepared.close()


def test_inline_video_bytes_bypass_nvdec(monkeypatch, tmp_path):
    data = _encode_video(
        tmp_path / "inline.mp4",
        "mp4",
        "mpeg4",
        [20, 100, 180],
    )

    def reject_nvdec(source, target_frames, gpu_id):
        raise AssertionError("NVDEC must not receive inline bytes")

    monkeypatch.setattr(
        media_module,
        "_decode_sampled_video_nvdec",
        reject_nvdec,
    )
    prepared = prepare_media(
        data,
        "video",
        target_frames=5,
        video_backend="nvdec",
    )

    assert isinstance(prepared, VideoFrames)
    prepared.close()


def test_nvdec_routes_decode_to_requested_gpu(monkeypatch):
    prepared = VideoFrames([Image.new("RGB", (2, 2), "red")])
    calls = []

    def decode(source, target_frames, gpu_id):
        calls.append((source, target_frames, gpu_id))
        return prepared

    monkeypatch.setattr(media_module, "_decode_sampled_video_nvdec", decode)

    assert (
        prepare_media(
            "clip.mp4",
            "video",
            target_frames=5,
            video_backend="nvdec",
            video_device=3,
        )
        is prepared
    )
    assert calls == [("clip.mp4", 5, 3)]
    prepared.close()


def test_unknown_video_backend_is_rejected():
    with pytest.raises(ValueError, match="Unknown video backend"):
        prepare_media(None, "video", 1, video_backend="unknown")


def test_unknown_media_type_is_rejected():
    image = Image.new("RGB", (1, 1))
    try:
        assert prepare_media(image, "audio", target_frames=1) is None
    finally:
        image.close()
