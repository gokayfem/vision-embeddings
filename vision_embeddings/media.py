"""Image preparation and uniformly sampled video decoding."""

from __future__ import annotations

import logging
import os
import re
from collections.abc import Mapping, Sequence
from io import BytesIO
from threading import local
from typing import Any, BinaryIO, TypeAlias

import av
import numpy as np
import torch
from PIL import Image

logger = logging.getLogger(__name__)
_nvdec_state = local()


class MediaMaterializationError(RuntimeError):
    """A remote media file could not be materialized locally."""


class VideoFrames(Sequence[Image.Image]):
    """Own sampled RGB video pixels, materializing PIL frames only on demand."""

    def __init__(
        self,
        frames: list[Image.Image] | None = None,
        *,
        tensor: torch.Tensor | None = None,
    ) -> None:
        if (frames is None) == (tensor is None):
            raise ValueError("VideoFrames requires exactly one pixel storage")
        if frames is not None and any(
            not isinstance(frame, Image.Image) or frame.mode != "RGB"
            for frame in frames
        ):
            raise ValueError("VideoFrames requires RGB PIL images")
        if tensor is not None and (
            tensor.dtype != torch.uint8 or tensor.ndim != 4 or tensor.shape[1] != 3
        ):
            raise ValueError("VideoFrames tensor must be uint8 TCHW RGB")
        self._frames = frames
        self._tensor = tensor
        self._closed = False

    @property
    def frames(self) -> list[Image.Image]:
        if self._frames is None:
            if self._tensor is None:
                return []
            tensor = self._tensor.cpu()
            self._frames = [
                Image.fromarray(
                    frame.permute(1, 2, 0).contiguous().numpy(),
                    mode="RGB",
                )
                for frame in tensor
            ]
            self._tensor = None
        return self._frames

    def _as_tensor(self) -> torch.Tensor:
        """Return an owned TCHW uint8 tensor without copying tensor-native clips."""
        if self._closed:
            raise ValueError("Cannot read a closed VideoFrames clip")
        if self._tensor is None:
            array = np.stack(
                [np.asarray(frame, dtype=np.uint8) for frame in self.frames],
                axis=0,
            )
            self._tensor = torch.from_numpy(array).permute(0, 3, 1, 2)
        return self._tensor

    @property
    def closed(self) -> bool:
        return self._closed

    def __len__(self) -> int:
        if self._closed:
            return 0
        return len(self._frames) if self._frames is not None else self._tensor.shape[0]

    def __getitem__(self, index: int | slice) -> Image.Image | list[Image.Image]:
        return self.frames[index]

    def close(self) -> None:
        """Release owned tensor/PIL pixels; repeated calls are harmless."""
        if self._closed:
            return
        self._closed = True
        if self._frames is not None:
            for frame in self._frames:
                try:
                    frame.close()
                except Exception:
                    pass
        self._frames = []
        self._tensor = None

    def __enter__(self) -> VideoFrames:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


MediaInput: TypeAlias = Image.Image | VideoFrames


def _mapping_value(value: Mapping[str, Any]) -> Any:
    data = value.get("bytes")
    if data is not None:
        return data
    return value.get("path")


def _owned_rgb(image: Image.Image) -> Image.Image:
    """Return a loaded RGB image independent of ``image``."""
    image.load()
    if image.mode == "RGB":
        return image.copy()
    return image.convert("RGB")


def _take_loaded_rgb(image: Image.Image) -> Image.Image:
    """Return an RGB image while taking ownership of an opened image."""
    image.load()
    return image if image.mode == "RGB" else image.convert("RGB")


def _prepare_image(value: Any) -> Image.Image | None:
    if isinstance(value, Mapping):
        value = _mapping_value(value)
    if value is None:
        return None

    if isinstance(value, Image.Image):
        try:
            value.load()
            if value.width <= 0 or value.height <= 0:
                return None
            # Preserve the existing no-copy behavior for already-RGB PIL inputs.
            return value if value.mode == "RGB" else value.convert("RGB")
        except Exception:
            return None

    source: Any
    owned_source: BytesIO | None = None
    if isinstance(value, (bytes, bytearray, memoryview)):
        owned_source = BytesIO(value)
        source = owned_source
    elif isinstance(value, (str, os.PathLike)):
        source = _resolve_hf_dataset_uri(os.fspath(value))
    else:
        return None

    image: Image.Image | None = None
    try:
        image = Image.open(source)
        if image.width <= 0 or image.height <= 0:
            image.close()
            return None
        rgb = _take_loaded_rgb(image)
        if rgb is not image:
            image.close()
        return rgb
    except (OSError, ValueError, TypeError):
        if image is not None:
            image.close()
        return None
    finally:
        if owned_source is not None:
            owned_source.close()


def _sample_indices(frame_count: int, target_frames: int) -> list[int]:
    if frame_count <= 0 or target_frames <= 0:
        return []
    if target_frames == 1:
        return [0]

    # Round half-way positions toward the later frame. Integer arithmetic keeps
    # the result deterministic and avoids a NumPy dependency in the decode path.
    denominator = target_frames - 1
    span = frame_count - 1
    return [
        (2 * sample * span + denominator) // (2 * denominator)
        for sample in range(target_frames)
    ]


def _frame_to_owned_rgb(frame: Any) -> Image.Image:
    if isinstance(frame, Image.Image):
        return _owned_rgb(frame)
    if isinstance(frame, av.VideoFrame):
        image = frame.to_image()
        try:
            image.load()
            if image.mode == "RGB":
                return image
            converted = image.convert("RGB")
        except Exception:
            image.close()
            raise
        image.close()
        return converted
    raise TypeError("video frame sequences must contain PIL images or PyAV VideoFrames")


def _prepare_frame_sequence(
    frames: Sequence[Any], target_frames: int
) -> VideoFrames | None:
    indices = _sample_indices(len(frames), target_frames)
    if not indices:
        return None

    sampled: list[Image.Image] = []
    try:
        for index in indices:
            sampled.append(_frame_to_owned_rgb(frames[index]))
        return VideoFrames(sampled)
    except Exception:
        for image in sampled:
            image.close()
        return None


def _snapshot_file(value: BinaryIO) -> bytes | None:
    position: int | None = None
    try:
        position = value.tell()
    except (AttributeError, OSError, ValueError):
        pass

    try:
        if position is not None:
            value.seek(0)
        data = value.read()
        if not isinstance(data, (bytes, bytearray, memoryview)):
            return None
        return bytes(data)
    except (AttributeError, OSError, TypeError, ValueError):
        return None
    finally:
        if position is not None:
            try:
                value.seek(position)
            except (AttributeError, OSError, ValueError):
                pass


def _resolve_hf_dataset_uri(value: str) -> str:
    prefix = "hf://datasets/"
    if not value.startswith(prefix):
        return value
    try:
        owner, repository_and_path = value[len(prefix) :].split("/", 1)
        repository_revision, filename = repository_and_path.split("/", 1)
        repository, revision = repository_revision.rsplit("@", 1)
    except ValueError:
        return value
    if not owner or not repository or not revision or not filename:
        return value
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise MediaMaterializationError(
            "hf:// dataset media requires an immutable 40-hex revision"
        )

    from huggingface_hub import hf_hub_download

    try:
        return hf_hub_download(
            f"{owner}/{repository}",
            filename,
            repo_type="dataset",
            revision=revision,
        )
    except Exception as exc:
        raise MediaMaterializationError(
            f"Could not materialize pinned dataset media {value!r}"
        ) from exc


def _video_source(value: Any) -> str | bytes | None:
    if isinstance(value, Mapping):
        value = _mapping_value(value)
    if isinstance(value, os.PathLike):
        return os.fspath(value)
    if isinstance(value, str):
        return _resolve_hf_dataset_uri(value)
    if isinstance(value, (bytes, bytearray, memoryview)):
        return bytes(value)
    if hasattr(value, "read"):
        return _snapshot_file(value)
    return None


def _open_video(source: str | bytes) -> av.container.InputContainer:
    if isinstance(source, bytes):
        return av.open(BytesIO(source), mode="r")
    return av.open(source, mode="r")


def _decode_selected_frames(
    container: av.container.InputContainer,
    stream: Any,
    indices: list[int],
    target_frames: int,
) -> VideoFrames | None:
    sampled: list[np.ndarray] = []
    target_index = 0
    for decoded_index, frame in enumerate(container.decode(stream)):
        if target_index >= len(indices):
            break
        if decoded_index != indices[target_index]:
            del frame
            continue

        rgb = frame.to_ndarray(format="rgb24")
        del frame
        sampled.append(rgb)
        target_index += 1
        while target_index < len(indices) and indices[target_index] == decoded_index:
            sampled.append(rgb)
            target_index += 1
        if target_index == len(indices):
            break

    if len(sampled) != target_frames:
        return None
    frames = torch.from_numpy(np.stack(sampled, axis=0)).permute(0, 3, 1, 2)
    return VideoFrames(tensor=frames)


def _decode_sampled_video(
    source: str | bytes,
    target_frames: int,
) -> VideoFrames | None:
    frame_count = 0
    with _open_video(source) as container:
        if not container.streams.video:
            return None
        stream = container.streams.video[0]
        stream.codec_context.thread_count = min(4, os.cpu_count() or 1)
        stream.codec_context.thread_type = "AUTO"
        if stream.frames > 0:
            indices = _sample_indices(stream.frames, target_frames)
            return _decode_selected_frames(
                container,
                stream,
                indices,
                target_frames,
            )
        for frame in container.decode(stream):
            frame_count += 1
            del frame

    # Unknown frame counts require an exact count pass to preserve frame-index
    # sampling semantics. Reopen only this uncommon path.
    indices = _sample_indices(frame_count, target_frames)
    if not indices:
        return None
    with _open_video(source) as container:
        if not container.streams.video:
            return None
        stream = container.streams.video[0]
        stream.codec_context.thread_count = min(4, os.cpu_count() or 1)
        stream.codec_context.thread_type = "AUTO"
        return _decode_selected_frames(
            container,
            stream,
            indices,
            target_frames,
        )


def _get_nvdec_decoder(source: str, nvc: Any, gpu_id: int) -> Any:
    decoder = getattr(_nvdec_state, "decoder", None)
    if getattr(_nvdec_state, "gpu_id", None) != gpu_id:
        decoder = None
        _nvdec_state.decoder = None
    if decoder is not None:
        decoder.reconfigure_decoder(source)
        return decoder

    decoder = nvc.CreateSimpleDecoder(
        source,
        gpu_id,
        0,
        0,
        True,
        0,
        0,
        False,
        4,
        nvc.OutputColorType.RGBP,
        False,
        False,
    )
    _nvdec_state.decoder = decoder
    _nvdec_state.gpu_id = gpu_id
    return decoder


def _decode_sampled_video_nvdec(
    source: str,
    target_frames: int,
    gpu_id: int,
) -> VideoFrames | None:
    """Decode sampled frames directly into an owned CUDA uint8 TCHW tensor."""
    import PyNvVideoCodec as nvc

    decoder = _get_nvdec_decoder(source, nvc, gpu_id)
    frame_count = decoder.get_stream_metadata().num_frames
    indices = _sample_indices(frame_count, target_frames)
    if not indices:
        return None

    unique_indices = sorted(set(indices))
    decoded = decoder.get_batch_frames_by_index(unique_indices)
    if len(decoded) != len(unique_indices):
        return None

    unique_frames = torch.stack(
        [torch.from_dlpack(frame) for frame in decoded],
        dim=0,
    )
    if len(unique_indices) == len(indices):
        frames = unique_frames
    else:
        positions = {
            frame_index: position for position, frame_index in enumerate(unique_indices)
        }
        gather = torch.tensor(
            [positions[index] for index in indices],
            device=unique_frames.device,
            dtype=torch.long,
        )
        frames = unique_frames.index_select(0, gather)

    # PyNvVideoCodec may recycle decoded surfaces on the next decode call.
    # Synchronize after materializing independent storage.
    torch.cuda.current_stream(frames.device).synchronize()
    return VideoFrames(tensor=frames)


def _prepare_video(
    value: Any,
    target_frames: int,
    video_backend: str,
    video_device: int | None,
) -> VideoFrames | None:
    if target_frames <= 0:
        return None
    if isinstance(value, Sequence) and not isinstance(
        value, (str, bytes, bytearray, memoryview, os.PathLike, Mapping)
    ):
        return _prepare_frame_sequence(value, target_frames)

    source = _video_source(value)
    if source is None:
        return None
    if (
        video_backend == "nvdec"
        and video_device is not None
        and isinstance(source, str)
    ):
        try:
            result = _decode_sampled_video_nvdec(
                source,
                target_frames,
                video_device,
            )
            if result is not None:
                return result
        except Exception:
            _nvdec_state.decoder = None
            _nvdec_state.gpu_id = None
            logger.debug(
                "NVDEC video decode failed; falling back to PyAV", exc_info=True
            )

    try:
        return _decode_sampled_video(source, target_frames)
    except (av.error.FFmpegError, OSError, TypeError, ValueError):
        return None


def prepare_media(
    value: Any,
    media_type: str,
    target_frames: int,
    video_backend: str = "pyav",
    video_device: int | None = 0,
) -> MediaInput | None:
    """Prepare one image or decode and uniformly sample one video.

    Invalid, missing, corrupt, and zero-frame values return ``None``. A pinned
    remote dataset URI that cannot be materialized raises
    :class:`MediaMaterializationError`. Video results contain exactly
    ``target_frames`` owned RGB frames in uint8 TCHW storage, including repeated
    nearest frames for short clips.
    """
    if video_backend not in {"pyav", "nvdec"}:
        raise ValueError(f"Unknown video backend: {video_backend}")
    if video_device is not None and video_device < 0:
        raise ValueError("video_device must be non-negative or None")
    try:
        if media_type == "image":
            return _prepare_image(value)
        if media_type == "video":
            return _prepare_video(
                value,
                target_frames,
                video_backend,
                video_device,
            )
    except MediaMaterializationError:
        raise
    except Exception:
        return None
    return None
