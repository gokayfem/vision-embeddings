from __future__ import annotations

import json
from pathlib import Path
from typing import NamedTuple

import pytest
import torch

from vision_embeddings.batch_upload import upload_shard_batched


class _CapturedFile(NamedTuple):
    local_path: Path
    remote_path: str
    content: bytes


class _FakeApi:
    """Capture file contents while upload_shard_batched still owns the files."""

    def __init__(self, *, fail_commit: bool = False) -> None:
        self.fail_commit = fail_commit
        self.commits: list[dict] = []
        self.uploads: list[dict] = []

    @staticmethod
    def _capture(path_or_fileobj: str, path_in_repo: str) -> _CapturedFile:
        local_path = Path(path_or_fileobj)
        return _CapturedFile(local_path, path_in_repo, local_path.read_bytes())

    def create_commit(self, **kwargs) -> None:
        operations = kwargs["operations"]
        self.commits.append(
            {
                "repo_id": kwargs["repo_id"],
                "repo_type": kwargs["repo_type"],
                "commit_message": kwargs["commit_message"],
                "files": [
                    self._capture(operation.path_or_fileobj, operation.path_in_repo)
                    for operation in operations
                ],
            }
        )
        if self.fail_commit:
            raise RuntimeError("simulated create_commit failure")

    def upload_file(self, **kwargs) -> None:
        self.uploads.append(
            {
                "repo_id": kwargs["repo_id"],
                "repo_type": kwargs["repo_type"],
                "file": self._capture(
                    kwargs["path_or_fileobj"], kwargs["path_in_repo"]
                ),
            }
        )


_METADATA = [
    {"source_index": 3, "caption": "café 東京"},
    {"source_index": 9, "nested": {"valid": True}, "tags": ["a", "b"]},
]
_SHARD_INDEX = 42
_REMOTE_PATHS = [
    "shards/shard_000042.safetensors",
    "shards/shard_000042.json",
]


def _upload(tmp_path: Path, api: _FakeApi, *, delete_local: bool) -> tuple[Path, Path]:
    upload_shard_batched(
        api=api,
        repo_id="owner/offline-dataset",
        tensors={"embeddings": torch.arange(12, dtype=torch.float16).reshape(1, 3, 4)},
        metadata=_METADATA,
        shard_idx=_SHARD_INDEX,
        output_dir=tmp_path,
        delete_local=delete_local,
    )
    shard_dir = tmp_path / "shards"
    return (
        shard_dir / "shard_000042.safetensors",
        shard_dir / "shard_000042.json",
    )


def _assert_call_identity(call: dict) -> None:
    assert call["repo_id"] == "owner/offline-dataset"
    assert call["repo_type"] == "dataset"


def _assert_metadata_file(captured: _CapturedFile) -> None:
    assert captured.remote_path == _REMOTE_PATHS[1]
    assert json.loads(captured.content.decode("utf-8")) == _METADATA


def test_upload_shard_uses_one_paired_commit_then_deletes_local_files(
    tmp_path: Path,
) -> None:
    api = _FakeApi()

    tensor_path, metadata_path = _upload(tmp_path, api, delete_local=True)

    assert len(api.commits) == 1
    commit = api.commits[0]
    _assert_call_identity(commit)
    assert commit["commit_message"] == "Add shard 000042"
    assert [file.remote_path for file in commit["files"]] == _REMOTE_PATHS
    assert [file.local_path for file in commit["files"]] == [
        tensor_path,
        metadata_path,
    ]
    assert commit["files"][0].content
    _assert_metadata_file(commit["files"][1])
    assert api.uploads == []
    assert not tensor_path.exists()
    assert not metadata_path.exists()


def test_upload_shard_falls_back_to_exact_per_file_paths_then_deletes(
    tmp_path: Path,
) -> None:
    api = _FakeApi(fail_commit=True)

    tensor_path, metadata_path = _upload(tmp_path, api, delete_local=True)

    assert len(api.commits) == 1
    assert len(api.uploads) == 2
    assert [upload["file"].remote_path for upload in api.uploads] == _REMOTE_PATHS
    assert [upload["file"].local_path for upload in api.uploads] == [
        tensor_path,
        metadata_path,
    ]
    for upload in api.uploads:
        _assert_call_identity(upload)
    assert api.uploads[0]["file"].content == api.commits[0]["files"][0].content
    assert api.uploads[1]["file"].content == api.commits[0]["files"][1].content
    _assert_metadata_file(api.uploads[1]["file"])
    assert not tensor_path.exists()
    assert not metadata_path.exists()


@pytest.mark.parametrize("fail_commit", [False, True], ids=["paired", "fallback"])
def test_upload_shard_retains_both_local_files_when_requested(
    tmp_path: Path, fail_commit: bool
) -> None:
    api = _FakeApi(fail_commit=fail_commit)

    tensor_path, metadata_path = _upload(tmp_path, api, delete_local=False)

    assert tensor_path.is_file()
    assert tensor_path.stat().st_size > 0
    assert metadata_path.is_file()
    assert json.loads(metadata_path.read_text(encoding="utf-8")) == _METADATA
    assert [file.remote_path for file in api.commits[0]["files"]] == _REMOTE_PATHS
    assert len(api.uploads) == (2 if fail_commit else 0)
