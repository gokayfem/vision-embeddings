from __future__ import annotations

import json
import subprocess
import sys
from importlib import resources
from pathlib import Path

import vision_embeddings
from vision_embeddings.version import __version__ as source_version

ROOT = Path(__file__).resolve().parents[1]


def test_root_public_surface_is_coherent() -> None:
    expected = {
        "AutoVisionEncoder",
        "BaseEncoder",
        "CAULDRON_SUBSETS",
        "DatasetConfig",
        "EncoderConfig",
        "HFVideoEncoder",
        "HFVisionEncoder",
        "Qwen35Encoder",
        "TimmVisionEncoder",
        "TorchHubEncoder",
        "__version__",
        "create_encoder",
        "find_optimal_batch_size",
        "get_dataset",
        "get_encoder_config",
        "list_datasets",
        "list_encoders",
        "process_dataset",
        "register_dataset",
        "register_encoder",
    }

    names = dir(vision_embeddings)
    assert set(vision_embeddings.__all__) == expected
    assert expected <= set(names)
    assert names == sorted(set(names))
    assert vision_embeddings.__version__ == source_version == "0.1.0"


def test_root_import_does_not_load_runtime_dependencies() -> None:
    script = """
import json
import sys
import vision_embeddings

tracked = (
    "datasets",
    "huggingface_hub",
    "torch",
    "transformers",
    "vision_embeddings.encoders",
    "vision_embeddings.pipeline",
)
print(json.dumps([name for name in tracked if name in sys.modules]))
"""
    completed = subprocess.run(
        [sys.executable, "-c", script],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )

    assert json.loads(completed.stdout) == []


def test_cli_version_does_not_import_model_dependencies() -> None:
    script = """
import importlib.abc
import runpy
import sys

blocked = {"datasets", "huggingface_hub", "torch", "transformers"}

class BlockModelImports(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.partition(".")[0] in blocked:
            raise AssertionError(f"unexpected model dependency import: {fullname}")
        return None

sys.meta_path.insert(0, BlockModelImports())
sys.argv = ["vision-embeddings", "--version"]
runpy.run_module("vision_embeddings", run_name="__main__")
"""
    completed = subprocess.run(
        [sys.executable, "-c", script],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )

    assert completed.stdout == "vision-embeddings 0.1.0\n"


def test_lazy_auto_encoder_export_resolves() -> None:
    from vision_embeddings.encoders import AutoVisionEncoder

    assert vision_embeddings.AutoVisionEncoder is AutoVisionEncoder


def test_typing_marker_is_a_package_resource() -> None:
    assert resources.files("vision_embeddings").joinpath("py.typed").is_file()
