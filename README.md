# vision-embeddings

Extract, cache, and upload vision encoder embeddings from VLM training datasets to HuggingFace Hub.

## Install

```bash
pip install vision-embeddings

# For timm vision-only checkpoints
pip install "vision-embeddings[timm]"

# For pinned remote-code encoders and V-JEPA 2.1
pip install "vision-embeddings[remote]"
pip install "vision-embeddings[vjepa]"

# Optional NVIDIA NVDEC video path (Windows/Linux NVIDIA GPUs)
pip install "vision-embeddings[nvdec]"
```

## Supported Encoders

| Family | Names | Loader |
| --- | --- | --- |
| SigLIP2 | `siglip2-base-256`, `siglip2-so400m-384` | timm / hf_vision |
| SigLIP v1 | `siglip-so400m-384` | hf_vision |
| CLIP | `clip-vit-l-336` | hf_vision |
| DINOv2 | `dinov2-small`, `dinov2-base`, `dinov2-large` | hf_vision |
| DINOv3 | `dinov3-vitb16`, `dinov3-convnext-base-224` | timm |
| AIMv2 | `aimv2-large-224` | hf_vision |
| EVA02 | `eva02-base-224` | timm |
| Nomic Embed Vision | `nomic-embed-vision-v1.5` | hf_vision |
| Jina CLIP | `jina-clip-v2` | hf_vision |
| RADIO | `c-radio-v4-so400m-512`, `radio-v2.5-l-512` | hf_vision |
| InternViT | `internvit-300m-448` | hf_vision |
| V-JEPA 2 | `vjepa2-vitl-256`, `vjepa2-vith-256`, `vjepa2-vitg-256`, `vjepa2-vitg-384` | hf_video |
| Qwen3.5 | `qwen3.5-0.8b-image-256`, `qwen3.5-0.8b-video-128x64` | qwen35 |
| V-JEPA 2.1 | `vjepa2.1-vitb-384`, `vjepa2.1-vitl-384`, `vjepa2.1-vitg-384`, `vjepa2.1-vitG-384` | torch_hub |

Checkpoint licenses are independent of this package. Inspect the model card at
the pinned revision before use; this package's Apache-2.0 license does not grant
rights to third-party weights.

## Supported Datasets

67 datasets: The Cauldron (50 subsets), seven VLM training datasets, and ten
pinned real-media probes spanning natural images, captions, documents, charts,
pathology, remote sensing, and short/long video.

## Usage

### Python API

```python
from vision_embeddings import (
    AutoVisionEncoder,
    get_dataset,
    get_encoder_config,
    process_dataset,
)

# Exact registered preset names load directly
encoder = AutoVisionEncoder.from_pretrained("siglip2-so400m-384")
enc_config = get_encoder_config("siglip2-so400m-384")

# Process a dataset -> shards -> HuggingFace Hub
process_dataset(
    encoder=encoder,
    dataset_config=get_dataset("textvqa"),
    encoder_config=enc_config,
    dataset_name="textvqa",
    repo_id="your-org/siglip2-so400m-384--textvqa",
    batch_size=64,
    shard_size=1000,
    save_mode="tokens",  # "tokens" | "pooled" | "both"
)
```

For video datasets on a supported NVIDIA GPU, pass `video_backend="nvdec"`; the
decoder follows the encoder's selected CUDA device.
Unsupported codecs and inline video bytes fall back to PyAV without dropping the
sample.

`AutoVisionEncoder.from_pretrained()` first matches an exact registered preset
name. Any other source must be a local descriptor JSON file, a local descriptor
directory, or a Hub descriptor repo containing `vision_encoder_config.json`.
It never reads a raw upstream model's `config.json` or infers an encoder
descriptor from a raw upstream model repo. `create_encoder(name, ...)` remains
the registry-only shortcut for registered presets and delegates to
`AutoVisionEncoder`.
All public construction paths use eager execution by default; pass
`compile_model=True` explicitly to opt into `torch.compile`.

`cache_dir`, `force_download`, `local_files_only`, and `token` apply to both the
descriptor and downstream Hugging Face model, processor, and checkpoint loads.
The GitHub-backed `torch_hub` loader rejects `local_files_only=True` rather than
silently accessing the network, and never forwards or logs a Hugging Face token.

### Encoder Descriptor Save/Load

```python
from vision_embeddings import AutoVisionEncoder, EncoderConfig, get_encoder_config

descriptor_dir = "./siglip2-descriptor"
config = get_encoder_config("siglip2-so400m-384")
config.save_pretrained(descriptor_dir)

loaded_config = EncoderConfig.from_pretrained(descriptor_dir)
encoder = AutoVisionEncoder.from_config(loaded_config)
```

`save_pretrained()` above is descriptor-only: it writes
`./siglip2-descriptor/vision_encoder_config.json` and does not serialize model
weights. The one-step equivalent for loading the descriptor and constructing
the encoder is `AutoVisionEncoder.from_pretrained(descriptor_dir)`.

For a descriptor stored on the Hub, select its repo revision independently:

```python
encoder = AutoVisionEncoder.from_pretrained(
    "your-org/siglip2-descriptor",
    config_revision="descriptor-branch-or-commit",
)
```

`config_revision` selects the revision of the descriptor repo. It does not
replace the loaded `EncoderConfig.revision`, which remains the pinned immutable
upstream checkpoint revision used to load model weights.

External descriptors cannot grant themselves permission to execute code. A
descriptor with `trust_remote_code=true` or `loader="torch_hub"` is rejected
unless the caller passes `trust_remote_code=True` after auditing its pinned
`model_id`, `revision`, `code_revision`, and `hub_repo`. Exact package-owned
presets retain their audited consent; custom or overwritten registry entries do
not inherit it.

### Custom Encoder

Register a loader class independently from named preset registration:

```python
from vision_embeddings import AutoVisionEncoder, EncoderConfig, HFVisionEncoder


class MyVisionEncoder(HFVisionEncoder):
    """Project-specific HF vision encoder implementation."""


AutoVisionEncoder.register("my_hf_vision", MyVisionEncoder)

config = EncoderConfig(
    model_id="google/siglip2-so400m-patch14-384",
    embed_dim=1152,
    num_tokens=729,
    resolution=384,
    loader="my_hf_vision",
    revision="e8e487298228002f3d8a82e0cd5c8ea9c567f57f",
)
encoder = AutoVisionEncoder.from_config(config)
```

`AutoVisionEncoder.register()` extends loader dispatch; it does not add a named
preset. Use `register_encoder()` to add a named preset for the registry-only
`create_encoder()` convenience surface.

### Custom Dataset

```python
from vision_embeddings import register_dataset, DatasetConfig

register_dataset(
    "my-data",
    DatasetConfig(
        hf_id="my-org/my-dataset",
        image_column="image",
        split="train",
        revision="<immutable-40-hex-commit>",
    ),
)
```

Actual video datasets use a dedicated video column. Each source clip is
uniformly sampled to the encoder's `frames_per_clip` over its full duration:

```python
register_dataset(
    "my-videos",
    DatasetConfig(
        hf_id="my-org/my-video-dataset",
        image_column="",
        video_column="video",
        media_type="video",
        split="train",
        revision="<immutable-40-hex-commit>",
    ),
)
```

Built-in models and datasets use immutable revisions (including versioned
V-JEPA 2.1 checkpoint objects). Every Hugging Face model encoder and every
dataset passed to `process_dataset` must set a 40-hex `revision=` so weights,
code, and resume order cannot drift. When trusted model code lives in another
repository, set its independent 40-hex `code_revision=` too.

### CLI

Authentication is read from the standard `HF_TOKEN` environment variable; it
is never accepted as a command-line argument.

Install the `nvdec` extra and pass `--video-backend nvdec` to decode file-backed
videos into CUDA tensors. The default `pyav` backend remains portable.

```bash
# Image encoder
vision-embeddings \
    --encoder siglip2-so400m-384 \
    --datasets textvqa,the_cauldron__ai2d \
    --hf-org your-username \
    --batch-size 64

# Video-capable encoder on image datasets (each still becomes a repeated clip)
vision-embeddings \
    --encoder vjepa2-vitg-384 \
    --datasets standard \
    --hf-org your-username \
    --batch-size 4 \
    --save-mode pooled

# List all available encoders / datasets (no credentials required)
vision-embeddings --list-encoders
vision-embeddings --list-datasets
```

### Save Modes

| Mode | Shape | Size per 1K images (SigLIP2) |
| --- | --- | --- |
| `tokens` | `[N, 729, 1152]` | ~1.6 GB |
| `pooled` | `[N, 1152]` | ~2.3 MB |
| `both` | both tensors | ~1.6 GB |

## Output Format

Each dataset is uploaded to its own HuggingFace dataset repo:

```
shards/
  shard_000000.safetensors   # {"embeddings": [1000, 729, 1152]}
  shard_000000.json          # metadata per image
  shard_000001.safetensors
  ...
config.json
README.md
```

### Loading

```python
from safetensors.torch import load_file

shard = load_file("shards/shard_000000.safetensors")
embeddings = shard["embeddings"]  # [1000, 729, 1152]
```

Resume validates the complete encoder, effective precision, preprocessing
implementation/library versions, dataset, media-backend, and output contract
before appending. It reconciles manifest row counts and cursors against every
remote shard metadata file, then resumes from the recorded source-media cursor.
`total_images` counts saved embeddings; `next_global_idx` records attempted
source positions, including invalid media.
`max_images` caps newly saved embeddings rather than attempted source rows. Use
one writer per `repo_id`; concurrent writers are not coordinated.

## Fast Offline Benchmarks

The pipeline benchmark uses synthetic tensors and no downloads, credentials, or
network. The Qwen benchmark uses only supplied media paths. The generic model
laboratory streams a tiny revision-pinned real dataset, validates shape/dtype,
finiteness, and every single-vs-batch output row, and records model/checkpoint
identity, requested/effective compile status, decode backend, combined
preprocessing-plus-encode throughput, encode-only throughput, and VRAM without
media payloads. Each model-lab run
executes in a child process whose model, dataset, Hub, assets, Xet,
dynamic-module, Torch, compiler, CUDA, and temporary caches are deleted and
verified by the parent. Its default path stops after the encoder measurements.

```bash
pip install -e ".[all,dev]"
python benchmarks/benchmark_pipeline.py --rounds 15 --warmup-rounds 3
python benchmarks/benchmark_qwen.py \
    --image /path/to/image.jpg \
    --video /path/to/video.mp4 \
    --video-backend nvdec \
    --rounds 9 --warmup 3
python benchmarks/benchmark_models.py \
    --encoder dinov2-small \
    --dataset-preset probe-beans \
    --samples 2 --rounds 5 --warmup 2 --no-compile

# Opt-in uninterrupted local-sink process_dataset scorecard
python benchmarks/benchmark_models.py \
    --encoder dinov2-small \
    --dataset-preset probe-cifar10 \
    --samples 32 --batch-size 32 --pipeline-shard-size 8 \
    --rounds 20 --warmup 5 --no-compile --pipeline-check
# Add --pipeline-check-mode resume to qualify interruption and resume.
python -m pytest -q
```

`--pipeline-check` runs after the normal encoder measurements inside the same
isolated child. Its default `single` mode executes one `max_images=0` pass so
the stage timings represent the normal overlapped scheduler. It reuses the
child’s loaded encoder and materialized real media, but injects a pinned local
stream identity and an HfApi-compatible temporary filesystem sink.

`--pipeline-check-mode resume` requires at least two selected media items. It
first stops at a deterministic successful-output boundary, then resumes against
the same sink. Both modes validate real `process_dataset` scheduling,
preprocessing and encoding, atomic shard pairs, safetensors and metadata
serialization, ordered `global_idx` values without duplicates, manifest
totals/cursor, exact saved rows, and staging/workspace deletion. The scorecard
contains only aggregate elapsed seconds, items/s, configured batch/shard sizes,
per-stage call counts/times, shard count, local commit count/time/bytes,
counters, and boolean invariants. This is a deterministic local-sink end-to-end
contract and serialization scorecard, **not Hub upload or Hub throughput**; it
performs no qualification upload and removes the temporary sink before the
child exits.

## Bounded Real-Media Validation

The real-media runner decodes actual files, streams capped Hugging Face image
rows, and downloads only the smallest capped set of loose Hub videos. It never
uploads or substitutes synthetic media. Remote runs use the same parent-owned,
delete-and-verify cache sandbox as the model laboratory.

```bash
# Local JPEG/PNG/WEBP/GIF/TIFF and MP4/MOV/MKV/AVI/WEBM files
python benchmarks/validate_real_media.py \
    --local-dir /path/to/media \
    --max-images 1000 --max-videos 100 \
    --require-category image --require-category video

# 1,000 embedded COCO images at an immutable revision
python benchmarks/validate_real_media.py \
    --image-dataset detection-datasets/coco \
    --image-revision cf0b22332314a937e9dc8a1957b21725430bb41d \
    --image-split val --image-column image --max-images 1000

# 100 loose real-world videos, selected smallest-first before download
python benchmarks/validate_real_media.py \
    --hf-video-repo imageomics/KABR-mini-scene-raw-videos \
    --hf-video-revision 4ddc5e7c4e0788e2391e97fb7197fe408ef2e0ec \
    --max-videos 100 --target-frames 64
```

## Features

- **Streaming** — no full dataset download needed
- **Resume-safe** — rejects changed encoder, preprocessing, dataset, or backend contracts
- **Disposable labs** — child-process caches are deleted and verified after every remote run
- **Colab-friendly** — save-upload-delete pattern keeps local disk clean
- **Fast** — batched CUDA preprocessing, shape-bucketed SDPA, TF32, and FP16/BF16 AMP
- **Extensible** — `register_encoder()` / `register_dataset()` for custom additions
- **Real video** — uniform full-duration PyAV sampling with optional NVDEC CUDA tensors

## License

Apache 2.0
