<h1 align="center">vision-embeddings</h1>

<p align="center">
  <strong>High-throughput vision and video embedding pipelines for VLM datasets</strong>
</p>

<p align="center">
  Stream revision-pinned datasets, run modern vision towers through an overlapped CPU/GPU pipeline,<br>
  and publish resume-safe Safetensors shards directly to the Hugging Face Hub.
</p>

<p align="center">
  <a href="https://github.com/gokayfem/vision-embeddings/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/gokayfem/vision-embeddings/actions/workflows/ci.yml/badge.svg"></a>
  <img alt="Python 3.10–3.13" src="https://img.shields.io/badge/Python-3.10%E2%80%933.13-3776AB?logo=python&logoColor=white">
  <img alt="PyTorch 2.1+" src="https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C?logo=pytorch&logoColor=white">
  <img alt="License: Apache-2.0" src="https://img.shields.io/badge/License-Apache--2.0-blue.svg">
  <img alt="Typed: PEP 561" src="https://img.shields.io/badge/Typing-PEP%20561-4B8BBE">
</p>

<p align="center">
  <a href="#architecture">Architecture</a> ·
  <a href="#installation">Installation</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#encoder-catalog">Encoders</a> ·
  <a href="#output-contract">Output contract</a> ·
  <a href="#benchmarking">Benchmarks</a>
</p>

---

## Overview

`vision-embeddings` precomputes image and video encoder outputs for large-scale
vision-language model workflows. It is built for jobs where a model is loaded
once, millions of media items are streamed through it, and every completed shard
must remain reproducible and recoverable.

| Capability | What the repository provides |
| --- | --- |
| **Broad encoder coverage** | 26 pinned presets across SigLIP, CLIP, DINO, AIMv2, EVA02, RADIO, InternViT, V-JEPA, and Qwen3.5 |
| **Image and video ingestion** | 67 revision-pinned dataset presets, full-duration video sampling, PyAV, and optional NVIDIA NVDEC |
| **Overlapped execution** | Media preparation, encoder inference, shard persistence, and Hub commits run as coordinated pipeline stages |
| **Deterministic resume** | Remote manifests validate model, precision, preprocessing, dataset, backend, shape, and cursor contracts before appending |
| **Portable artifacts** | Standard Safetensors plus compact JSON metadata; token, pooled, or dual output modes |
| **Hugging Face–style API** | `AutoVisionEncoder`, immutable `EncoderConfig`, `save_pretrained()`, and local or Hub descriptor loading |

The package is useful when repeatedly decoding and encoding the same training
corpus would be wasteful. Compute the vision tower once, preserve the source
mapping, then reuse the resulting shards in downstream data and model pipelines.

## Architecture

```mermaid
flowchart LR
    A[Revision-pinned<br>streaming dataset] --> B

    subgraph P[Overlapped extraction pipeline]
      direction LR
      B[Parallel media<br>decode and validation] --> C[CPU or CUDA<br>preprocessing]
      C --> D[Vision or video<br>encoder]
      D --> E[Ordered<br>shard buffer]
      E --> F[Safetensors + JSON<br>shard pair]
      F --> G[Background batched<br>Hub commit]
    end

    G --> H[(Hugging Face<br>dataset repository)]
    H -. manifest and cursor validation .-> A
```

The hot path is intentionally staged:

1. **Prepare** — worker threads decode and normalize the next media batch.
2. **Encode** — the current batch runs under inference mode on the selected device.
3. **Persist** — completed ordered chunks become Safetensors/JSON shard pairs.
4. **Publish** — a background uploader commits each pair in one Hub transaction.

CPU preparation, GPU inference, and shard upload overlap. Ordered chunk queues
avoid repeated full-shard copies, while automatic shard bounding keeps a float16
payload near the 2 GiB Safetensors target.

## Installation

### Requirements

- Python 3.10–3.13
- PyTorch 2.1 or newer
- A CUDA GPU is recommended for production extraction; CPU execution is supported
- A Hugging Face account and write token for publishing dataset repositories

Clone and install the package:

```bash
git clone https://github.com/gokayfem/vision-embeddings.git
cd vision-embeddings
python -m pip install .
```

Install only the optional backends you need:

| Extra | Enables |
| --- | --- |
| `timm` | timm-backed SigLIP2, DINOv3, and EVA02 presets |
| `remote` | Dependencies used by pinned remote-code encoders |
| `vjepa` | V-JEPA 2.1 Torch Hub preprocessing dependencies |
| `nvdec` | NVIDIA `PyNvVideoCodec` decoding on supported Windows/Linux systems |
| `all` | All model extras except the platform-specific NVDEC package |
| `dev` | Pytest and Ruff development tools |

```bash
python -m pip install ".[timm]"
python -m pip install ".[remote,vjepa]"
python -m pip install ".[nvdec]"
```

For editable development:

```bash
python -m pip install -e ".[all,dev]"
```

## Quick start

Set authentication through the standard environment variable. Tokens are never
accepted as command-line arguments.

```bash
export HF_TOKEN=hf_...                 # Linux / macOS
# $env:HF_TOKEN = "hf_..."             # PowerShell
```

### Python

```python
from vision_embeddings import (
    AutoVisionEncoder,
    get_dataset,
    get_encoder_config,
    process_dataset,
)

preset = "siglip2-so400m-384"
encoder_config = get_encoder_config(preset)
encoder = AutoVisionEncoder.from_pretrained(
    preset,
    device="cuda",
    compile_model=False,
)

process_dataset(
    encoder=encoder,
    encoder_config=encoder_config,
    dataset_config=get_dataset("textvqa"),
    dataset_name="textvqa",
    repo_id="your-org/siglip2-so400m-384-textvqa",
    batch_size=64,
    shard_size=1_000,
    max_images=10_000,
    save_mode="tokens",
)
```

`process_dataset()` creates or resumes a Hugging Face **dataset** repository.
Set `max_images=0` for an unlimited run after validating a bounded extraction.

### CLI

```bash
vision-embeddings \
  --encoder siglip2-so400m-384 \
  --datasets textvqa,the_cauldron__ai2d \
  --hf-org your-org \
  --batch-size 0 \
  --save-mode tokens
```

A batch size of `0` probes for the largest batch that fits available VRAM.
Useful discovery commands do not require credentials or model construction:

```bash
vision-embeddings --list-encoders
vision-embeddings --list-datasets
vision-embeddings --help
vision-embeddings --version
```

For video datasets, add `--video-backend nvdec` after installing the `nvdec`
extra. Unsupported codecs and inline video bytes fall back to PyAV without
dropping the sample.

## Encoder catalog

All built-in presets resolve exact model or code revisions. Names below can be
passed directly to `AutoVisionEncoder.from_pretrained()` or `--encoder`.

| Family | Modality | Presets | Loader |
| --- | --- | --- | --- |
| **Qwen3.5** | image / video | `qwen3.5-0.8b-image-256`, `qwen3.5-0.8b-video-128x64` | native Qwen vision tower |
| **SigLIP2** | image | `siglip2-base-256`, `siglip2-so400m-384` | timm / Transformers |
| **SigLIP** | image | `siglip-so400m-384` | Transformers |
| **CLIP** | image | `clip-vit-l-336` | Transformers |
| **DINOv2** | image | `dinov2-small`, `dinov2-base`, `dinov2-large` | Transformers |
| **DINOv3** | image | `dinov3-vitb16`, `dinov3-convnext-base-224` | timm |
| **AIMv2** | image | `aimv2-large-224` | Transformers |
| **EVA02** | image | `eva02-base-224` | timm |
| **Nomic Embed Vision** | image | `nomic-embed-vision-v1.5` | pinned remote code |
| **Jina CLIP** | image | `jina-clip-v2` | pinned remote code |
| **NVIDIA RADIO** | image | `c-radio-v4-so400m-512`, `radio-v2.5-l-512` | pinned remote code |
| **InternViT** | image | `internvit-300m-448` | pinned remote code |
| **V-JEPA 2** | video | `vjepa2-vitl-256`, `vjepa2-vith-256`, `vjepa2-vitg-256`, `vjepa2-vitg-384` | Transformers video |
| **V-JEPA 2.1** | video | `vjepa2.1-vitb-384`, `vjepa2.1-vitl-384`, `vjepa2.1-vitg-384`, `vjepa2.1-vitG-384` | pinned Torch Hub |

Third-party model weights and datasets retain their own licenses and terms. The
Apache-2.0 license for this package does not grant rights to those assets. Review
each model card and dataset card before use.

## Dataset catalog

The built-in registry contains **67 immutable dataset presets**:

| Group | Count | Coverage |
| --- | ---: | --- |
| The Cauldron | 50 | documents, charts, OCR, diagrams, VQA, tables, math, and multi-image tasks |
| Standard VLM training sets | 7 | TextVQA, GQA, A-OKVQA, VQAv2, COCO, OK-VQA, and Visual Genome |
| Real-media qualification probes | 10 | natural images, captions, documents, charts, pathology, remote sensing, and short/long video |

Datasets are streamed with `datasets.load_dataset(..., streaming=True)`; a full
source dataset is never downloaded before extraction begins. Video presets use a
dedicated video column and uniformly sample each clip across its full duration.

```python
from vision_embeddings import get_dataset, list_datasets

print(len(list_datasets()))
textvqa = get_dataset("textvqa")
video_probe = get_dataset("probe-short-video")
```

## Hugging Face–style descriptors

`EncoderConfig` is an immutable, strictly versioned description of the loader,
model identity, output geometry, pooling behavior, and trust requirements. It can
be stored beside an experiment or published as a lightweight Hub repository.

```python
from vision_embeddings import AutoVisionEncoder, EncoderConfig, get_encoder_config

config = get_encoder_config("siglip2-so400m-384")
config.save_pretrained("./siglip2-descriptor")

restored = EncoderConfig.from_pretrained("./siglip2-descriptor")
encoder = AutoVisionEncoder.from_config(restored, device="cuda")
```

`save_pretrained()` writes only
`vision_encoder_config.json`; it does **not** serialize model weights. Load a
published descriptor and its encoder in one step:

```python
encoder = AutoVisionEncoder.from_pretrained(
    "your-org/siglip2-descriptor",
    config_revision="descriptor-branch-or-commit",
    cache_dir="./model-cache",
)
```

`config_revision` selects the descriptor repository revision. The descriptor's
own `revision` remains the immutable upstream model revision. Cache controls—
`cache_dir`, `force_download`, `local_files_only`, and `token`—are forwarded to
both descriptor and supported downstream model/processor loads.

> [!IMPORTANT]
> External descriptors cannot authorize their own executable code. A descriptor
> using `trust_remote_code=true` or `loader="torch_hub"` requires the caller to
> pass `trust_remote_code=True` after auditing its pinned model, code revision,
> and repository. Package-owned presets retain only their audited built-in
> consent.

## Output contract

Each source dataset is published to its own Hugging Face dataset repository:

```text
shards/
├── shard_000000.safetensors
├── shard_000000.json
├── shard_000001.safetensors
├── shard_000001.json
└── ...
config.json
README.md
```

| Save mode | Tensor keys | Shape | Approx. size / 1K SigLIP2 images |
| --- | --- | --- | ---: |
| `tokens` | `embeddings` | `[N, sequence, hidden]` | ~1.6 GB |
| `pooled` | `embeddings` | `[N, hidden]` | ~2.3 MB |
| `both` | `embeddings`, `pooled` | both representations | ~1.6 GB |

Shards use CPU float16 tensors. The paired JSON file preserves ordered source
metadata and a stable `global_idx` for every saved embedding.

```python
from safetensors.torch import load_file

shard = load_file("shards/shard_000000.safetensors")
tokens = shard["embeddings"]
pooled = shard.get("pooled")
```

The root `config.json` records encoder and dataset identity, output geometry,
save mode, runtime fingerprint, totals, and the next source cursor required for
resume.

## Reproducibility, resume, and safety

The pipeline treats resumption as a contract, not a best-effort file count.
Before appending to an existing repository it checks:

- encoder preset, immutable model revision, and complete encoder descriptor;
- requested and effective dtype, compile state, and relevant library versions;
- preprocessing implementation and media backend;
- dataset identity, revision, subset, split, and source column;
- token count, embedding width, save mode, shard metadata, and manifest totals.

Remote metadata is reconciled against every completed shard. `total_images`
counts saved embeddings, while `next_global_idx` tracks attempted source rows,
including invalid media. This distinction prevents duplicate output after bad
samples or interruption. `max_images` limits newly saved embeddings, not source
rows examined.

Additional boundaries:

- built-in models and datasets use immutable revisions;
- remote-code presets pin both weights and executable code where applicable;
- Hugging Face tokens are read from `HF_TOKEN` by the CLI and are never logged;
- Torch Hub offline mode fails closed instead of silently accessing the network;
- each shard's tensor and metadata files are submitted in one Hub commit;
- failed background uploads propagate to the foreground job;
- one writer per `repo_id` is required—concurrent writers are not coordinated.

## Performance design

| Layer | Implementation |
| --- | --- |
| Input | Hugging Face streaming; no full-dataset materialization |
| Decode | Parallel image preparation; uniform full-duration PyAV video sampling; optional NVDEC CUDA tensors |
| Preprocess | Double-buffered CPU preprocessing or optional NVIDIA DALI for supported image encoders |
| Inference | `torch.inference_mode()`, FP16/BF16, TF32, optional autocast, and opt-in `torch.compile` |
| Qwen3.5 | Shape-bucketed packed batches and vectorized attention paths |
| Sharding | Ordered chunk queue, single final concatenation, contiguous Safetensors payloads |
| Upload | Background execution and one `create_commit` request per tensor/metadata pair |
| Capacity | Startup binary-search batch tuner with CUDA OOM recovery |

`torch.compile` is intentionally disabled by default because startup cost and
backend support vary by model and platform. Enable it only after measuring your
steady-state workload with `compile_model=True` or `--compile`.

## Benchmarking

The repository includes short, bounded tools for measuring separate layers
without committing to a long extraction run.

### Synthetic pipeline benchmark

No model downloads, credentials, dataset access, or network:

```bash
python benchmarks/benchmark_pipeline.py --rounds 15 --warmup-rounds 3
```

### Real encoder laboratory

Streams a small revision-pinned dataset, validates tensor shape/dtype/finiteness
and single-vs-batch agreement, records preprocessing-plus-encode and encode-only
throughput, then deletes and verifies all temporary caches:

```bash
python benchmarks/benchmark_models.py \
  --encoder dinov2-small \
  --dataset-preset probe-beans \
  --samples 8 \
  --rounds 5 \
  --warmup 2 \
  --no-compile
```

Add `--pipeline-check` for an uninterrupted local-sink `process_dataset`
scorecard, or `--pipeline-check-mode resume` to qualify deterministic
interruption and continuation. These modes validate scheduling, shard pairs,
serialization, cursor order, manifest totals, and workspace deletion. They do
not upload and must not be interpreted as Hub throughput measurements.

### Qwen and real-media validation

```bash
python benchmarks/benchmark_qwen.py \
  --image /path/to/image.jpg \
  --video /path/to/video.mp4 \
  --video-backend nvdec \
  --rounds 9 \
  --warmup 3

python benchmarks/validate_real_media.py \
  --local-dir /path/to/media \
  --max-images 1000 \
  --max-videos 100 \
  --require-category image \
  --require-category video
```

`validate_real_media.py` accepts local media, capped revision-pinned Hugging Face
image streams, and bounded loose-video repositories. It never uploads or
replaces real inputs with synthetic media.

## Extending the registry

### Custom dataset

```python
from vision_embeddings import DatasetConfig, register_dataset

register_dataset(
    "my-dataset",
    DatasetConfig(
        hf_id="my-org/my-dataset",
        image_column="image",
        split="train",
        revision="<immutable-40-hex-commit>",
    ),
)
```

For video, set `media_type="video"`, provide `video_column`, and leave
`image_column=""`.

### Custom encoder loader

```python
from vision_embeddings import AutoVisionEncoder, EncoderConfig, HFVisionEncoder


class MyVisionEncoder(HFVisionEncoder):
    """Project-specific Transformers vision loader."""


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

`AutoVisionEncoder.register()` adds loader dispatch. It does not create a named
preset. Use `register_encoder()` when a custom configuration should also be
addressable by registry name.

## Development

```bash
python -m pip install -e ".[all,dev]"
python -m ruff format --check .
python -m ruff check .
python -m pytest -q
python -m pip wheel . --no-deps --wheel-dir dist
```

CI exercises the CPU test suite on Python 3.10 and 3.13, runs Ruff, builds the
wheel, installs it into an isolated target, and smoke-tests imports plus the
listing/help commands in strict offline mode.

## License

`vision-embeddings` is licensed under the [Apache License 2.0](LICENSE).
Model weights, model code, and datasets are separate works governed by their own
licenses and usage terms.

<details>
<summary><strong>Cite this project</strong></summary>

If `vision-embeddings` supports your work, GitHub provides ready-to-copy APA and
BibTeX entries through **Cite this repository**.

```bibtex
@software{Aydogan_vision_embeddings_2026,
  author  = {Aydoğan, Gökay},
  title   = {vision-embeddings},
  version = {0.1.0},
  year    = {2026},
  url     = {https://github.com/gokayfem/vision-embeddings}
}
```

[ORCID](https://orcid.org/0000-0002-2343-9433) · [Citation metadata](CITATION.cff)

</details>
