# vision-embeddings

Extract, cache, and upload vision encoder embeddings from VLM training datasets to HuggingFace Hub.

## Install

```bash
pip install vision-embeddings

# For V-JEPA 2.1 support
pip install "vision-embeddings[vjepa]"

# Optional NVIDIA NVDEC video path (Windows/Linux NVIDIA GPUs)
pip install "vision-embeddings[nvdec]"
```

## Supported Encoders

| Family | Names | Loader |
| --- | --- | --- |
| SigLIP2 | `siglip2-so400m-384` | hf_vision |
| SigLIP v1 | `siglip-so400m-384` | hf_vision |
| CLIP | `clip-vit-l-336` | hf_vision |
| DINOv2 | `dinov2-base`, `dinov2-large` | hf_vision |
| DINOv3 | `dinov3-vitb16` | hf_vision |
| InternViT | `internvit-300m-448` | hf_vision |
| V-JEPA 2 | `vjepa2-vitl-256`, `vjepa2-vith-256`, `vjepa2-vitg-256`, `vjepa2-vitg-384` | hf_video |
| Qwen3.5 | `qwen3.5-0.8b-image-256`, `qwen3.5-0.8b-video-128x64` | qwen35 |
| V-JEPA 2.1 | `vjepa2.1-vitb-384`, `vjepa2.1-vitl-384`, `vjepa2.1-vitg-384`, `vjepa2.1-vitG-384` | torch_hub |

## Supported Datasets

57 datasets: The Cauldron (50 subsets), TextVQA, GQA, VQAv2, A-OKVQA, COCO, OK-VQA, Visual Genome.

## Usage

### Python API

```python
from vision_embeddings import (
    create_encoder,
    get_dataset,
    process_dataset,
    get_encoder_config,
)

# Create encoder
encoder = create_encoder("siglip2-so400m-384")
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

### Custom Encoder

```python
from vision_embeddings import register_encoder, EncoderConfig

register_encoder(
    "my-vit",
    EncoderConfig(
        model_id="my-org/my-vit",
        embed_dim=768,
        num_tokens=196,
        resolution=224,
    ),
)

encoder = create_encoder("my-vit")
```

### Custom Dataset

```python
from vision_embeddings import register_dataset, DatasetConfig

register_dataset(
    "my-data",
    DatasetConfig(
        hf_id="my-org/my-dataset",
        image_column="image",
        split="train",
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
        revision="<immutable-commit>",
    ),
)
```

Built-in models and datasets use immutable revisions. Custom configurations may
set `revision=` as well. If `trust_remote_code=True`, an immutable `revision` is
required.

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

Resume validates the existing repository manifest before appending and resumes
from the recorded source-media cursor. Use one writer per `repo_id`; concurrent
writers are not coordinated.

## Fast Offline Benchmarks

The pipeline benchmark uses synthetic tensors and no downloads, credentials, or
network. The Qwen benchmark uses only media paths supplied on the command line:

```bash
pip install -e ".[dev]"
python benchmarks/benchmark_pipeline.py --rounds 15 --warmup-rounds 3
python benchmarks/benchmark_qwen.py \
    --image /path/to/image.jpg \
    --video /path/to/video.mp4 \
    --video-backend nvdec \
    --rounds 9 --warmup 3
python -m pytest -q
```

## Bounded Real-Media Validation

The real-media runner decodes actual files, streams capped Hugging Face image
rows, and downloads only the smallest capped set of loose Hub videos. It never
uploads or substitutes synthetic media.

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
- **Resume-safe** — detects existing shards on HF Hub, picks up where it left off
- **Colab-friendly** — save-upload-delete pattern keeps local disk clean
- **Fast** — batched CUDA preprocessing, shape-bucketed SDPA, TF32, and FP16
- **Extensible** — `register_encoder()` / `register_dataset()` for custom additions
- **Real video** — uniform full-duration PyAV sampling with optional NVDEC CUDA tensors

## License

Apache 2.0
