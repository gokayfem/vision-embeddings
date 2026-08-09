"""CLI entry point: ``python -m vision_embeddings``."""

from __future__ import annotations

import argparse
import os
from typing import Any

from .version import __version__

CAULDRON_SUBSETS: tuple[str, ...] | list[str] | None = None


def find_optimal_batch_size(*args: Any, **kwargs: Any) -> int:
    from .auto_batch import find_optimal_batch_size as implementation

    return implementation(*args, **kwargs)


def get_dataset(*args: Any, **kwargs: Any) -> Any:
    from .datasets import get_dataset as implementation

    return implementation(*args, **kwargs)


def list_datasets() -> list[str]:
    from .datasets import list_datasets as implementation

    return implementation()


def create_encoder(*args: Any, **kwargs: Any) -> Any:
    from .encoders import create_encoder as implementation

    return implementation(*args, **kwargs)


def get_encoder_config(*args: Any, **kwargs: Any) -> Any:
    from .encoders import get_encoder_config as implementation

    return implementation(*args, **kwargs)


def list_encoders() -> list[str]:
    from .encoders import list_encoders as implementation

    return implementation()


def process_dataset(*args: Any, **kwargs: Any) -> None:
    from .pipeline import process_dataset as implementation

    implementation(*args, **kwargs)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Cache vision/video encoder embeddings for VLM datasets",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"vision-embeddings {__version__}",
    )
    parser.add_argument(
        "--encoder",
        type=str,
        default="siglip2-so400m-384",
        help="Encoder name (default: siglip2-so400m-384)",
    )
    parser.add_argument(
        "--datasets",
        type=str,
        help="Comma-separated names, or: all | cauldron_all | standard",
    )
    parser.add_argument("--hf-org", type=str)
    parser.add_argument(
        "--batch-size",
        type=int,
        default=0,
        help="Images per batch (0 = auto-detect max that fits VRAM)",
    )
    parser.add_argument("--shard-size", type=int, default=1000)
    parser.add_argument(
        "--max-images",
        type=int,
        default=0,
        help="Maximum new embeddings to save per dataset (0 = unlimited)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Parallel media preparation workers (default: 4)",
    )
    parser.add_argument(
        "--save-mode",
        type=str,
        default="tokens",
        choices=["tokens", "pooled", "both"],
        help="tokens=full last_hidden_state, pooled=mean, both=both",
    )
    parser.add_argument("--output-dir", type=str, default="/tmp/embedding_cache")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument(
        "--compile", action="store_true", help="Enable torch.compile (off by default)"
    )
    parser.add_argument(
        "--dtype", type=str, default="float16", choices=["float16", "bfloat16"]
    )
    parser.add_argument(
        "--use-dali",
        action="store_true",
        help="Use NVIDIA DALI for GPU preprocessing (requires nvidia-dali)",
    )
    parser.add_argument(
        "--video-backend",
        choices=["pyav", "nvdec"],
        default="pyav",
        help="Video decoder: portable PyAV or optional NVIDIA NVDEC",
    )
    parser.add_argument("--list-datasets", action="store_true")
    parser.add_argument("--list-encoders", action="store_true")

    args = parser.parse_args()
    if args.list_datasets:
        for d in list_datasets():
            print(d)
        return
    if args.list_encoders:
        for name in list_encoders():
            c = get_encoder_config(name)
            print(f"  {name:25s}  {c.model_id}  [{c.loader}]")
        return
    available_encoders = list_encoders()
    if args.encoder not in available_encoders:
        choices = ", ".join(repr(name) for name in available_encoders)
        parser.error(
            f"argument --encoder: invalid choice: {args.encoder!r} "
            f"(choose from {choices})"
        )
    hf_token = os.environ.get("HF_TOKEN")

    if not args.datasets:
        parser.error("--datasets is required unless using a listing mode")
    if not args.hf_org:
        parser.error("--hf-org is required unless using a listing mode")
    if args.batch_size < 0:
        parser.error("--batch-size must be zero (auto) or positive")
    if args.max_images < 0:
        parser.error("--max-images must be zero (unlimited) or positive")
    if args.workers <= 0:
        parser.error("--workers must be positive")

    if args.shard_size <= 0:
        parser.error("--shard-size must be positive")

    standard = [
        "textvqa",
        "gqa",
        "a_okvqa",
        "vqav2",
        "coco",
        "okvqa",
        "visual_genome",
    ]
    if args.datasets == "all":
        ds_names = list_datasets()
    elif args.datasets == "cauldron_all":
        subsets = CAULDRON_SUBSETS
        if subsets is None:
            from .datasets import CAULDRON_SUBSETS as subsets

        ds_names = [f"the_cauldron__{s}" for s in subsets]
    elif args.datasets == "standard":
        ds_names = standard
    else:
        ds_names = [d.strip() for d in args.datasets.split(",")]

    import torch

    dtype = torch.float16 if args.dtype == "float16" else torch.bfloat16
    enc_config = get_encoder_config(args.encoder)

    encoder = create_encoder(
        args.encoder,
        device=args.device,
        dtype=dtype,
        compile_model=args.compile,
        use_dali=args.use_dali,
    )

    batch_size = args.batch_size
    if batch_size <= 0:
        print("Auto-detecting optimal batch size...")
        batch_size = find_optimal_batch_size(
            encoder,
            resolution=enc_config.resolution,
            frames_per_clip=enc_config.frames_per_clip,
            max_batch=16 if enc_config.frames_per_clip > 1 else 512,
        )

    print(f"Encoder   : {enc_config.model_id}  [{enc_config.loader}]")
    print(f"Batch size: {batch_size}")
    print(f"Datasets  : {len(ds_names)}")
    print(f"Save mode : {args.save_mode}")
    print(f"Upload    : {args.hf_org}/<encoder>-<dataset>\n")

    failures: list[str] = []
    for ds_name in ds_names:
        ds_config = get_dataset(ds_name)
        repo_id = f"{args.hf_org}/{args.encoder}-{ds_name}"
        try:
            process_dataset(
                encoder=encoder,
                dataset_config=ds_config,
                encoder_config=enc_config,
                dataset_name=ds_name,
                repo_id=repo_id,
                output_dir=args.output_dir,
                shard_size=args.shard_size,
                batch_size=batch_size,
                max_images=args.max_images,
                save_mode=args.save_mode,
                hf_token=hf_token,
                num_prep_workers=args.workers,
                video_backend=args.video_backend,
                delete_local=True,
            )
        except Exception as exc:
            failures.append(ds_name)
            print(f"ERROR {ds_name}: {exc}")

    if failures:
        parser.exit(1, f"Failed datasets: {', '.join(failures)}\n")


if __name__ == "__main__":
    main()
