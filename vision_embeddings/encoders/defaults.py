"""Built-in encoder configurations."""

from __future__ import annotations

from ..config import EncoderConfig

DEFAULT_ENCODERS: dict[str, EncoderConfig] = {
    # ---- Qwen3.5 unified image/video vision tower ----
    "qwen3.5-0.8b-image-256": EncoderConfig(
        model_id="Qwen/Qwen3.5-0.8B",
        embed_dim=1024,
        num_tokens=1,
        resolution=256,
        loader="qwen35",
        pooling="mean",
        frames_per_clip=1,
        revision="2fc06364715b967f1860aea9cf38778875588b17",
    ),
    "qwen3.5-0.8b-video-128x64": EncoderConfig(
        model_id="Qwen/Qwen3.5-0.8B",
        embed_dim=1024,
        num_tokens=1,
        resolution=128,
        loader="qwen35",
        pooling="mean",
        frames_per_clip=64,
        revision="2fc06364715b967f1860aea9cf38778875588b17",
    ),
    # ---- SigLIP2 ----
    "siglip2-base-256": EncoderConfig(
        model_id="timm/vit_base_patch16_siglip_256.v2_webli",
        embed_dim=768,
        num_tokens=256,
        resolution=256,
        loader="timm",
        hub_name="vit_base_patch16_siglip_256.v2_webli",
        revision="ac4cc431026674dcac29e34a00d3bd2048390eb3",
    ),
    "siglip2-so400m-384": EncoderConfig(
        model_id="google/siglip2-so400m-patch14-384",
        embed_dim=1152,
        num_tokens=729,
        resolution=384,
        revision="e8e487298228002f3d8a82e0cd5c8ea9c567f57f",
    ),
    # ---- SigLIP v1 ----
    "siglip-so400m-384": EncoderConfig(
        model_id="google/siglip-so400m-patch14-384",
        embed_dim=1152,
        num_tokens=729,
        resolution=384,
        revision="9fdffc58afc957d1a03a25b10dba0329ab15c2a3",
    ),
    # ---- CLIP ----
    "clip-vit-l-336": EncoderConfig(
        model_id="openai/clip-vit-large-patch14-336",
        embed_dim=1024,
        num_tokens=577,
        resolution=336,
        revision="ce19dc912ca5cd21c8a653c79e251e808ccabcd1",
    ),
    # ---- DINOv2 ----
    "dinov2-small": EncoderConfig(
        model_id="facebook/dinov2-small",
        embed_dim=384,
        num_tokens=257,
        resolution=224,
        revision="ed25f3a31f01632728cabb09d1542f84ab7b0056",
    ),
    "dinov2-base": EncoderConfig(
        model_id="facebook/dinov2-base",
        embed_dim=768,
        num_tokens=257,
        resolution=224,
        revision="f9e44c814b77203eaa57a6bdbbd535f21ede1415",
    ),
    "dinov2-large": EncoderConfig(
        model_id="facebook/dinov2-large",
        embed_dim=1024,
        num_tokens=257,
        resolution=224,
        revision="47b73eefe95e8d44ec3623f8890bd894b6ea2d6c",
    ),
    # ---- DINOv3 ----
    "dinov3-vitb16": EncoderConfig(
        model_id="timm/vit_base_patch16_dinov3.lvd1689m",
        embed_dim=768,
        num_tokens=261,
        resolution=256,
        loader="timm",
        hub_name="vit_base_patch16_dinov3.lvd1689m",
        revision="c6a5fb7d12bbd3cf3b0079253141c3332aaed7da",
    ),
    "dinov3-convnext-base-224": EncoderConfig(
        model_id="timm/convnext_base.dinov3_lvd1689m",
        embed_dim=1024,
        num_tokens=49,
        resolution=224,
        loader="timm",
        hub_name="convnext_base.dinov3_lvd1689m",
        revision="8e953102486d832f58e073cb4080f04001bb71ca",
    ),
    "aimv2-large-224": EncoderConfig(
        model_id="apple/aimv2-large-patch14-224",
        embed_dim=1024,
        num_tokens=256,
        resolution=224,
        revision="fcb5093a9c5b3efb7db5acee213849967fd18210",
    ),
    # ---- Nomic image/text-aligned embedding ----
    "nomic-embed-vision-v1.5": EncoderConfig(
        model_id="nomic-ai/nomic-embed-vision-v1.5",
        embed_dim=768,
        num_tokens=1,
        resolution=224,
        revision="e3a725bce72db07ca4adb1d83da08903f3ee02f8",
        trust_remote_code=True,
        code_revision="7710840340a098cfb869c4f65e87cf2b1b70caca",
        pooling="cls",
        normalize=True,
    ),
    # ---- Jina multilingual image/text embedding ----
    "jina-clip-v2": EncoderConfig(
        model_id="jinaai/jina-clip-v2",
        embed_dim=1024,
        num_tokens=1,
        resolution=512,
        revision="e10d47f5691d0454a0fb5d13f46f2199b74cb436",
        trust_remote_code=True,
        code_revision="39e6a55ae971b59bea6e44675d237c99762e7ee2",
        output_field="image_embeds",
        normalize=True,
    ),
    # ---- NVIDIA RADIO spatial features ----
    "c-radio-v4-so400m-512": EncoderConfig(
        model_id="nvidia/C-RADIOv4-SO400M",
        embed_dim=1152,
        num_tokens=1024,
        resolution=512,
        revision="c0457f5dc26ca145f954cd4fc5bb6114e5705ad8",
        trust_remote_code=True,
        code_revision="c0457f5dc26ca145f954cd4fc5bb6114e5705ad8",
        model_input_name="x",
        output_field="features",
        force_square=True,
        model_dtype="float32",
        autocast=True,
    ),
    "radio-v2.5-l-512": EncoderConfig(
        model_id="nvidia/RADIO-L",
        embed_dim=1024,
        num_tokens=1024,
        resolution=512,
        revision="e337932e3abb0c9d9f7d4bbcfad15aca783e91bc",
        trust_remote_code=True,
        code_revision="e337932e3abb0c9d9f7d4bbcfad15aca783e91bc",
        model_input_name="x",
        output_field="features",
        force_square=True,
        model_dtype="float32",
        autocast=True,
    ),
    # ---- EVA02 masked-image-modeling backbone ----
    "eva02-base-224": EncoderConfig(
        model_id="timm/eva02_base_patch14_224.mim_in22k",
        embed_dim=768,
        num_tokens=257,
        resolution=224,
        loader="timm",
        hub_name="eva02_base_patch14_224.mim_in22k",
        revision="0ecfe3fab2be96198054b55157bd448097ba1828",
    ),
    # ---- InternViT ----
    "internvit-300m-448": EncoderConfig(
        model_id="OpenGVLab/InternViT-300M-448px-V2_5",
        embed_dim=1024,
        num_tokens=1025,
        resolution=448,
        revision="8f86a5e87697180b439811ca69fabbfccd38d996",
        trust_remote_code=True,
    ),
    # ---- V-JEPA 2 (HuggingFace) ----
    "vjepa2-vitl-256": EncoderConfig(
        model_id="facebook/vjepa2-vitl-fpc64-256",
        embed_dim=1024,
        num_tokens=8192,
        resolution=256,
        loader="hf_video",
        frames_per_clip=64,
        revision="b3c1679b7c34d3255ef3547f27c7b226aefab26f",
    ),
    "vjepa2-vith-256": EncoderConfig(
        model_id="facebook/vjepa2-vith-fpc64-256",
        embed_dim=1280,
        num_tokens=8192,
        resolution=256,
        loader="hf_video",
        frames_per_clip=64,
        revision="b5eac8703e3efdc1547fbb6ddfbeb133dc0bdee5",
    ),
    "vjepa2-vitg-256": EncoderConfig(
        model_id="facebook/vjepa2-vitg-fpc64-256",
        embed_dim=1408,
        num_tokens=8192,
        resolution=256,
        loader="hf_video",
        frames_per_clip=64,
        revision="875c192b7b704b87d1e1d99345769632dd5f739a",
    ),
    "vjepa2-vitg-384": EncoderConfig(
        model_id="facebook/vjepa2-vitg-fpc64-384",
        embed_dim=1408,
        num_tokens=18432,
        resolution=384,
        loader="hf_video",
        frames_per_clip=64,
        revision="12ca91694b230e0d4b5b0078af6f4ae1d51e933d",
    ),
    # ---- V-JEPA 2.1 (torch.hub) ----
    "vjepa2.1-vitb-384": EncoderConfig(
        model_id="vjepa2.1-vitb-384",
        embed_dim=768,
        num_tokens=18432,
        resolution=384,
        loader="torch_hub",
        frames_per_clip=64,
        hub_repo="facebookresearch/vjepa2:204698b45b3712590f06245fbfba32d3be539812",
        hub_name="vjepa2_1_vit_base_384",
        ckpt_url=(
            "https://dl.fbaipublicfiles.com/vjepa2/"
            "vjepa2_1_vitb_dist_vitG_384.pt"
            "?versionId=xJBU4AkoA4gv5boeC6gOA7eElzWcubxY"
        ),
        encoder_key="ema_encoder",
    ),
    "vjepa2.1-vitl-384": EncoderConfig(
        model_id="vjepa2.1-vitl-384",
        embed_dim=1024,
        num_tokens=18432,
        resolution=384,
        loader="torch_hub",
        frames_per_clip=64,
        hub_repo="facebookresearch/vjepa2:204698b45b3712590f06245fbfba32d3be539812",
        hub_name="vjepa2_1_vit_large_384",
        ckpt_url=(
            "https://dl.fbaipublicfiles.com/vjepa2/"
            "vjepa2_1_vitl_dist_vitG_384.pt"
            "?versionId=rvOh9i1lxn4MTZlgKtGSNjnMHsZ5hvfL"
        ),
        encoder_key="ema_encoder",
    ),
    "vjepa2.1-vitg-384": EncoderConfig(
        model_id="vjepa2.1-vitg-384",
        embed_dim=1408,
        num_tokens=18432,
        resolution=384,
        loader="torch_hub",
        frames_per_clip=64,
        hub_repo="facebookresearch/vjepa2:204698b45b3712590f06245fbfba32d3be539812",
        hub_name="vjepa2_1_vit_giant_384",
        ckpt_url=(
            "https://dl.fbaipublicfiles.com/vjepa2/"
            "vjepa2_1_vitg_384.pt"
            "?versionId=SrdmM6QZPgtXI6ptRcKuO1CC3fL4i3gl"
        ),
        encoder_key="target_encoder",
    ),
    "vjepa2.1-vitG-384": EncoderConfig(
        model_id="vjepa2.1-vitG-384",
        embed_dim=1664,
        num_tokens=18432,
        resolution=384,
        loader="torch_hub",
        frames_per_clip=64,
        hub_repo="facebookresearch/vjepa2:204698b45b3712590f06245fbfba32d3be539812",
        hub_name="vjepa2_1_vit_gigantic_384",
        ckpt_url=(
            "https://dl.fbaipublicfiles.com/vjepa2/"
            "vjepa2_1_vitG_384.pt"
            "?versionId=WZJr_60fcNRK9s382UvGFJSBBNw.yIRW"
        ),
        encoder_key="target_encoder",
    ),
}
