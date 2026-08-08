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
        frames_per_clip=1,
        revision="2fc06364715b967f1860aea9cf38778875588b17",
    ),
    "qwen3.5-0.8b-video-128x64": EncoderConfig(
        model_id="Qwen/Qwen3.5-0.8B",
        embed_dim=1024,
        num_tokens=1,
        resolution=128,
        loader="qwen35",
        frames_per_clip=64,
        revision="2fc06364715b967f1860aea9cf38778875588b17",
    ),
    # ---- SigLIP2 ----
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
        model_id="facebook/dinov3-vitb16-pretrain-lvd1689m",
        embed_dim=768,
        num_tokens=197,
        resolution=224,
        revision="5931719e67bbdb9737e363e781fb0c67687896bc",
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
        ckpt_url="https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitb_dist_vitG_384.pt",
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
        ckpt_url="https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitl_dist_vitG_384.pt",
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
        ckpt_url="https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitg_384.pt",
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
        ckpt_url="https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitG_384.pt",
        encoder_key="target_encoder",
    ),
}
