"""Built-in dataset configurations."""

from __future__ import annotations

from ..config import DatasetConfig

CAULDRON_SUBSETS: list[str] = [
    "ai2d",
    "aokvqa",
    "chart2text",
    "chartqa",
    "clevr",
    "clevr_math",
    "cocoqa",
    "datikz",
    "diagram_image_to_text",
    "docvqa",
    "dvqa",
    "figureqa",
    "finqa",
    "geomverse",
    "hateful_memes",
    "hitab",
    "iam",
    "iconqa",
    "infographic_vqa",
    "intergps",
    "localized_narratives",
    "mapqa",
    "mimic_cgd",
    "multihiertt",
    "nlvr2",
    "ocrvqa",
    "okvqa",
    "plotqa",
    "raven",
    "rendered_text",
    "robut_sqa",
    "robut_wikisql",
    "robut_wtq",
    "scienceqa",
    "screen2words",
    "spot_the_diff",
    "st_vqa",
    "tabmwp",
    "tallyqa",
    "tat_qa",
    "textcaps",
    "textvqa",
    "tqa",
    "vistext",
    "visual7w",
    "visualmrc",
    "vqarad",
    "vqav2",
    "vsr",
    "websight",
]

DEFAULT_DATASETS: dict[str, DatasetConfig] = {}

for _s in CAULDRON_SUBSETS:
    DEFAULT_DATASETS[f"the_cauldron__{_s}"] = DatasetConfig(
        hf_id="HuggingFaceM4/the_cauldron",
        image_column="images",
        split="train",
        subset=_s,
        multi_image=True,
        revision="847a98a779b1652d65111daf20c972dfcd333605",
    )

DEFAULT_DATASETS.update(
    {
        "textvqa": DatasetConfig(
            hf_id="lmms-lab-encoder/textvqa",
            image_column="image",
            split="train",
            revision="9c0699cd19768ac5ab97568f6b3cbac4c0062884",
        ),
        "gqa": DatasetConfig(
            hf_id="lmms-lab-encoder/GQA",
            image_column="image",
            split="train",
            subset="train_all_images",
            revision="a6e72d6e1b912da88af8b2f9eba05d5ea8ec2dd8",
        ),
        "a_okvqa": DatasetConfig(
            hf_id="HuggingFaceM4/A-OKVQA",
            image_column="image",
            split="train",
            revision="d1b0efa3a436e9101dfbde3752db7607da696c35",
        ),
        "vqav2": DatasetConfig(
            hf_id="lmms-lab/VQAv2",
            image_column="image",
            split="validation",
            revision="32665d35052eb4a6d4414851c3c829a72754915a",
        ),
        "coco": DatasetConfig(
            hf_id="detection-datasets/coco",
            image_column="image",
            split="train",
            revision="cf0b22332314a937e9dc8a1957b21725430bb41d",
        ),
        "okvqa": DatasetConfig(
            hf_id="lmms-lab-encoder/OK-VQA",
            image_column="image",
            split="val2014",
            revision="c9f858961f4095a9aeef615057b0822cce967096",
        ),
        "visual_genome": DatasetConfig(
            hf_id="ljnlonoljpiljm/visual_genome",
            image_column="image",
            split="train",
            revision="87c825ca1e070d9bc2f9d86f84e60b2346b96c45",
        ),
    }
)
