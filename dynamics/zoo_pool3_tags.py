"""Amendment A18, part 2: the tables that a person made for the third pool.

Every table is fixed before any model of the list is evaluated. The list script
`dynamics.zoo_pool3_list` copies the rows into the frozen list.

`zoo_pool3_facts.json` holds, for each weight that the draw looked at, what its
documentation says about label smoothing, mixup, CutMix, distillation, and other
training data, with the source, and the published accuracy of a weight that has
no row in the results file of timm. For a weight of the Hugging Face hub it also
holds the commit of the repository, the configuration of the network, and the
configuration of the image processor, as they were read on the hub.

Protocol: ../documentation/third_pool_frozen_rule_amendment_2026-11-27.md
"""
from __future__ import annotations

import json
from pathlib import Path

from dynamics.zoo_timm_tags import REMOVING_FIELDS, recipe_tag

HERE = Path(__file__).resolve().parent
FACTS_PATH = HERE / "zoo_pool3_facts.json"

#: Source T: timm module -> lineage. These modules have eligible weights and no
#: model in the list of amendment A17. LowFormer and CPUBone come from the same
#: authors and one design line, so they are one lineage.
TIMM_LINEAGES = {
    "fasternet": "fasternet", "cspnext": "cspnext", "iformer": "iformer",
    "lowformer": "lowformer", "cpubone": "lowformer", "crossvit": "crossvit",
    "efficientvim": "efficientvim", "dla": "dla", "dpn": "dpn"}
#: A part of an architecture name that marks distillation.
NAME_MARKS = ("dist",)
#: Tier X1: repository of the Hugging Face hub -> (lineage, architecture name,
#: model class, configuration class, keyword of the images).
HUB = {
    "microsoft/cvt-13": ("cvt", "cvt-13", "CvtForImageClassification",
                         "CvtConfig", "pixel_values"),
    "microsoft/cvt-21": ("cvt", "cvt-21", "CvtForImageClassification",
                         "CvtConfig", "pixel_values"),
    "microsoft/cvt-13-384": ("cvt", "cvt-13", "CvtForImageClassification",
                             "CvtConfig", "pixel_values"),
    "microsoft/cvt-21-384": ("cvt", "cvt-21", "CvtForImageClassification",
                             "CvtConfig", "pixel_values"),
    "deepmind/vision-perceiver-learned": (
        "perceiver", "perceiver-learned", "PerceiverForImageClassificationLearned",
        "PerceiverConfig", "inputs"),
    "deepmind/vision-perceiver-fourier": (
        "perceiver", "perceiver-fourier", "PerceiverForImageClassificationFourier",
        "PerceiverConfig", "inputs"),
    "deepmind/vision-perceiver-conv": (
        "perceiver", "perceiver-conv",
        "PerceiverForImageClassificationConvProcessing", "PerceiverConfig", "inputs"),
    **{f"nvidia/mit-b{size}": ("mit", f"mit-b{size}",
                               "SegformerForImageClassification", "SegformerConfig",
                               "pixel_values") for size in range(6)}}
#: Lineage -> reason, for a family of the plan that the build removes before the
#: draw. The plan demanded a check of the preprocessing of the MiT classifiers
#: before the family enters the list.
NOT_TAKEN = {
    "mit": ("the documentation gives no evaluation preprocessing and no accuracy "
            "that is measured for the released weights (the paper table has other "
            "expansion ratios than the released networks of sizes b0 to b4, and "
            "the image processor of the repositories is the one for "
            "segmentation); the first author also states that the training "
            "setting is the one of PVT v2, a lineage of the fit, and the encoder "
            "has the block of PVT v2 with a small change, so the family is a "
            "relative of that lineage")}
#: Tier X2: first part of an mmpretrain model name -> lineage. ViG and Pyramid ViG
#: come from one paper and are one lineage.
MM_LINEAGES = {"van": "van", "conformer": "conformer", "replknet": "replknet",
               "repmlp": "repmlp", "vig": "vig", "pvig": "vig", "hornet": "hornet"}
#: A part of an mmpretrain model name that marks pretraining on other data.
MM_MARKS = ("-pre_",)
#: Family -> how several layers with one output for each class make the output
#: of the network, from the code of the library (`dynamics.heads.COMBINE`).
COMBINE = {"crossvit": {"combine": "mean"},
           "efficientvim": {"combine": "softmax", "parameter": "weights"},
           "conformer": {"combine": "sum"}}
#: Lineage -> images in a batch, where the default batch needs too much memory.
#: Two Perceiver networks attend from 512 latent vectors to each of the 50,176
#: pixels. The batch size does not change a result (no layer uses the batch).
BATCH = {"perceiver": 32}
#: Lineage -> (type, reason), where the code test of amendment A17 gives another
#: type. The type follows the main operation that mixes the positions in the
#: blocks: self-attention between positions in a block gives `transformer`; with
#: no such attention, convolutions with a kernel above 1 give `convolutional`;
#: every other network is `other`. The code test reads class names and kernels.
TYPE_FIXES: dict[str, tuple[str, str]] = {
    "iformer": ("transformer", (
        "the layer SHMA of the last stages is self-attention between positions "
        "with one head; its class name is not a mark of the code test")),
    "van": ("convolutional", (
        "the layer with the class name SpatialAttention is a convolution with a "
        "large kernel; the network has no attention between positions")),
    "vig": ("other", (
        "the blocks are graph convolutions over the nearest patches in the feature "
        "space; the convolutions with a kernel above 1 are in the stem and in the "
        "downsampling only"))}


def load_facts(path: Path = FACTS_PATH) -> dict:
    return json.loads(Path(path).read_text())


FACTS = load_facts() if FACTS_PATH.exists() else {"weights": {}, "hub": {}}
ROWS: dict[str, dict] = FACTS["weights"]
HUB_FACTS: dict[str, dict] = FACTS["hub"]


def not_eligible(name: str) -> str:
    """Why the documentation removes a weight, or an empty text.

    A weight leaves if its documentation shows distillation or other training
    data, or if it has no row of documentation.
    """
    row = ROWS.get(name)
    if row is None:
        return "the documentation of the weight was not read"
    shown = [field.replace("_", " ") for field in REMOVING_FIELDS
             if row[field] == "yes"]
    return (f"the documentation shows {' and '.join(shown)} ({row['source']})"
            if shown else "")


def recipe(name: str) -> tuple[str, dict, str, str]:
    """The recipe tag of a weight, its fields, the source, and the evidence."""
    row = ROWS[name]
    fields = {field: row[field] for field in ("label_smoothing", "mixup", "cutmix")}
    return recipe_tag(row), fields, row["source"], row["evidence"]
