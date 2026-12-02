"""Amendment A19: the tables that a person made for the list of the new population.

The new population: public classifiers with 1,000 ImageNet classes whose training
used more than the ImageNet-1k labels from a random start. These are weights that
the eligibility rule of amendments A16, A17, and A18 excluded. It has five kinds:
distillation of a teacher classifier, image-text pretraining, weak or
semi-supervised extra data, more ImageNet classes, and self-supervised
pretraining.

Every table is fixed before any model of the list is evaluated. The list script
`dynamics.zoo_pool4_list` copies the rows into the frozen list.

Protocol: ../documentation/new_population_tabpfn_rule_amendment_2026-12-02.md
"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RECIPES_PATH = HERE / "zoo_pool4_recipes.json"
#: The kinds of training, in the order that decides the kind of a weight with
#: marks of several kinds: the first kind with a mark is the kind of the weight.
KINDS = ("distillation", "image_text", "weak", "more_classes", "self_supervised")
#: Kind -> the starts of a tag part that mark it. For distillation the marks also
#: count in the parts of the architecture name.
KIND_PREFIXES = {
    "distillation": ("dist", "kd", "ssld"),
    "image_text": ("laion", "openai", "clip", "datacomp", "webli", "metaclip", "dfn",
                   "merged2b", "commonpool", "siglip"),
    "weak": ("ig1b", "yfcc", "jft", "swag", "seer", "ssl", "swsl", "wsl",
             "instagram"),
    "more_classes": ("in21k", "in22k", "in12k", "in5k"),
    "self_supervised": ("mae", "mim", "fcmae", "dino", "ibot", "moco", "simclr",
                        "lvd"),
}
#: Kind -> tag parts that mark it as a whole part (`ns` is Noisy Student, which
#: trains on unlabeled JFT images with the labels of a teacher).
KIND_PARTS = {"weak": ("ns",)}
#: Tag parts that mark AdvProp or adversarial training: other recipes with
#: ImageNet-1k only, which are not in the population.
OTHER_RECIPE_PARTS = ("ap", "adv", "advprop")
#: The small networks that timm trains for its own tests.
TEST_PREFIX = "test_"
#: Largest number of parameters of a model, in millions (cost limit of the plan).
MAX_PARAMS_M = 350.0
#: Module -> how the layers with one output for each class make the output, for a
#: network with a second head for distillation: in evaluation the output is the
#: mean of the two heads.
COMBINE = {"deit": {"combine": "mean"}, "levit": {"combine": "mean"},
           "repvit": {"combine": "mean"}, "efficientformer": {"combine": "mean"},
           "efficientformer_v2": {"combine": "mean"},
           "swiftformer": {"combine": "mean"}, "pit": {"combine": "mean"}}
#: Lineage -> (type, reason), where the code test gives another type.
TYPE_FIXES: dict[str, tuple[str, str]] = {}
#: The fields of a recipe row that decide the recipe tag, as in amendment A17.
RECIPE_FIELDS = ("label_smoothing", "mixup", "cutmix")


def parts_of(tag: str) -> list[str]:
    return tag.lower().split("_")


def kind_of(architecture: str, tag: str) -> str:
    """The kind of training that the name of a weight marks, or an empty text if
    the name has no mark of training beyond ImageNet-1k labels from a random
    start."""
    parts = parts_of(tag)
    names = architecture.lower().split("_")
    for kind in KINDS:
        where = [*parts, *names] if kind == "distillation" else parts
        if any(part.startswith(KIND_PREFIXES[kind]) for part in where) or any(
                part in KIND_PARTS.get(kind, ()) for part in parts):
            return kind
    return ""


def tag_eligible(architecture: str, tag: str) -> bool:
    """True for a weight of the new population, as far as its name says: the tag
    names ImageNet-1k, the name has a mark of one of the five kinds, and the tag
    does not mark AdvProp or adversarial training."""
    parts = parts_of(tag)
    if "in1k" not in parts or architecture.startswith(TEST_PREFIX):
        return False
    if any(part in OTHER_RECIPE_PARTS for part in parts):
        return False
    return bool(kind_of(architecture, tag))


def recipe_tag(row: dict) -> str:
    """`yes` if the documented recipe has label smoothing, mixup, or CutMix, `no`
    if the documentation shows that it has none, and `unknown` in the other cases
    (the rule of amendment A17)."""
    values = [row[field] for field in RECIPE_FIELDS]
    if "yes" in values:
        return "yes"
    return "no" if all(value == "no" for value in values) else "unknown"


def load_rows(path: Path = RECIPES_PATH) -> dict[str, dict]:
    """The recipe rows by weight, or an empty table before the file exists."""
    return json.loads(Path(path).read_text())["weights"] if Path(path).exists() else {}


ROWS = load_rows()
