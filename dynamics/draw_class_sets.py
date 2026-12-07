"""Amendment A20: draw the class sets of Food-101 and of OrganAMNIST, once.

    python -m dynamics.draw_class_sets

Food-101 has 10 class sets of 10 classes, with no class in two sets, drawn with
seed 20 from its 101 classes. One class is not used. A set takes the official
split: the 750 training images of each class, and its 250 test images as the
validation images.

OrganAMNIST (MedMNIST) has 11 organs. Four organs are drawn with seed 20, and
class set i has the 10 organs without organ i of the draw. The left-out organ is
a near OOD set of its class set. A class takes at most 947 training and 392
validation images, the counts of a class in the earlier runs.

The draw is written to `dynamics/frozen/a20_class_sets.json`. The file is frozen:
this script does not write it a second time. The class names below are the
official ones. Each list names the public page that it was read from.

Protocol: ../documentation/other_image_sources_amendment_2026-12-02.md
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from dynamics import build_class_sets as cs
from dynamics.config import A20_CLASS_SETS_PATH, A20_SETS

PATH = A20_CLASS_SETS_PATH
SEED = 20
#: The 101 classes of Food-101, in the order of their label numbers.
FOOD101_SOURCE = ("https://huggingface.co/datasets/ethz/food101 (dataset card, "
                  "names of the class label; read on 2026-12-07). The list `_NAMES` "
                  "of https://huggingface.co/datasets/nateraw/food101/blob/main/"
                  "food101.py is the same")
FOOD101_CLASSES = (
    "apple_pie", "baby_back_ribs", "baklava", "beef_carpaccio", "beef_tartare",
    "beet_salad", "beignets", "bibimbap", "bread_pudding", "breakfast_burrito",
    "bruschetta", "caesar_salad", "cannoli", "caprese_salad", "carrot_cake",
    "ceviche", "cheesecake", "cheese_plate", "chicken_curry", "chicken_quesadilla",
    "chicken_wings", "chocolate_cake", "chocolate_mousse", "churros",
    "clam_chowder", "club_sandwich", "crab_cakes", "creme_brulee", "croque_madame",
    "cup_cakes", "deviled_eggs", "donuts", "dumplings", "edamame", "eggs_benedict",
    "escargots", "falafel", "filet_mignon", "fish_and_chips", "foie_gras",
    "french_fries", "french_onion_soup", "french_toast", "fried_calamari",
    "fried_rice", "frozen_yogurt", "garlic_bread", "gnocchi", "greek_salad",
    "grilled_cheese_sandwich", "grilled_salmon", "guacamole", "gyoza", "hamburger",
    "hot_and_sour_soup", "hot_dog", "huevos_rancheros", "hummus", "ice_cream",
    "lasagna", "lobster_bisque", "lobster_roll_sandwich", "macaroni_and_cheese",
    "macarons", "miso_soup", "mussels", "nachos", "omelette", "onion_rings",
    "oysters", "pad_thai", "paella", "pancakes", "panna_cotta", "peking_duck",
    "pho", "pizza", "pork_chop", "poutine", "prime_rib", "pulled_pork_sandwich",
    "ramen", "ravioli", "red_velvet_cake", "risotto", "samosa", "sashimi",
    "scallops", "seaweed_salad", "shrimp_and_grits", "spaghetti_bolognese",
    "spaghetti_carbonara", "spring_rolls", "steak", "strawberry_shortcake", "sushi",
    "tacos", "takoyaki", "tiramisu", "tuna_tartare", "waffles")
#: Images of a class in the official split of Food-101.
FOOD101_TRAIN = 750
FOOD101_VAL = 250
#: The 11 organs of OrganAMNIST, OrganCMNIST, and OrganSMNIST. The place of an
#: organ is its label number, 0 to 10.
ORGAN_SOURCE = ("https://github.com/MedMNIST/MedMNIST/blob/main/medmnist/info.py "
                "(version 3.0.2, key `label` of the entry `organamnist`; read on "
                "2026-12-07). The entries `organcmnist` and `organsmnist` have the "
                "same labels")
ORGANS = ("bladder", "femur-left", "femur-right", "heart", "kidney-left",
          "kidney-right", "liver", "lung-left", "lung-right", "pancreas", "spleen")
#: Largest number of images of a class: the counts of a class in the earlier runs.
ORGAN_TRAIN = 947
ORGAN_VAL = 392


def draw_file() -> dict:
    """The content of the frozen file."""
    food = cs.draw_sets(list(FOOD101_CLASSES), n_sets=A20_SETS["food101"], seed=SEED)
    used = [name for classes in food.values() for name in classes]
    left = {number: drawn[0] for number, drawn in cs.draw_sets(
        list(ORGANS), n_sets=A20_SETS["organamnist"], size=1, seed=SEED).items()}
    organs = {number: sorted(name for name in ORGANS if name != out)
              for number, out in left.items()}
    return {
        "amendment": "A20", "seed": SEED,
        "food101": {
            "sets": food, "unused": sorted(set(FOOD101_CLASSES) - set(used)),
            "train_images": cs.SET_SIZE * FOOD101_TRAIN,
            "val_images": cs.SET_SIZE * FOOD101_VAL,
            "source_classes": len(FOOD101_CLASSES), "source": FOOD101_SOURCE,
            "source_sha256": cs.list_hash(list(FOOD101_CLASSES)),
            "class_list_sha256": cs.list_hash(used)},
        "organamnist": {
            "sets": organs, "left_out": left,
            "labels": {str(label): name for label, name in enumerate(ORGANS)},
            "train_images_per_class": ORGAN_TRAIN,
            "val_images_per_class": ORGAN_VAL,
            "source_classes": len(ORGANS), "source": ORGAN_SOURCE,
            "source_sha256": cs.list_hash(list(ORGANS)),
            "class_list_sha256": cs.list_hash(
                [name for classes in organs.values() for name in classes])}}


def load(source: str, path: Path = PATH) -> dict:
    """One image source of the frozen file, after a check of its hash.

    Args:
        source: `food101` or `organamnist`.

    Raises:
        SystemExit: If the class lists do not have the recorded hash.
    """
    part = json.loads(Path(path).read_text())[source]
    every = [name for classes in part["sets"].values() for name in classes]
    if cs.list_hash(every) != part["class_list_sha256"]:
        raise SystemExit(f"the frozen class lists of {source} do not have the "
                         "recorded hash")
    return part


def main() -> None:
    argparse.ArgumentParser(description=__doc__.split("\n")[0]).parse_args()
    if PATH.exists():
        raise SystemExit(f"{PATH.name} exists: the classes are drawn once "
                         f"(sha256 {cs.file_hash(PATH)})")
    PATH.write_text(json.dumps(draw_file(), indent=1) + "\n")
    print(f"wrote {PATH.name}, sha256 {cs.file_hash(PATH)}")


if __name__ == "__main__":
    main()
