"""Amendments A14, A15, and A20: draw the recipes, once.

    python -m dynamics.draw_recipes
    python -m dynamics.draw_recipes --amendment a15
    python -m dynamics.draw_recipes --amendment a20

Amendment A15 has 128 recipes, S001 to S128, with seed 15: every block of 4
recipes (a class set) has one recipe of each cell. Its file is
`dynamics/frozen/a15_recipes.json`.

Amendment A20 has three parts with seed 20: F001 to F080 (Food-101), G001 to
G032 (OrganAMNIST), and M01 to M04 (the pilot of OrganAMNIST). Every block of 8
recipes of the first two parts (a class set) has two recipes of each cell. A
recipe also has the field `flip`, which is not drawn: the Food-101 recipes have
the left-to-right flip of the earlier stages, and the organ recipes have none,
because six of the 11 organs are left and right pairs. Its file is
`dynamics/frozen/a20_recipes.json`. The rest of this text is amendment A14.

Each part has 48 recipes. Recipe number i belongs to cell (i - 1) mod 4 of kind
and label smoothing, so each cell has 12 recipes, and every block of 12 recipes
(a class set in part 2) has 3 of each cell. The weight decay and the peak learning
rate are log-uniform in their range, and a recipe with label smoothing takes its
value from a uniform range. Values are rounded to two significant digits.

The draw is written to `dynamics/frozen/a14_recipes.json`, which the configuration
reads. The file is frozen: this script does not write it a second time.

Protocol: ../documentation/random_recipes_new_classes_amendment_2026-11-22.md
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PATH = HERE / "frozen" / "a14_recipes.json"
SEED = 14
#: Letter of the recipes of each part.
PARTS = {1: "P", 2: "Q"}
PER_PART = 48
#: (augmented, with label smoothing), in the order of the recipe numbers.
CELLS = ((False, False), (False, True), (True, False), (True, True))
WEIGHT_DECAY = (1e-5, 5e-3)
LR = (0.01, 0.1)
SMOOTHING = (0.05, 0.20)


def two_digits(value: float) -> float:
    """The value with two significant digits."""
    return float(f"{value:.2g}")


def log_uniform(rng: np.random.Generator, low: float, high: float) -> float:
    return float(10 ** rng.uniform(np.log10(low), np.log10(high)))


def draw(part: int, count: int = PER_PART, seed: int = SEED,
         name: str | None = None) -> dict[str, dict]:
    """The recipes of one part, by name. `name` formats the recipe number."""
    rng = np.random.default_rng([seed, part])
    name = PARTS[part] + "{:02d}" if name is None else name
    recipes = {}
    for number in range(1, count + 1):
        augment, smooth = CELLS[(number - 1) % len(CELLS)]
        decay = two_digits(log_uniform(rng, *WEIGHT_DECAY))
        rate = two_digits(log_uniform(rng, *LR))
        level = round(float(rng.uniform(*SMOOTHING)), 2)
        recipes[name.format(number)] = {
            "augment": augment, "weight_decay": decay,
            "label_smoothing": level if smooth else 0.0, "lr": rate}
    return recipes


def table() -> dict:
    """The content of the frozen file."""
    return {"amendment": "A14", "seed": SEED,
            "space": {"weight_decay_log_uniform": list(WEIGHT_DECAY),
                      "lr_log_uniform": list(LR),
                      "label_smoothing_uniform": list(SMOOTHING),
                      "cells_augment_smoothing": [list(cell) for cell in CELLS]},
            "recipes": {**draw(1), **draw(2)}}


#: Amendment A15: its file, seed, and number of recipes (4 for each class set).
A15_PATH = HERE / "frozen" / "a15_recipes.json"
A15_SEED = 15
A15_COUNT = 128


def table_a15() -> dict:
    """The content of the frozen file of amendment A15."""
    return {"amendment": "A15", "seed": A15_SEED, "space": table()["space"],
            "recipes": draw(1, A15_COUNT, A15_SEED, "S{:03d}")}


#: Amendment A20: its file, its seed, and the name format and the number of the
#: recipes of each part (Food-101, OrganAMNIST, and the pilot of OrganAMNIST).
A20_PATH = HERE / "frozen" / "a20_recipes.json"
A20_SEED = 20
A20_PARTS = {1: ("F{:03d}", 80), 2: ("G{:03d}", 32), 3: ("M{:02d}", 4)}
#: The left-to-right flip of the augmented recipes of each part. It is fixed, not
#: drawn: an organ image with a flip can show the organ of the other side.
A20_FLIP = {1: True, 2: False, 3: False}
#: Recipes of one class set in the first two parts: two in each cell.
A20_PER_SET = 8
#: Class set of each pilot recipe. The four recipes are one of each cell. Each of
#: the two class sets has one plain and one augmented recipe, and one of the two
#: has label smoothing.
A20_PILOT_SETS = {"M01": 1, "M02": 2, "M03": 2, "M04": 1}


def table_a20() -> dict:
    """The content of the frozen file of amendment A20."""
    recipes: dict[str, dict] = {}
    for part, (name, count) in A20_PARTS.items():
        recipes.update({recipe: {**settings, "flip": A20_FLIP[part]} for recipe,
                        settings in draw(part, count, A20_SEED, name).items()})
    return {"amendment": "A20", "seed": A20_SEED, "space": table()["space"],
            "per_set": A20_PER_SET, "pilot_sets": A20_PILOT_SETS, "recipes": recipes}


def file_hash(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--amendment", choices=("a14", "a15", "a20"), default="a14")
    args = parser.parse_args()
    path, content = {"a14": (PATH, table), "a15": (A15_PATH, table_a15),
                     "a20": (A20_PATH, table_a20)}[args.amendment]
    if path.exists():
        raise SystemExit(f"{path.name} exists: the recipes are drawn once "
                         f"(sha256 {file_hash(path)})")
    path.write_text(json.dumps(content(), indent=1) + "\n")
    print(f"wrote {path.name}, sha256 {file_hash(path)}")


if __name__ == "__main__":
    main()
