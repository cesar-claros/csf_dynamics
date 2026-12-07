"""Amendment A20: class sets, recipes, data builders, and stages of the runs on
Food-101 and on OrganAMNIST. All data are fabricated."""
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import torch
from conftest import pattern
from PIL import Image

from dynamics import build_class_sets as cs
from dynamics import build_sets_food101 as bf
from dynamics import build_sets_medmnist as bm
from dynamics import draw_class_sets as dc
from dynamics import draw_recipes, run_stage, train
from dynamics.config import (
    A20_MEDICAL_FAR,
    A20_MEDICAL_NEAR,
    A20_PER_SET,
    A20_PILOT_SETS,
    EXTRA_LIMIT,
    RECIPES,
    RESERVED_SETS,
    STAGES,
    RunSpec,
    a15_set_of,
    a20_class_sets,
    a20_set_of,
    expected_classes,
    parse_run,
    required_sets,
    set_folder,
)
from dynamics.data import train_transform, training_set

#: SHA-256 of the frozen files, set after the draws and before any run.
RECIPES_SHA256 = "99a0cab4fc32c05fe37510f5b725422b94de2da647c7c21d55df47829b0800b3"
CLASS_SETS_SHA256 = "ba577fbc0908e08e27bf78722181425b2b56779daa8f7cc656d1a02ee757444b"
MEDICAL = (*A20_MEDICAL_FAR, *A20_MEDICAL_NEAR)


def names(letter: str, count: int, digits: int = 3) -> list[str]:
    return [f"{letter}{number:0{digits}d}" for number in range(1, count + 1)]


# ---- the frozen files ----

def test_frozen_recipes_of_amendment_a20():
    stored = json.loads(draw_recipes.A20_PATH.read_text())
    assert stored == draw_recipes.table_a20()        # the draw gives the frozen file
    assert draw_recipes.file_hash(draw_recipes.A20_PATH) == RECIPES_SHA256
    food, organ, pilot = names("F", 80), names("G", 32), names("M", 4, 2)
    assert list(stored["recipes"]) == food + organ + pilot and stored["seed"] == 20
    assert stored["space"] == draw_recipes.table()["space"]   # the range of A14
    assert (stored["per_set"], A20_PER_SET) == (8, 8)
    # Each class set has 8 recipes, two in each cell of kind and label smoothing.
    for part in (food, organ):
        cells = [(RECIPES[name].augment, RECIPES[name].label_smoothing > 0)
                 for name in part]
        for start in range(0, len(part), A20_PER_SET):
            assert Counter(cells[start:start + A20_PER_SET]) == dict.fromkeys(
                draw_recipes.CELLS, 2)
    # The pilot: one recipe of each cell. Each of its two class sets has one plain
    # and one augmented recipe, and one of the two has label smoothing.
    assert stored["pilot_sets"] == A20_PILOT_SETS == {
        "M01": 1, "M02": 2, "M03": 2, "M04": 1}
    for number in (1, 2):
        chosen = [RECIPES[name] for name in pilot if A20_PILOT_SETS[name] == number]
        assert sorted(recipe.augment for recipe in chosen) == [False, True]
        assert sorted(recipe.label_smoothing > 0 for recipe in chosen) == [False,
                                                                           True]
    new = food + organ + pilot
    for recipe in (RECIPES[name] for name in new):
        assert 1e-5 <= recipe.weight_decay <= 5e-3 and 0.01 <= recipe.lr <= 0.1
        assert recipe.label_smoothing == 0 or 0.05 <= recipe.label_smoothing <= 0.2
        assert (recipe.epochs, recipe.arch, recipe.lr_floor) == (200, "resnet18", 0)
    # No two new recipes are equal, and no earlier recipe has the same settings.
    earlier = {recipe for name, recipe in RECIPES.items() if name not in new}
    assert len({RECIPES[name] for name in new}) == 116
    assert not earlier & {RECIPES[name] for name in new}
    # The flip is a fixed field, not a drawn one. The Food-101 recipes have the
    # flip of every earlier recipe, and the organ recipes have none.
    assert all(RECIPES[name].flip for name in food)
    assert not any(RECIPES[name].flip for name in organ + pilot)
    assert all(recipe.flip for recipe in earlier)
    # The four drawn values of each recipe are those of the draw of the earlier
    # amendments with seed 20, as before the flip became a field.
    drawn = {**draw_recipes.draw(1, 80, 20, "F{:03d}"),
             **draw_recipes.draw(2, 32, 20, "G{:03d}"),
             **draw_recipes.draw(3, 4, 20, "M{:02d}")}
    assert {name: {key: value for key, value in settings.items() if key != "flip"}
            for name, settings in stored["recipes"].items()} == drawn
    assert stored["recipes"]["F001"] == {
        "augment": False, "weight_decay": 0.00012, "label_smoothing": 0.0,
        "lr": 0.051, "flip": True}
    assert stored["recipes"]["M04"] == {
        "augment": True, "weight_decay": 0.0049, "label_smoothing": 0.11,
        "lr": 0.015, "flip": False}


# ---- the training transform: no flip for the organ runs ----

def kinds(transform) -> list[str]:
    return [type(step).__name__ for step in transform.transforms]


def test_organ_recipes_train_with_no_flip(tiny_data):
    def steps(name: str) -> list[str]:
        recipe = RECIPES[name]
        dataset, _ = training_set(tiny_data, None, 32, recipe.augment,
                                  flip=recipe.flip)
        return kinds(dataset.transform)

    crop, mirror = "RandomResizedCrop", "RandomHorizontalFlip"
    # An augmented organ recipe, of the test or of the pilot: a crop and no flip.
    assert all(RECIPES[name].augment for name in ("G003", "G004", "M03", "M04"))
    assert steps("G003") == steps("G004") == steps("M03") == steps("M04") == [
        crop, "ToTensor"]
    # An augmented recipe of Food-101 and of an earlier stage has the flip.
    assert steps("F003") == steps("F004") == [crop, mirror, "ToTensor"]
    assert steps("S003") == steps("Q03") == steps("B") == [crop, mirror, "ToTensor"]
    assert kinds(train_transform(32, True)) == [crop, mirror, "ToTensor"]
    assert kinds(training_set(tiny_data, None, 32, True)[0].transform) == [
        crop, mirror, "ToTensor"]
    # A plain recipe has the evaluation transform with every value of the field.
    assert steps("G001") == steps("F001") == steps("A") == [
        "Resize", "CenterCrop", "ToTensor"]
    # An image that is dark on the left and bright on the right keeps its sides
    # with no flip. With the flip, some crops have them the other way.
    image = Image.fromarray(np.tile(np.linspace(0, 255, 64).astype(np.uint8),
                                    (64, 1))).convert("RGB")

    def bright_left(flip: bool) -> list[bool]:
        torch.manual_seed(0)
        transform = train_transform(32, True, flip)
        crops = [transform(image) for _ in range(40)]
        return [bool(crop[:, :, 0].mean() > crop[:, :, -1].mean()) for crop in crops]

    assert not any(bright_left(flip=False))
    assert any(bright_left(flip=True)) and not all(bright_left(flip=True))


def test_frozen_class_sets_of_amendment_a20(tmp_path):
    frozen = json.loads(dc.PATH.read_text())
    assert frozen == dc.draw_file()                  # the draw gives the frozen file
    assert cs.file_hash(dc.PATH) == CLASS_SETS_SHA256
    assert (frozen["amendment"], frozen["seed"]) == ("A20", 20)
    # Food-101: 10 sets of 10 classes, no class in two sets, one class not used.
    food = frozen["food101"]
    every = [name for classes in food["sets"].values() for name in classes]
    assert list(food["sets"]) == [str(number) for number in range(1, 11)]
    assert all(len(classes) == 10 and classes == sorted(classes)
               for classes in food["sets"].values())
    assert len(dc.FOOD101_CLASSES) == len(set(dc.FOOD101_CLASSES)) == 101
    assert len(set(every)) == 100 and set(every) < set(dc.FOOD101_CLASSES)
    assert food["unused"] == sorted(set(dc.FOOD101_CLASSES) - set(every))
    assert len(food["unused"]) == 1
    assert cs.list_hash(every) == food["class_list_sha256"]
    assert cs.list_hash(list(dc.FOOD101_CLASSES)) == food["source_sha256"]
    assert (food["train_images"], food["val_images"]) == (7500, 2500)
    assert food["source"].startswith("https://huggingface.co/datasets/ethz/food101")
    # OrganAMNIST: 4 sets, each with 10 of the 11 organs and another one left out.
    organ = frozen["organamnist"]
    assert organ["labels"] == {str(label): name
                               for label, name in enumerate(dc.ORGANS)}
    assert len(dc.ORGANS) == 11 and list(dc.ORGANS) == sorted(dc.ORGANS)
    assert list(organ["sets"]) == list(organ["left_out"]) == ["1", "2", "3", "4"]
    assert len(set(organ["left_out"].values())) == 4
    for number, classes in organ["sets"].items():
        assert len(classes) == 10 and classes == sorted(classes)
        assert set(classes) == set(dc.ORGANS) - {organ["left_out"][number]}
    assert (organ["train_images_per_class"], organ["val_images_per_class"]) == (
        947, 392)
    assert cs.list_hash([name for classes in organ["sets"].values()
                         for name in classes]) == organ["class_list_sha256"]
    assert "MedMNIST/blob/main/medmnist/info.py" in organ["source"]
    # The configuration reads the same sets, and each recipe has its classes.
    for source in ("food101", "organamnist"):
        assert a20_class_sets(source) == {
            int(number): tuple(classes)
            for number, classes in frozen[source]["sets"].items()}
        assert dc.load(source) == frozen[source]
    assert expected_classes("F001") == expected_classes("F008") == tuple(
        food["sets"]["1"])
    assert expected_classes("F009") == tuple(food["sets"]["2"])
    assert expected_classes("F080") == tuple(food["sets"]["10"])
    assert expected_classes("G001") == tuple(organ["sets"]["1"])
    assert expected_classes("G032") == tuple(organ["sets"]["4"])
    assert expected_classes("M02") == expected_classes("M03") == tuple(
        organ["sets"]["2"])
    # A class list that is not the recorded one stops a builder.
    frozen["food101"]["sets"]["1"][0] = food["unused"][0]
    changed = tmp_path / "changed.json"
    changed.write_text(json.dumps(frozen))
    with pytest.raises(SystemExit, match="recorded hash"):
        dc.load("food101", changed)
    assert dc.load("organamnist", changed) == organ


def test_stages_and_run_names_of_amendment_a20():
    assert [spec.name for spec in STAGES["f"]] == [
        f"{name}_seed0" for name in names("F", 80)]
    assert [spec.name for spec in STAGES["f_first"]] == ["F001_seed0"]
    assert [spec.name for spec in STAGES["g"]] == [
        f"{name}_seed0" for name in names("G", 32)]
    assert [spec.name for spec in STAGES["g_pilot"]] == [
        f"{name}_seed0" for name in names("M", 4, 2)]
    # The pilot runs are not test runs, and no run is in two image sources.
    runs = [set(STAGES[stage]) for stage in ("f", "g", "g_pilot", "s", "q", "p")]
    assert sum(len(stage) for stage in runs) == len(set().union(*runs))
    assert parse_run("F080_seed0") == RunSpec("F080", 0)
    assert parse_run("G032_seed0") == RunSpec("G032", 0)
    assert parse_run("M04_seed0") == RunSpec("M04", 0)
    for name in ("F081_seed0", "G033_seed0", "M05_seed0"):
        with pytest.raises(ValueError):
            parse_run(name)
    assert [a20_set_of(name) for name in ("F001", "F008", "F009", "F080")] == [
        ("food101", 1), ("food101", 1), ("food101", 2), ("food101", 10)]
    assert [a20_set_of(name) for name in ("G001", "G008", "G009", "G032")] == [
        ("organamnist", 1), ("organamnist", 1), ("organamnist", 2),
        ("organamnist", 4)]
    assert [a20_set_of(name) for name in ("M01", "M02", "M03", "M04")] == [
        ("organamnist", 1), ("organamnist", 2), ("organamnist", 2),
        ("organamnist", 1)]
    assert all(a20_set_of(name) is None for name in ("S001", "Q13", "P01", "Z1"))
    assert a15_set_of("F001") is None
    assert [set_folder(name) for name in ("F001", "F080", "G032", "M02", "S128",
                                          "Q13", "Z1")] == [
        "set01", "set10", "set04", "set02", "set32", "set2", None]
    # Only the OrganAMNIST runs need the medical OOD sets.
    assert MEDICAL == ("pathmnist", "bloodmnist", "chestmnist", "organ_left_out",
                       "organcmnist", "organsmnist")
    assert not set(MEDICAL) & set(RESERVED_SETS)
    assert required_sets("G001") == required_sets("M03") == MEDICAL
    assert required_sets("F001") == required_sets("S001") == ()


# ---- the builder of Food-101 ----

def fake_food(root: Path, classes: list[str], train: int, val: int) -> Path:
    """A folder with the layout of the official archive of Food-101."""
    rng = np.random.default_rng(0)
    lines: dict[str, list[str]] = {"train": [], "test": []}
    for index, name in enumerate(classes):
        folder = root / "images" / name
        folder.mkdir(parents=True)
        for item in range(train + val):
            ident = str(1000 * (index + 1) + item)
            pattern(rng, index / len(classes), 1 + index % 4, (48, 64)).save(
                folder / f"{ident}.jpg", quality=92)
            lines["train" if item < train else "test"].append(f"{name}/{ident}")
    (root / "meta").mkdir()
    for split, entries in lines.items():
        (root / "meta" / f"{split}.txt").write_text("\n".join(entries) + "\n")
    return root


def test_build_and_gate_d_of_food101_class_sets(tmp_path, monkeypatch, capsys):
    classes = ["apple_pie", "baklava", "pizza", "waffles", "gyoza"]
    source = fake_food(tmp_path / "food-101", classes, train=5, val=3)
    listed = bf.read_split(source / "meta" / "train.txt")
    assert list(listed) == classes and listed["pizza"] == [
        "3000", "3001", "3002", "3003", "3004"]
    sets = {"1": ["apple_pie", "baklava"], "2": ["pizza", "waffles"]}
    out = tmp_path / "sets"
    manifests = bf.build(source, out, sets, size=32, workers=2)
    assert sorted(path.name for path in out.iterdir()) == ["set01", "set02"]
    for number, chosen in ((1, sets["1"]), (2, sets["2"])):
        folder = out / f"set{number:02d}"
        assert manifests[number]["counts"] == {
            "train": dict.fromkeys(chosen, 5), "val": dict.fromkeys(chosen, 3)}
        assert json.loads((folder / "split_manifest.json").read_text()) == manifests[
            number]
        assert bf.check_set(folder, manifests[number], (5, 3)) == []
        # The official split: the test images are the validation images.
        for name in chosen:
            assert sorted(path.stem for path in (folder / "val" / name).iterdir()
                          ) == bf.read_split(source / "meta" / "test.txt")[name]
        image = next((folder / "train" / chosen[0]).iterdir())
        assert min(Image.open(image).size) == 32 and image.suffix == ".jpg"
    # A second build gives the same manifests, and the sets have other splits.
    assert bf.build(source, out, sets, size=32, workers=2) == manifests
    assert manifests[1]["split_sha256"] != manifests[2]["split_sha256"]
    # Gate D finds a wrong count and an image in both splits.
    folder = out / "set01"
    problems = bf.check_set(folder, manifests[1], (6, 3))
    assert "train: 10 images, not 12" in problems[0] and "not 6 images" in problems[1]
    twice = next((folder / "train" / "baklava").iterdir())
    (folder / "val" / "baklava" / twice.name).write_bytes(twice.read_bytes())
    assert any("training and in the validation" in text
               for text in bf.check_set(folder, manifests[1], (5, 3)))
    (folder / "val" / "baklava" / twice.name).unlink()
    # The command writes the manifest of the build, with gate D.
    monkeypatch.setattr(dc, "load", lambda source: {
        "sets": sets, "class_list_sha256": "the hash of the lists"})
    monkeypatch.setattr(dc, "FOOD101_TRAIN", 5)
    monkeypatch.setattr(dc, "FOOD101_VAL", 3)
    monkeypatch.setattr("sys.argv", ["build_sets_food101", "--source", str(source),
                                     "--out", str(out), "--workers", "2"])
    bf.main()
    printed = capsys.readouterr().out
    assert printed.count("gate D passes") == 2 and CLASS_SETS_SHA256 in printed
    assert "set02: 10 training and 6 validation images" in printed
    stored = json.loads((out / bf.MANIFEST).read_text())
    assert stored["sets"] == {str(number): manifest
                              for number, manifest in manifests.items()}
    assert (stored["source"], stored["gate_d"], stored["size"]) == ("food101", True,
                                                                    160)
    assert stored["class_sets_sha256"] == CLASS_SETS_SHA256
    monkeypatch.setattr(dc, "FOOD101_VAL", 4)
    with pytest.raises(SystemExit, match="gate D fails"):
        bf.main()
    assert json.loads((out / bf.MANIFEST).read_text())["gate_d"] is False


def test_food101_builder_refuses_a_wrong_source(tmp_path):
    source = fake_food(tmp_path / "food-101", ["pizza", "waffles"], train=3, val=2)
    out, meta = tmp_path / "sets", tmp_path / "food-101" / "meta"
    with pytest.raises(ValueError, match="gyoza is not in the meta file"):
        bf.build(source, out, {"1": ["gyoza", "pizza"]}, workers=1)
    (source / "images" / "pizza" / "1001.jpg").unlink()
    with pytest.raises(ValueError, match="1 listed images are not in the folder"):
        bf.build(source, out, {"1": ["pizza", "waffles"]}, workers=1)
    assert not out.exists()                          # nothing is written before
    train = (meta / "train.txt").read_text()
    (meta / "test.txt").write_text((meta / "test.txt").read_text() + "pizza/1000\n")
    with pytest.raises(ValueError, match="pizza has an image in both meta files"):
        bf.build(source, out, {"1": ["pizza", "waffles"]}, workers=1)
    (meta / "train.txt").write_text(train + "pizza/1000\n")
    with pytest.raises(ValueError, match="listed twice"):
        bf.read_split(meta / "train.txt")
    (meta / "train.txt").write_text(train + "images/pizza/1000\n")
    with pytest.raises(ValueError, match="not a line of the form"):
        bf.read_split(meta / "train.txt")


# ---- the builder of the MedMNIST sets ----

def organ_images(labels: np.ndarray, side: int, rng: np.random.Generator,
                 color: bool = False) -> np.ndarray:
    """Noisy 8-bit images whose level and stripe count follow the label."""
    wave = np.sin(np.outer(labels + 1, np.linspace(0, np.pi, side)))[:, None, :]
    images = (60 + 12 * labels[:, None, None] + 50 * wave
              + rng.normal(0, 8, (len(labels), side, side))).clip(0, 255)
    images = images.astype(np.uint8)
    return np.repeat(images[..., None], 3, axis=3) if color else images


def fake_npz(folder: Path, flag: str, labels: dict[str, list[int]], side: int = 20,
             color: bool = False, many_labels: bool = False) -> None:
    """A file with the six arrays of a MedMNIST file. `labels` has each split."""
    rng = np.random.default_rng(sum(flag.encode()))
    arrays = {}
    for split in ("train", "val", "test"):
        values = rng.permutation(np.array(labels.get(split, [0]), dtype=np.int64))
        arrays[f"{split}_images"] = organ_images(values, side, rng, color)
        arrays[f"{split}_labels"] = (
            rng.integers(0, 2, (len(values), 14)) if many_labels
            else values[:, None]).astype(np.uint8)
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(folder / bm.FILE.format(flag), **arrays)


def repeat(counts: list[int]) -> list[int]:
    """Labels with `counts[label]` images of each label."""
    return [label for label, count in enumerate(counts) for _ in range(count)]


def fake_medmnist(folder: Path, organs: dict[str, list[int]], views: list[int],
                  far: tuple[int, int, int], side: int = 20) -> Path:
    """The six files, with the given numbers of images of each organ."""
    fake_npz(folder, "organamnist", {split: repeat(counts)
                                     for split, counts in organs.items()}, side)
    for flag in ("organcmnist", "organsmnist"):
        fake_npz(folder, flag, {"test": repeat(views)}, side)
    fake_npz(folder, "pathmnist", {"test": [0] * far[0]}, side, color=True)
    fake_npz(folder, "bloodmnist", {"test": [0] * far[1]}, side, color=True)
    fake_npz(folder, "chestmnist", {"test": [0] * far[2]}, side, many_labels=True)
    return folder


SMALL = {"sets": {"1": ["bladder", "heart", "liver"],
                  "2": ["bladder", "heart", "spleen"]},
         "left_out": {"1": "spleen", "2": "liver"},
         "labels": {"0": "bladder", "1": "heart", "2": "liver", "3": "spleen"},
         "train_images_per_class": 5, "val_images_per_class": 3,
         "class_list_sha256": "the hash of the lists"}


def rows_of(folder: Path) -> list[int]:
    return sorted(int(path.stem.split("_")[1]) for path in folder.iterdir())


def test_build_and_gate_d_of_medmnist_sets(tmp_path, monkeypatch, capsys):
    source = fake_medmnist(tmp_path / "npz", {"train": [4, 9, 7, 8],
                                              "test": [2, 6, 5, 8]},
                           views=[3, 3, 3, 3], far=(9, 4, 7))
    out = tmp_path / "sets"
    built = bm.build(source, out, SMALL, limit=6, size=16, workers=2)
    first, second = built["sets"][1], built["sets"][2]
    # At most 5 training and 3 validation images; a class with fewer keeps all.
    assert first["counts"] == {"train": {"bladder": 4, "heart": 5, "liver": 5},
                               "val": {"bladder": 2, "heart": 3, "liver": 3}}
    assert first["available"] == {"train": {"bladder": 4, "heart": 9, "liver": 7},
                                  "val": {"bladder": 2, "heart": 6, "liver": 5}}
    assert second["counts"]["train"] == {"bladder": 4, "heart": 5, "spleen": 5}
    assert (first["left_out"], second["left_out"]) == ("spleen", "liver")
    # An OOD set has at most 6 images here; a smaller set keeps all.
    assert {name: (entry["images"], entry["used"])
            for name, entry in first["ood"].items()} == {
        "organ_left_out": (8, 6), "organcmnist": (9, 6), "organsmnist": (9, 6)}
    assert second["ood"]["organ_left_out"]["used"] == 5
    assert {name: (entry["images"], entry["used"])
            for name, entry in built["ood"].items()} == {
        "pathmnist": (9, 6), "bloodmnist": (4, 4), "chestmnist": (7, 6)}
    assert sorted(path.name for path in out.iterdir()) == ["ood", "set01", "set02"]
    # Each image is the row of its file name: the right split and the right label.
    with np.load(source / "organamnist_224.npz") as stored:
        train, test = stored["train_labels"][:, 0], stored["test_labels"][:, 0]
        pixels = stored["test_images"]
    for number, entry in built["sets"].items():
        folder = out / f"set{number:02d}"
        assert json.loads((folder / "split_manifest.json").read_text()) == entry
        for name in entry["classes"]:
            label = int(next(k for k, v in SMALL["labels"].items() if v == name))
            files = sorted((folder / "train" / name).iterdir())
            assert all(path.name.startswith("train_") for path in files)
            assert set(train[rows_of(folder / "train" / name)]) == {label}
            assert set(test[rows_of(folder / "val" / name)]) == {label}
        out_label = int(next(k for k, v in SMALL["labels"].items()
                             if v == entry["left_out"]))
        assert set(test[rows_of(folder / "ood" / "organ_left_out")]) == {out_label}
        assert bm.check_set(folder, entry, (5, 3), 6) == []
    with np.load(source / "organcmnist_224.npz") as stored:
        view = stored["test_labels"][:, 0]
    assert set(view[rows_of(out / "set01" / "ood" / "organcmnist")]) <= {0, 1, 2}
    assert set(view[rows_of(out / "set02" / "ood" / "organcmnist")]) <= {0, 1, 3}
    # A grey image stays grey and is resized. A color image keeps three channels.
    place = min((out / "set01" / "val" / "heart").iterdir())
    with Image.open(place) as image:
        assert (image.mode, image.size, place.suffix) == ("L", (16, 16), ".png")
        row = int(place.stem.split("_")[1])
        wanted = Image.fromarray(pixels[row]).resize((16, 16), Image.Resampling.LANCZOS)
        assert np.array_equal(np.asarray(image), np.asarray(wanted))
    with Image.open(next((out / "ood" / "pathmnist").iterdir())) as image:
        assert (image.mode, image.size) == ("RGB", (16, 16))
    with Image.open(next((out / "ood" / "chestmnist").iterdir())) as image:
        assert image.mode == "L"
    # A second build gives the same sets, and another seed gives other images.
    assert bm.build(source, out, SMALL, limit=6, size=16, workers=2) == built
    other = bm.build(source, tmp_path / "other", SMALL, seed=1, limit=6, size=16)
    assert other["sets"][1]["split_sha256"] != first["split_sha256"]
    assert other["sets"][1]["counts"] == first["counts"]
    # The two class sets take other images of a class that both have.
    assert rows_of(out / "set01" / "train" / "heart") != rows_of(
        out / "set02" / "train" / "heart")
    # Gate D finds another limit, a lost image, and an image of another split.
    folder = out / "set01"
    assert "train/heart: 5 images, not 4" in bm.check_set(folder, first, (4, 3), 6)
    assert bm.check_set(folder, first, (5, 3), 5) == [
        f"the OOD set {name} does not have the images of its manifest"
        for name in A20_MEDICAL_NEAR]
    lost = min((folder / "ood" / "organsmnist").iterdir())
    lost.rename(folder / "train" / "liver" / lost.name)
    problems = bm.check_set(folder, first, (5, 3), 6)
    assert "train: 15 images, not 14" in problems
    assert "train/liver: an image of another source split" in problems
    assert "the OOD set organsmnist does not have the images of its manifest" in (
        problems)
    (folder / "train" / "liver" / lost.name).rename(lost)
    assert not bm.check_ood(out / "ood" / "bloodmnist", built["ood"]["bloodmnist"], 3)
    # The command writes the manifest of the build, with gate D.
    monkeypatch.setattr(dc, "load", lambda source: SMALL)
    monkeypatch.setattr(bm, "EXTRA_LIMIT", 6)
    monkeypatch.setattr("sys.argv", ["build_sets_medmnist", "--source", str(source),
                                     "--out", str(out), "--workers", "2"])
    bm.main()                           # it keeps the images that are there
    printed = capsys.readouterr().out
    assert printed.count("gate D passes") == 2 and "FAILS" not in printed
    assert "set01 (without spleen): 14 training and 8 validation images" in printed
    stored = json.loads((out / bm.MANIFEST).read_text())
    assert stored["sets"] == {str(number): entry
                              for number, entry in built["sets"].items()}
    assert stored["ood"] == built["ood"] and stored["gate_d"] is True
    assert (stored["source"], stored["seed"], stored["ood_limit"]) == (
        "organamnist", 20, 6)
    assert stored["class_sets_sha256"] == CLASS_SETS_SHA256
    monkeypatch.setattr(dc, "load", lambda source: {**SMALL,
                                                    "left_out": {"1": "heart",
                                                                 "2": "liver"}})
    with pytest.raises(SystemExit, match="gate D fails"):
        bm.main()
    assert json.loads((out / bm.MANIFEST).read_text())["gate_d"] is False
    assert "the left-out organ is a class of the set" in capsys.readouterr().out


def test_medmnist_builder_refuses_another_format(tmp_path):
    source = fake_medmnist(tmp_path / "npz", {"train": [3, 3, 3, 0],
                                              "test": [2, 2, 2, 2]},
                           views=[1, 1, 1, 1], far=(2, 2, 2))
    images, labels = bm.load_split(source, "pathmnist", "test")
    assert images.shape == (2, 20, 20, 3) and labels.shape == (2, 1)
    assert bm.class_labels(labels).tolist() == [0, 0]
    with pytest.raises(ValueError, match="not one for an image"):
        bm.class_labels(bm.load_split(source, "chestmnist", "test")[1])
    # An organ of a class set with no image in a split.
    with pytest.raises(ValueError, match="spleen has no image in the split train"):
        bm.build(source, tmp_path / "sets", SMALL, size=16)
    # Images that are not 8-bit, and labels of another length.
    np.savez(source / "bloodmnist_224.npz", test_images=np.zeros((2, 20, 20, 3)),
             test_labels=np.zeros((2, 1), dtype=np.uint8))
    with pytest.raises(ValueError, match="not the documented format"):
        bm.load_split(source, "bloodmnist", "test")
    np.savez(source / "bloodmnist_224.npz",
             test_images=np.zeros((2, 20, 20), dtype=np.uint8),
             test_labels=np.zeros((3, 1), dtype=np.uint8))
    with pytest.raises(ValueError, match="not the documented format"):
        bm.load_split(source, "bloodmnist", "test")
    # The subsample keeps all rows below the limit, and it has a fixed seed.
    rows = np.arange(40)
    assert bm.subsample(rows[::-1], 40, (20, 1)).tolist() == rows.tolist()
    drawn = bm.subsample(rows, 10, (20, 1))
    assert len(set(drawn.tolist())) == 10 and drawn.tolist() == sorted(drawn)
    assert drawn.tolist() == bm.subsample(rows, 10, (20, 1)).tolist()
    assert drawn.tolist() != bm.subsample(rows, 10, (20, 2)).tolist()
    assert bm.subsample(rows, None, (20, 1)).tolist() == rows.tolist()


# ---- the stage runner with the OOD sets of each class set ----

def test_each_run_takes_the_extra_sets_of_its_class_set(tmp_path):
    for name in ("set01", "set02"):
        (tmp_path / name / "ood" / "organ_left_out").mkdir(parents=True)
    (tmp_path / "ood" / "pathmnist").mkdir(parents=True)
    extra = [("pathmnist", str(tmp_path / "ood" / "pathmnist")),
             ("organ_left_out", str(tmp_path / "{set}" / "ood" / "organ_left_out"))]
    first, ninth = RunSpec("G001", 0), RunSpec("G009", 0)
    assert run_stage.extra_sets(first, extra) == (
        ("pathmnist", tmp_path / "ood" / "pathmnist"),
        ("organ_left_out", tmp_path / "set01" / "ood" / "organ_left_out"))
    assert run_stage.extra_sets(ninth, extra)[1][1] == (
        tmp_path / "set02" / "ood" / "organ_left_out")
    assert run_stage.extra_sets(RunSpec("M03", 0), extra) == run_stage.extra_sets(
        ninth, extra)
    # A run of an earlier stage takes the folders as they are.
    assert run_stage.extra_sets(RunSpec("Z1", 0), extra[:1]) == (
        ("pathmnist", tmp_path / "ood" / "pathmnist"),)
    assert run_stage.extra_sets(RunSpec("S005", 0), extra)[1][1] == (
        tmp_path / "set02" / "ood" / "organ_left_out")
    with pytest.raises(ValueError, match="Z1_seed0 has no class set"):
        run_stage.extra_sets(RunSpec("Z1", 0), extra)
    with pytest.raises(ValueError, match="organ_left_out of G017_seed0 has no folder"):
        run_stage.extra_sets(RunSpec("G017", 0), extra)
    with pytest.raises(ValueError, match="has no folder"):
        run_stage.extra_sets(first, [("places", str(tmp_path / "places"))])
    # The medical sets that a list of runs needs.
    assert run_stage.missing_sets([RunSpec("F001", 0), RunSpec("S001", 0)], []) == []
    assert run_stage.missing_sets([first], list(MEDICAL)) == []
    assert run_stage.missing_sets([RunSpec("F001", 0), ninth],
                                  ["pathmnist", "organsmnist", "places"]) == [
        "bloodmnist", "chestmnist", "organ_left_out", "organcmnist"]


# ---- runs of the new kind on tiny data ----

def stage(monkeypatch, tiny_data, *extra: str, smoke: bool = True) -> None:
    settings = ["--epochs", "1", "--image-size", "32", "--save-epochs", "1",
                "--eval-epochs", "1"] if smoke else []
    monkeypatch.setattr("sys.argv", [
        "run_stage", *extra, "--imagewoof-dir", str(tiny_data.imagewoof),
        "--textures-dir", str(tiny_data.textures), "--workers", "0", "--device",
        "cpu", *settings])
    run_stage.main()


def test_food101_run_on_tiny_data(tiny_data, tmp_path, monkeypatch, capsys):
    classes = list(a20_class_sets("food101")[1])
    source = fake_food(tmp_path / "food-101", classes, train=24, val=12)
    sets = tmp_path / "sets"
    manifests = bf.build(source, sets, {"1": classes}, size=40, workers=2)
    assert bf.check_set(sets / "set01", manifests[1], (24, 12)) == []
    first, ninth = RunSpec("F001", 0), RunSpec("F009", 0)
    assert run_stage.id_folder(first, None, sets) == sets / "set01"
    assert run_stage.wrong_folder([first, ninth], None, sets) == ["F009_seed0"]
    # A protocol run needs the folder of its class set.
    with pytest.raises(SystemExit):
        stage(monkeypatch, tiny_data, "--only", "F009_seed0", "--out-root",
              str(tmp_path / "unused"), "--id-root", str(sets), smoke=False)
    assert "does not have the classes of these runs: F009_seed0" in (
        capsys.readouterr().err)
    places = tiny_data.imagenette.parent / "openood" / "places"
    stage(monkeypatch, tiny_data, "--stage", "f_first", "--out-root", str(tmp_path),
          "--id-root", str(sets), "--suite", "step0", "--extra-limit", "20",
          "--extra-set", f"places={places}")
    folder = tmp_path / "runs" / "F001_seed0"
    meta = json.loads((folder / "meta.json").read_text())
    assert meta["classes"] == classes and meta["train_images"] == 240
    assert (meta["recipe"], meta["lr"]) == ("F001", RECIPES["F001"].lr)
    assert meta["flip"] is True                      # the run records the setting
    out = json.loads((folder / "results_f64_step0" / "epoch_001.json").read_text())
    assert out["n_classes"] == 10 and out["errors"] == {}
    assert out["counts"] == {"val": 120, "blend": 120, "shuffle": 120,
                             "imagewoof": 60, "textures": 40, "places": 20,
                             "train": 240}
    counted = json.loads((folder / "manifest.json").read_text())["imagenette"]
    assert counted == manifests[1]["counts"]


def test_organamnist_run_on_tiny_data(tiny_data, tmp_path, monkeypatch, capsys):
    frozen = dc.load("organamnist")
    small = {**frozen, "sets": {key: frozen["sets"][key] for key in ("1", "2")},
             "train_images_per_class": 24, "val_images_per_class": 12}
    source = fake_medmnist(tmp_path / "npz", {"train": [26] * 11, "test": [14] * 11},
                           views=[3] * 11, far=(12, 12, 12), side=40)
    sets = tmp_path / "sets"
    built = bm.build(source, sets, small, size=40, workers=2)
    for number in (1, 2):
        assert bm.check_set(sets / f"set{number:02d}", built["sets"][number],
                            (24, 12), EXTRA_LIMIT) == []
    pilot = STAGES["g_pilot"]
    assert run_stage.wrong_folder(pilot, None, sets) == []
    assert run_stage.wrong_folder([RunSpec("G017", 0)], None, sets) == ["G017_seed0"]
    medical = [option for name in A20_MEDICAL_FAR
               for option in ("--extra-set", f"{name}={sets / 'ood' / name}")]
    medical += [option for name in A20_MEDICAL_NEAR
                for option in ("--extra-set", f"{name}={sets}/{{set}}/ood/{name}")]
    common = ["--out-root", str(tmp_path), "--id-root", str(sets)]
    # A protocol run stops with no training if a medical set is not given.
    with pytest.raises(SystemExit):
        stage(monkeypatch, tiny_data, "--stage", "g_pilot", *common, smoke=False)
    assert "these runs need the extra sets bloodmnist, chestmnist" in (
        capsys.readouterr().err)
    with pytest.raises(SystemExit):
        stage(monkeypatch, tiny_data, "--stage", "g_pilot", *common, "--suite",
              "step0", *medical[:-2], smoke=False)
    assert "need the extra sets organsmnist" in capsys.readouterr().err
    assert not (tmp_path / "runs").exists()
    # M04 is the augmented recipe with label smoothing of the first class set.
    seen, real = [], train.training_set

    def spy(*args, **kwargs):
        dataset, classes = real(*args, **kwargs)
        seen.append(kinds(dataset.transform))
        return dataset, classes

    monkeypatch.setattr(train, "training_set", spy)
    stage(monkeypatch, tiny_data, "--only", "M04_seed0", *common, "--suite", "step0",
          "--extra-limit", "20", *medical)
    folder = tmp_path / "runs" / "M04_seed0"
    meta = json.loads((folder / "meta.json").read_text())
    assert meta["classes"] == frozen["sets"]["1"] and meta["train_images"] == 240
    assert meta["augment"] and meta["label_smoothing"] > 0
    # The training of an organ run has no flip, and the run records the setting.
    assert seen == [["RandomResizedCrop", "ToTensor"]] and meta["flip"] is False
    out = json.loads((folder / "results_f64_step0" / "epoch_001.json").read_text())
    assert out["n_classes"] == 10 and out["errors"] == {}
    assert {name: out["counts"][name] for name in MEDICAL} == {
        "pathmnist": 12, "bloodmnist": 12, "chestmnist": 12, "organ_left_out": 14,
        "organcmnist": 20, "organsmnist": 20}
    assert set(MEDICAL) < {row["set"] for row in out["metrics"]}
    assert all("auroc_correct" in row for row in out["metrics"]
               if row["set"] in MEDICAL)
    # The run read the near sets of its own class set, with no ID class folder.
    counted = json.loads((folder / "manifest.json").read_text())
    assert counted["imagenette"] == built["sets"][1]["counts"]
    for name in A20_MEDICAL_NEAR:
        assert counted[name] == {
            "images": built["sets"][1]["ood"][name]["used"],
            "used": min(20, built["sets"][1]["ood"][name]["used"]),
            "id_class_folders": []}


# ---- gate D of the analysis: every run has the flip of its recipe ----

def test_gate_d_of_the_analysis_compares_the_flip(tmp_path):
    import pandas as pd
    from test_stage_p import meta_of

    from dynamics import analyze_f as af
    from dynamics import analyze_z as az

    images = dict.fromkeys(az.every_set(), 40)

    def problems(part: str, changes: dict[str, bool | None]) -> dict[str, str]:
        """The runs with a problem. `changes` has the flip that a run records in
        the place of the one of its recipe, or None for a run that records none."""
        chosen = af.PARTS[part]
        classes = list(a20_class_sets(chosen.source)[1])
        counts = {"train": dict.fromkeys(classes, 30),
                  "val": dict.fromkeys(classes, 10)}
        manifest = {"sets": {"1": {"counts": counts, "ood": {
            name: {"used": 50} for name in A20_MEDICAL_NEAR}}},
            "ood": {name: {"used": 50} for name in A20_MEDICAL_FAR}}
        letter = "F" if part == "food" else "G"
        runs = [f"{letter}{number:03d}_seed0" for number in range(1, 5)]
        medical = required_sets(parse_run(runs[0]).recipe)
        for run in runs:
            folder = tmp_path / part / "runs" / run
            folder.mkdir(parents=True, exist_ok=True)
            meta = meta_of(run, train_images=300)
            if run in changes:
                meta["flip"] = changes[run]
                if changes[run] is None:
                    del meta["flip"]
            (folder / "meta.json").write_text(json.dumps(meta))
            (folder / "manifest.json").write_text(json.dumps({"imagenette": counts}))
        facts = pd.DataFrame({
            "set": 1, "recipe": [parse_run(run).recipe for run in runs],
            "counts": [{"train": 300, "val": 100, **images,
                        **dict.fromkeys(medical, 50)}] * len(runs)}, index=runs)
        found = af.run_problems(af.Job(tmp_path / part, chosen, chosen.stage), facts,
                                manifest, images)
        return dict(zip(found["run"], found["problem"]))

    # Each fabricated run records the flip of its recipe: no problem.
    assert meta_of("G003_seed0")["flip"] is False and meta_of("F003_seed0")["flip"]
    assert problems("medmnist", {}) == problems("food", {}) == {}
    # An organ run with the flip, or of the code that had no such setting.
    assert problems("medmnist", {"G003_seed0": True, "G001_seed0": None}) == {
        "G001_seed0": "flip", "G003_seed0": "flip"}
    # A Food-101 run with no flip. A run of the earlier code had the flip.
    assert problems("food", {"F003_seed0": False, "F001_seed0": None}) == {
        "F003_seed0": "flip"}
