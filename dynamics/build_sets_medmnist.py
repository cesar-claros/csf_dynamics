"""Amendment A20, part 2: the class sets of OrganAMNIST and the medical OOD sets.

On the HPC, after the download of the six files of MedMNIST (see README.md):

    python -m dynamics.build_sets_medmnist --source $MEDMNIST_DIR --out $A20_MED_DIR

`--source` holds `organamnist_224.npz`, `organcmnist_224.npz`,
`organsmnist_224.npz`, `pathmnist_224.npz`, `bloodmnist_224.npz`, and
`chestmnist_224.npz`. A file holds the arrays `train_images`, `train_labels`,
`val_images`, `val_labels`, `test_images`, and `test_labels`. The images are
(N, 224, 224) in a grey set and (N, 224, 224, 3) in a color set. The labels of an
organ set are (N, 1).

The script writes PNG files of 160 pixels, with the row of the source array in
the file name:

- `setNN/train/<organ>/` and `setNN/val/<organ>/` for each class set of
  `dynamics/frozen/a20_class_sets.json`, with the layout of imagenette2-160. The
  training images come from the `train` split and the validation images from the
  `test` split of OrganAMNIST. A class takes at most 947 training and 392
  validation images, by a random subsample with a fixed seed.
- `setNN/ood/organ_left_out/`: the test images of the organ that the class set
  leaves out. `setNN/ood/organcmnist/` and `setNN/ood/organsmnist/`: the test
  images of the 10 organs of the class set in the two other views.
- `ood/pathmnist/`, `ood/bloodmnist/`, and `ood/chestmnist/`: test images of
  three other sets, the same for every class set.

An OOD set has at most 5,000 images, the limit of an extra set of the pipeline,
by a random subsample with a fixed seed. A grey image stays a grey file. The data
code of the runs copies its channel to three channels.

Then the script checks gate D and writes `build_manifest.json`, with the image
counts and a hash of the file list of each set.

Protocol: ../documentation/other_image_sources_amendment_2026-12-02.md
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from dynamics import build_class_sets as cs
from dynamics import build_subset as bs
from dynamics import draw_class_sets as dc
from dynamics.build_sets_parquet import folder_of
from dynamics.config import A20_MEDICAL_FAR, A20_MEDICAL_NEAR, EXTRA_LIMIT
from dynamics.data import list_images

FILE = "{}_224.npz"
ID_FLAG = "organamnist"
LEFT_OUT, *VIEWS = A20_MEDICAL_NEAR
#: Split of the source file for each split folder of a class set.
SOURCE_SPLIT = {"train": "train", "val": "test"}
#: Split of the source file of every OOD set, and the folder of the OOD sets.
OOD_SPLIT = "test"
OOD = "ood"
MANIFEST = "build_manifest.json"


def load_split(source: Path, flag: str, split: str) -> tuple[np.ndarray, np.ndarray]:
    """The images and the labels of one split of one file of MedMNIST.

    Raises:
        ValueError: If the images are not square 8-bit images, grey or with three
            channels, or if the number of labels is not the number of images.
    """
    path = Path(source) / FILE.format(flag)
    with np.load(path) as stored:
        images, labels = stored[f"{split}_images"], stored[f"{split}_labels"]
    grey_or_color = images.ndim == 3 or (images.ndim == 4 and images.shape[3] == 3)
    if (images.dtype != np.uint8 or not grey_or_color
            or images.shape[1] != images.shape[2] or len(labels) != len(images)):
        raise ValueError(f"{path.name}, {split}: images {images.shape} "
                         f"{images.dtype} with {len(labels)} labels are not the "
                         "documented format")
    return images, labels


def class_labels(labels: np.ndarray) -> np.ndarray:
    """The label number of each image of a set with one label for an image.

    Raises:
        ValueError: If an image has more than one label.
    """
    flat = labels.reshape(len(labels), -1)
    if flat.shape[1] != 1:
        raise ValueError(f"labels of shape {labels.shape}: not one for an image")
    return flat[:, 0].astype(np.int64)


def subsample(rows: np.ndarray, limit: int | None, key: tuple[int, ...]) -> np.ndarray:
    """At most `limit` of the rows, drawn at random. `key` seeds the draw. Sorted."""
    if limit is None or len(rows) <= limit:
        return np.sort(rows)
    return np.sort(np.random.default_rng(list(key)).choice(rows, size=limit,
                                                           replace=False))


def save(array: np.ndarray, place: Path, size: int) -> None:
    """Write one image as a square PNG file of `size` pixels, if it is not there."""
    if place.exists():
        return
    image = Image.fromarray(array)
    if image.size != (size, size):
        image = image.resize((size, size), Image.Resampling.LANCZOS)
    image.save(place)


def write_rows(images: np.ndarray, rows: np.ndarray, folder: Path, split: str,
               size: int, workers: int = 8) -> list[str]:
    """Write the chosen rows of one split to a folder. Returns the file names."""
    Path(folder).mkdir(parents=True, exist_ok=True)
    names = [f"{split}_{row:06d}.png" for row in rows]
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(lambda job: save(images[job[0]], Path(folder) / job[1], size),
                      zip(rows, names)))
    return names


def write_ood(images: np.ndarray, rows: np.ndarray, folder: Path, limit: int | None,
              key: tuple[int, ...], size: int, workers: int = 8) -> dict:
    """Write one OOD set from rows of a test split. Returns its manifest entry."""
    names = write_rows(images, subsample(rows, limit, key), folder, OOD_SPLIT, size,
                       workers)
    return {"images": len(rows), "used": len(names), "list_sha256": cs.list_hash(names)}


def build(source: Path, out: Path, frozen: dict, seed: int = dc.SEED,
          limit: int | None = EXTRA_LIMIT, size: int = bs.SIZE,
          workers: int = 8) -> dict:
    """Write every class set and every medical OOD set.

    Args:
        source: Folder of the files of MedMNIST.
        out: Folder that gets the class sets and the OOD sets.
        frozen: The part `organamnist` of the frozen file of the class sets.
        seed: Seed of every subsample.
        limit: Largest number of images of an OOD set.
        size: Side of a written image in pixels.
        workers: Threads that write the images.

    Returns:
        `sets`, with the manifest of each class set by its number, and `ood`,
        with the entry of each OOD set that is the same for every class set.

    Raises:
        ValueError: If a file does not have the documented format, or if an organ
            has no image in a split.
    """
    source, out = Path(source), Path(out)
    label_of = {name: int(label) for label, name in frozen["labels"].items()}
    caps = {"train": frozen["train_images_per_class"],
            "val": frozen["val_images_per_class"]}
    numbers = sorted(int(number) for number in frozen["sets"])
    manifests = {number: {
        "set": number, "classes": frozen["sets"][str(number)],
        "left_out": frozen["left_out"][str(number)],
        "counts": {split: {} for split in cs.SPLITS},
        "available": {split: {} for split in cs.SPLITS}, OOD: {}}
        for number in numbers}
    lines: dict[int, list[str]] = {number: [] for number in numbers}
    for index, split in enumerate(cs.SPLITS):
        images, labels = load_split(source, ID_FLAG, SOURCE_SPLIT[split])
        labels = class_labels(labels)
        for number in numbers:
            entry = manifests[number]
            for name in entry["classes"]:
                rows = np.flatnonzero(labels == label_of[name])
                if not len(rows):
                    raise ValueError(f"{name} has no image in the split "
                                     f"{SOURCE_SPLIT[split]} of {ID_FLAG}")
                chosen = subsample(rows, caps[split],
                                   (seed, number, label_of[name], index))
                names = write_rows(images, chosen,
                                   out / folder_of(number) / split / name,
                                   SOURCE_SPLIT[split], size, workers)
                entry["available"][split][name] = len(rows)
                entry["counts"][split][name] = len(names)
                lines[number] += [f"{split}/{name}/{item}" for item in names]
            if SOURCE_SPLIT[split] == OOD_SPLIT:
                rows = np.flatnonzero(labels == label_of[entry["left_out"]])
                entry[OOD][LEFT_OUT] = write_ood(
                    images, rows, out / folder_of(number) / OOD / LEFT_OUT, limit,
                    (seed, number, 0), size, workers)
        print(f"[sets] wrote the {split} images of {len(numbers)} class sets",
              flush=True)
    for code, flag in enumerate(VIEWS, start=1):
        images, labels = load_split(source, flag, OOD_SPLIT)
        labels = class_labels(labels)
        for number in numbers:
            kept = [label_of[name] for name in manifests[number]["classes"]]
            manifests[number][OOD][flag] = write_ood(
                images, np.flatnonzero(np.isin(labels, kept)),
                out / folder_of(number) / OOD / flag, limit, (seed, number, code),
                size, workers)
        print(f"[sets] wrote the near set {flag} of {len(numbers)} class sets",
              flush=True)
    far = {}
    for code, flag in enumerate(A20_MEDICAL_FAR):
        images, _ = load_split(source, flag, OOD_SPLIT)
        far[flag] = write_ood(images, np.arange(len(images)), out / OOD / flag, limit,
                              (seed, 0, code), size, workers)
        print(f"[sets] wrote the far set {flag}: {far[flag]['used']} of "
              f"{far[flag]['images']} images", flush=True)
    for number in numbers:
        manifests[number]["split_sha256"] = cs.list_hash(sorted(lines[number]))
        (out / folder_of(number) / "split_manifest.json").write_text(
            json.dumps(manifests[number], indent=1))
    return {"sets": manifests, OOD: far}


def check_ood(folder: Path, entry: dict, limit: int | None) -> bool:
    """True if an OOD folder has the images of its manifest entry."""
    wanted = entry["images"] if limit is None else min(entry["images"], limit)
    return 0 < entry["used"] == wanted == len(list_images(folder))


def check_set(folder: Path, manifest: dict, caps: tuple[int, int],
              limit: int | None) -> list[str]:
    """Gate D for one folder. Returns the problems, and an empty list if none.

    Args:
        folder: Folder of one class set.
        manifest: The manifest of the set, from `build`.
        caps: Largest number of training and of validation images of a class.
        limit: Largest number of images of an OOD set.
    """
    classes, counts = manifest["classes"], manifest["counts"]
    totals = (sum(counts["train"].values()), sum(counts["val"].values()))
    problems = cs.check_set(folder, classes, [], totals)
    if manifest["left_out"] in classes:
        problems.append("the left-out organ is a class of the set")
    for split, cap in zip(cs.SPLITS, caps):
        root = Path(folder) / split
        for name in classes:
            found = cs.images_of(root / name) if (root / name).is_dir() else {}
            wanted = min(cap, manifest["available"][split][name])
            if not len(found) == counts[split][name] == wanted:
                problems.append(f"{split}/{name}: {len(found)} images, not {wanted}")
            if not all(item.startswith(f"{SOURCE_SPLIT[split]}_") for item in found):
                problems.append(f"{split}/{name}: an image of another source split")
    problems += [f"the OOD set {name} does not have the images of its manifest"
                 for name in A20_MEDICAL_NEAR
                 if not check_ood(Path(folder) / OOD / name, manifest[OOD][name],
                                  limit)]
    return problems


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--source", required=True,
                        help="folder with the six *_224.npz files of MedMNIST")
    parser.add_argument("--out", required=True,
                        help="folder that gets set01/ to set04/ and ood/")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    frozen = dc.load("organamnist")
    print(f"[sets] {dc.PATH.name} sha256 {cs.file_hash(dc.PATH)}", flush=True)
    out = Path(args.out)
    built = build(Path(args.source), out, frozen, limit=EXTRA_LIMIT,
                  workers=args.workers)
    caps = (frozen["train_images_per_class"], frozen["val_images_per_class"])
    failed = False
    for number, manifest in sorted(built["sets"].items()):
        problems = check_set(out / folder_of(number), manifest, caps, EXTRA_LIMIT)
        failed |= bool(problems)
        near = ", ".join(f"{name} {entry['used']}"
                         for name, entry in manifest[OOD].items())
        print(f"[sets] {folder_of(number)} (without {manifest['left_out']}): "
              f"{sum(manifest['counts']['train'].values())} training and "
              f"{sum(manifest['counts']['val'].values())} validation images, split "
              f"sha256 {manifest['split_sha256']}, near sets: {near}, gate D "
              + ("passes" if not problems else f"FAILS: {problems}"), flush=True)
    wrong = [name for name, entry in built[OOD].items()
             if not check_ood(out / OOD / name, entry, EXTRA_LIMIT)]
    if wrong:
        failed = True
        print(f"[sets] the far sets {wrong} do not have the images of their "
              "manifest", flush=True)
    (out / MANIFEST).write_text(json.dumps({
        "amendment": "A20", "source": ID_FLAG,
        "class_sets_sha256": cs.file_hash(dc.PATH),
        "class_list_sha256": frozen["class_list_sha256"], "seed": dc.SEED,
        "size": bs.SIZE, "ood_limit": EXTRA_LIMIT, "gate_d": not failed,
        "sets": {str(number): manifest for number, manifest in sorted(
            built["sets"].items())},
        OOD: built[OOD]}, indent=1) + "\n")
    if failed:
        raise SystemExit("gate D fails")
    print(f"[sets] done; wrote {MANIFEST}", flush=True)


if __name__ == "__main__":
    main()
