"""Amendment A20, part 1: the 10 class sets of Food-101, from the official folder.

On the HPC, after the download of the dataset (see README.md):

    python -m dynamics.build_sets_food101 --source $FOOD101_DIR --out $A20_FOOD_DIR

`--source` is the folder `food-101` of the official archive. It holds
`images/<class>/<id>.jpg`, `meta/train.txt`, and `meta/test.txt`. A line of a
meta file is `<class>/<id>`.

The script writes one folder for each class set of
`dynamics/frozen/a20_class_sets.json`, `set01` to `set10`, with the layout of
imagenette2-160. A set takes the official split: the 750 training images of each
class, and its 250 test images as the validation images. Images are resized as in
`build_subset.py`. Then it checks gate D for each folder and writes
`build_manifest.json`, with the image counts and a hash of the split of each set.

Protocol: ../documentation/other_image_sources_amendment_2026-12-02.md
"""
from __future__ import annotations

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

from dynamics import build_class_sets as cs
from dynamics import build_subset as bs
from dynamics import draw_class_sets as dc
from dynamics.build_sets_parquet import folder_of

#: Meta file of the official archive for each split folder of a class set.
META = {"train": "train.txt", "val": "test.txt"}
MANIFEST = "build_manifest.json"


def read_split(path: Path) -> dict[str, list[str]]:
    """The image ids of each class in one meta file, sorted.

    Raises:
        ValueError: If a line is not `<class>/<id>`, or if an image is listed twice.
    """
    found: dict[str, list[str]] = {}
    for line in Path(path).read_text().split():
        name, separator, item = line.partition("/")
        if not separator or not name or not item or "/" in item:
            raise ValueError(f"{path}: not a line of the form <class>/<id>: {line}")
        found.setdefault(name, []).append(item)
    for name, items in found.items():
        if len(set(items)) != len(items):
            raise ValueError(f"{path}: an image of {name} is listed twice")
        items.sort()
    return found


def write_image(job: tuple[str, str, int]) -> None:
    """Resize one image of the official folder and write it, if it is not there."""
    source, target, size = job
    place = Path(target)
    if not place.exists():
        place.parent.mkdir(parents=True, exist_ok=True)
        bs.resize(Path(source).read_bytes(), size).save(place, quality=bs.QUALITY)


def build(source: Path, out: Path, sets: dict[str, list[str]], size: int = bs.SIZE,
          workers: int = 8) -> dict[int, dict]:
    """Write the folder of every class set. Returns the manifest of each set.

    Raises:
        ValueError: If a class is not in a meta file, if an image is in both
            meta files, or if an image file is missing.
    """
    listed = {split: read_split(Path(source) / "meta" / name)
              for split, name in META.items()}
    jobs: list[tuple[str, str, int]] = []
    manifests = {}
    for number, classes in ((int(key), value) for key, value in sets.items()):
        lines: list[str] = []
        counts: dict[str, dict[str, int]] = {split: {} for split in cs.SPLITS}
        for name in classes:
            missing = [split for split in cs.SPLITS if name not in listed[split]]
            if missing:
                raise ValueError(f"class {name} is not in the meta file of {missing}")
            if set(listed["train"][name]) & set(listed["val"][name]):
                raise ValueError(f"class {name} has an image in both meta files")
            for split in cs.SPLITS:
                counts[split][name] = len(listed[split][name])
                for item in listed[split][name]:
                    image = Path(source) / "images" / name / f"{item}.jpg"
                    place = Path(out) / folder_of(number) / split / name / image.name
                    jobs.append((str(image), str(place), size))
                    lines.append(f"{split}/{name}/{image.name}")
        manifests[number] = {"set": number, "classes": classes, "counts": counts,
                             "split_sha256": cs.list_hash(sorted(lines))}
    absent = [image for image, _, _ in jobs if not Path(image).is_file()]
    if absent:
        raise ValueError(f"{len(absent)} listed images are not in the folder, for "
                         f"example {absent[0]}")
    with Pool(workers) as pool:
        for done, _ in enumerate(pool.imap_unordered(write_image, jobs, 64), 1):
            if done % 10000 == 0 or done == len(jobs):
                print(f"[sets] wrote {done}/{len(jobs)} images", flush=True)
    for number, manifest in manifests.items():
        (Path(out) / folder_of(number) / "split_manifest.json").write_text(
            json.dumps(manifest, indent=1))
    return manifests


def check_set(folder: Path, manifest: dict, per_class: tuple[int, int]) -> list[str]:
    """Gate D for one folder. Returns the problems, and an empty list if none.

    Args:
        folder: Folder of one class set.
        manifest: The manifest of the set, from `build`.
        per_class: Training and validation images that each class must have.
    """
    classes = manifest["classes"]
    totals = (per_class[0] * len(classes), per_class[1] * len(classes))
    problems = cs.check_set(folder, classes, [], totals)
    for split, wanted in zip(cs.SPLITS, per_class):
        uneven = sorted(name for name, count in manifest["counts"][split].items()
                        if count != wanted)
        if uneven:
            problems.append(f"{split}: not {wanted} images in the classes {uneven}")
    return problems


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--source", required=True,
                        help="the folder food-101 of the official archive")
    parser.add_argument("--out", required=True,
                        help="folder that gets set01/ to set10/")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    frozen = dc.load("food101")
    print(f"[sets] {dc.PATH.name} sha256 {cs.file_hash(dc.PATH)}", flush=True)
    manifests = build(Path(args.source), Path(args.out), frozen["sets"],
                      workers=args.workers)
    failed = False
    for number, manifest in sorted(manifests.items()):
        problems = check_set(Path(args.out) / folder_of(number), manifest,
                             (dc.FOOD101_TRAIN, dc.FOOD101_VAL))
        failed |= bool(problems)
        print(f"[sets] {folder_of(number)}: "
              f"{sum(manifest['counts']['train'].values())} training and "
              f"{sum(manifest['counts']['val'].values())} validation images, split "
              f"sha256 {manifest['split_sha256']}, gate D "
              + ("passes" if not problems else f"FAILS: {problems}"), flush=True)
    (Path(args.out) / MANIFEST).write_text(json.dumps({
        "amendment": "A20", "source": "food101",
        "class_sets_sha256": cs.file_hash(dc.PATH),
        "class_list_sha256": frozen["class_list_sha256"], "size": bs.SIZE,
        "gate_d": not failed,
        "sets": {str(number): manifest for number, manifest in sorted(
            manifests.items())}}, indent=1) + "\n")
    if failed:
        raise SystemExit("gate D fails")
    print(f"[sets] done; wrote {MANIFEST}", flush=True)


if __name__ == "__main__":
    main()
