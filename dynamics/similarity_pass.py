"""Side study (exploratory): one pass that stores what the similarity measures need.

    python -m dynamics.similarity_pass --list a19 --models all \
        --imagenet-dir $IMAGENET1K_DIR --out-root $DYN_ROOT

For each public model of a frozen list (`a16`, `a17`, `a18`, `a19`), with ID
images only and with full precision, the pass writes
<out-root>/similarity/<list>/<id>.npz:

- `features`: the input of the head for the validation images of the stand-in
  tasks (10 for each class, `zoo.standin_indices`), and `labels`;
- `head_weight`, `head_bias`: the head as one linear layer;
- `metric`: for each triple of images (an anchor and two partners of other
  classes) and each point of a flat simplex between them, the 2 by 2 pullback
  metric of the head input along the two coordinates of the simplex, from
  central differences;
- `metric_input`: the same matrix for the input of the network (the inner
  products of the two image differences).

The simplex is in the input space of the network, after its normalization. A
combination of images with weights that sum to 1 is the same in pixel space and
after a normalization of each channel, so the points are the pixel blends of the
stand-in task with other weights. The passes run with exact float32 arithmetic
(no TF32), because the differences need it. No OOD image is read, and no score
is computed.
A model with an output file is skipped.

Plan: ../documentation/representation_similarity_side_study_2026-12-16.md
"""
from __future__ import annotations

import argparse
import json
import time
import traceback
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset

from dynamics import heads, zoo

FOLDER = "similarity"
#: Triples of images for the slices, and the seed of their draw.
TRIPLES = 500
SEED = 2026
#: The points of the simplex: the anchor, two edge middles, and the centre.
POINTS = ((0.0, 0.0), (0.5, 0.0), (0.0, 0.5), (1 / 3, 1 / 3))
#: The step of the central differences, in the coordinates of the simplex.
STEP = 0.05
#: Triples in one group of forward passes.
GROUP = 8


def triples_of(labels: np.ndarray, count: int = TRIPLES, seed: int = SEED
               ) -> np.ndarray:
    """Positions of an anchor and two partners for each triple. The three images
    have three different classes. The draw depends on the labels and the seed only,
    so it is the same for every model."""
    rng = np.random.default_rng(seed)
    labels = np.asarray(labels)
    out = np.empty((count, 3), dtype=np.int64)
    for row in range(count):
        anchor = int(rng.integers(len(labels)))
        first = int(rng.choice(np.flatnonzero(labels != labels[anchor])))
        second = int(rng.choice(np.flatnonzero(
            (labels != labels[anchor]) & (labels != labels[first]))))
        out[row] = anchor, first, second
    return out


def features_of(model: torch.nn.Module, head, images: torch.Tensor,
                device: torch.device, batch: int) -> torch.Tensor:
    """The input of the head for a tensor of images, in float32 on the CPU."""
    parts = []
    with torch.no_grad(), heads.Capture(head) as capture:
        for start in range(0, len(images), batch):
            model(images[start:start + batch].to(device))
            parts.append(capture.take().float().cpu())
    return torch.cat(parts)


def slice_inputs(anchor: torch.Tensor, first: torch.Tensor, second: torch.Tensor,
                 step: float = STEP) -> torch.Tensor:
    """The inputs of the central differences of one triple: for each point of
    `POINTS`, the point plus and minus `step` along each of the two coordinates
    (16 images, in the order point, coordinate, sign)."""
    directions = (first - anchor, second - anchor)
    out = []
    for a1, a2 in POINTS:
        point = anchor + a1 * directions[0] + a2 * directions[1]
        for direction in directions:
            out += [point + step * direction, point - step * direction]
    return torch.stack(out)


def metric_of(features: torch.Tensor, step: float = STEP) -> np.ndarray:
    """The pullback metric at each point of one triple, from the head inputs of
    `slice_inputs`: a (points, 2, 2) array in float64."""
    values = features.double().reshape(len(POINTS), 2, 2, -1)
    changes = (values[:, :, 0] - values[:, :, 1]) / (2 * step)   # (points, 2, d)
    return torch.einsum("pid,pjd->pij", changes, changes).numpy()


def gram(first: torch.Tensor, second: torch.Tensor) -> np.ndarray:
    """The 2 by 2 matrix of inner products of two tensors, in float64."""
    rows = torch.stack([first.double().flatten(), second.double().flatten()])
    return (rows @ rows.T).numpy()


def pullback(model: torch.nn.Module, head, dataset: Dataset, triples: np.ndarray,
             device: torch.device, batch: int) -> tuple[np.ndarray, np.ndarray]:
    """The pullback metrics of the head input, and the metrics of the input
    space, for every triple."""
    metrics = np.empty((len(triples), len(POINTS), 2, 2))
    inputs = np.empty((len(triples), 2, 2))
    per_triple = 4 * len(POINTS)
    for start in range(0, len(triples), GROUP):
        group = triples[start:start + GROUP]
        images = {int(position): dataset[int(position)][0]
                  for position in np.unique(group)}
        stacked = []
        for row, (anchor, first, second) in enumerate(group):
            a, b, c = images[int(anchor)], images[int(first)], images[int(second)]
            inputs[start + row] = gram(b - a, c - a)
            stacked.append(slice_inputs(a, b, c))
        found = features_of(model, head, torch.cat(stacked), device, batch)
        for row in range(len(group)):
            metrics[start + row] = metric_of(
                found[row * per_triple:(row + 1) * per_triple])
    return metrics, inputs


def probe(model: torch.nn.Module, head, dataset: Dataset, device: torch.device,
          batch: int, workers: int) -> tuple[torch.Tensor, np.ndarray]:
    """The head inputs and the labels of the probe images."""
    loader = DataLoader(dataset, batch_size=batch, shuffle=False, num_workers=workers)
    parts, labels = [], []
    with torch.no_grad(), heads.Capture(head) as capture:
        for images, targets in loader:
            model(images.to(device))
            parts.append(capture.take().float().cpu())
            labels.append(np.asarray(targets))
    return torch.cat(parts), np.concatenate(labels)


def run_model(entry: dict, imagenet: Path, target: Path, device: torch.device,
              workers: int = 8, batch: int | None = None,
              per_class: int = zoo.STANDIN_PER_CLASS, count: int = TRIPLES) -> None:
    """Write the file of one model. Does nothing if it exists."""
    if target.exists():
        print(f"[similarity] {entry['id']}: already complete", flush=True)
        return
    began = time.time()
    model, transform = zoo.load_model(entry)
    model = model.to(device).eval()
    head = zoo.head_of(model, entry)
    files, labels = zoo.id_files(Path(imagenet), "val")
    kept = zoo.standin_indices(np.asarray(labels), per_class)
    dataset = Subset(zoo.ImageFiles(files, labels, transform), kept.tolist())
    size = batch or entry.get("batch_size") or zoo.batch_size_of(entry["crop_size"][0])
    with heads.exact():
        features, found = probe(model, head, dataset, device, size, workers)
        triples = triples_of(found, count)
        metrics, inputs = pullback(model, head, dataset, triples, device, size)
        arithmetic = heads.arithmetic(device)   # the settings of these passes
    weight, bias = zoo.head_parameters(head)
    meta = {"model": entry["id"], "feature_dim": int(features.shape[1]),
            "images": len(dataset), "per_class": per_class, "triples": count,
            "seed": SEED, "points": POINTS, "step": STEP,
            "protocol": per_class == zoo.STANDIN_PER_CLASS and count == TRIPLES,
            "arithmetic": arithmetic,
            "seconds": round(time.time() - began, 1)}
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(".partial.npz")
    np.savez(partial, features=features.numpy().astype(np.float16),
             labels=found.astype(np.int16), triples=triples.astype(np.int32),
             metric=metrics, metric_input=inputs,
             head_weight=weight.numpy().astype(np.float16),
             head_bias=bias.numpy().astype(np.float32), meta=np.array(json.dumps(meta)))
    partial.rename(target)
    print(f"[similarity] {entry['id']}: {len(dataset)} images, feature "
          f"{features.shape[1]}, {count} triples, {meta['seconds']}s", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--list", choices=sorted(zoo.LISTS), required=True)
    parser.add_argument("--models", nargs="+", required=True, metavar="ID",
                        help="`pilot`, `all`, or ids of the frozen list")
    parser.add_argument("--imagenet-dir", required=True)
    parser.add_argument("--out-root", required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available()
                        else "cpu")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--per-class", type=int, default=zoo.STANDIN_PER_CLASS,
                        help="smoke runs only")
    parser.add_argument("--triples", type=int, default=TRIPLES, help="smoke runs only")
    args = parser.parse_args()
    load_list, pilot, _ = zoo.LISTS[args.list]
    entries = zoo.chosen(args.models, load_list(),
                         pilot() if args.models == ["pilot"] else ())
    device = torch.device(args.device)
    print(f"[similarity] {len(entries)} models of {args.list} on {device}",
          flush=True)
    failures = []
    for entry in entries:
        target = Path(args.out_root) / FOLDER / args.list / f"{entry['id']}.npz"
        try:
            run_model(entry, Path(args.imagenet_dir), target, device, args.workers,
                      args.batch_size, args.per_class, args.triples)
        except Exception:  # noqa: BLE001 - continue with the next model
            failures.append(entry["id"])
            print(f"[similarity] {entry['id']} FAILED\n{traceback.format_exc()}",
                  flush=True)
    print("[similarity] failures: " + (", ".join(failures) if failures else "none"),
          flush=True)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
