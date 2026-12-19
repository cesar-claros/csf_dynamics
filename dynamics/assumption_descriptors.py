"""Matching test, part B: validation statistics of the head inputs of the public
models (HPC).

For each model of the side study, this reads the stored head inputs of the 10,000
ID validation images and the stored head. It loads no model and no image. It
computes the statistics that the eight descriptors of the matching test need,
with the definitions of `dynamics.descriptors.validation_statistics`. One thing
differs: a class has 10 images here, so the class mean of an image leaves that
image out.

    python -m dynamics.assumption_descriptors --root $DYN_ROOT/similarity \
        --out assumption_descriptors.npz

Exploratory. Plan: ../documentation/assumption_matching_test_plan_2026-12-19.md
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from dynamics import similarity_measures as sm
from dynamics.descriptors import cosine_to, neighbor_agreement, spectrum

#: The statistics of the output file, in the order of its columns.
STATISTICS = ("accuracy", "max_softmax", "max_logit", "logit_norm", "margin",
              "norm_cv", "radial_tail", "effective_rank", "neighbor_agreement",
              "class_cosine")


def left_out_means(features: torch.Tensor, labels: torch.Tensor, n_classes: int
                   ) -> torch.Tensor:
    """Per row: the mean of the other rows of its class.

    Raises:
        ValueError: If a row is the only one of its class.
    """
    counts = torch.bincount(labels, minlength=n_classes)[labels]
    if (counts < 2).any():
        raise ValueError("a class has one image, so it has no other row")
    sums = torch.zeros(n_classes, features.shape[1], dtype=features.dtype)
    sums.index_add_(0, labels, features)
    return (sums[labels] - features) / (counts - 1)[:, None]


def statistics(features: np.ndarray | torch.Tensor, labels: np.ndarray | torch.Tensor,
               weight: np.ndarray | torch.Tensor, bias: np.ndarray | torch.Tensor,
               device: torch.device | None = None) -> dict[str, float]:
    """The statistics of one model, from its head inputs, its labels, and its head."""
    v = torch.as_tensor(np.asarray(features)).double()
    y = torch.as_tensor(np.asarray(labels)).long()
    w = torch.as_tensor(np.asarray(weight)).double()
    logits = v @ w.T + torch.as_tensor(np.asarray(bias)).double()
    probability = torch.softmax(logits, dim=1)
    top = logits.topk(2, dim=1).values
    centre = v.mean(dim=0)
    z = v - centre
    means = left_out_means(v, y, len(w))
    norms = z.norm(dim=1).numpy()
    radial = (v - means).norm(dim=1).numpy()
    return {
        "accuracy": float((logits.argmax(dim=1) == y).double().mean()),
        "max_softmax": float(probability.max(dim=1).values.mean()),
        "max_logit": float(top[:, 0].mean()),
        "logit_norm": float(logits.norm(dim=1).mean()),
        "margin": float(np.median((top[:, 0] - top[:, 1]).numpy())),
        "norm_cv": float(norms.std() / norms.mean()),
        "radial_tail": float(np.quantile(radial, 0.95) / np.median(radial)),
        "effective_rank": spectrum(v)["effective_rank"],
        "neighbor_agreement": neighbor_agreement(v, y, device=device),
        "class_cosine": float(np.median(cosine_to(z, means - centre).numpy())),
    }


def table(files: dict[str, Path], device: torch.device | None = None
          ) -> dict[str, np.ndarray]:
    """The arrays of the output file.

    Raises:
        ValueError: If a file comes from a smoke run.
    """
    rows, sizes = [], []
    for name, path in files.items():
        started = time.time()
        saved = np.load(path, allow_pickle=False)
        if not json.loads(str(saved["meta"]))["protocol"]:
            raise ValueError(f"{name}: the file comes from a smoke run")
        found = statistics(saved["features"], saved["labels"], saved["head_weight"],
                           saved["head_bias"], device)
        rows.append([found[key] for key in STATISTICS])
        sizes.append(saved["features"].shape[1])
        print(f"[descriptors] {name}: feature {sizes[-1]}, "
              f"{time.time() - started:.1f}s", flush=True)
    return {"names": np.array(list(files)), "columns": np.array(STATISTICS),
            "values": np.array(rows, dtype=np.float64),
            "feature_dim": np.array(sizes, dtype=np.int64)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--root", required=True,
                        help="the folder with one folder of model files for each list")
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available()
                        else "cpu")
    args = parser.parse_args()
    files = sm.files_of(Path(args.root))
    print(f"[descriptors] {len(files)} models on {args.device}", flush=True)
    arrays = table(files, torch.device(args.device))
    np.savez_compressed(args.out, **arrays)  # type: ignore[arg-type]
    finite = bool(np.isfinite(arrays["values"]).all())
    print(f"[descriptors] {len(files)} models, all values finite: {finite}: "
          f"{args.out}", flush=True)


if __name__ == "__main__":
    main()
