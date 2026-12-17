"""Side study (exploratory): the measures between models, from the files of
`dynamics.similarity_pass`.

    python -m dynamics.similarity_measures --root $DYN_ROOT/similarity \
        --out similarity_measures.npz

For all models with a file under <root>/<list>/, the command writes one small
file: the names, the distance 1 - linear CKA of the head inputs, the MSA distance
(the mean spectral ratio of the pullback metrics over the slice points), and the
descriptors of each model (the distortion of the slices, and four collapse
descriptors of the head inputs). It reads no target and no OOD result.

Plan: ../documentation/representation_similarity_side_study_2026-12-16.md
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

#: A metric with a determinant below this share of its squared trace has one
#: direction only. Its points are not used.
DEGENERATE = 1e-10
#: The names of the descriptors of one model, in the order of the output.
DISTORTION = ("distortion_anchor", "distortion_centre", "distortion_change")
COLLAPSE = ("nc_within_between", "nc_norm_spread", "nc_angle_spread", "nc_duality")
#: The positions of the anchor and of the centre in `similarity_pass.POINTS`.
ANCHOR, CENTRE = 0, 3


def usable(metric: np.ndarray) -> np.ndarray:
    """True for a 2 by 2 metric with two directions (finite, positive definite)."""
    trace = metric[..., 0, 0] + metric[..., 1, 1]
    det = metric[..., 0, 0] * metric[..., 1, 1] - metric[..., 0, 1] * metric[..., 1, 0]
    with np.errstate(invalid="ignore"):
        return np.isfinite(trace) & np.isfinite(det) & (det > DEGENERATE * trace ** 2)


def spectral_ratio(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """The spectral ratio distance of 2 by 2 metrics: 1 minus the smallest
    generalized eigenvalue of (first, second) divided by the largest. NaN where a
    metric is not usable.

    The eigenvalues of `second^-1 first` have the sum `t` and the product `p`, so
    the distance is `2 s / (t + s)` with `s = sqrt(t^2 - 4 p)`.
    """
    a, b, d = first[..., 0, 0], first[..., 0, 1], first[..., 1, 1]
    e, f, h = second[..., 0, 0], second[..., 0, 1], second[..., 1, 1]
    det_second = e * h - f * f
    with np.errstate(invalid="ignore", divide="ignore"):
        total = (a * h - 2 * b * f + d * e) / det_second
        product = (a * d - b * b) / det_second
        root = np.sqrt(np.clip(total ** 2 - 4 * product, 0, None))
        out = 2 * root / (total + root)
    return np.where(usable(first) & usable(second), out, np.nan)


def msa_matrix(metrics: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The MSA distance between every two models, and the share of the points of
    each pair that are used. `metrics` has one (points, 2, 2) array for each model."""
    count = len(metrics)
    distance, share = np.zeros((count, count)), np.ones((count, count))
    for row in range(count):
        found = spectral_ratio(metrics[row][None], metrics)      # (models, points)
        share[row] = np.isfinite(found).mean(axis=1)
        with np.errstate(invalid="ignore"):
            distance[row] = np.nanmean(found, axis=1)
    return (distance + distance.T) / 2, share


def linear_cka(first: torch.Tensor, second: torch.Tensor) -> float:
    """Linear centred kernel alignment of two feature tables with the same rows."""
    first = first.float() - first.float().mean(dim=0)
    second = second.float() - second.float().mean(dim=0)
    cross = (first.T @ second).pow(2).sum()
    return float(cross / ((first.T @ first).norm() * (second.T @ second).norm()))


def cka_matrix(tables: list[torch.Tensor], device: torch.device) -> np.ndarray:
    """The distance 1 - linear CKA between every two feature tables."""
    centred, norms = [], []
    for table in tables:
        value = table.to(device).float()
        value = value - value.mean(dim=0)
        norms.append((value.T @ value).norm())
        centred.append(value.half() if device.type == "cuda" else value)
    count = len(tables)
    out = np.zeros((count, count))
    for row in range(count):
        first = centred[row].float()
        for column in range(row + 1, count):
            cross = (first.T @ centred[column].float()).pow(2).sum()
            out[row, column] = out[column, row] = 1 - float(
                cross / (norms[row] * norms[column]))
    return out


def distortion(metric: np.ndarray, metric_input: np.ndarray) -> np.ndarray:
    """The three distortion descriptors of one model: the mean spectral ratio of
    the pullback metric against the metric of the input space at the anchors and
    at the centres, and the second minus the first."""
    found = spectral_ratio(metric, metric_input[:, None])            # (triples, points)
    with np.errstate(invalid="ignore"):
        anchor = np.nanmean(found[:, ANCHOR])
        centre = np.nanmean(found[:, CENTRE])
    return np.array([anchor, centre, centre - anchor])


def collapse(features: np.ndarray, labels: np.ndarray, weight: np.ndarray
             ) -> np.ndarray:
    """Four collapse descriptors of the head inputs: the within-class variance
    over the between-class variance, the relative spread of the norms of the
    centred class means, the spread of the cosines between them, and the mean
    cosine between a centred class mean and the centred row of the head."""
    features = features.astype(np.float64)
    classes = np.unique(labels)
    means = np.stack([features[labels == c].mean(axis=0) for c in classes])
    centred = means - features.mean(axis=0)
    within = np.mean([((features[labels == c] - means[k]) ** 2).sum(axis=1).mean()
                      for k, c in enumerate(classes)])
    between = (centred ** 2).sum(axis=1).mean()
    norms = np.linalg.norm(centred, axis=1)
    unit = centred / norms[:, None]
    cosines = (unit @ unit.T)[np.triu_indices(len(classes), 1)]
    rows = weight.astype(np.float64)[classes]
    rows = rows - rows.mean(axis=0)
    duality = np.mean((unit * (rows / np.linalg.norm(rows, axis=1)[:, None])).sum(axis=1))
    return np.array([within / between, norms.std() / norms.mean(), cosines.std(),
                     duality])


def files_of(root: Path) -> dict[str, Path]:
    """The file of each model under <root>/<list>/, by model name.

    Raises:
        ValueError: If two lists have a model with the same name.
    """
    out: dict[str, Path] = {}
    for path in sorted(Path(root).glob("*/*.npz")):
        if path.name.endswith(".partial.npz"):
            continue
        if path.stem in out:
            raise ValueError(f"two files for the model {path.stem}")
        out[path.stem] = path
    return out


def measures(files: dict[str, Path], device: torch.device) -> dict[str, np.ndarray]:
    """The arrays of the output file.

    Raises:
        ValueError: If the files do not have the same images and triples, or if a
            file comes from a smoke run.
    """
    names = sorted(files)
    tables, metrics, described, dims, reference = [], [], [], [], None
    for name in names:
        saved = np.load(files[name], allow_pickle=False)
        meta = json.loads(str(saved["meta"]))
        if not meta["protocol"]:
            raise ValueError(f"{name}: the file comes from a smoke run")
        key = (saved["labels"].tobytes(), saved["triples"].tobytes())
        if reference is not None and key != reference:
            raise ValueError(f"{name}: other images or triples than the first model")
        reference = key
        features = saved["features"]
        metric = saved["metric"]
        tables.append(torch.from_numpy(features))
        metrics.append(metric.reshape(-1, 2, 2))
        described.append(np.concatenate([
            distortion(metric, saved["metric_input"]),
            collapse(features, saved["labels"], saved["head_weight"])]))
        dims.append(features.shape[1])
    msa, share = msa_matrix(np.stack(metrics))
    return {"names": np.array(names), "cka": cka_matrix(tables, device), "msa": msa,
            "msa_share": share, "descriptors": np.stack(described),
            "descriptor_names": np.array([*DISTORTION, *COLLAPSE]),
            "feature_dim": np.array(dims)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--root", required=True, help="<out-root>/similarity")
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available()
                        else "cpu")
    args = parser.parse_args()
    files = files_of(Path(args.root))
    arrays = measures(files, torch.device(args.device))
    np.savez_compressed(args.out, **arrays)
    share = arrays["msa_share"]
    print(f"[similarity] {len(files)} models; smallest share of usable slice points "
          f"of a pair: {share.min():.3f}; wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
