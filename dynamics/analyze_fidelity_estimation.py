"""Nested development analysis of signed switching gain using saved A16 outputs.

Run python -m dynamics.analyze_fidelity_estimation from the code checkout.
Only the original development partition is read. All gate scores in this
module are oriented so larger values have higher priority for HF.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.linalg import solve

from dynamics import fidelity as f
from dynamics import fidelity_panel as panel
from dynamics import fidelity_pilot as pilot
from dynamics import fidelity_study as st
from dynamics import zoo_list

DESIGN = Path(__file__).parent / "frozen" / "fidelity_estimation.json"
PLAN = json.loads(DESIGN.read_text())
PENALTIES = PLAN["ridge_mean_loss_penalties"]
GATES = (*PLAN["controls"], PLAN["primary_gate"])
RATES = np.asarray(PLAN["exact_rate_percent"])
MSR = GATES.index("MSR")
WIDTHS = {"FE-MSR": 1, "FE-8": 8, "FE-23": 23}


def _folds(ids: list[str], labels: np.ndarray) -> np.ndarray:
    """Keep all partners of an image together and each class equally represented."""
    k = PLAN["folds"]
    if len(set(ids)) != len(ids) or len(labels) != len(ids):
        raise ValueError("expected one unique ID per image")
    groups, counts = np.unique(labels, return_counts=True)
    if not len(groups) or np.any(counts % k):
        raise ValueError("each class must divide evenly across folds")
    keys = [
        hashlib.sha256(f"{PLAN['seed']}|{image}".encode()).hexdigest() for image in ids
    ]
    order = np.lexsort((keys, labels))
    fold = np.empty(len(ids), dtype=np.int8)
    fold[order] = np.arange(len(ids)) % k
    return fold


def _development(source: Path) -> tuple[st.Sample, np.ndarray]:
    """Check the archived development manifest and each aligned model export."""
    folder = source / "development"
    manifest = folder / "manifest.json"
    if zoo_list.file_hash(manifest) != PLAN["development_manifest_sha256"]:
        raise ValueError("wrong development manifest")
    saved = json.loads(manifest.read_text())
    if (
        saved["plan"] != f.PLAN
        or saved["panel"] != st.PANEL
        or st.RATES != RATES.tolist()
        or f.CSFS[0] != "MSR"
    ):
        raise ValueError("the score, budget or partner specification changed")
    cases = panel._saved_cases(source, "development")
    sample, records = panel._collect(
        folder,
        pilot.roster(st.PANEL["hf"]),
        "development",
        cases,
        None,
        {},
        dict.fromkeys(st.MODELS),
        None,
        0,
        0,
    )
    if records != saved["models"]:
        raise ValueError("changed development exports")
    return sample, _folds(cases.ids, sample.labels)


def _basis(x: np.ndarray, train: np.ndarray) -> np.ndarray:
    """Build training mid-ECDF hinges, grouped by score, before standardization."""
    u = np.empty_like(x, dtype=float)
    for j, column in enumerate(x.T):
        ref = np.sort(column[train])
        u[:, j] = (
            ref.searchsorted(column) + ref.searchsorted(column, side="right")
        ) / (2 * len(ref))
    return np.maximum(u[:, :, None] - np.r_[0.0, PLAN["knots"]], 0).reshape(len(x), -1)


def _ridge_path(x: np.ndarray, y: np.ndarray, train: np.ndarray) -> np.ndarray:
    """Predict on excluded rows for each ridge penalty, then intercept only."""
    fit = x[train]
    keep = np.ptp(fit, axis=0) > 0
    fit = fit[:, keep]
    center, scale = fit.mean(0), fit.std(0)
    a = (fit - center) / scale
    b = (x[~train][:, keep] - center) / scale
    target = y[train]
    mean = target.mean(0)
    path = np.full((len(PENALTIES) + 1, len(b), y.shape[1]), mean)
    if keep.any():
        gram = a.T @ a / len(a)
        rhs = a.T @ (target - mean) / len(a)
        identity = np.eye(len(gram))
        for j, penalty in enumerate(PENALTIES):
            path[j] += b @ solve(gram + penalty * identity, rhs, assume_a="pos")
    return path


def _paths(
    x: np.ndarray, gain: np.ndarray, lf: np.ndarray, train: np.ndarray
) -> dict[str, np.ndarray]:
    """Reuse a single solve over all response columns for the 23-score controls."""
    basis = _basis(x, train)
    width = len(PLAN["knots"]) + 1
    paths = {
        name: _ridge_path(basis[:, : size * width], gain, train)
        for name, size in WIDTHS.items()
        if size < len(f.CSFS)
    }
    full = _ridge_path(basis, np.column_stack([gain, gain == 1, ~lf]), train)
    h = gain.shape[1]
    paths["FE-23"] = full[:, :, :h]
    paths["Fix-23"] = full[:, :, h : 2 * h]
    paths["LF-error-23"] = full[:, :, -1:]
    return paths


def _select(path: np.ndarray, target: np.ndarray, shared: bool) -> tuple[int, int]:
    """Minimize weighted out-of-fold MSE for a common and a residual penalty."""
    weights = st.WEIGHTS if target.shape[1] > 1 else np.ones(1)
    error = path - target
    common = error @ weights
    main_loss = np.mean(common**2, axis=1)
    residual_loss = np.mean((error - common[..., None]) ** 2 @ weights, axis=1)
    # Weighted residuals have mean zero, so the two squared losses add.
    loss = main_loss[:-1, None] + residual_loss
    loss[np.tril_indices(len(PENALTIES), -1)] = np.inf
    if shared:
        loss[:, :-1] = np.inf
    j, i = np.argwhere(loss.T <= loss.min() + f.TOL)[-1]
    return int(i), int(j)


def _predict(path: np.ndarray, pair: tuple[int, int]) -> np.ndarray:
    """Combine linear ridge predictions for the weighted mean and deviations."""
    i, j = pair
    if path.shape[2] == 1:
        return np.broadcast_to(path[i], (path.shape[1], len(st.HF)))
    if i == j:
        return path[i]
    return (path[i] @ st.WEIGHTS)[:, None] + (path[j] - (path[j] @ st.WEIGHTS)[:, None])


def _nested(
    x: np.ndarray, gain: np.ndarray, lf: np.ndarray, fold: np.ndarray, held: int
) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    """Tune inside one outer training split. Return validation and held priorities."""
    train = fold != held
    inner = fold[train]
    val_gain, val_lf = gain[train], lf[train]
    paths: dict[str, np.ndarray] = {}
    for k in np.unique(inner):
        fitted = _paths(x[train], val_gain, val_lf, inner != k)
        for name, values in fitted.items():
            if name not in paths:
                paths[name] = np.empty((len(values), len(inner), values.shape[2]))
            paths[name][:, inner == k] = values
    outer = _paths(x, gain, lf, train)
    val = np.empty((*val_gain.shape, len(GATES)))
    test = np.empty((*gain[~train].shape, len(GATES)))
    tuning = []
    for g, gate in enumerate(GATES):
        if gate == "MSR":
            val[:, :, g], test[:, :, g] = -x[train, :1], -x[~train, :1]
            continue
        key = "FE-23" if gate == "Shared-23" else gate
        target = val_gain
        if gate == "LF-error-23":
            target = ~val_lf[:, None]
        elif gate == "Fix-23":
            target = val_gain == 1
        pair = _select(paths[key], target, gate == "Shared-23")
        val[:, :, g] = _predict(paths[key], pair)
        test[:, :, g] = _predict(outer[key], pair)
        tuning.append(
            {
                "fold": held,
                "gate": gate,
                "shared": PENALTIES[pair[0]],
                "residual": (*PENALTIES, "intercept")[pair[1]],
            }
        )
    return val, test, tuning


def _counts(scores: np.ndarray, gain: np.ndarray) -> np.ndarray:
    """Return fixes and harms by rate, partner and gate with uniform ties."""
    calls = RATES * len(gain) // 100
    return np.stack(
        [
            f.prefix_counts(-priority, np.column_stack([y == 1, y == -1]), calls)
            for priority, y in zip(scores.transpose(1, 0, 2), gain.T, strict=True)
        ],
        axis=1,
    )


def _stops(val: np.ndarray, gain: np.ndarray) -> np.ndarray:
    """Choose the cheapest maximizing validation rate under each ceiling."""
    fixed, harmed = np.moveaxis(_counts(val, gain), -1, 0)
    net = (fixed - harmed) / len(gain)
    return np.stack(
        [
            (net[: j + 1] >= net[: j + 1].max(axis=0) - f.TOL).argmax(axis=0)
            for j in range(len(RATES))
        ]
    )


def _metrics(scores: np.ndarray, gain: np.ndarray, stops: np.ndarray) -> np.ndarray:
    """Compute rates, outcomes and matched MSR gains on one excluded batch."""
    counts = _counts(scores, gain)
    if np.any(counts[0]) or np.any(counts[-1] != counts[-1, :, :1]):
        raise ArithmeticError("endpoints disagree")
    capacity = np.arange(len(RATES))[:, None, None]
    if np.any(stops < 0) or np.any(stops > capacity):
        raise ValueError("infeasible operating point")
    rates = np.stack([np.broadcast_to(capacity, stops.shape), stops])
    h, g = np.indices(stops.shape[1:])
    fixed, harmed = np.moveaxis(counts[rates, h, g], -1, 0)
    matched = counts[rates, h, MSR]
    calls = RATES[rates] * len(gain) // 100
    random_gain = calls * gain.mean(0)[None, None, :, None]
    return np.stack(
        [calls, fixed, harmed, matched[..., 0] - matched[..., 1], random_gain], axis=-1
    )


def _tables(metrics: np.ndarray, lf: np.ndarray) -> tuple[list[dict], list[dict]]:
    """Summarize equal-sized held batches, first by partner then by lineage."""
    calls, fixed, harmed, matched, random = np.moveaxis(metrics, -1, 0)
    n = len(lf)
    net = fixed - harmed
    msr = net[..., MSR : MSR + 1]
    values = {
        "hf_rate": calls / n,
        "accuracy": (lf.sum() + net) / n,
        "fixed": fixed / n,
        "harmed": harmed / n,
        "random_accuracy": (lf.sum() + random) / n,
        "gain_msr_pp": 100 * (net - msr) / n,
        "routing_pp": 100 * (net - matched) / n,
        "spend_pp": 100 * (matched - msr) / n,
    }
    rows, pooled = [], []
    for t, mode in enumerate(("exact", "ceiling")):
        for r, q in enumerate(RATES):
            for g, gate in enumerate(GATES):
                key = {"mode": mode, "budget_percent": q, "gate": gate}
                columns = {k: v[t, r, :, g] for k, v in values.items()}
                for j, h in enumerate(st.HF):
                    rows.append(
                        dict(
                            **key,
                            hf=h,
                            lineage=st.LINEAGE[h],
                            **{k: v[j] for k, v in columns.items()},
                        )
                    )
                pooled.append(
                    dict(**key, **{k: v @ st.WEIGHTS for k, v in columns.items()})
                )
    return rows, pooled


def analyze(source: Path, out: Path) -> None:
    """Evaluate nested development predictions without touching test data.

    Args:
        source: Root of the original panel, containing development/manifest.json.
        out: Separate folder for the development matrices and policy summaries.

    Raises:
        ValueError: If the panel changed, the splits are invalid, or paths overlap.
        ArithmeticError: If gates disagree at an exact endpoint.
    """
    if source.resolve() in (out.resolve(), *out.resolve().parents):
        raise ValueError("keep analysis outputs outside the archived panel")
    sample, fold = _development(source)
    x = sample.scores
    lf = sample.correct[:, 0]
    gain = sample.correct[:, 1:].astype(np.int8) - lf[:, None]
    oof = np.empty((*gain.shape, len(GATES)))
    metrics, tuning, stops = [], [], []
    for k in range(PLAN["folds"]):
        held = fold == k
        val, predictions, choices = _nested(x, gain, lf, fold, k)
        chosen = _stops(val, gain[~held])
        metrics.append(_metrics(predictions, gain[held], chosen))
        oof[held] = predictions
        tuning.extend(choices)
        stops.append(RATES[chosen])
    rows, pooled = _tables(np.sum(metrics, axis=0), lf)
    out.mkdir(parents=True, exist_ok=True)
    st.write_csv(out / "by_partner.csv", rows)
    st.write_csv(out / "pooled.csv", pooled)
    st.write_csv(out / "tuning.csv", tuning)
    st.write_csv(
        out / "by_fold.csv",
        [
            {"fold": k, **row}
            for k, values in enumerate(metrics)
            for row in _tables(values, lf[fold == k])[1]
        ],
    )
    np.savez_compressed(
        out / "development.npz",
        lf_scores=x,
        csfs=f.CSFS,
        lf_correct=lf,
        gain=gain,
        hf=st.HF,
        weights=st.WEIGHTS,
        fold=fold,
        gates=GATES,
        priority=oof,
        rates=RATES,
        ceiling_percent=np.stack(stops),
        design_sha256=zoo_list.file_hash(DESIGN),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("runs/fidelity_panel"))
    parser.add_argument(
        "--out", type=Path, default=Path("runs/fidelity_estimation_dev")
    )
    args = parser.parse_args()
    analyze(args.source, args.out)
