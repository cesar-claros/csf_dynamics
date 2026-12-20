"""Analyze the A16 development pilot without modifying the HPC exports.

    python -m dynamics.analyze_fidelity

Only the paired development cases enter the exploratory rank sensitivity analysis.
The two HF partners have equal weight. All accuracy differences are in points.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.stats import kendalltau, rankdata

from dynamics import fidelity as f

RATES = np.array(f.PLAN["rate_percent"][1:-1])
PRIMARY = f.PLAN["primary_rate_percent"]
SEED = 20261220
SOURCE = Path("runs/fidelity_pilot")
OUTPUT = Path("dynamics/outputs/fidelity_pilot")
MODELS = (f.LF, *f.HF)
SHORT = ("r50", "vit")
MSR = f.CSFS.index("MSR")


@dataclass
class Cases:
    """LF scores and three boolean correctness columns in the order of MODELS."""

    scores: np.ndarray
    correct: np.ndarray
    labels: np.ndarray


def _digest(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def _check_csv(path: Path, rows: list[dict]) -> None:
    """Check every field of the exported rows against a fresh replay."""
    with path.open(newline="") as stream:
        for i, (saved, row) in enumerate(
            zip(csv.DictReader(stream), rows, strict=True), 2
        ):
            if not row.keys() <= saved.keys():
                raise ValueError(f"missing columns in {path}")
            for key, text in saved.items():
                value = row.get(key, "")
                if isinstance(value, (float, np.floating)):
                    equal = abs(float(text) - float(value)) <= 1e-10
                else:
                    equal = text == str(value)
                if not equal:
                    raise ValueError(f"replay mismatch in {path}, line {i}, {key}")


def verify(source: Path) -> tuple[Cases, dict[str, list[dict]]]:
    """Check hashes, order, labels and predictions, then replay every pilot CSV.

    Raises:
        ValueError: If any input differs from the frozen pilot or its replay.
    """
    manifest = json.loads((source / "manifest.json").read_text())
    plan_hash = hashlib.sha256(json.dumps(f.PLAN, sort_keys=True).encode()).hexdigest()
    if manifest["plan"] != f.PLAN or manifest["plan_sha256"] != plan_hash:
        raise ValueError("unexpected pilot configuration")
    images = f.PLAN["images"]
    classes = images["label_count"]
    labels = np.repeat(np.arange(classes), images["development"]["per_class"])
    correct = []
    for name in MODELS:
        path = source / f"{name}.npz"
        record = manifest["models"][name]
        if _digest(path) != record["file_sha256"]:
            raise ValueError(f"checksum mismatch in {path}")
        with np.load(path, allow_pickle=False) as data:
            meta = json.loads(data["metadata"].item())
            if (
                meta["model"] != name
                or meta["plan_sha256"] != plan_hash
                or meta["split"] != "development"
                or meta["development_checks"]["top1_mismatches"]
                or record != {**meta, "file_sha256": record["file_sha256"]}
            ):
                raise ValueError(f"invalid model metadata in {path}")
            if name == f.LF:
                ids, scores = data["ids"], data["scores"]
                if (
                    ids.shape != labels.shape
                    or not np.array_equal(ids, np.unique(ids))
                    or not np.array_equal(data["csfs"], f.CSFS)
                    or scores.dtype != np.float64
                ):
                    raise ValueError("unexpected LF IDs or scores")
            pred = data["prediction"]
            if (
                not np.array_equal(data["ids"], ids)
                or not np.array_equal(data["labels"], labels)
                or pred.shape != labels.shape
                or pred.dtype.kind not in "iu"
                or np.any((pred < 0) | (pred >= classes))
            ):
                raise ValueError(f"misaligned data or invalid predictions in {path}")
            correct.append(pred == labels)
    cases = Cases(scores, np.column_stack(correct), labels)
    tables = f.development_tables(scores, cases.correct[:, 0], cases.correct[:, 1:])
    if {k: len(v) for k, v in tables.items()} != manifest["rows"]:
        raise ValueError("unexpected table sizes")
    for table, rows in tables.items():
        _check_csv(source / f"{table}.csv", rows)
    return cases, tables


def resample(
    cases: Cases, rates: np.ndarray, draws: int, seed: int = SEED
) -> np.ndarray:
    """Return paired class-stratified accuracy draws, ordered by draw, rate, HF, CSF.

    Draw the original number of images per class with replacement. All scores
    and partners see the same sampled cases. Recompute LF cutoffs and fractional
    ties on each draw. Keep classifiers and fitted CSF reference statistics fixed.

    Raises:
        ValueError: If the development classes are unbalanced or draws is invalid.
    """
    labels, scores, correct = cases.labels, cases.scores, cases.correct
    _, sizes = np.unique(labels, return_counts=True)
    if draws < 1 or len(np.unique(sizes)) != 1:
        raise ValueError("need balanced classes and a positive draw count")
    per_class = int(sizes[0])
    n = len(labels)
    groups = np.argsort(labels, kind="stable").reshape(-1, per_class)
    rng = np.random.default_rng(seed)
    calls = n * rates // 100
    out = np.empty((draws, len(rates), len(f.HF), scores.shape[1]))
    for b in range(draws):
        within = rng.integers(per_class, size=groups.shape)
        keep = np.take_along_axis(groups, within, axis=1).ravel()
        y = correct[keep]
        selected = f.prefix_counts(scores[keep], y, calls)
        acc = (y[:, 0].sum() + selected[:, :, 1:] - selected[:, :, :1]) / n
        out[b] = acc.transpose(0, 2, 1)
    return out


def sensitivity(accuracy: np.ndarray) -> dict[str, np.ndarray]:
    """Summarize ranks and MSR contrasts, splitting first-place credit across ties."""
    a = np.round(accuracy, 12)
    ranks = rankdata(-a, axis=-1)
    top = a == a.max(axis=-1, keepdims=True)
    delta = 100 * (accuracy - accuracy[..., MSR : MSR + 1])
    return {
        "rank": ranks,
        "first_share": (top / top.sum(axis=-1, keepdims=True)).mean(axis=0),
        "rank_interval": np.quantile(ranks, [0.025, 0.5, 0.975], axis=0),
        "msr_interval": np.quantile(delta, [0.025, 0.5, 0.975], axis=0),
    }


def _names(mask: np.ndarray) -> str:
    return " / ".join(name for name, flag in zip(f.CSFS, mask, strict=True) if flag)


def agreement(accuracy: np.ndarray) -> dict:
    """Compare HF orderings. Count strict reversals only for untied score pairs.

    Args:
        accuracy: Two by number of CSFs array of accuracy fractions.

    Returns:
        Average-rank association, strict pair counts and the descriptive benefit
        of optimizing a separate score for each partner at this budget.
    """
    a = np.round(accuracy, 12)
    ranks = rankdata(-a, axis=1)
    shift = np.abs(ranks[0] - ranks[1])
    i, j = np.triu_indices(a.shape[1], k=1)
    product = (a[0, i] - a[0, j]) * (a[1, i] - a[1, j])
    have_order = bool(np.all(np.ptp(a, axis=1) > 0))
    mean = a.mean(axis=0)
    separate = a.max(axis=1).mean()
    return {
        "r50_leaders": _names(a[0] == a[0].max()),
        "vit_leaders": _names(a[1] == a[1].max()),
        "shared_leaders": _names(mean >= mean.max() - f.TOL),
        "spearman": np.corrcoef(ranks)[0, 1] if have_order else None,
        "kendall_tau_b": kendalltau(*ranks).statistic if have_order else None,
        "strict_reversals": int((product < 0).sum()),
        "comparable_pairs": int((product != 0).sum()),
        "mean_abs_rank_change": shift.mean() if have_order else None,
        "max_abs_rank_change": shift.max() if have_order else None,
        "largest_movers": _names(shift == shift.max()) if have_order else "",
        "partner_over_shared_pp": round(100 * (separate - mean.max()), 10),
        "partner_over_msr_pp": round(100 * (separate - mean[MSR]), 10),
    }


def _gate(score: np.ndarray, k: int) -> np.ndarray:
    """Direct threshold calculation, independent of the cumulative replay."""
    if k == 0:
        return np.zeros_like(score, dtype=float)
    cut = np.partition(score, k - 1)[k - 1]
    low, tied = score < cut, score == cut
    return low + tied * ((k - low.sum()) / tied.sum())


def crossover(cases: Cases, rate: int, a: np.ndarray, boot: np.ndarray) -> dict:
    """Decompose the two selected gates' signed margins using HF disagreements.

    All margins compare the ResNet-50 winner minus the ViT winner. A positive
    ResNet margin and a negative ViT margin constitute a strict crossover.
    """
    x, y = (int(np.flatnonzero(v >= v.max() - f.TOL)[0]) for v in a)
    k = len(cases.labels) * rate // 100
    r = _gate(cases.scores[:, x], k)
    v = _gate(cases.scores[:, y], k)
    diff = r - v
    rh, vh = cases.correct[:, 1:].T
    margins = 100 * (a[:, x] - a[:, y])
    direct = 100 * np.mean(diff * (rh.astype(int) - vh), axis=0)
    if not np.isclose(margins[0] - margins[1], direct, rtol=0, atol=1e-10):
        raise ArithmeticError("inconsistent partner interaction")
    resampled = boot[:, :, x] - boot[:, :, y]
    return {
        "hf_percent": rate,
        "gate_a": f.CSFS[x],
        "gate_b": f.CSFS[y],
        "shared_calls": float(np.minimum(r, v).sum()),
        "distinct_calls_each": float(np.maximum(diff, 0).sum()),
        "a_only_r50_right_vit_wrong": np.maximum(diff, 0)[rh & ~vh].sum(),
        "a_only_vit_right_r50_wrong": np.maximum(diff, 0)[vh & ~rh].sum(),
        "b_only_r50_right_vit_wrong": np.maximum(-diff, 0)[rh & ~vh].sum(),
        "b_only_vit_right_r50_wrong": np.maximum(-diff, 0)[vh & ~rh].sum(),
        "r50_a_minus_b_pp": margins[0],
        "vit_a_minus_b_pp": margins[1],
        "difference_of_differences_pp": direct,
        "strict_crossover": bool(margins[0] > f.TOL and margins[1] < -f.TOL),
        "bootstrap_same_strict_direction": float(
            np.mean((resampled[:, 0] > f.TOL) & (resampled[:, 1] < -f.TOL))
        )
        if x != y
        else None,
    }


def _write(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    k: round(float(v), 10) if isinstance(v, (float, np.floating)) else v
                    for k, v in row.items()
                }
            )


def _grids(tables: dict[str, list[dict]], out: Path) -> dict[str, np.ndarray]:
    """Pair both partners at each budget and keep the two budget units separate."""
    curves, by_budget, by_gate = {}, [], []
    for kind, rows in tables.items():
        if kind == "choices":
            continue
        axis = "rate_percent" if kind.startswith("rate") else "compute_multiples_of_lf"
        budgets = f.PLAN[axis]
        lookup = {(r["budget"], r["hf"], r["csf"]): r for r in rows}
        values = []
        for q in budgets:
            partners = [[lookup[q, h, s] for s in f.CSFS] for h in f.HF]
            a = np.array([[r["accuracy"] for r in group] for group in partners])
            values.append(a)
            summary = {"table": kind, "budget": q, **agreement(a)}
            for tag, group in zip(SHORT, partners, strict=True):
                best = max(group, key=lambda r: round(r["accuracy"], 12))
                summary.update(
                    {
                        f"{tag}_best_pct": 100 * best["accuracy"],
                        f"{tag}_msr_pct": 100 * group[MSR]["accuracy"],
                        f"{tag}_best_calls": best["calls"],
                        f"{tag}_capacity": best["capacity"],
                    }
                )
            by_budget.append(summary)
            for s, (r, v) in enumerate(zip(*partners, strict=True)):
                row = {
                    "table": kind,
                    "budget": q,
                    "csf": f.CSFS[s],
                    "places_gained_on_vit": r["rank"] - v["rank"],
                }
                for tag, result in zip(SHORT, (r, v), strict=True):
                    row[f"{tag}_accuracy_pct"] = 100 * result["accuracy"]
                    for field in (
                        "rank",
                        "gap_best_pp",
                        "gain_msr_pp",
                        "gain_random_pp",
                        "calls",
                    ):
                        row[f"{tag}_{field}"] = result[field]
                by_gate.append(row)
        curves[kind] = np.stack(values)
    _write(out / "by_budget.csv", by_budget)
    _write(out / "paired_scores.csv", by_gate)
    return curves


def summarize(
    cases: Cases, tables: dict[str, list[dict]], boot: np.ndarray, out: Path
) -> None:
    """Save paired comparisons, sensitivity tables and figures to a separate folder.

    Args:
        cases: Verified predictions and LF confidence on the development data.
        tables: Original grid rows reproduced by verify.
        boot: Paired development resamples returned by resample.
        out: Directory for aggregates only. No image identifiers are exported.
    """
    from dynamics.plot_fidelity import figures

    out.mkdir(parents=True, exist_ok=True)
    curves = _grids(tables, out)
    a = curves["rate_exact"][1:-1]
    ranks = rankdata(-a.round(12), axis=2)
    gap = 100 * (a.max(axis=2, keepdims=True) - a)
    order = np.argsort(ranks.mean(axis=(0, 1)), kind="stable")
    records = []
    for s in order:
        row = {
            "csf": f.CSFS[s],
            "mean_rank": ranks[:, :, s].mean(),
            "mean_gap_pp": gap[:, :, s].mean(),
            "mean_abs_rank_change": np.abs(ranks[:, 0, s] - ranks[:, 1, s]).mean(),
        }
        for j, tag in enumerate(SHORT):
            row[f"{tag}_mean_rank"] = ranks[:, j, s].mean()
            row[f"{tag}_mean_gap_pp"] = gap[:, j, s].mean()
            row[f"{tag}_max_gap_pp"] = gap[:, j, s].max()
            row[f"{tag}_times_best_including_ties"] = int((gap[:, j, s] < f.TOL).sum())
        records.append(row)
    _write(out / "by_score.csv", records)
    _write(
        out / "crossovers.csv",
        [crossover(cases, int(q), a[i], boot[:, i]) for i, q in enumerate(RATES)],
    )
    stats = sensitivity(boot)
    stability = []
    for i, rate in enumerate(RATES):
        for j, name in enumerate(f.HF):
            for s, csf in enumerate(f.CSFS):
                row = {
                    "hf_percent": rate,
                    "hf": name,
                    "csf": csf,
                    "rank": ranks[i, j, s],
                    "first_share": stats["first_share"][i, j, s],
                    "vs_msr_pp": 100 * (a[i, j, s] - a[i, j, MSR]),
                }
                for key, label in (
                    ("rank_interval", "rank"),
                    ("msr_interval", "vs_msr_pp"),
                ):
                    for t, suffix in enumerate(("p025", "p50", "p975")):
                        row[f"{label}_{suffix}"] = stats[key][t, i, j, s]
                stability.append(row)
    _write(out / "stability.csv", stability)
    figures(out, curves, stats, order)


def main() -> None:
    """Validate the development exports and build all tables and plots on CPU."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    parser.add_argument("--draws", type=int, default=2000)
    args = parser.parse_args()
    if args.out.resolve() == args.source.resolve():
        parser.error("use a separate analysis folder")
    cases, tables = verify(args.source)
    print(
        f"Verified {len(cases.labels):,} cases and all five CSVs. "
        f"Resampling {args.draws:,} times.",
        flush=True,
    )
    boot = resample(cases, RATES, args.draws)
    summarize(cases, tables, boot, args.out)
    audit = {
        "pilot_manifest_sha256": _digest(args.source / "manifest.json"),
        "split": "development",
        "n": len(cases.labels),
        "models": list(MODELS),
        "scores": len(f.CSFS),
        "accuracy": dict(zip(MODELS, cases.correct.mean(axis=0).tolist(), strict=True)),
        "hf_correctness_disagreements": int(
            (cases.correct[:, 1] != cases.correct[:, 2]).sum()
        ),
        "replayed_rows": {k: len(v) for k, v in tables.items()},
        "rates_for_rank_summaries": RATES.tolist(),
        "bootstrap": {
            "draws": args.draws,
            "seed": SEED,
            "unit": "image within class",
            "scope": "Exploratory development sensitivity, paired across scores and partners",
        },
    }
    (args.out / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
