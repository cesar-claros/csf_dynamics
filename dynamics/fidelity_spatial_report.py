"""Matched-call development comparisons and checks against legacy OOF policies."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from dynamics import fidelity_spatial_model as model
from dynamics import fidelity_study as st
from dynamics import fidelity_time_budget as budget

CONTROLS = ("msr", "lite", "rescue")
GATES = (*CONTROLS, *model.ARMS)
NAMES = dict(
    zip(
        GATES,
        (
            "MSR",
            "FE-Lite",
            "FE-Rescue",
            "Pooled",
            "Spatial",
            "Intermediate",
            "Combined",
        ),
        strict=True,
    )
)
MODES = ("within_fold", "shortlist", "legacy")
POINTS = (*budget.BUDGETS, "fixed20")
METRICS = (
    "accuracy_pct",
    "fix_pct",
    "harm_pct",
    "both_wrong_pct",
    "both_correct_pct",
    "oracle_pct",
    "exchanged_vs_lite_pct",
    *(f"vs_{key}_pp" for key in (*CONTROLS, "pooled")),
)


def _batches(fold: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Preserve the historical relative order inside each outer validation fold."""
    if not np.array_equal(np.unique(fold), np.arange(5)):
        raise ValueError("expected five development folds")
    order = budget.order(len(fold))
    separate = np.vstack(
        [order[fold[order] == i].reshape(-1, budget.BATCH) for i in range(5)]
    )
    return separate, order.reshape(-1, budget.BATCH)


def _events(y: np.ndarray, ranks: dict, k: int, shortlist: bool) -> dict:
    """Compute per-batch correct answers, calls and harms for one partner."""
    if not 0 <= k <= budget.BATCH or y.shape[1:] != (100, 2):
        raise ValueError("invalid quota or batch")
    low, high = y[:, :, 0], y[:, :, 1]
    fixes, harms = ~low & high, low & ~high
    before = low.sum(1)
    oracle = (
        before + np.minimum(k, fixes.sum(1)) - np.maximum(0, k - 100 + harms.sum(1))
    )
    selected = ranks["lite"] < k
    results = {}
    for tag, rank in ranks.items():
        if shortlist and tag in model.ARMS:
            restricted = np.where(ranks["lite"] < 2 * k, rank, 100)
            take = restricted.argsort(axis=1).argsort(axis=1) < k
        else:
            take = rank < k
        hit, harm = (take & fixes).sum(1), (take & harms).sum(1)
        bad, good = (take & ~low & ~high).sum(1), (take & low & high).sum(1)
        accuracy = before + hit - harm
        if np.any(hit + harm + bad + good != k) or np.any(accuracy > oracle):
            raise ValueError("inconsistent call accounting")
        results[tag] = {
            "accuracy_pct": accuracy,
            "fix_pct": hit,
            "harm_pct": harm,
            "both_wrong_pct": bad,
            "both_correct_pct": good,
            "oracle_pct": oracle,
            "exchanged_vs_lite_pct": (take & ~selected).sum(1),
        }
    for values in results.values():
        for key in (*CONTROLS, "pooled"):
            values[f"vs_{key}_pp"] = (
                values["accuracy_pct"] - results[key]["accuracy_pct"]
            )
    return results


def _details(
    correct: np.ndarray, fold: np.ndarray, scores: dict, quotas: dict
) -> tuple[list[dict], list[dict]]:
    n = len(fold)
    if (
        correct.dtype != np.bool_
        or correct.shape != (n, len(st.MODELS))
        or set(scores) != set(GATES)
        or any(
            v.shape != (n, model.H) or not np.isfinite(v).all() for v in scores.values()
        )
    ):
        raise ValueError("invalid development outcomes or priorities")
    separate, legacy = _batches(fold)
    folds = fold[separate[:, 0]]
    baseline = correct[:, 0].mean() * 100
    partners, by_fold = [], []
    for j, h in enumerate(st.HF):
        for mode in MODES:
            batches = legacy if mode == "legacy" else separate
            y = correct[:, [0, j + 1]][batches]
            ranks = {
                key: (-s[batches, j]).argsort(axis=1, kind="stable").argsort(axis=1)
                for key, s in scores.items()
            }
            for point in POINTS:
                policy = None if point == "fixed20" else quotas[h, point]
                k = model.PLAN["fixed_calls"] if policy is None else policy["k_lite"]
                events = _events(y, ranks, k, mode == "shortlist")
                for tag, values in events.items():
                    base = {
                        "mode": mode,
                        "budget": point,
                        "gate": tag,
                        "hf": h,
                        "lineage": st.LINEAGE[h],
                        "calls": k,
                    }
                    row = {**base, **{t: float(x.mean()) for t, x in values.items()}}
                    if (
                        mode == "legacy"
                        and policy is not None
                        and tag in ("lite", "rescue")
                    ):
                        expected = baseline + policy["oof_" + tag + "_pp"]
                        if abs(row["accuracy_pct"] - expected) > 1e-9:
                            raise ValueError(
                                f"changed {tag} baseline for {h} at {point}"
                            )
                    partners.append(row)
                    if mode != "legacy":
                        for i in range(5):
                            by_fold.append(
                                {
                                    **base,
                                    "fold": i,
                                    **{
                                        t: float(x[folds == i].mean())
                                        for t, x in values.items()
                                    },
                                }
                            )
    return partners, by_fold


def _pool(rows: list[dict]) -> list[dict]:
    """Pool over the same five families at every quota, retaining forced ties."""
    groups: dict[tuple, list] = {}
    keys = ("mode", "budget", "gate") + (("fold",) if "fold" in rows[0] else ())
    for row in rows:
        groups.setdefault(tuple(row[t] for t in keys), []).append(row)
    output = []
    for labels, group in groups.items():
        if tuple(r["hf"] for r in group) != st.HF:
            raise ValueError("incomplete or misordered partner group")
        row = dict(zip(keys, labels, strict=True))
        for tag in ("calls", *METRICS):
            row[tag] = float(st.WEIGHTS @ [r[tag] for r in group])
        for tag in CONTROLS:
            diff = np.array([r[f"vs_{tag}_pp"] for r in group])
            row[f"wins_{tag}"] = int((diff > 0).sum())
            row[f"ties_{tag}"] = int((diff == 0).sum())
            row[f"losses_{tag}"] = int((diff < 0).sum())
        output.append(row)
    return output


def _summary(pooled: list[dict]) -> str:
    lines = [
        "# Two-stage routing on 10,000 development images",
        "",
        (
            "Each gate buys the same number of HF predictions. The six multiples "
            "index archived FE-Lite capacities. No new gate has been timed."
        ),
        (
            "Each family receives equal weight. The fixed-20 row uses 20 calls for "
            "every partner. The oracle uses labels with exactly the same count."
        ),
        (
            "Primary batches stay within held-out folds. Differences are percentage "
            "points. These development comparisons are exploratory."
        ),
        "",
    ]
    for mode, title in zip(
        MODES,
        (
            "Full ranking within each fold",
            "Corrections restricted to Lite's top 2k",
            "Historical mixed-fold order",
        ),
        strict=True,
    ):
        index = {(r["budget"], r["gate"]): r for r in pooled if r["mode"] == mode}
        lines += [
            "## " + title,
            "",
            "| Point | Calls | " + " | ".join(NAMES.values()) + " | Oracle |",
            "|---|" + "---:|" * (len(GATES) + 2),
        ]
        for point in POINTS:
            r = index[point, "combined"]
            values = [
                r["calls"],
                *[index[point, t]["accuracy_pct"] for t in GATES],
                r["oracle_pct"],
            ]
            label = "20 calls" if point == "fixed20" else f"{point:g}×"
            lines.append(
                f"| {label} | " + " | ".join(f"{v:.3f}" for v in values) + " |"
            )
        main = index[2, "combined"]
        lines += ["", "At 2×, Combined minus each control in pp", ""]
        for t in (*CONTROLS, "pooled"):
            lines.append(f"- {NAMES[t]} {main[f'vs_{t}_pp']:+.4f}")
        lines.append("")
    return "\n".join(lines)


def _plot(out: Path, pooled: list[dict], partners: list[dict]) -> None:
    """Plot full-ranking matched-count gains from the primary fold design."""
    from matplotlib.figure import Figure

    index = {(r["gate"], r["budget"]): r for r in pooled if r["mode"] == MODES[0]}
    caps = budget.BUDGETS
    fig = Figure(figsize=(15, 10), facecolor="white")
    ink, quiet = "#17384d", "#49677b"
    fig.text(
        0.05,
        0.946,
        "Two-stage routing from ResNet-18 features",
        color=ink,
        weight="bold",
        fontsize=21,
    )
    fig.text(
        0.05,
        0.91,
        "10,000 development images   /   30 HF partners   /   "
        "One held-out fold per batch   /   Identical call counts across gates",
        color=quiet,
        fontsize=12,
    )
    top = fig.add_axes((0.074, 0.55, 0.38, 0.28))
    bottom = fig.add_axes((0.074, 0.14, 0.38, 0.28))
    labels = [f"{m:g}×" for m in caps]
    for ax, title in (
        (top, "A    Combined minus each baseline"),
        (bottom, "B    Feature contributions relative to FE-Lite"),
    ):
        ax.set_title(title, loc="left", pad=26, fontsize=13, color=ink, weight="bold")
        ax.spines[:].set_visible(False)
        ax.set_xticks(range(len(labels)), labels)
        ax.set_ylabel("Difference in accuracy (pp)", color=quiet)
        ax.tick_params(colors=quiet, length=0, pad=6)
        ax.grid(axis="y", color="#dce7ed")
        ax.axhline(0, color=quiet, lw=1)
    colors = ("#766095", "#00766a", "#2667a6", "#c94d0d")
    for ax, names in ((top, CONTROLS), (bottom, model.ARMS)):
        for i, tag in enumerate(names):
            key = ("combined", f"vs_{tag}_pp") if ax is top else (tag, "vs_lite_pp")
            values = [index[key[0], m][key[1]] for m in caps]
            ax.plot(
                values,
                color=colors[i],
                marker=("D", "o", "^", "s")[i],
                label=NAMES[tag],
                linewidth=2,
            )
        ax.legend(
            frameon=False,
            ncols=len(names),
            loc="lower left",
            fontsize=9,
            bbox_to_anchor=(0, 1),
            borderaxespad=0,
            columnspacing=1,
        )
    rows = [
        r
        for r in partners
        if r["mode"] == MODES[0] and r["budget"] == 2 and r["gate"] == "combined"
    ]
    cols = [*CONTROLS, "pooled"]
    z = np.array([[r[f"vs_{t}_pp"] for t in cols] for r in rows])
    limit = max(0.01, float(np.max(np.abs(z))))
    ax = fig.add_axes((0.639, 0.118, 0.32, 0.72))
    ax.set_title(
        "C    Combined minus control at 2× (pp)",
        loc="left",
        pad=16,
        fontsize=13,
        color=ink,
        weight="bold",
    )
    ax.imshow(z, cmap="RdBu", aspect="auto", vmin=-limit, vmax=limit)
    ax.set_xticks(range(len(cols)), [NAMES[t] for t in cols])
    ax.set_yticks(range(len(rows)), [r["hf"].removesuffix("-v1") for r in rows])
    ax.xaxis.tick_top()
    ax.tick_params(labelsize=9, length=0, colors=ink)
    ax.spines[:].set_visible(False)
    for (i, j), v in np.ndenumerate(z):
        ax.text(
            j,
            i,
            f"{v:+.2f}" if abs(v) >= 0.005 else "0.00",
            ha="center",
            va="center",
            color="white" if abs(v) > 0.58 * limit else ink,
            fontsize=9,
        )
    fig.text(
        0.05,
        0.055,
        "Budgets index historical FE-Lite capacities. The new gates "
        "have no latency measurements. Positive values favor the first method.",
        color=quiet,
        fontsize=11,
    )
    fig.text(
        0.05,
        0.029,
        "Curves give equal weight to each lineage. The heatmap "
        "uses blue for gains and red for losses. Zero-call partners stay in the panel.",
        color=quiet,
        fontsize=10,
    )
    for suffix in ("png", "svg"):
        fig.savefig(out / f"comparison.{suffix}", dpi=150)


def write(
    out: Path, correct: np.ndarray, fold: np.ndarray, scores: dict, quotas: dict
) -> None:
    """Validate aligned development arrays, write partner, pooled and fold tables."""
    partners, splits = _details(correct, fold, scores, quotas)
    pooled = _pool(partners)
    st.write_csv(out / "by_partner.csv", partners)
    st.write_csv(out / "by_fold.csv", _pool(splits))
    st.write_csv(out / "pooled.csv", pooled)
    st.write_csv(
        out / "quotas.csv", [quotas[h, b] for h in st.HF for b in budget.BUDGETS]
    )
    (out / "summary.md").write_text(_summary(pooled))
    _plot(out, pooled, partners)
