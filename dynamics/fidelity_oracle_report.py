"""Summaries and static figures for the paired oracle comparison."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from dynamics import fidelity_supervision_report as paired

LITE = "#2054a0"
DIRECT = "#ac4a18"
STRICT = "#007964"
PAIR = "#626476"


def _subset(rows: list[dict], gate: str) -> list[dict]:
    study = "supervision" if gate == paired.DIRECT else "distillation"
    return [
        r
        for r in rows
        if r["rule"] == "capacity" and r["study"] == study and r["gate"] == gate
    ]


def _overview(path: Path, pooled: list[dict]) -> None:
    lite = _subset(pooled, paired.LITE)
    direct = _subset(pooled, paired.DIRECT)
    budgets = [r["budget_lf"] for r in lite]
    fig = Figure(figsize=(11.6, 5.2))
    left, right = fig.subplots(1, 2)
    fig.subplots_adjust(left=0.065, bottom=0.22, right=0.98, top=0.74, wspace=0.19)
    fig.text(
        0.065,
        0.92,
        "Accuracy and HF use at the largest affordable quota",
        fontsize=16,
        weight="bold",
    )
    for ax, title in ((left, "Top-1 accuracy (%)"), (right, "HF calls per 100 images")):
        ax.set_title(title, loc="left", fontsize=12, pad=12)
        ax.spines[:].set_visible(False)
        ax.set_xticks(budgets, [f"{m:g}" for m in budgets], fontsize=9)
        ax.set_xlabel("Latency cap (× LF p90)", labelpad=7)
        ax.tick_params(length=0, pad=5)
        ax.grid(axis="y", color="#dfe4eb", linewidth=0.75)
        ax.set_axisbelow(True)
        ax.axvline(2, color="#c4c9d0", lw=1, ls=":")
    for ax, name in ((left, "pair_oracle_pct"), (right, "pair_use_pct")):
        ax.axhline(lite[0][name], color=PAIR, ls="--", label="Unrestricted pair oracle")
    for data, label, color, marker, key in (
        (lite, "FE-Lite", LITE, "o", "accuracy_pct"),
        (direct, "FE-Direct", DIRECT, "x", "accuracy_pct"),
        (lite, "Oracle at cap (fixes only)", STRICT, "s", "strict_oracle_pct"),
    ):
        if not data:
            continue
        left.vlines(
            budgets,
            [r[key + "_lo"] for r in data],
            [r[key + "_hi"] for r in data],
            color=color,
            lw=1.4,
        )
        left.plot(
            budgets,
            [r[key] for r in data],
            color=color,
            lw=2,
            marker=marker,
            label=label,
            ms=5,
        )
        if data is not direct:
            use = "calls_pct" if key == "accuracy_pct" else "strict_use_pct"
            right.plot(
                budgets, [r[use] for r in data], color=color, lw=2, marker=marker
            )
    right.set_ylim(bottom=-1.5)
    ref = next(r for r in lite if r["budget_lf"] == 2)
    left.annotate(
        f"FE-Lite gap {ref['strict_gap_pp']:.2f} pp",
        xy=(2, ref["strict_oracle_pct"]),
        xytext=(7, -19),
        textcoords="offset points",
        color=STRICT,
        weight="bold",
    )
    fig.legend(
        *left.get_legend_handles_labels(),
        ncol=4,
        frameon=False,
        loc="upper left",
        bbox_to_anchor=(0.055, 0.90),
    )
    fig.text(
        0.065,
        0.035,
        "30 pairs  /  Equal lineage weights  /  "
        "Accuracy bars show 95% intervals from 2,000 batch resamples"
        + ("  /  Gates share quotas" if direct else ""),
        fontsize=9,
        color=PAIR,
    )
    fig.savefig(path, dpi=170)


def _partners(path: Path, rows: list[dict]) -> None:
    data = sorted(
        (r for r in _subset(rows, paired.LITE) if r["budget_lf"] == 2),
        key=lambda r: r["pair_oracle_pct"],
        reverse=True,
    )
    direct = {r["hf"]: r for r in _subset(rows, paired.DIRECT) if r["budget_lf"] == 2}
    y = np.arange(len(data))
    fig = Figure(figsize=(11.8, 10.8))
    fig.subplots_adjust(left=0.25, bottom=0.085, right=0.98, top=0.855, wspace=0.13)
    left, right = fig.subplots(
        1, 2, sharey=True, gridspec_kw={"width_ratios": [1.4, 1]}
    )
    fig.text(
        0.035,
        0.95,
        "Routing outcomes for each HF partner at 2× LF p90",
        fontsize=16,
        weight="bold",
    )
    for ax, title in ((left, "Top-1 accuracy (%)"), (right, "HF calls per 100 images")):
        ax.set_title(title, loc="left", fontsize=12, pad=12)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=5, labelsize=9)
        ax.grid(axis="x", color="#dfe4eb", linewidth=0.65)
        ax.set_axisbelow(True)
        for i in y[::2]:
            ax.axhspan(i - 0.5, i + 0.5, color="#f4f6f9", zorder=-1)
    left.set_yticks(y, [r["hf"] for r in data])
    left.set_ylim(len(data) - 0.5, -0.5)
    left.axvline(data[0]["lf_pct"], color=PAIR, ls=":", label="LF alone")
    for ax, actual, useful, pair in (
        (left, "accuracy_pct", "strict_oracle_pct", "pair_oracle_pct"),
        (right, "calls_pct", "strict_use_pct", "pair_use_pct"),
    ):
        ax.hlines(
            y,
            [r[actual] for r in data],
            [r[useful] for r in data],
            color="#abb6c4",
            lw=1.8,
        )
        for key, color, marker, label in (
            (pair, PAIR, "|", "Unrestricted pair oracle"),
            (actual, LITE, "o", "FE-Lite"),
            (useful, STRICT, "s", "Oracle at cap (fixes only)"),
        ):
            ax.plot(
                [r[key] for r in data],
                y,
                marker,
                ms=9 if key == pair else 5,
                color=color,
                label=label,
                markerfacecolor="none" if key == useful else color,
            )
    if direct:
        left.plot(
            [direct[r["hf"]]["accuracy_pct"] for r in data],
            y,
            "x",
            color=DIRECT,
            label=paired.DIRECT,
        )
    fig.legend(
        *left.get_legend_handles_labels(),
        ncol=5,
        loc="upper left",
        bbox_to_anchor=(0.025, 0.939),
        frameon=False,
    )
    fig.text(
        0.035,
        0.025,
        "Largest affordable quota per model  /  "
        "Markers coincide when the policies agree  /  40,000 images per pair"
        + ("  /  Both gates use the same quota" if direct else ""),
        fontsize=9,
        color=PAIR,
    )
    fig.savefig(path, dpi=155)


def write(out: Path, pooled: list[dict], partners: list[dict]) -> None:
    """Write a summary and two figures from the complete verified replay tables."""
    ref = next(r for r in _subset(pooled, paired.LITE) if r["budget_lf"] == 2)
    direct = bool(_subset(pooled, paired.DIRECT))
    lines = [
        "# Oracle comparison for ResNet-18 and 30 fixed HF partners",
        "",
        (
            "This post-hoc comparison uses 40,000 test images in the original 400 "
            "batches. Each lineage has equal weight. Oracles can see test outcomes. "
            "The trained gates keep their locked decisions."
        ),
        "",
        "The full FE-Direct comparison is included."
        if direct
        else "FE-Direct is pending. Only the four archived gates are included.",
        "",
        (
            f"LF alone gets {ref['lf_pct']:.3f}%. With no quota, calling the paired "
            f"HF only on fixes gives **{ref['pair_oracle_pct']:.3f}%** accuracy at "
            f"**{ref['pair_use_pct']:.3f}%** HF use. Both models miss "
            f"{ref['both_wrong_pct']:.3f}% of cases. An infallible fallback would "
            f"require {ref['perfect_use_pct']:.3f}% HF use to reach 100%."
        ),
        "",
        f"## Full capacity at 2× LF p90 ({ref['cap_ms']:.3f} ms per 100)",
        "",
        (
            f"At full capacity, FE-Lite reaches {ref['accuracy_pct']:.3f}% "
            f"using {ref['calls_pct']:.3f} calls per 100. Calling HF only for "
            f"fixes at affordable quotas gives {ref['strict_oracle_pct']:.3f}% "
            f"using {ref['strict_use_pct']:.3f} calls. The paired gap is "
            f"**{ref['strict_gap_pp']:.3f} pp** [95% interval "
            f"{ref['strict_gap_pp_lo']:.3f}, {ref['strict_gap_pp_hi']:.3f}]."
        ),
        "",
        (
            f"Per 100 images, {ref['fix_pct']:.3f} FE-Lite calls fix an LF error, "
            f"{ref['harm_pct']:.3f} spoil a correct answer, "
            f"{ref['called_both_correct_pct']:.3f} leave a correct answer correct "
            f"and {ref['called_both_wrong_pct']:.3f} leave an error wrong."
        ),
        "",
        (
            f"Of the {ref['pair_gap_pp']:.3f} pp gap to the unrestricted pair, "
            f"{ref['budget_limited_pp']:.3f} pp exceed the available slots, "
            f"{ref['ranking_missed_pp']:.3f} pp are missed fixes within the quota "
            f"and {ref['harm_pct']:.3f} pp are harmful switches. Even an infallible "
            f"replacement at these prices would reach {ref['perfect_strict_pct']:.3f}% "
            f"at this cap."
        ),
        "",
    ]
    if direct:
        other = next(r for r in _subset(pooled, paired.DIRECT) if r["budget_lf"] == 2)
        lines.append(
            f"FE-Direct uses the same quotas. It reaches {other['accuracy_pct']:.3f}% "
            f"with a gap of **{other['strict_gap_pp']:.3f} pp** "
            f"[95% interval {other['strict_gap_pp_lo']:.3f}, "
            f"{other['strict_gap_pp_hi']:.3f}] to the same capped oracle. "
            f"It misses {other['ranking_missed_pp']:.3f} available fixes and spoils "
            f"{other['harm_pct']:.3f} correct answers per 100 images.\n"
        )
    lines += [
        "![Accuracy and use](overview.png)",
        "",
        "## All caps",
        "",
        (
            "The oracle column uses only fixes at an affordable measured quota. "
            "FE-Direct shares FE-Lite prices. Other gates use their own prices. "
            "Overruns count actual gate p90 audit failures out of 30. Oracle costs "
            "are counterfactual and have no separate audit. Intervals use 2,000 "
            "paired resamples of whole batches conditional on the saved policies."
        ),
    ]
    for study, rule in dict.fromkeys((r["study"], r["rule"]) for r in pooled):
        lines.extend(
            [
                "",
                f"### {study.title()} / {rule.replace('_', ' ')}",
                "",
                (
                    "| Cap | Gate | Top-1 % | HF % | Oracle % | Oracle HF % | "
                    "Gap in pp [95% CI] | Overruns |"
                ),
                "|---:|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        group = [r for r in pooled if r["study"] == study and r["rule"] == rule]
        for r in sorted(group, key=lambda r: r["budget_lf"]):
            lines.append(
                f"| {r['budget_lf']:g}× | {r['gate']} | {r['accuracy_pct']:.3f} "
                f"| {r['calls_pct']:.3f} | {r['strict_oracle_pct']:.3f} "
                f"| {r['strict_use_pct']:.3f} | {r['strict_gap_pp']:.3f} "
                f"[{r['strict_gap_pp_lo']:.3f}, {r['strict_gap_pp_hi']:.3f}] "
                f"| {r['audit_overruns']} |"
            )
    lines.extend(["", "![Breakdown by partner](partners.png)", ""])
    _overview(out / "overview.png", pooled)
    _partners(out / "partners.png", partners)
    (out / "summary.md").write_text("\n".join(lines))
