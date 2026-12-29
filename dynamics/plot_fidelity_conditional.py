"""Plot matched development counts and completed latency experiments."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from dynamics.fidelity_conditional_fit import NAMES
from dynamics.fidelity_time_budget import BUDGETS

INK, MUTED = "#152f40", "#496578"
STYLES = {
    "oracle": ("#74569f", "D--"),
    "direct": ("#b94a18", "v:"),
    "lite": ("#007560", "s--"),
    "rescue": ("#246db0", "o-"),
    "conditional": (INK, "^-"),
}


def draw(out: Path, rule: str) -> None:
    """Write PNG and SVG for one rule. Reject incomplete or unsorted tables."""
    dev = rule == "development"
    with (out / ("development.csv" if dev else "pooled.csv")).open() as f:
        table = [
            r
            for r in csv.DictReader(f)
            if dev or (r["subset"] == "all" and r["rule"] == rule)
        ]
    if tuple(float(r["budget_lf"]) for r in table) != BUDGETS:
        raise ValueError("incomplete budget comparison")
    x = np.log2(BUDGETS)
    fig = Figure(figsize=(12, 5.2))
    left, right = fig.subplots(1, 2)
    fig.subplots_adjust(left=0.065, bottom=0.19, right=0.978, top=0.75, wspace=0.23)
    title = (
        "Development accuracy at matched HF counts"
        if dev
        else f"Test accuracy under measured latency budgets  /  {rule}"
    )
    fig.text(0.036, 0.925, title, color=INK, fontsize=17, weight="bold")
    note = (
        "10,000 out-of-fold predictions  /  quotas from the original FE-Lite timings"
        if dev
        else "40,000 images  /  paired 95% intervals from 2,000 batch resamples"
    )
    fig.text(
        0.036,
        0.863,
        "ResNet-18  /  30 HF partners  /  " + note,
        color=MUTED,
        fontsize=10.5,
    )
    labels = [f"{v:g}×" for v in BUDGETS]
    if dev:
        labels = [
            f"{label}\n{float(r['calls_pct']):.2f}"
            for label, r in zip(labels, table, strict=True)
        ]
    for ax, heading in (
        (left, "Top-1 accuracy (%)"),
        (right, "FE-Conditional minus each baseline (pp)"),
    ):
        ax.set_title(heading, loc="left", color=INK, weight="bold", fontsize=11, pad=9)
        ax.set_xticks(x, labels)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6, colors=MUTED)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dbe4e8")
        ax.set_xlabel(
            "FE-Lite cap and mean HF calls per 100"
            if dev
            else "Latency cap relative to LF p90",
            color=MUTED,
            labelpad=9,
        )
    right.axhline(0, color=MUTED, lw=1)

    def values(key: str) -> np.ndarray:
        return np.array([float(r[key]) for r in table])

    suffix = "_pct" if dev else "_accuracy_pct"
    for tag, (color, fmt) in STYLES.items():
        name = NAMES.get(tag, "Capped oracle")
        column = (
            ("oracle_pct" if dev else "strict_oracle_pct")
            if tag == "oracle"
            else tag + suffix
        )
        left.plot(x, values(column), fmt, color=color, label=name, ms=5.5, lw=1.8)
        if tag in ("conditional", "oracle"):
            continue
        if dev:
            right.plot(
                x,
                values("conditional_pct") - values(column),
                fmt,
                color=color,
                label=name,
                lw=1.8,
                ms=5,
            )
        else:
            key = f"vs_{tag}_pp"
            mean = values(key)
            offset = {"rescue": 0.0, "lite": -0.035, "direct": 0.035}[tag]
            right.vlines(
                x + offset, values(key + "_lo"), values(key + "_hi"), color=color
            )
            right.plot(x + offset, mean, fmt, lw=1.4, ms=5, color=color, label=name)
    left.legend(
        loc="upper left", ncol=2, fontsize=8.5, frameon=False, columnspacing=0.7
    )
    right.legend(loc="best", fontsize=9, frameon=False)
    left.set_ylim(top=left.get_ylim()[1] + 1.8)
    for ext in ("png", "svg"):
        fig.savefig(out / f"{rule}.{ext}", dpi=145)


def main() -> None:
    """Regenerate all available comparisons for the supplied run directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/fidelity_conditional"))
    out = parser.parse_args().out
    draw(out, "development")
    if (out / "pooled.csv").is_file():
        for rule in ("capacity", "matched", "optimized"):
            draw(out, rule)


if __name__ == "__main__":
    main()
