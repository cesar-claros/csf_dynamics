"""Render FE-Hybrid accuracy, paired differences and per-partner comparisons."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from dynamics import fidelity_hybrid_report as report
from dynamics import fidelity_study as st
from dynamics import plot_fidelity_rescue as style

SERIES = {
    "oracle": (style.ORACLE, "D--"),
    "direct": (style.DIRECT, "v:"),
    "conditional": ("#9e476e", "^-."),
    "rescue": (style.RESCUE, "o-"),
    "lite": (style.LITE, "s--"),
    "hybrid": (style.INK, "o-"),
}
LABELS = {
    "capacity": "Full capacity",
    "matched": "Matched counts",
    "optimized": "Development-selected stopping",
}


def _overview(rows: list[dict], out: Path, rule: str, note: str) -> None:
    if not np.array_equal(style._series(rows, "budget_lf"), style.BUDGETS):
        raise ValueError("incomplete or unsorted budget table")
    title = "FE-Hybrid on ImageNet-1k    /    " + LABELS[rule]
    fig = style._figure((13.1, 6.3), title, note)
    left, right = fig.subplots(1, 2, width_ratios=[1.03, 1])
    fig.subplots_adjust(left=0.067, right=0.977, top=0.715, bottom=0.22, wspace=0.21)
    style._axis(left, "Top-1 accuracy (%)")
    style._axis(right, "FE-Hybrid minus each gate (percentage points)")
    x = np.log2(style.BUDGETS)
    for tag, (color, fmt) in SERIES.items():
        key = "strict_oracle_pct" if tag == "oracle" else tag + "_accuracy_pct"
        label = report.NAMES.get(tag, "Capped oracle")
        left.plot(
            x,
            style._series(rows, key),
            fmt,
            color=color,
            lw=1.8,
            label=label,
            ms=4.5 if tag == "hybrid" else 6,
            mfc="none" if tag in ("lite", "conditional") else color,
        )
    left.set_xticks(x, style.LABELS)
    left.set_xlabel("Budget relative to LF p90", labelpad=8)
    left.axvspan(0.982, 1.018, color="#e3eef7", zorder=-1)
    handles, labels = left.get_legend_handles_labels()
    fig.legend(
        handles[::-1],
        labels[::-1],
        frameon=False,
        ncol=6,
        loc="upper left",
        bbox_to_anchor=(0.026, 0.875),
        fontsize=10,
    )
    right.grid(False)
    right.grid(axis="x", color=style.GRID, lw=0.7)
    right.axvline(0, color=style.MUTED, lw=1)
    right.axhspan(1.52, 2.48, color="#edf5fb", zorder=-1)
    right.set_ylim(4.5, -0.5)
    right.set_yticks(np.arange(5), style.LABELS[1:])
    for i, t in enumerate(report.CONTROLS):
        key = f"vs_{t}_pp"
        center, lo, hi = (style._series(rows[1:], key + s) for s in ("", "_lo", "_hi"))
        color, fmt = SERIES[t]
        y = np.arange(5) + (i - 1.5) * 0.195
        right.hlines(y, lo, hi, color=color, lw=1.4)
        right.plot(center, y, fmt[0], ms=5, color=color)
    right.set_xlabel("Positive values favor FE-Hybrid", labelpad=8)
    style._save(
        fig,
        out,
        rule,
        "ResNet-18   /   30 HF partners   /   40,000 test images   /   "
        "Equal lineage weights. Paired 95% intervals from 2,000 batch resamples.",
    )


def _label(name: str) -> str:
    stem = name.removesuffix("-v1")
    if stem.startswith("vit"):
        _, size, patch = stem.split("_")
        return f"ViT-{size.upper()}/{patch}"
    if stem.startswith("regnet"):
        _, kind, size = stem[:-2].split("_", 2)
        return f"RegNet{kind.upper()}-{size.replace('_', '.')}G"
    for prefix in ("Wide ResNet", "ResNeXt", "ResNet", "DenseNet", "VGG"):
        if stem.startswith(prefix.lower().replace(" ", "_")):
            bits = stem[len(prefix) :].replace("_bn", " BN").replace("_2", " ×2")
            return prefix + "-" + bits.replace("_", " ").replace("x", "×")
    return stem


def _partners(rows: list[dict], out: Path, rule: str, note: str) -> None:
    index = {(r["hf"], float(r["budget_lf"])): r for r in rows}
    expected = {(h, m) for h in st.HF for m in style.BUDGETS}
    if len(index) != len(rows) or set(index) != expected:
        raise ValueError("incomplete or duplicated partner grid")
    names = sorted(
        st.HF, key=lambda h: (st.LINEAGE[h], re.sub(r"\d+", lambda a: a[0].zfill(3), h))
    )
    fig = style._figure(
        (17.6, 11.6), "FE-Hybrid by HF partner    /    " + LABELS[rule], note
    )
    fig.text(
        0.035,
        0.914,
        "Each cell shows a top-1 difference in percentage points. "
        "Teal favors Hybrid. Rust favors its comparator. Purple shows the oracle gap.",
        color=style.MUTED,
        fontsize=11,
    )
    axes = fig.subplots(1, 5)
    fig.subplots_adjust(left=0.141, right=0.985, bottom=0.065, top=0.84, wspace=0.075)
    for j, (ax, key) in enumerate(zip(axes, report.DIFF, strict=True)):
        oracle = j == 4
        title = (
            "Oracle − Hybrid" if oracle else "vs. " + report.NAMES[report.CONTROLS[j]]
        )
        grid = [[index[h, m] for m in style.BUDGETS[1:]] for h in names]
        values = np.stack([style._series(line, key) for line in grid])
        palette = (
            ["#f7fafc", "#5e4489"] if oracle else ["#aa4128", "#f7fafc", "#007461"]
        )
        limit = 9 if oracle else 0.6
        ax.imshow(
            values,
            cmap=LinearSegmentedColormap.from_list("diff", palette),
            vmin=0 if oracle else -limit,
            vmax=limit,
            aspect="auto",
            interpolation="nearest",
        )
        ax.set_title(title, pad=11, fontsize=12, weight="bold")
        ax.set_xticks(range(5), style.LABELS[1:])
        ax.xaxis.tick_top()
        ax.set_yticks(range(len(names)), [_label(h) for h in names])
        ax.tick_params(length=0, labelleft=j == 0, pad=6, labelsize=9)
        ax.spines[:].set_visible(False)
        for i, line in enumerate(grid):
            if i and st.LINEAGE[names[i]] != st.LINEAGE[names[i - 1]]:
                ax.axhline(i - 0.5, color=style.MUTED, lw=0.7)
            for k, r in enumerate(line):
                v = values[i, k]
                text = f"{v:.2f}" if oracle else f"{v:+.2f}"
                if abs(v) < 0.005:
                    text = "0" if v == 0 else ("<0" if v < 0 else ">0")
                if not oracle:
                    tag = report.CONTROLS[j]
                    if r["k_hybrid"] == r["k_" + tag] and r["k_hybrid"] in ("0", "100"):
                        text = "LF" if r["k_hybrid"] == "0" else "HF"
                ax.text(
                    k,
                    i,
                    text,
                    ha="center",
                    va="center",
                    fontsize=8.6,
                    color="white" if abs(v) > 0.63 * limit else style.INK,
                )
    style._save(
        fig,
        out,
        rule + "_partners",
        "All gates bypass HF at 1×. LF and HF mark forced ties. "
        "Differences smaller than 0.005 pp retain their sign. "
        "Color limits are ±0.60 pp for gates and 0–9 pp for the oracle.",
    )


def _sensitivity(rows: list[dict], out: Path) -> None:
    table = {(r["rule"], float(r["budget_lf"])): r for r in rows}
    fig = style._figure(
        (12.8, 6.2),
        "How much does the latency assumption change the comparison?",
        "FE-Hybrid minus FE-Lite in percentage points. "
        "The proxy uses FE-Conditional timing. Extra time applies per 100 images.",
    )
    axes = fig.subplots(1, 2, sharey=True)
    fig.subplots_adjust(left=0.185, right=0.959, top=0.732, bottom=0.213, wspace=0.2)
    rules = ["matched", "capacity", *report.EXTRA]
    labels = [
        "Matched calls",
        "Proxy at capacity",
        *[f"Proxy + {v:.2f} ms" for v in report.EXTRA.values()],
    ]
    for ax, m in zip(axes, (2, 3), strict=True):
        style._axis(ax, f"{m}× LF latency")
        ax.grid(False)
        ax.grid(axis="x", color=style.GRID, lw=0.75)
        ax.axvline(0, color=style.INK, lw=1)
        ax.set_yticks(range(len(rules)), labels)
        ax.set_ylim(len(rules) - 0.5, -0.5)
        ax.axhspan(-0.47, 0.47, color="#edf5fb", zorder=-1)
        for i, rule in enumerate(rules):
            row = table[rule, m]
            mid, lo, hi = (float(row["vs_lite_pp" + s]) for s in ("", "_lo", "_hi"))
            color = style.RESCUE if not i else style.INK
            ax.hlines(i, lo, hi, color=color, lw=1.7)
            ax.plot(mid, i, "o" if i else "D", color=color, ms=5)
            ax.text(
                0.97,
                i,
                f"{mid:+.3f}",
                ha="right",
                va="center",
                color=color,
                weight="bold",
                transform=ax.get_yaxis_transform(),
            )
        ax.set_xlim(-0.14, 0.095)
        ax.set_xticks([-0.12, -0.08, -0.04, 0, 0.04])
        ax.set_xlabel("Positive values favor FE-Hybrid", labelpad=9)
    style._save(
        fig,
        out,
        "sensitivity",
        "The blue row holds HF usage fixed. Other rows use each gate’s largest "
        "affordable count. Whiskers show paired 95% intervals.",
    )


def draw(root: Path) -> None:
    """Write PNG and SVG figures from complete, consistent result tables."""
    pooled = style._read(root, "pooled")
    partners = style._read(root, "by_partner")
    pricing = {r["pricing"] for r in pooled + partners}
    if pricing == {report.LIVE}:
        note = "A100 timing for FE-Hybrid and archived calibration for the controls. "
    elif pricing == {report.PROXY}:
        note = "FE-Hybrid latency is unmeasured. Its quotas use FE-Conditional timing. "
    else:
        raise ValueError("mixed or unknown latency sources")
    out = root / "figures"
    out.mkdir(exist_ok=True)
    with mpl.rc_context(
        {
            "text.color": style.INK,
            "axes.labelcolor": style.MUTED,
            "xtick.color": style.MUTED,
            "ytick.color": style.MUTED,
            "svg.hashsalt": "fidelity_hybrid",
            "font.size": 10,
        }
    ):
        for rule in LABELS:
            subtitle = note
            if rule == "matched" and pricing == {report.PROXY}:
                subtitle = (
                    "All gates use the same HF count for each partner. "
                    "The two archived timing curves set these counts. "
                    "FE-Hybrid latency is unmeasured."
                )
            table = [r for r in pooled if r["subset"] == "all" and r["rule"] == rule]
            _overview(table, out, rule, subtitle)
            _partners([r for r in partners if r["rule"] == rule], out, rule, subtitle)
        if pricing == {report.PROXY} and (root / "sensitivity_pooled.csv").exists():
            _sensitivity(pooled + style._read(root, "sensitivity_pooled"), out)


def main() -> None:
    """Regenerate plots in the supplied Hybrid output directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/fidelity_hybrid"))
    draw(parser.parse_args().out)


if __name__ == "__main__":
    main()
