"""Make raster and vector figures from the FE-Rescue test report."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.figure import Figure

INK, MUTED, GRID = "#142f43", "#496274", "#d8e2e8"
RESCUE, LITE, DIRECT, ORACLE = "#125aa0", "#007560", "#b94a18", "#604898"
BUDGETS = np.array([1, 1.25, 1.5, 2, 3, 4])
LABELS = [f"{x:g}×" for x in BUDGETS]


def _read(root: Path, name: str) -> list[dict]:
    with (root / f"{name}.csv").open() as stream:
        return list(csv.DictReader(stream))


def _series(rows: list[dict], key: str) -> np.ndarray:
    return np.array([float(r[key]) for r in rows])


def _figure(size: tuple[float, float], title: str, subtitle: str) -> Figure:
    fig = Figure(figsize=size)
    top = size[1]
    fig.text(0.035, 1 - 0.35 / top, title, fontsize=18, weight="bold")
    fig.text(0.035, 1 - 0.64 / top, subtitle, fontsize=10.5, color=MUTED)
    return fig


def _axis(ax: Axes, title: str) -> None:
    ax.set_title(title, loc="left", fontsize=11.5, fontweight="bold", pad=11)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=6)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, linewidth=0.7)


def _save(fig: Figure, out: Path, name: str, caption: str) -> None:
    fig.text(0.035, 0.20 / fig.get_figheight(), caption, fontsize=9.5, color=MUTED)
    fig.savefig(out / f"{name}.png", dpi=150)
    fig.savefig(out / f"{name}.svg", metadata={"Date": None})


def _overview(rows: list[dict], out: Path) -> None:
    if not np.array_equal(_series(rows, "budget_lf"), BUDGETS):
        raise ValueError("incomplete budget table")
    fig = _figure(
        (12, 7.6),
        "Accuracy under six latency budgets",
        "ResNet-18  /  30 fixed HF partners  /  40,000 images  /  "
        "full affordable quota at each multiple of LF p90",
    )
    axes = fig.subplots(2, 2).ravel()
    fig.subplots_adjust(
        left=0.079, right=0.974, bottom=0.135, top=0.83, wspace=0.23, hspace=0.53
    )
    for ax in axes:
        ax.set_xscale("log", base=2)
        ax.minorticks_off()
        ax.set_xticks(BUDGETS, LABELS)
        ax.set_xlim(0.95, 4.22)
        ax.axvspan(1.92, 2.08, color="#edf3f8", zorder=-3)
    ax = axes[0]
    _axis(ax, "A    Top-1 accuracy (%)")
    for key, label, color, marker, size in (
        ("strict_oracle_pct", "Capped oracle", ORACLE, "D", 5),
        ("lite_accuracy_pct", "FE-Lite", LITE, "o", 9),
        ("rescue_accuracy_pct", "FE-Rescue", RESCUE, "o", 4),
        ("direct_accuracy_pct", "FE-Direct", DIRECT, "v", 4.5),
    ):
        ax.plot(
            BUDGETS,
            _series(rows, key),
            marker=marker,
            color=color,
            ms=size,
            mfc="white" if size == 9 else color,
            lw=1.7,
            mew=1.3,
            ls="--" if color in (DIRECT, ORACLE) else "-",
            label=label,
        )
    ax.set_ylim(69, 82)
    ax.set_yticks([70, 72, 74, 76, 78, 80])
    ax.legend(
        frameon=False,
        ncols=2,
        fontsize=9,
        loc="upper left",
        columnspacing=0.9,
        handlelength=1.7,
        handletextpad=0.55,
        borderaxespad=0.1,
    )
    panels = (
        ("vs_lite_pp", "B    FE-Rescue minus FE-Lite", LITE),
        ("vs_direct_pp", "C    FE-Rescue minus FE-Direct", DIRECT),
        ("vs_constant_pp", "D    FE-Rescue minus fixed-rate gate", RESCUE),
    )
    for ax, (key, title, color) in zip(axes[1:], panels):
        _axis(ax, title + " (pp)")
        mean = _series(rows, key)
        low = _series(rows, key + "_lo")
        high = _series(rows, key + "_hi")
        ax.axhline(0, color=MUTED, lw=1)
        ax.errorbar(
            BUDGETS,
            mean,
            yerr=[mean - low, high - mean],
            fmt="o-",
            color=color,
            lw=1.7,
            ms=5,
            capsize=4,
            capthick=1.4,
        )
        ax.margins(y=0.14)
        ax.annotate(
            f"2×    {mean[3]:+.3f} pp",
            (2, high[3]),
            (13, -2),
            textcoords="offset points",
            color=INK,
            weight="bold",
            va="center",
        )
    _save(
        fig,
        out,
        "overview",
        "Equal lineage weights. Whiskers show pointwise paired 95% intervals "
        "from 2,000 batch resamples. FE-Rescue reuses FE-Lite timings.",
    )


def _conditional(root: Path, out: Path) -> None:
    bins = _read(root, "conditional_quintiles")
    pooled = {r["model"]: r for r in _read(root, "conditional")}
    partners = _read(root, "conditional_by_partner")
    n = int(pooled["Compact q"]["lf_errors"])
    fig = _figure(
        (12, 5.55),
        "Which ResNet-18 errors can the HF partner correct?",
        f"{n:,} LF errors per partner  /  30 HF partners  /  "
        "q estimates the chance of a correction given an LF error",
    )
    left, right = fig.subplots(1, 2)
    fig.subplots_adjust(left=0.075, right=0.95, bottom=0.22, top=0.765, wspace=0.47)
    _axis(left, "A    LF mistakes corrected by HF (%)")
    base = 100 * float(pooled["Compact q"]["fix_rate"])
    left.axhline(base, color=MUTED, ls=":", lw=1.2)
    for model, color, style in (
        ("Teacher q", ORACLE, "s--"),
        ("FE-Rescue", RESCUE, "^-."),
        ("Compact q", LITE, "o-"),
    ):
        group = [r for r in bins if r["model"] == model]
        x = _series(group, "quintile")
        y = 100 * _series(group, "fix_rate")
        if (
            not np.array_equal(x, np.arange(1, 6))
            or sum(int(r["lf_errors"]) for r in group) != n
        ):
            raise ValueError("incomplete LF error profile")
        label = "Routing score" if model == "FE-Rescue" else model
        left.plot(x, y, style, color=color, lw=2, label=label, ms=6)
        if model == "Compact q":
            for i in (0, -1):
                left.annotate(
                    f"{y[i]:.1f}%",
                    (x[i], y[i]),
                    (8, -8),
                    textcoords="offset points",
                    va="top",
                    weight="bold",
                    color=color,
                )
    left.set_xlim(0.82, 5.65)
    left.set_ylim(17, 54)
    left.set_xticks(np.arange(1, 6), ["Lowest", "2", "3", "4", "Highest"])
    left.set_xlabel("Score quintile within each partner’s LF errors", labelpad=9)
    left.text(0.94, base + 1, f"Mean {base:.1f}%", color=MUTED, fontsize=9)
    left.legend(frameon=False, loc="lower right", fontsize=9)
    _axis(right, "B    AUROC for fixes versus shared errors")
    names = [
        "Teacher q",
        "Compact q",
        "FE-Rescue",
        "FE-Lite",
        "FE-Direct",
        "Constant q",
    ]
    right.set_yticks(np.arange(len(names)), [*names[:-1], "Fixed-rate gate"])
    right.set_ylim(len(names) - 0.45, -0.6)
    right.set_xlim(0.495, 0.68)
    right.set_xticks([0.50, 0.54, 0.58, 0.62])
    right.grid(False)
    right.grid(axis="x", color=GRID)
    right.set_xlabel(
        "One dot per HF partner    /    diamond marks the mean", labelpad=9
    )
    for i, key in enumerate(names):
        vals = _series([r for r in partners if r["model"] == key], "auroc")
        if len(vals) != 30:
            raise ValueError("expected the complete partner panel")
        mean = float(pooled[key]["auroc"])
        right.scatter(vals, np.full_like(vals, i), c="#7da1b6", s=20, alpha=0.6)
        right.scatter(mean, i, c=INK, marker="D", s=50, edgecolors="white", zorder=4)
        right.text(0.68, i, f"{mean:.3f}", ha="right", va="center", weight="bold")
    _save(
        fig,
        out,
        "correctability",
        "Post-hoc quintiles use known LF errors. The routing score also accounts "
        "for harmful switches. All averages give equal weight to each lineage.",
    )


def _partners(rows: list[dict], out: Path) -> None:
    index = {(r["hf"], float(r["budget_lf"])): r for r in rows}
    names = sorted({r["hf"] for r in rows}, key=lambda h: (index[h, 2]["lineage"], h))
    if len(index) != len(rows) or len(names) != 30 or len(index) != 180:
        raise ValueError("expected one row per partner and budget")
    fig = _figure(
        (14, 11.45),
        "Accuracy differences for every HF partner",
        "Full capacity  /  percentage points  /  each column shows a multiple "
        "of the LF p90  /  the color scales differ by panel",
    )
    axes = fig.subplots(1, 3)
    fig.subplots_adjust(left=0.165, right=0.98, bottom=0.08, top=0.855, wspace=0.065)
    grid = [[index[h, b] for b in BUDGETS] for h in names]
    panels = [
        (
            "vs_lite_pp",
            "FE-Rescue − FE-Lite",
            -0.08,
            0.08,
            ["#ad4516", "#f7fafc", "#135d96"],
        ),
        ("vs_direct_pp", "FE-Rescue − FE-Direct", 0, 0.47, ["#f7fafc", "#145d95"]),
        (
            "rescue_strict_gap_pp",
            "Capped oracle − FE-Rescue",
            0,
            8.25,
            ["#f7fafc", "#514198"],
        ),
    ]
    for j, (ax, (key, title, low, high, palette)) in enumerate(zip(axes, panels)):
        ax.set_title(title, fontsize=12, weight="bold", pad=13)
        values = np.stack([_series(group, key) for group in grid])
        cmap = LinearSegmentedColormap.from_list("scale", palette)
        norm = Normalize(low, high)
        ax.imshow(values, norm=norm, cmap=cmap, aspect="auto", interpolation="nearest")
        ax.spines[:].set_visible(False)
        ax.set_xticks(range(6), LABELS)
        ax.xaxis.tick_top()
        ax.set_yticks(range(30), [h.removesuffix("-v1") for h in names])
        ax.tick_params(length=0, labelleft=j == 0, pad=6, labelsize=9)
        for y, group in enumerate(grid):
            if y and group[0]["lineage"] != grid[y - 1][0]["lineage"]:
                ax.axhline(y - 0.5, color="#93aaba", lw=1)
            for x, row in enumerate(group):
                value = values[y, x]
                r, g, b, _ = cmap(norm(value))
                color = INK if 0.21 * r + 0.72 * g + 0.07 * b > 0.53 else "white"
                label = f"{value:+.4f}" if value else "0"
                if int(row["capacity"]) == 0:
                    label = "LF"
                elif int(row["capacity"]) == 100 and j < 2:
                    label = "HF"
                ax.text(
                    x,
                    y,
                    label,
                    ha="center",
                    va="center",
                    fontsize=8.1,
                    color=MUTED if label in ("LF", "HF") else color,
                )
    _save(
        fig,
        out,
        "partners",
        "LF = no affordable calls. HF = all 100 images sent. The oracle calls "
        "HF only for affordable fixes. Positive values favor the first method in "
        "each title.",
    )


def main() -> None:
    """Read a completed rescue run and render PNG/SVG. Reject incomplete panels."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/fidelity_rescue"))
    root = parser.parse_args().out
    out = root / "figures"
    out.mkdir(exist_ok=True)
    with mpl.rc_context(
        {
            "text.color": INK,
            "axes.labelcolor": MUTED,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "font.size": 10,
            "svg.hashsalt": "fidelity_rescue",
        }
    ):
        _overview(
            [
                r
                for r in _read(root, "pooled")
                if r["rule"] == "capacity" and r["subset"] == "all"
            ],
            out,
        )
        _conditional(root, out)
        _partners(
            [r for r in _read(root, "by_partner") if r["rule"] == "capacity"], out
        )


if __name__ == "__main__":
    main()
