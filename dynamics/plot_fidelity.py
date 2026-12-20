"""Static scientific figures for the fixed-LF development pilot."""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import numpy as np

mpl.use("Agg")

from matplotlib import pyplot as plt
from matplotlib.axes import Axes
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
from scipy.stats import rankdata

from dynamics import fidelity as f

RATES = np.array(f.PLAN["rate_percent"])
PRIMARY = f.PLAN["primary_rate_percent"]
NAMES = ("ResNet-50", "ViT-B/32")
MSR = f.CSFS.index("MSR")
INK, MUTED, GRID = "#132d3d", "#486170", "#dfe7eb"
TEAL, ORANGE, BLUE = "#007666", "#b44819", "#245aa1"
RANK = LinearSegmentedColormap.from_list(
    "rank", [(0, "#064755"), (0.23, "#33878c"), (0.53, "#a7d5ce"), (1, "#f1f6f5")]
)
CHANGE = LinearSegmentedColormap.from_list(
    "shift", ["#a73e10", "#fac694", "#f7f8fa", "#9ac6ed", "#164c8a"]
)
GAP = LinearSegmentedColormap.from_list(
    "loss", [(0, "#f7f5fa"), (0.15, "#e0d8ef"), (0.55, "#937abf"), (1, "#412563")]
)


def _page(title: str, subtitle: str, number: int) -> Figure:
    fig = plt.figure(figsize=(16, 10.5), facecolor="white")
    fig.text(
        0.046,
        0.952,
        "CSF DYNAMICS     /     IMAGENET-1K DEVELOPMENT     /     FIXED LF   RESNET-18",
        weight="bold",
        size=10,
        color=TEAL,
    )
    fig.text(0.957, 0.952, f"{number:02d}  /  05", size=10, ha="right", color=MUTED)
    fig.text(0.045, 0.905, title, size=23, weight="bold")
    fig.text(0.046, 0.872, subtitle, size=12, color=MUTED)
    return fig


def _footer(fig: Figure, one: str, two: str) -> None:
    fig.add_artist(
        Line2D(
            [0.045, 0.958], [0.077, 0.077], color=GRID, lw=1, transform=fig.transFigure
        )
    )
    fig.text(0.046, 0.051, one, size=10.5)
    fig.text(0.046, 0.027, two, size=10.5, color=MUTED)


def _matrix(
    ax: Axes,
    values: np.ndarray,
    labels: list[str],
    order: np.ndarray,
    title: str,
    kind: str,
    names: bool,
) -> None:
    """Draw labeled cells. Positions always use the same cross-budget CSF order."""
    a = values[:, order].T
    cmap, norm = {
        "rank": (RANK, Normalize(1, len(order))),
        "change": (CHANGE, Normalize(-9, 9)),
        "gap": (GAP, Normalize(0, 4)),
    }[kind]
    ax.imshow(a, aspect="auto", cmap=cmap, norm=norm, interpolation="nearest")
    ax.set_title(title, loc="left", fontsize=13, pad=36, weight="bold")
    ax.xaxis.tick_top()
    ax.set_xticks(np.arange(len(labels)), labels)
    ax.set_yticks(np.arange(len(order)), [f.CSFS[j] for j in order])
    ax.tick_params(axis="both", labelsize=10, pad=6)
    ax.tick_params(axis="y", labelleft=names)
    for tick in ax.get_xticklabels():
        if tick.get_text() == f"{PRIMARY}%":
            tick.set_color(TEAL)
            tick.set_fontweight("bold")
    for y in np.arange(0.5, len(a), 1):
        ax.axhline(y, color="white", lw=0.85)
    for x in np.arange(0.5, len(labels), 1):
        ax.axvline(x, color="white", lw=0.85)
    if kind == "gap":
        ax.axvline(len(labels) - 1.5, color="white", lw=4)
    for (i, j), val in np.ndenumerate(a):
        light = np.dot(cmap(norm(val))[:3], [0.2126, 0.7152, 0.0722])
        text = f"{val:g}"
        bold = val == a[:, j].min()
        if kind == "change":
            text = f"{val:+g}".replace("-", "−") if val else "·"
            bold = abs(val) >= 4
        if kind == "gap":
            text = f"{val:.2f}"
        ax.text(
            j,
            i,
            text,
            ha="center",
            va="center",
            size=9.3 if kind == "change" else 9.6,
            color="white" if light < 0.46 else "#071826",
            weight="bold" if bold else "normal",
        )


def _ranks(a: np.ndarray, order: np.ndarray, compute: bool) -> Figure:
    ranks = rankdata(-a.round(12), axis=-1)
    if compute:
        labels = [f"{v:g}×" for v in f.PLAN["compute_multiples_of_lf"][1:-1]]
        fig = _page(
            "CSF ranks at equal forward compute",
            "Each budget pays for ResNet-18 on every case. The more expensive ViT-B/32 receives fewer calls.",
            5,
        )
        limits = [
            [
                f.capacity(f.PLAN["images"]["development"]["n"], h, m)
                for m in f.PLAN["compute_multiples_of_lf"][1:-1]
            ]
            for h in f.HF
        ]
        notes = [
            f"{h}     " + "  /  ".join(f"{n:,}" for n in cap) + " calls"
            for h, cap in zip(NAMES, limits, strict=True)
        ]
    else:
        labels = [f"{q}%" for q in RATES[1:-1]]
        fig = _page(
            "How the 23 CSFs rank at each HF call rate",
            "Both partners receive exactly the same images for a given score and rate. Darker cells mark higher ranks.",
            2,
        )
    for j, name in enumerate((*NAMES, "Places gained with ViT-B/32")):
        ax = fig.add_axes((0.141 + j * 0.278, 0.112, 0.261, 0.646))
        delta = ranks[:, 0] - ranks[:, 1]
        _matrix(
            ax,
            delta if j == 2 else ranks[:, j],
            labels,
            order,
            name,
            "change" if j == 2 else "rank",
            j == 0,
        )
    if compute:
        _footer(
            fig,
            "     ·     ".join(notes),
            "Budgets use torchvision forward costs with zero gate overhead. All scores tie at 1× and 4×. Positive shifts favor ViT-B/32.",
        )
    else:
        _footer(
            fig,
            "Rank 1 is best. Ties share the average rank, so three tied leaders each rank 2. Rows follow the mean rank over both partners and eight rates.",
            "Blue (+) means a higher position with ViT-B/32. Orange (−) means a lower position. A dot means no change. All gates tie at 0% and 100%.",
        )
    return fig


def _gaps(a: np.ndarray, order: np.ndarray) -> Figure:
    fig = _page(
        "Accuracy lost relative to the leading CSF",
        "Each cell gives the gap in percentage points at the same HF call rate. Zero marks a leading score.",
        3,
    )
    gaps = 100 * (a.max(axis=2, keepdims=True) - a)
    labels = [f"{q}%" for q in RATES[1:-1]] + ["Mean"]
    for j, name in enumerate(NAMES):
        ax = fig.add_axes((0.142 + j * 0.421, 0.112, 0.394, 0.646))
        values = np.vstack((gaps[:, j], gaps[:, j].mean(axis=0)))
        _matrix(ax, values, labels, order, name, "gap", j == 0)
    _footer(
        fig,
        "The mean gives each of the eight rates equal weight. Gaps use all 10,000 cases as the denominator. One hundredth of a point equals one image.",
        "Darker cells indicate more accuracy lost. Each column uses its own best observed score. These are in-sample comparisons.",
    )
    return fig


def _axis(ax: Axes, title: str, ylabel: str) -> None:
    ax.set_title(title, loc="left", fontsize=13, pad=13, weight="bold")
    ax.set_ylabel(ylabel, labelpad=10, size=10.5)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID)
    ax.tick_params(labelsize=10, pad=6)


def _overview(full: np.ndarray) -> Figure:
    fig = _page(
        "What changes when the HF partner changes?",
        "Each gate replaces the least confident ResNet-18 predictions. The same 10,000 images determine the ranking and the accuracy.",
        1,
    )
    for j, name in enumerate(NAMES):
        ax = fig.add_axes((0.09 + j * 0.477, 0.547, 0.385, 0.239))
        _axis(ax, name, "System accuracy (%)")
        a = 100 * full[:, j]
        random = a[0, 0] + RATES / 100 * (a[-1, 0] - a[0, 0])
        ax.plot(RATES, a, lw=1.15, color="#b9c9d3")
        ax.plot(RATES, random, lw=1.8, ls="--", color=ORANGE)
        ax.plot(RATES, a.max(axis=1), color=INK, lw=2.3)
        ax.scatter(
            RATES,
            a[:, MSR],
            facecolor="white",
            edgecolor=TEAL,
            linewidths=1.7,
            s=34,
            zorder=5,
        )
        primary = a[RATES == PRIMARY, MSR].item()
        ax.annotate(
            f"MSR {primary:.2f}%",
            (PRIMARY, primary),
            xytext=(-5, 22),
            arrowprops={"arrowstyle": "-", "color": TEAL, "lw": 0.9, "shrinkB": 5},
            textcoords="offset points",
            ha="right",
            color=TEAL,
            size=10.5,
            weight="bold",
        )
        ax.set(
            xticks=[0, 10, 20, 30, 50, 75, 100],
            xlim=(-1.5, 101.5),
            yticks=range(70, 78, 2),
            ylim=(69, 77),
            xlabel="HF call rate",
        )
        ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    fig.legend(
        handles=[
            Line2D([], [], color=INK, lw=2.3, label="Best at each rate"),
            Line2D(
                [],
                [],
                marker="o",
                linestyle="",
                markerfacecolor="white",
                markeredgecolor=TEAL,
                markeredgewidth=1.6,
                label="MSR",
            ),
            Line2D([], [], color="#b9c9d3", label="All 23 CSFs"),
            Line2D([], [], color=ORANGE, ls="--", label="Random escalation"),
        ],
        loc="upper right",
        bbox_to_anchor=(0.964, 0.847),
        frameon=False,
        ncol=4,
        fontsize=10,
    )
    a = full[1:-1] * 100
    x = np.arange(len(a))
    labels = [f"{v}%" for v in RATES[1:-1]]
    ax = fig.add_axes((0.09, 0.157, 0.385, 0.233))
    _axis(ax, "Rank agreement between HF partners", "Spearman ρ")
    ranks = rankdata(-a.round(10), axis=-1)
    rho = np.array([np.corrcoef(r)[0, 1] for r in ranks])
    ax.vlines(x, 0.8, rho, color="#aac7cb", lw=3)
    ax.scatter(x, rho, color=TEAL, s=42, zorder=3)
    for xpos, y in zip(x, rho, strict=True):
        ax.text(xpos, y + 0.008, f"{y:.3f}", va="bottom", ha="center", size=9.5)
    ax.set(
        ylim=(0.8, 1.03),
        yticks=[0.8, 0.85, 0.9, 0.95, 1],
        xlim=(-0.55, 7.55),
        xlabel="HF call rate",
    )
    ax.set_xticks(x, labels)
    ax = fig.add_axes((0.567, 0.157, 0.385, 0.233))
    _axis(ax, "Mean gain from picking a CSF per partner", "Accuracy gain (pp)")
    best = a.max(axis=2).mean(axis=1)
    mean = a.mean(axis=1)
    vs_msr = best - mean[:, MSR]
    vs_shared = best - mean.max(axis=1)
    ax.bar(x - 0.18, vs_msr, 0.34, color="#adc4d5", label="Over MSR")
    ax.bar(x + 0.18, vs_shared, 0.34, color=BLUE, label="Over best shared CSF")
    for xpos, gain in zip(x, vs_shared, strict=True):
        ax.text(
            xpos + 0.29,
            gain + 0.004,
            f"{gain:.3f}" if gain > 1e-8 else "0",
            color=BLUE,
            ha="center",
            weight="bold",
            size=8.7,
        )
    ax.set(ylim=(0, 0.15), yticks=[0, 0.03, 0.06, 0.09, 0.12], xlabel="HF call rate")
    ax.set_xticks(x, labels)
    ax.legend(loc="upper right", frameon=False, fontsize=10)
    _footer(
        fig,
        "The shared CSF maximizes the mean accuracy of the two partners separately at each rate. The partner-specific policy optimizes each partner independently.",
        "Lower panels omit 0% and 100% because all scores tie. Bars compare development winners and can overstate gains on new images. pp = percentage points.",
    )
    return fig


def _stability(
    a: np.ndarray, stats: dict[str, np.ndarray], order: np.ndarray
) -> Figure:
    draws = len(stats["rank"])
    fig = _page(
        "How stable are the ranks when the images change?",
        f"Points show observed ranks. Lines span the 2.5th to 97.5th percentiles of {draws:,} paired, class-stratified development resamples.",
        4,
    )
    ranks = rankdata(-a.round(12), axis=2)
    rho = [np.corrcoef(r)[0, 1] for r in ranks]
    pick = [int(np.argmin(rho)), list(RATES[1:-1]).index(PRIMARY)]
    y = np.arange(len(order))
    for col, i in enumerate(pick):
        ax = fig.add_axes((0.142 + col * 0.422, 0.134, 0.383, 0.64))
        label = "Lowest observed agreement" if not col else "Primary rate"
        ax.set_title(
            f"{RATES[i + 1]}% HF use   ·   {label}",
            loc="left",
            pad=15,
            weight="bold",
            size=13,
        )
        ax.set(xlim=(0.55, 23.45), ylim=(22.6, -0.6))
        ax.set_xticks([1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23])
        ax.set_yticks(y, [f.CSFS[j] for j in order])
        ax.tick_params(labelleft=col == 0, labelsize=10, pad=6)
        ax.grid(axis="x", color=GRID, lw=0.7)
        ax.set_axisbelow(True)
        for pos in y[::2]:
            ax.axhspan(pos - 0.5, pos + 0.5, color="#f1f5f7", zorder=-1)
        for j, color in enumerate((ORANGE, BLUE)):
            yy = y + (j - 0.5) * 0.38
            lo, _, hi = stats["rank_interval"][:, i, j][:, order]
            ax.hlines(yy, lo, hi, color=color, lw=2, alpha=0.62)
            ax.scatter(
                ranks[i, j, order],
                yy,
                color=color,
                marker=["o", "D"][j],
                s=22,
                label=NAMES[j],
                zorder=4,
            )
    ax.legend(
        loc="lower right",
        bbox_to_anchor=(1.02, 1.03),
        ncol=2,
        frameon=False,
        fontsize=10,
        handletextpad=0.3,
        columnspacing=0.9,
    )
    _footer(
        fig,
        "Lower ranks are better. Each draw samples ten images per class with replacement and recalculates all LF thresholds. The classifiers and fitted score statistics stay fixed.",
        "The left rate was chosen after inspecting the data. These ranges measure sensitivity to this development sample and do not evaluate selection on held-out data.",
    )
    return fig


def figures(
    out: Path,
    curves: dict[str, np.ndarray],
    stats: dict[str, np.ndarray],
    order: np.ndarray,
) -> None:
    """Render five PNG plots and a multipage vector PDF with a common row order."""
    full = curves["rate_exact"]
    rates, compute = full[1:-1], curves["compute_exact"][1:-1]
    style = {
        "font.family": "DejaVu Sans",
        "pdf.fonttype": 42,
        "text.color": INK,
        "axes.labelcolor": MUTED,
        "axes.titlecolor": INK,
        "xtick.color": MUTED,
        "ytick.color": INK,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        **{f"axes.spines.{s}": False for s in ("left", "right", "bottom", "top")},
    }
    pages = {
        "overview": lambda: _overview(full),
        "rank_by_rate": lambda: _ranks(rates, order, False),
        "gap_by_rate": lambda: _gaps(rates, order),
        "rank_stability": lambda: _stability(rates, stats, order),
        "rank_by_compute": lambda: _ranks(compute, order, True),
    }
    with mpl.rc_context(style), PdfPages(out / "fidelity_pilot.pdf") as pdf:
        for name, draw in pages.items():
            fig = draw()
            fig.savefig(out / f"{name}.png", dpi=150)
            pdf.savefig(fig)
            plt.close(fig)
