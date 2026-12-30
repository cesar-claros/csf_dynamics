"""Render the archived three-stage comparison without loading predictions."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib.axes import Axes
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.transforms import Bbox

from dynamics import plot_fidelity_rescue as s
from dynamics.fidelity_three_stage_model import HF, PLAN
from dynamics.plot_fidelity_hybrid import _label

X = np.arange(6)
C, MID, OTHER = "#c04c19", "#54687c", "#a02362"
SCENARIOS = {
    "lower_hf": "HF cost −10%",
    "no_extra": "No extra time",
    "base": "Base case",
    "extra_1ms": "1 ms extra",
    "higher_hf": "HF cost +10%",
}
BLUE = LinearSegmentedColormap.from_list("gain", ["#ad3b15", "#fffaf4", "#126384"])
PURPLE = LinearSegmentedColormap.from_list("gap", ["#f3f0fa", "#4c348a"])
LABEL = {
    "mf": "ResNet-34",
    "lite": "FE-Lite",
    "rescue": "FE-Rescue",
    "cascade": "Cascade",
}


def _table(
    fig: Figure,
    rect: tuple,
    titles: list[str],
    cells: list[list[str]],
    emph: tuple[int, ...],
    widths: list[float] | None = None,
    size: float = 10,
) -> None:
    ax = fig.add_axes(rect)
    ax.axis("off")
    table = ax.table(
        cellText=cells,
        colLabels=titles,
        cellLoc="center",
        bbox=Bbox.from_bounds(0, 0, 1, 1),
        colWidths=widths,
    )
    table.auto_set_font_size(False)
    table.set_fontsize(size)
    for (i, j), cell in table.get_celld().items():
        cell.set_linewidth(0)
        ink = "white" if not i else C if j in emph else s.INK
        bg = s.INK if not i else "#edf3f7" if i % 2 else "#fafdff"
        cell.set_facecolor(bg)
        cell.get_text().set_color(ink)
        if not i or j in emph or not j:
            cell.get_text().set_fontweight("bold")


def _panel(ax: Axes, title: str) -> None:
    s._axis(ax, title)
    ax.set_xticks(X, s.LABELS)
    ax.set_xlim(-0.24, 5.24)


def _paired(ax: Axes, rows: list[dict], keys: list[tuple[str, str, str]]) -> None:
    ax.axhline(0, color=s.MUTED, lw=0.95)
    for j, (key, label, color) in enumerate(keys):
        vals = s._series(rows, key)
        lo, hi = (s._series(rows, key + "_" + k) for k in ("lo", "hi"))
        x = X + 0.075 * (j - (len(keys) - 1) / 2)
        ax.errorbar(
            x,
            vals,
            yerr=[vals - lo, hi - vals],
            color=color,
            capsize=3,
            fmt="os^D"[j] + "-",
            ms=5,
            lw=1.6,
            label=label,
        )
    ax.legend(
        frameon=False,
        ncols=2,
        fontsize=9.2,
        loc="upper left",
        columnspacing=1,
        handlelength=1.4,
        handletextpad=0.45,
    )


def _overview(rows: list[dict]) -> Figure:
    fig = s._figure(
        (14, 8.6),
        "ResNet-18 → ResNet-34 → HF under six estimated latency budgets",
        "ImageNet-1k   /   40,000 test images   /   29 fixed HF partners   /   "
        "Lineage-balanced   /   Budgets in multiples of ResNet-18 batch p90",
    )
    ax, bx = fig.subplots(1, 2)
    fig.subplots_adjust(left=0.066, right=0.968, bottom=0.425, top=0.825, wspace=0.16)
    _panel(ax, "A    Top-1 accuracy (%)")
    for key, label, color, fmt, ms in (
        ("oracle", "Nested oracle", s.ORACLE, "D--", 5),
        ("direct_oracle", "Direct oracle", "#907eab", "^:", 5),
        ("lite", "FE-Lite", s.LITE, "o-", 8),
        ("rescue", "FE-Rescue", s.RESCUE, "o-", 3.5),
        ("cascade", "Cascade", C, "s-", 5),
        ("mf", "Stop at ResNet-34", MID, "x--", 6),
    ):
        ax.plot(
            X,
            s._series(rows, key + "_accuracy_pct"),
            fmt,
            color=color,
            ms=ms,
            mfc="white" if key == "lite" else color,
            mew=1.3,
            lw=2 if key == "cascade" else 1.55,
            label=label,
        )
    ax.set_ylim(68.9, 86.25)
    ax.set_yticks(range(70, 86, 3))
    ax.legend(
        frameon=False,
        ncols=2,
        fontsize=9.1,
        loc="upper left",
        columnspacing=0.95,
        handlelength=1.65,
        handletextpad=0.48,
    )
    _panel(bx, "B    Cascade minus each alternative (percentage points)")
    _paired(
        bx,
        rows,
        [
            ("cascade_vs_lite_pp", "FE-Lite", s.LITE),
            ("cascade_vs_rescue_pp", "FE-Rescue", s.RESCUE),
            ("cascade_vs_mf_pp", "Stop at ResNet-34", MID),
            ("cascade_vs_best_two_pp", "Two-stage choice", OTHER),
        ],
    )
    bx.set_ylim(-0.38, 3)
    bx.set_yticks([0, 0.5, 1, 1.5, 2, 2.5])
    nums = []
    for i, r in enumerate(rows):
        nums.append(
            [
                s.LABELS[i],
                f"{float(r['cap_ms']):.2f}",
                r["active"] + "/29",
                *[
                    f"{float(r[t + '_accuracy_pct']):.3f}"
                    for t in (
                        "lite",
                        "rescue",
                        "mf",
                        "best_two",
                        "cascade",
                        "direct_oracle",
                        "oracle",
                    )
                ],
                f"{float(r['oracle_gap_pp']):.2f}",
            ]
        )
    _table(
        fig,
        (0.035, 0.111, 0.93, 0.237),
        [
            "Budget",
            "Cap (ms)",
            "Active",
            "FE-Lite",
            "FE-Rescue",
            "Stop at 34",
            "Two-stage",
            "Cascade",
            "Direct oracle",
            "Nested oracle",
            "Gap (pp)",
        ],
        nums,
        (7,),
        [0.07, 0.08, 0.075, 0.08, 0.09, 0.088, 0.09, 0.087, 0.115, 0.13, 0.078],
        9.55,
    )
    fig.text(
        0.035,
        0.073,
        "Active counts partners that retain some ResNet-34 predictions "
        "and send others to HF. The two-stage choice uses development data to select "
        "Lite, Rescue or stopping at 34.",
        fontsize=9.45,
    )
    return fig


def _usage(rows: list[dict], possible: list[dict]) -> Figure:
    fig = s._figure(
        (14, 8.6),
        "When does buying an HF prediction help?",
        "The first gate sends m images to ResNet-34. The second sends h of those "
        "to HF. A genuine split requires 0 < h < m within each batch of 100.",
    )
    ax, bx = fig.subplots(1, 2)
    fig.subplots_adjust(left=0.069, right=0.968, bottom=0.42, top=0.823, wspace=0.17)
    _panel(ax, "A    Which model supplies the final prediction? (%)")
    m, h = (s._series(rows, "cascade_" + t) for t in ("m", "h"))
    bottom = np.zeros(len(X))
    for y, label, color in (
        (100 - m, "ResNet-18", "#cedbe5"),
        (m - h, "ResNet-34", s.LITE),
        (h, "HF", C),
    ):
        ax.bar(X, y, bottom=bottom, width=0.63, color=color, label=label)
        for j, v in enumerate(y):
            if v > 4:
                ax.text(
                    j,
                    bottom[j] + v / 2,
                    f"{v:.1f}",
                    ha="center",
                    va="center",
                    weight="bold",
                    color=s.INK if label == "ResNet-18" else "white",
                    fontsize=9,
                )
        bottom += y
    ax.set_xlim(-0.52, 5.52)
    ax.set_ylim(0, 117)
    ax.legend(
        frameon=False, ncols=3, fontsize=9, loc="upper center", columnspacing=1.55
    )
    _panel(bx, "B    Accuracy gained by the cascade (percentage points)")
    _paired(
        bx,
        rows,
        [
            ("cascade_vs_mf_pp", "vs. stopping at 34", MID),
            ("cascade_vs_blind_pp", "vs. LF-only ranking", C),
            ("cascade_vs_best_two_pp", "vs. two-stage choice", OTHER),
        ],
    )
    bx.set_ylim(-0.35, 2.95)
    bx.set_yticks([0, 0.5, 1, 1.5, 2, 2.5])
    forced = {r["budget_lf"]: r for r in possible}
    nums = []
    for i, r in enumerate(rows):
        f = forced.get(r["budget_lf"])
        nums.append(
            [
                s.LABELS[i],
                r["possible"],
                r["active"],
                *[
                    f"{float(r['cascade_' + t]):.2f}"
                    for t in (
                        "m",
                        "h",
                        "mf_fix_pct",
                        "mf_harm_pct",
                        "hf_fix_pct",
                        "hf_harm_pct",
                    )
                ],
                f"{float(f['both_vs_mf_pp']):+.3f}" if f else "—",
            ]
        )
    _table(
        fig,
        (0.035, 0.118, 0.93, 0.232),
        [
            "Budget",
            "Feasible",
            "Active",
            "m",
            "h",
            "34 fixes",
            "34 harms",
            "HF fixes",
            "HF harms",
            "Forced split − stop (pp)",
        ],
        nums,
        (2, 4, 9),
        [0.08, 0.09, 0.08, 0.08, 0.08, 0.09, 0.09, 0.09, 0.095, 0.205],
        9.6,
    )
    fig.text(
        0.035,
        0.078,
        "Fixes and harms are per 100 images relative to the previous "
        "stage. The last column covers partners that could afford a genuine split "
        "and compares with stopping at 34.",
        fontsize=9.4,
    )
    return fig


def _partners(index: dict, names: list[str]) -> Figure:
    fig = s._figure(
        (16.8, 10.7),
        "How the cascade compares for each HF partner",
        "Columns show estimated latency caps. Positive differences favor the cascade. "
        "The last block measures the accuracy still available to the nested oracle.",
    )
    axes = fig.subplots(1, 5)
    fig.subplots_adjust(left=0.146, right=0.98, bottom=0.061, top=0.864, wspace=0.074)
    for block, (ax, (key, title, limit)) in enumerate(
        zip(
            axes,
            (
                ("cascade_vs_lite_pp", "vs. FE-Lite", 2),
                ("cascade_vs_rescue_pp", "vs. FE-Rescue", 2),
                ("cascade_vs_best_two_pp", "vs. two-stage choice", 2),
                ("cascade_vs_blind_pp", "vs. LF-only ranking", 1),
                ("oracle_gap_pp", "Gap to nested oracle", 11),
            ),
            strict=True,
        )
    ):
        data = np.array(
            [[float(index[h, k][key]) for k in s.BUDGETS[1:]] for h in names]
        )
        gap = key == "oracle_gap_pp"
        ax.imshow(
            data,
            aspect="auto",
            cmap=PURPLE if gap else BLUE,
            vmin=0 if gap else -limit,
            vmax=limit,
            interpolation="nearest",
        )
        ax.spines[:].set_visible(False)
        ax.set_title(title, fontsize=11.8, weight="bold", pad=11)
        ax.set_xticks(np.arange(5), s.LABELS[1:], fontsize=9)
        ax.xaxis.tick_top()
        ax.tick_params(length=0, pad=5)
        ax.set_yticks(np.arange(len(names)), [_label(h) for h in names], fontsize=9.15)
        ax.tick_params(labelleft=block == 0)
        for i, h in enumerate(names):
            if i and index[h, 2]["lineage"] != index[names[i - 1], 2]["lineage"]:
                ax.axhline(i - 0.5, color="white", lw=2.6)
                ax.axhline(i - 0.5, color=s.MUTED, lw=0.6)
            for j, v in enumerate(data[i]):
                label = f"{v:.2f}" if gap else f"{v:+.2f}" if abs(v) >= 0.005 else "0"
                ax.text(
                    j,
                    i,
                    label,
                    fontsize=8.7,
                    va="center",
                    ha="center",
                    color="white" if abs(v) / limit > 0.58 else s.INK,
                )
    return fig


def _detail(index: dict, names: list[str]) -> Figure:
    fig = s._figure(
        (16.8, 10.7),
        "The 3× budget gives all 29 partners a genuine split",
        "Each HF partner is fixed before inference. The two-stage column names the "
        "alternative selected on development data. The interval compares the cascade "
        "with that choice on the same test batches.",
    )
    cells = []
    for h in names:
        r = index[h, 3]
        k = "cascade_vs_best_two_pp"
        diff = (
            f"{float(r[k]):+.2f}  "
            f"[{float(r[k + '_lo']):+.2f}, {float(r[k + '_hi']):+.2f}]"
        )

        def quota(cap: int, partner: str = h) -> str:
            a = index[partner, cap]
            return a["cascade_m"] + " / " + a["cascade_h"]

        cells.append(
            [
                _label(h),
                quota(2),
                quota(3),
                quota(4),
                *[
                    f"{float(r[t + '_accuracy_pct']):.2f}"
                    for t in ("lite", "rescue", "cascade", "direct_oracle", "oracle")
                ],
                LABEL[r["best_two_path"]],
                diff,
            ]
        )
    _table(
        fig,
        (0.034, 0.074, 0.932, 0.831),
        [
            "HF partner",
            "m / h at 2×",
            "m / h at 3×",
            "m / h at 4×",
            "FE-Lite",
            "FE-Rescue",
            "Cascade",
            "Direct oracle",
            "Nested oracle",
            "Two-stage",
            "Gain (pp) [95% CI]",
        ],
        cells,
        (2, 6),
        [0.145, 0.073, 0.073, 0.073, 0.062, 0.068, 0.062, 0.085, 0.089, 0.084, 0.159],
        9.4,
    )
    return fig


def _sensitivity(curves: dict, partners: list[dict]) -> Figure:
    fig = s._figure(
        (14, 8.6),
        "How much do the latency assumptions change the result?",
        "The base estimate adds 0.25 ms per batch with HF calls. Each alternative "
        "adjusts the HF cost, then reselects quotas on development data.",
    )
    axes = fig.subplots(1, 3)
    fig.subplots_adjust(left=0.157, right=0.957, bottom=0.472, top=0.828, wspace=0.11)
    for j, (ax, cap) in enumerate(zip(axes, (2, 3, 4), strict=True)):
        s._axis(ax, f"{cap}×   /   Cascade − two-stage (pp)")
        ax.grid(False)
        ax.grid(axis="x", color=s.GRID, lw=0.7)
        ax.axvline(0, color=s.MUTED, lw=1.05)
        ax.axhspan(1.55, 2.45, color="#fbeee8", zorder=-1)
        ax.set_xlim(-0.2, 0.76)
        ax.set_xticks([-0.2, 0, 0.2, 0.4, 0.6])
        ax.set_yticks(range(5), list(SCENARIOS.values()))
        ax.tick_params(labelleft=j == 0)
        ax.set_ylim(4.5, -0.5)
        for i, tag in enumerate(SCENARIOS):
            row = curves[tag][cap + 1]
            k = "cascade_vs_best_two_pp"
            val, lo, hi = (float(row[k + suffix]) for suffix in ("", "_lo", "_hi"))
            color = C if tag == "base" else s.RESCUE
            ax.errorbar(
                val,
                i,
                xerr=[[val - lo], [hi - val]],
                fmt="o",
                color=color,
                lw=1.65,
                ms=6,
                capsize=4,
            )
            ax.text(
                val,
                i - 0.22,
                f"{val:+.3f}",
                ha="center",
                va="center",
                fontsize=9.5,
                color=color,
                weight="bold",
            )
    fig.text(
        0.035, 0.354, "Allowing a direct route to HF", fontsize=12.5, weight="bold"
    )
    fig.text(
        0.035,
        0.315,
        "For each partner and budget, choose the best development "
        "accuracy among direct Lite, direct Rescue, stopping at ResNet-34 and the "
        "cascade. Test results below use the base estimate.",
        fontsize=9.6,
    )
    cells = []
    for i, r in enumerate(curves["base"][3:], 3):
        g = [a for a in partners if float(a["budget_lf"]) == s.BUDGETS[i]]
        paths = [a["flex_path"] for a in g]
        wins = sum(float(a["cascade_vs_best_two_pp"]) > 0 for a in g)
        k = "flex_vs_best_two_pp"
        diff = (
            f"{float(r[k]):+.3f}  "
            f"[{float(r[k + '_lo']):+.3f}, {float(r[k + '_hi']):+.3f}]"
        )
        cells.append(
            [
                s.LABELS[i],
                f"{wins}/29",
                str(paths.count("cascade")),
                str(paths.count("mf")),
                str(paths.count("lite") + paths.count("rescue")),
                *[
                    f"{float(r[t + '_accuracy_pct']):.3f}"
                    for t in ("best_two", "cascade", "flex")
                ],
                diff,
            ]
        )
    _table(
        fig,
        (0.035, 0.113, 0.93, 0.163),
        [
            "Cap",
            "Cascade wins",
            "Pick cascade",
            "Pick stop",
            "Pick direct",
            "Two-stage",
            "Cascade",
            "Flexible",
            "Flexible − two-stage [95% CI]",
        ],
        cells,
        (7,),
        [0.057, 0.112, 0.11, 0.086, 0.095, 0.091, 0.09, 0.088, 0.24],
        9.5,
    )
    fig.text(
        0.035,
        0.073,
        "Wins count partners where the cascade beats the development-selected "
        "two-stage route on test. Pick counts describe the flexible policy’s "
        "development decisions.",
        fontsize=9.4,
    )
    return fig


def draw(root: Path) -> None:
    """Render a complete study, checking the rows and policies before plotting."""
    table = s._read(root, "pooled")
    curves = {
        key: sorted(
            (r for r in table if r["scenario"] == key and r["subset"] == "all"),
            key=lambda r: float(r["budget_lf"]),
        )
        for key in SCENARIOS
    }
    if set(SCENARIOS) != set(PLAN["scenarios"]) or any(
        not np.array_equal(s._series(rows, "budget_lf"), s.BUDGETS)
        or any(int(r["n_hf"]) != len(HF) for r in rows)
        for rows in curves.values()
    ):
        raise ValueError("missing scenario or budget")
    partners = [r for r in s._read(root, "by_partner") if r["scenario"] == "base"]
    index = {(r["hf"], float(r["budget_lf"])): r for r in partners}
    if len(index) != len(partners) or set(index) != {
        (h, k) for h in HF for k in s.BUDGETS
    }:
        raise ValueError("invalid partner table")
    names = sorted(HF, key=lambda h: (index[h, 2]["lineage"], _label(h)))
    rows = curves["base"]
    possible = [
        r for r in table if r["scenario"] == "base" and r["subset"] == "possible"
    ]
    out = root / "figures"
    dest = root / "output/pdf"
    for folder in (out, dest):
        folder.mkdir(parents=True, exist_ok=True)
    figures = [
        (
            "overview",
            _overview(rows),
            (
                "Gap is nested oracle minus cascade. Paired 95% intervals use 2,000 "
                "batch draws. Times combine separate A100 calibration curves."
            ),
        ),
        (
            "usage",
            _usage(rows, possible),
            (
                "LF-only ranking hides ResNet-34’s answer from the second gate at "
                "the same counts. Paired 95% intervals hold prices and quotas fixed."
            ),
        ),
        (
            "partners",
            _partners(index, names),
            (
                "All values in percentage points. At 1× every policy keeps ResNet-18. "
                "Colors saturate at ±2 pp for the first three blocks, ±1 pp for "
                "ranking and 11 pp for the oracle gap."
            ),
        ),
        (
            "partner_detail",
            _detail(index, names),
            (
                "All accuracies and gains refer to 3×. Quotas show ResNet-34 / HF "
                "calls per 100 images at three caps. HF calls require ResNet-34. "
                "Intervals are pointwise."
            ),
        ),
        (
            "sensitivity",
            _sensitivity(curves, partners),
            (
                "Pointwise 95% intervals cover test-batch variation. The scenarios "
                "address cost uncertainty. Full cascade latency remains unmeasured."
            ),
        ),
    ]
    with PdfPages(
        dest / "fidelity_three_stage.pdf",
        metadata={
            "Title": "Three-stage fidelity selection on ImageNet-1k",
            "Author": "CSF Dynamics",
        },
    ) as pdf:
        for name, fig, caption in figures:
            s._save(fig, out, name, caption)
            pdf.savefig(fig)


def main() -> None:
    """Export the five scientific figures and a multipage report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/fidelity_three_stage"))
    args = parser.parse_args()
    with mpl.rc_context(
        {
            "text.color": s.INK,
            "axes.labelcolor": s.MUTED,
            "xtick.color": s.MUTED,
            "ytick.color": s.MUTED,
            "svg.hashsalt": "three_stage",
            "pdf.fonttype": 42,
            "font.size": 10,
        }
    ):
        draw(args.out)


if __name__ == "__main__":
    main()
