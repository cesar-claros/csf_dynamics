"""Plot live three-stage calibration, held-out audit compliance and accuracy."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib as mpl
import numpy as np

from dynamics import plot_fidelity_rescue as s
from dynamics import plot_fidelity_three_stage as style
from dynamics.fidelity_three_stage_budget import PRIMARY
from dynamics.fidelity_three_stage_model import HF
from dynamics.plot_fidelity_hybrid import _label

SERIES = (
    ("lite", "FE-Lite", s.LITE, "o"),
    ("rescue", "FE-Rescue", s.RESCUE, "^"),
    ("cascade", "Cascade", style.C, "s"),
)


def _overview(rows: list[dict], joint: list[dict], out: Path) -> None:
    fig = s._figure(
        (13.5, 9.1),
        "Three-stage inference at measured latency caps",
        f"ResNet-18 → ResNet-34 → HF    /    29 partners    /    40,000 test images"
        f"    /    1× = {float(rows[0]['cap_ms']):.2f} ms per 100 resident images",
    )
    axes = fig.subplots(2, 2).ravel()
    fig.subplots_adjust(
        left=0.07, right=0.97, bottom=0.11, top=0.84, wspace=0.2, hspace=0.43
    )
    labels = [
        "A    Top-1 accuracy across all partners (%)",
        "B    Cascade gain across all partners (pp)",
        "C    Partners passing the independent p90 audit",
        "D    Cascade gain where all three paths pass (pp)",
    ]
    for ax, title in zip(axes, labels, strict=True):
        style._panel(ax, title)
    for key, label, color, marker in (
        ("oracle", "Nested oracle", s.ORACLE, "D"),
        ("direct_oracle", "Direct oracle", "#a182aa", "v"),
        *SERIES,
    ):
        axes[0].plot(
            style.X,
            s._series(rows, key + "_accuracy_pct"),
            marker=marker,
            ms=7 if key == "lite" else 4.2,
            label=label,
            color=color,
            ls="--" if "oracle" in key else "-",
            mfc="white" if key == "lite" else color,
        )
    axes[0].margins(y=0.22)
    axes[0].legend(ncols=2, fontsize=8.8, frameon=False, loc="upper left")
    keys = [
        ("cascade_vs_lite_pp", "vs. Lite", s.LITE),
        ("cascade_vs_rescue_pp", "vs. Rescue", s.RESCUE),
    ]
    for ax, table in ((axes[1], rows), (axes[3], joint)):
        by_cap = {float(r["budget_lf"]): r for r in table}
        padded = [
            by_cap.get(
                k, {key + x: "nan" for key, _, _ in keys for x in ("", "_lo", "_hi")}
            )
            for k in s.BUDGETS
        ]
        if table:
            style._paired(ax, padded, keys)
            ax.margins(y=0.25)
        else:
            ax.text(0.5, 0.5, "No joint passes", ha="center", transform=ax.transAxes)
    ax = axes[2]
    ax.set_xlim(-0.5, 5.5)
    for i, (t, label, color, _) in enumerate(SERIES):
        ax.bar(
            style.X + 0.21 * (i - 1),
            s._series(rows, t + "_pass"),
            width=0.2,
            label=label,
            color=color,
        )
    ax.plot(style.X, s._series(rows, "joint_pass"), "o-", color=s.INK, label="Joint")
    ax.set_ylim(0, 35)
    ax.set_yticks([0, 10, 20, 29])
    ax.legend(ncols=4, fontsize=8.4, loc="upper center", frameon=False)
    axes[3].set_xticks(
        style.X, [f"{s.LABELS[i]}\nn={r['joint_pass']}" for i, r in enumerate(rows)]
    )
    s._save(
        fig,
        out,
        "overview",
        "Paired 95% intervals resample whole test batches. Each lineage gets equal "
        "weight. A missing point in D means no partner passed all three audits.",
    )


def _partners(rows: list[dict], out: Path) -> None:
    table = {(r["hf"], float(r["budget_lf"])): r for r in rows}
    if len(table) != len(rows) or set(table) != {(h, k) for k in s.BUDGETS for h in HF}:
        raise ValueError("invalid 29-partner test table")
    names = sorted(HF, key=lambda h: (table[h, 1]["lineage"], _label(h)))
    fig = s._figure(
        (16, 10.8),
        "Accuracy and held-out latency by HF partner",
        "Cells show percentage points for the first three panels and fractions of "
        "the latency cap for the last two. A ratio above one exceeds the cap.",
    )
    axes = fig.subplots(1, 5)
    fig.subplots_adjust(left=0.145, right=0.978, bottom=0.061, top=0.865, wspace=0.085)
    titles = (
        "vs. FE-Lite",
        "vs. FE-Rescue",
        "Nested oracle gap",
        "Cascade p90 / cap",
        "Worst p90 / cap",
    )

    def value(r: dict, j: int) -> float:
        if j < 3:
            return float(
                r[("cascade_vs_lite_pp", "cascade_vs_rescue_pp", "oracle_gap_pp")[j]]
            )
        tags = PRIMARY if j == 4 else ("cascade",)
        return max(float(r[t + "_audit_ms"]) for t in tags) / float(r["cap_ms"])

    for j, ax in enumerate(axes):
        data = np.array([[value(table[h, k], j) for k in s.BUDGETS] for h in names])
        color = data / 2 if j < 2 else data / 11 if j == 2 else (1 - data) / 0.2
        ax.imshow(
            color,
            aspect="auto",
            cmap=style.PURPLE if j == 2 else style.BLUE,
            vmin=0 if j == 2 else -1,
            vmax=1,
            interpolation="nearest",
        )
        ax.set_title(titles[j], weight="bold", fontsize=11.5, pad=10)
        ax.spines[:].set_visible(False)
        ax.set_xticks(style.X, s.LABELS, fontsize=8.3)
        ax.xaxis.tick_top()
        ax.set_yticks(range(len(names)), [_label(h) for h in names], fontsize=9)
        ax.tick_params(length=0, labelleft=j == 0, pad=5)
        for i, h in enumerate(names):
            if i and table[h, 1]["lineage"] != table[names[i - 1], 1]["lineage"]:
                ax.axhline(i - 0.5, lw=1, color=s.MUTED)
            for k, v in enumerate(data[i]):
                label = f"{v:.2f}" if j < 3 else f"{v:.3f}"
                if j >= 3 and v > 1:
                    label += "*"
                ax.text(
                    k,
                    i,
                    label,
                    va="center",
                    ha="center",
                    fontsize=7.5,
                    color="white" if abs(color[i, k]) > 0.6 else s.INK,
                )
    s._save(
        fig,
        out,
        "partners",
        "Positive differences favor the cascade. The asterisk flags an overrun "
        "before rounding. Worst uses the maximum across the cascade, Lite and Rescue.",
    )


def draw(root: Path) -> None:
    """Render PNG and SVG charts from complete test and audit tables."""
    pooled = s._read(root, "pooled")
    rows = [r for r in pooled if r["subset"] == "all"]
    if not np.array_equal(s._series(rows, "budget_lf"), s.BUDGETS):
        raise ValueError("missing pooled cap")
    out = root / "figures"
    out.mkdir(exist_ok=True)
    with mpl.rc_context(
        {
            "text.color": s.INK,
            "xtick.color": s.MUTED,
            "ytick.color": s.MUTED,
            "svg.hashsalt": "three_stage_live",
        }
    ):
        _overview(rows, [r for r in pooled if r["subset"] == "joint_audit"], out)
        _partners(s._read(root, "by_partner"), out)


def main() -> None:
    """Redraw the live study without replaying inference."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", type=Path, default=Path("runs/fidelity_three_stage_live")
    )
    draw(parser.parse_args().out)


if __name__ == "__main__":
    main()
