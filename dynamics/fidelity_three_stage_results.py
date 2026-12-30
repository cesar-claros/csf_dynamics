"""Paired test accuracy at measured caps, with held-out latency audits."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from dynamics import fidelity_study as st
from dynamics import fidelity_three_stage_budget as budget
from dynamics import fidelity_three_stage_policy as p
from dynamics import fidelity_three_stage_report as base
from dynamics import fidelity_time_budget as b
from dynamics.fidelity_three_stage_model import HF


def _values(y: np.ndarray, ranks: dict, row: dict, prices: dict) -> dict:
    cap = row["cap_ms"]
    matrix = prices["cascade"]
    allowed = matrix <= cap
    direct = np.minimum(prices["lite"], prices["rescue"]) <= cap
    batches = y[ranks["first"]]
    v = base.oracles(batches, allowed, direct)
    # Optimistically allow every unmeasured ordered pair to quantify grid coverage.
    unknown = np.tril(~np.isfinite(matrix))
    possible = base.oracles(batches, allowed | unknown, direct)
    extra = possible["oracle_accuracy_pct"] - v["oracle_accuracy_pct"]
    v["oracle_grid_uncertain_pct"] = (extra > 0).astype(float) * 100
    v["oracle_grid_max_extra_pp"] = extra
    for tag in ("cascade", "both", "mf", *budget.DIRECT):
        m, h = row[tag + "_m"], row[tag + "_h"]
        if tag in budget.DIRECT:
            if m or not 0 <= h <= b.BATCH:
                raise ValueError("invalid direct test quota")
            price = prices[tag][h]
            ids = ranks[tag][:, :h]
            gain = (y[ids, 2].astype(int) - y[ids, 0]).sum(1)
        else:
            price = matrix[m, h]
            changes = base._nested(y, ranks, tag, m, h)
            gain = changes.pop("change")
            for key, a in changes.items():
                v[tag + "_" + key + "_pct"] = a
            if (v["lf_pct"] + gain > v["slot_accuracy_pct"]).any():
                raise ValueError("exceeded relaxed oracle bound")
        if price > cap or price != row[tag + "_price_ms"]:
            raise ValueError(f"mispriced test quota for {tag}")
        v[tag + "_accuracy_pct"] = v["lf_pct"] + gain
    for tag in ("best_two", "flex"):
        v[tag + "_accuracy_pct"] = v[row[tag + "_path"] + "_accuracy_pct"]
    for tag in ("lite", "rescue", "mf", "best_two"):
        v["cascade_vs_" + tag + "_pp"] = (
            v["cascade_accuracy_pct"] - v[tag + "_accuracy_pct"]
        )
    v["flex_vs_best_two_pp"] = v["flex_accuracy_pct"] - v["best_two_accuracy_pct"]
    v["both_vs_mf_pp"] = v["both_accuracy_pct"] - v["mf_accuracy_pct"]
    v["oracle_gap_pp"] = v["oracle_accuracy_pct"] - v["cascade_accuracy_pct"]
    return v


def _pool(group: list, subset: str, draws: np.ndarray) -> dict:
    rows = [r for r, _ in group]
    weights = b._weights([r["hf"] for r in rows])
    result = {k: rows[0][k] for k in ("budget_lf", "cap_ms")}
    result.update(
        subset=subset,
        n_hf=len(rows),
        n_lineages=len({r["lineage"] for r in rows}),
        joint_pass=sum(r["joint_pass"] for r in rows),
        active=sum(r["active"] for r in rows),
        middle_only=sum(r["cascade_h"] == 0 and r["cascade_m"] > 0 for r in rows),
        all_promoted=sum(r["cascade_h"] == r["cascade_m"] > 0 for r in rows),
    )
    for t in (*budget.TAGS, *("proxy_" + t for t in budget.PRIMARY)):
        result[t + "_pass"] = sum(r[t + "_pass"] for r in rows)
        for k in ("_m", "_h", "_price_ms", "_audit_p50_ms", "_audit_ms"):
            result[t + k] = weights @ [r[t + k] for r in rows]
    values = {k: weights @ np.stack([v[k] for _, v in group]) for k in group[0][1]}
    return {**result, **base._summarize(values, draws)}


def grid(rows: list[dict]) -> dict:
    """Index all HF and budget pairs and reject missing or duplicated policies."""
    table = {(r["hf"], r["budget_lf"]): r for r in rows}
    if len(rows) != len(table) or set(table) != {(h, c) for h in HF for c in b.BUDGETS}:
        raise ValueError("need all partners and budgets")
    anchors = [r["cap_ms"] / r["budget_lf"] for r in rows]
    if not np.allclose(anchors, anchors[0], rtol=0, atol=1e-10):
        raise ValueError("inconsistent LF reference")
    return table


def compare(test: p.Sample, rows: list[dict], curves: dict) -> tuple[list, list]:
    """Return per-partner and pooled paired results on a complete locked grid."""
    table = grid(rows)
    idx = b.order(len(test.first)).reshape(-1, b.BATCH)
    first = p.rank(test.first, idx)
    n = len(idx)
    draws = (
        np.random.default_rng(b.SEED).multinomial(
            n, np.full(n, 1 / n), size=b.PLAN["bootstrap_draws"]
        )
        / n
    )
    ranks = [base._ranked(test, j, idx, first) for j in range(len(HF))]
    detail, pooled = [], []
    for cap in b.BUDGETS:
        group = []
        for j, hf in enumerate(HF):
            row = table[hf, cap]
            y = test.correct[:, [0, 1, j + 2]]
            values = _values(y, ranks[j], row, curves[hf])
            detail.append({**row, **base._summarize(values, draws)})
            group.append((row, values))
        pooled.append(_pool(group, "all", draws))
        for key, label in (
            ("joint_pass", "joint_audit"),
            ("active", "active"),
            ("both_possible", "possible"),
        ):
            selected = [a for a in group if a[0][key]]
            if selected:
                pooled.append(_pool(selected, label, draws))
    return detail, pooled


def publish(out: Path, detail: list, pooled: list, mode: str) -> None:
    """Write full tables and a short audit-aware study summary under out."""
    st.write_csv(out / "pooled.csv", pooled)
    st.write_csv(out / "by_partner.csv", detail)
    lines = [
        "# Measured three-stage inference",
        "",
        f"Search mode is {mode}. Times are milliseconds per 100 resident images.",
        "Accuracy replays the locked policies on the archived 40,000 test images.",
        "Times include all deployed stages. Oracles use measured calibration costs.",
        "Each budget shows all partners and those passing all three audit p90s.",
        "A missing joint row means that no partner passed all three paths.",
        "",
        (
            "| Cap | ms | Subset | Active | Joint | Cascade % | Lite % | Rescue % "
            "| MF % | Direct oracle % | Nested oracle % | Gap pp |"
        ),
        "|---|" + "---:|" * 11,
    ]
    tidy = []
    for r in pooled:
        if r["subset"] not in ("all", "joint_audit"):
            continue
        nums = " | ".join(
            f"{r[t + '_accuracy_pct']:.3f}"
            for t in (*budget.PRIMARY, "mf", "direct_oracle", "oracle")
        )
        lines.append(
            f"| {r['budget_lf']:g}× | {r['cap_ms']:.2f} | {r['subset']} "
            f"| {r['active']}/{r['n_hf']} | {r['joint_pass']}/{r['n_hf']} "
            f"| {nums} | {r['oracle_gap_pp']:.3f} |"
        )
        for t in (*budget.TAGS, "oracle", "direct_oracle"):
            v = {
                k: r[k] for k in ("budget_lf", "cap_ms", "subset", "n_hf", "n_lineages")
            }
            key = t + "_accuracy_pct"
            v.update(
                policy=t,
                accuracy_pct=r[key],
                lo=r[key + "_lo"],
                hi=r[key + "_hi"],
                m=r.get(t + "_m", 0),
                h=r[t + "_h"],
                calibration_p90_ms=r.get(t + "_price_ms", ""),
                audit_p90_ms=r.get(t + "_audit_ms", ""),
                passes=r.get(t + "_pass", ""),
            )
            tidy.append(v)
    st.write_csv(out / "budget_summary.csv", tidy)
    lines.extend(["", "## Cascade minus direct gates in percentage points", ""])
    for r in pooled:
        if r["subset"] != "all":
            continue
        parts = []
        for tag in budget.DIRECT:
            key = "cascade_vs_" + tag + "_pp"
            parts.append(
                f"{tag} {r[key]:+.3f} [{r[key + '_lo']:+.3f}, {r[key + '_hi']:+.3f}]"
            )
        lines.append(f"- {r['budget_lf']:g}× " + ", ".join(parts))
    lines.extend(
        [
            "",
            "95% paired intervals resample batches. Lineages have equal weight.",
            "Audit times are weighted means of partner p90s. Check individual passes.",
            "Only joint rows compare gates that all satisfied the independent audit.",
            (
                "The oracle gap uses fixes only. Inspect oracle_grid_max_extra_pp for "
                "sensitivity to missing counts."
            ),
        ]
    )
    (out / "summary.md").write_text("\n".join(lines) + "\n")
