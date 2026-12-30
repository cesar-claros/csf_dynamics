"""Frozen latency choices and paired, fixed-partner FE-Hybrid comparisons."""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from dynamics import fidelity_conditional_report as base
from dynamics import fidelity_oracle as oracle
from dynamics import fidelity_study as st
from dynamics import fidelity_time_budget as b
from dynamics.fidelity_hybrid_fit import Development
from dynamics.fidelity_hybrid_model import NAME, PLAN
from dynamics.zoo_list import file_hash

CONTROLS = ("lite", "rescue", "conditional", "direct")
NAMES = {"hybrid": NAME, **{t: base.NAMES[t] for t in CONTROLS}}
DIFF = tuple(f"vs_{t}_pp" for t in CONTROLS) + ("oracle_gap_pp",)
EXTRA = {f"capacity_plus_{e:g}ms": e for e in PLAN["extra_ms"]}
PROXY = "FE-Conditional proxy"
LIVE = "measured FE-Hybrid"
REFERENCE = (
    "lf_pct",
    "pair_oracle_pct",
    "pair_use_pct",
    "both_wrong_pct",
    "slot_oracle_pct",
    "strict_oracle_pct",
    "strict_use_pct",
)


def prices(dev: Development, hf: str, live: dict | None = None) -> dict:
    """Return calibrated cost arrays. Missing live counts are unaffordable."""
    old = base._prices(dev.raw[hf]["calibration"], dev.anchor)
    if live is None:
        return dict(old, hybrid=old["conditional"].copy())
    curve = np.full(b.BATCH + 1, np.inf)
    curve[0] = dev.anchor
    for k in range(1, b.BATCH + 1):
        key = b.key(NAME, k)
        if key in live:
            curve[k] = b.p90(live[key])
    return dict(old, hybrid=curve)


def _scenario(curves: dict, rule: str) -> dict:
    if rule not in EXTRA:
        return curves
    hybrid = curves["hybrid"].copy()
    hybrid[1:] += EXTRA[rule]
    return dict(curves, hybrid=hybrid)


def choices(dev: Development, hf: str, live: dict | None = None) -> list[dict]:
    """Lock integer quotas from OOF gain and calibration before test access.

    Use the conditional price curve only if no live hybrid samples are passed.
    No interpolation. Choose the smaller count for tied development gains.
    """
    j = st.HF.index(hf)
    target = dev.correct[:, j + 1].astype(int) - dev.correct[:, 0]
    idx = b.order(len(target))
    gains = {t: b.prefix_gain(dev.scores[t][:, j], target, idx).sum(0) for t in NAMES}
    curves = prices(dev, hf, live)
    rules = base.RULES if live is not None else (*base.RULES, *EXTRA)
    result = []
    for rule in rules:
        costs = _scenario(curves, rule)
        for m in b.BUDGETS:
            cap = dev.anchor * m
            common = np.logical_and.reduce([v <= cap for v in costs.values()])
            row = {
                "hf": hf,
                "lineage": st.LINEAGE[hf],
                "rule": rule,
                "pricing": LIVE if live is not None else PROXY,
                "extra_ms": EXTRA.get(rule, 0.0),
                "budget_lf": m,
                "cap_ms": cap,
            }
            for t in NAMES:
                feasible = np.flatnonzero(costs[t] <= cap)
                if rule == "matched":
                    k = np.flatnonzero(common)[-1]
                elif rule == "optimized":
                    k = feasible[np.argmax(gains[t][feasible])]
                else:
                    k = feasible[-1]
                row["k_" + t] = int(k)
                row["price_" + t + "_ms"] = float(costs[t][k])
                row["oof_" + t + "_pp"] = 100 * int(gains[t][k]) / len(target)
            result.append(row)
    return result


def _outcomes(ranks: dict, row: dict, curves: dict) -> dict:
    costs = _scenario(curves, row["rule"])
    feasible = {t: v <= row["cap_ms"] for t, v in costs.items()}
    union = np.logical_or.reduce(list(feasible.values()))
    reference = oracle._counts(*ranks["hybrid"], 0, union)
    values = {key: reference[key] for key in REFERENCE}
    for t in NAMES:
        k = row["k_" + t]
        if row["price_" + t + "_ms"] != costs[t][k]:
            raise ValueError("calibration differs from locked price")
        events = oracle._counts(*ranks[t], k, feasible[t])
        values.update({t + "_" + key: events[key] for key in base.EVENTS})
    acc = values["hybrid_accuracy_pct"]
    for t in CONTROLS:
        values[f"vs_{t}_pp"] = acc - values[t + "_accuracy_pct"]
    values["oracle_gap_pp"] = values["strict_oracle_pct"] - acc
    return values


def _pool(group: list, draws: np.ndarray, subset: str) -> dict:
    keys = ("pricing", "rule", "extra_ms", "budget_lf", "cap_ms")
    summary = {k: group[0][0][k] for k in keys}
    summary.update(subset=subset, n_hf=len(group))
    weights = b._weights([r["hf"] for r, _ in group])
    if summary["pricing"] == LIVE:
        for t in NAMES:
            summary["passes_" + t] = sum(r["pass_" + t] for r, _ in group)
        summary["passes_all"] = sum(r["all_pass"] for r, _ in group)
    for k in group[0][1]:
        batch = weights @ np.stack([v[k] for _, v in group])
        summary[k] = batch.mean()
        if k in DIFF or k.endswith("_accuracy_pct") or k == "strict_oracle_pct":
            summary[k + "_lo"], summary[k + "_hi"] = b._interval(batch, draws)
    return summary


def compare(
    correct: np.ndarray, scores: dict, policies: list[dict], curves: dict
) -> tuple[list[dict], list[dict]]:
    """Evaluate locked policies. Return partner and weighted results with CIs.

    Require matching case order, boolean correctness and a complete policy
    grid. Each bootstrap draw pairs all gates and partners on the same batches.
    """
    if (
        not policies
        or len(correct) == 0
        or len(correct) % b.BATCH
        or correct.shape != (len(correct), len(st.MODELS))
        or correct.dtype != np.bool_
        or any(
            scores[t].shape != correct[:, 1:].shape or not np.isfinite(scores[t]).all()
            for t in NAMES
        )
    ):
        raise ValueError("invalid paired test panel")
    live = policies[0]["pricing"] == LIVE
    rules = base.RULES if live else (*base.RULES, *EXTRA)
    lookup = {(r["hf"], r["rule"], r["budget_lf"]): r for r in policies}
    expected = {(h, rule, m) for h in st.HF for rule in rules for m in b.BUDGETS}
    if set(lookup) != expected or len(lookup) != len(policies):
        raise ValueError("incomplete or duplicate policy grid")
    idx = b.order(len(correct)).reshape(-1, b.BATCH)
    n = len(idx)
    draws = (
        np.random.default_rng(b.SEED).multinomial(
            n, np.full(n, 1 / n), size=b.PLAN["bootstrap_draws"]
        )
        / n
    )
    groups = defaultdict(list)
    for j, hf in enumerate(st.HF):
        ranks = {
            t: oracle._ranked(correct[idx, 0], correct[idx, j + 1], scores[t][idx, j])
            for t in NAMES
        }
        for rule in rules:
            for m in b.BUDGETS:
                row = lookup[hf, rule, m]
                values = _outcomes(ranks, row, curves[hf])
                groups[rule, m].append((row, values))
    partners = []
    pooled = []
    for group in groups.values():
        pooled.append(_pool(group, draws, "all"))
        if live:
            passing = [pair for pair in group if pair[0]["all_pass"]]
            if passing:
                pooled.append(_pool(passing, draws, "joint_audit"))
        rows = [{**r, **{k: v.mean() for k, v in vals.items()}} for r, vals in group]
        for k in DIFF:
            sample = draws @ np.stack([vals[k] for _, vals in group]).T
            limits = np.percentile(sample, [2.5, 97.5], axis=0)
            for i, row in enumerate(rows):
                row[k + "_lo"], row[k + "_hi"] = limits[:, i]
        partners.extend(rows)
    return partners, pooled


def verify_controls(root: Path, partners: list[dict]) -> int:
    """Check all unchanged decisions and events against the source test table."""
    path = root / PLAN["source"] / "by_partner.csv"
    if file_hash(path) != PLAN["partner_sha256"]:
        raise ValueError("changed conditional comparison")
    with path.open() as f:
        reference = {
            (r["hf"], r["rule"], float(r["budget_lf"])): r for r in csv.DictReader(f)
        }
    checked = 0
    for row in partners:
        live = row["pricing"] == LIVE
        if row["rule"] in EXTRA or (live and row["rule"] == "matched"):
            continue
        other = reference[row["hf"], row["rule"], row["budget_lf"]]
        fields = [] if live else list(REFERENCE)
        for t in CONTROLS:
            fields.extend(("k_" + t, f"price_{t}_ms", f"oof_{t}_pp"))
            fields.extend(t + "_" + k for k in base.EVENTS)
        if any(abs(float(other[k]) - row[k]) > 1e-10 for k in fields):
            raise ValueError(f"control or oracle mismatch for {row['hf']}")
        checked += 1
    return checked


def _summary(rows: list[dict], checked: int) -> str:
    live = rows[0]["pricing"] == LIVE
    lines = [
        "# FE-Hybrid on ImageNet-1k",
        "",
        (
            "Measured FE-Hybrid calibration with original control curves and "
            "a fresh five-gate audit. Primary comparison at 2× capacity."
            if live
            else "**FE-Hybrid latency is unmeasured.** The primary comparison uses "
            "matched counts at 2×. Capacity and optimized estimates use the "
            "FE-Conditional timing curve for Hybrid."
        ),
        "",
        (
            "Top-1 accuracy on 40,000 images with ResNet-18 and 30 fixed partners. "
            "Equal weight per lineage. The oracle buys only fixes at counts feasible "
            "under at least one calibration curve. Pointwise 95% intervals resample "
            "400 paired batches 2,000 times. The test panel was examined previously."
        ),
        "",
        (
            f"Verified {checked} unchanged model, budget and rule combinations "
            "against the conditional archive."
        ),
        "",
    ]
    sections = base.RULES if live else ("matched", "capacity", "optimized")
    for rule in sections:
        table = [r for r in rows if r["rule"] == rule and r["subset"] == "all"]
        lines.extend(
            [
                "## " + rule.title(),
                "",
                (
                    "| Cap | Hybrid | Lite | Rescue | Conditional | Direct | Oracle | "
                    "Hybrid − Lite, pp [95% CI] | Oracle gap, pp | Hybrid calls/100 |"
                ),
                "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for r in table:
            acc = " | ".join(f"{r[t + '_accuracy_pct']:.3f}" for t in NAMES)
            lines.append(
                f"| {r['budget_lf']:g}× | {acc} | {r['strict_oracle_pct']:.3f} | "
                f"{r['vs_lite_pp']:+.3f} [{r['vs_lite_pp_lo']:+.3f}, "
                f"{r['vs_lite_pp_hi']:+.3f}] | {r['oracle_gap_pp']:.3f} | "
                f"{r['hybrid_calls_pct']:.3f} |"
            )
        lines.append("")
        if live:
            counts = ", ".join(f"{r['passes_all']}/30" for r in table)
            lines.extend(
                [f"All five passed the audit at successive caps on {counts}.", ""]
            )
    if not live:
        lines.extend(
            [
                "## Sensitivity to additional gate latency",
                "",
                (
                    "Extra time applies to positive call counts. Controls retain "
                    "their original capacity quotas."
                ),
                "",
                "| Cap | Extra ms | Hybrid calls/100 | Hybrid % | Hybrid − Lite, pp |",
                "|---:|---:|---:|---:|---:|",
            ]
        )
        for r in rows:
            if r["rule"] in EXTRA:
                lines.append(
                    f"| {r['budget_lf']:g}× | {r['extra_ms']:.2f} | "
                    f"{r['hybrid_calls_pct']:.3f} | {r['hybrid_accuracy_pct']:.3f} | "
                    f"{r['vs_lite_pp']:+.3f} |"
                )
    return "\n".join(lines) + "\n"


def publish(out: Path, partners: list[dict], pooled: list[dict], checked: int) -> None:
    """Write locked main results and separate hypothetical sensitivity tables."""
    for name, rows in (("by_partner", partners), ("pooled", pooled)):
        st.write_csv(out / f"{name}.csv", [r for r in rows if r["rule"] in base.RULES])
        extra = [r for r in rows if r["rule"] in EXTRA]
        if extra:
            st.write_csv(out / f"sensitivity_{name}.csv", extra)
    (out / "summary.md").write_text(_summary(pooled, checked))
