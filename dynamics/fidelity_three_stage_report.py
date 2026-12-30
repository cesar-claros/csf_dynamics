"""Paired evaluation of nested and direct policies, including budgeted oracles."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from dynamics import fidelity_oracle as oracle
from dynamics import fidelity_three_stage_policy as policy
from dynamics import fidelity_time_budget as b
from dynamics.fidelity_three_stage_model import HF, MF, PLAN
from dynamics.zoo_list import file_hash

PAIRS = (
    ("cascade", "lite"),
    ("cascade", "rescue"),
    ("cascade", "mf"),
    ("cascade", "best_two"),
    ("cascade", "blind"),
    ("flex", "best_two"),
    ("both", "mf"),
    ("both", "lite"),
    ("both", "rescue"),
    ("both", "best_two"),
    ("cascade", "lite_capacity"),
    ("cascade", "rescue_capacity"),
)
INTERVALS = ("_accuracy_pct", "_pp")
KEYS = ("scenario", "budget_lf", "cap_ms")


def oracles(y: np.ndarray, feasible: np.ndarray, direct: np.ndarray) -> dict:
    """Return per-batch clairvoyant references at the current latency cap.

    y has shape (batches, 100, 3) in LF, MF, HF order. The strict nested
    reference never buys a useless terminal prediction. The relaxed bound
    can leave paid slots idle. Reject nonnested or missing zero quotas.
    """
    if (
        not feasible[0, 0]
        or np.triu(feasible, 1).any()
        or y.shape[1:] != (b.BATCH, 3)
        or y.dtype != np.bool_
    ):
        raise ValueError("invalid ordered oracle inputs")
    low, mid, high = np.moveaxis(y, 2, 0)
    base = low.sum(1)
    a = (~low & mid).sum(1)
    d = (~low & ~mid & high).sum(1)
    m, h = np.nonzero(feasible)
    # With m-h MF fixes and h HF-only fixes, maximize m then minimize h.
    # Prefix maxima answer all batch-size inventory queries without assuming
    # monotone measured costs.
    unit = b.BATCH + 1
    best = np.zeros_like(feasible, dtype=int)
    best[m - h, h] = m * unit + b.BATCH - h
    chosen = np.maximum.accumulate(best, axis=0)
    key = np.maximum.accumulate(chosen, axis=1)[a, d]
    calls = key // unit
    hf_calls = b.BATCH - key % unit
    # A relaxed allocation may skip both unnecessary queries and switches.
    max_high = np.full(unit, -1)
    np.maximum.at(max_high, m, h)
    ms = np.flatnonzero(max_high >= 0)
    slots = np.minimum(ms, a[:, None] + np.minimum(d[:, None], max_high[ms])).max(1)
    ref = oracle._counts(low, high, 0, direct)
    return {
        "lf_pct": base,
        "oracle_accuracy_pct": base + calls,
        "oracle_m": calls,
        "oracle_h": hf_calls,
        "slot_accuracy_pct": base + slots,
        "direct_oracle_accuracy_pct": ref["strict_oracle_pct"],
        "direct_oracle_h": ref["strict_use_pct"],
        "union_accuracy_pct": base + a + d,
        "both_extra_correct_pct": d,
    }


def _ranked(test: policy.Sample, j: int, idx: np.ndarray, first: np.ndarray) -> dict:
    return {
        "first": first,
        **{t: policy.rank(getattr(test, t)[:, j], idx) for t in ("lite", "rescue")},
        "aware": test.aware[:, j],
        "blind": test.blind[:, j],
    }


def _nested(y: np.ndarray, ranks: dict, tag: str, m: int, h: int) -> dict:
    if not 0 <= h <= m <= b.BATCH:
        raise ValueError("nonnested test calls")
    ids = ranks["first"][:, :m]
    lf, mid = y[ids, 0], y[ids, 1]
    mf_fix = (~lf & mid).sum(1)
    mf_harm = (lf & ~mid).sum(1)
    purchase = policy.rank(ranks["blind" if tag == "blind" else "aware"], ids)[:, :h]
    prev, final = y[purchase, 1], y[purchase, 2]
    hf_fix = (~prev & final).sum(1)
    hf_harm = (prev & ~final).sum(1)
    return {
        "mf_fix": mf_fix,
        "mf_harm": mf_harm,
        "hf_fix": hf_fix,
        "hf_harm": hf_harm,
        "change": mf_fix - mf_harm + hf_fix - hf_harm,
    }


def _values(y: np.ndarray, ranks: dict, row: dict, prices: tuple) -> dict:
    matrix, curve = prices
    cap = row["cap_ms"]
    values = oracles(y[ranks["first"]], matrix <= cap, curve <= cap)
    for t in policy.TAGS:
        m, h = row[t + "_m"], row[t + "_h"]
        path = row.get(t + "_path", t)
        if path in policy.NESTED:
            if matrix[m, h] != row[t + "_price_ms"] or matrix[m, h] > cap:
                raise ValueError("mispriced nested quota")
            changes = _nested(y, ranks, path, m, h)
            gain = changes.pop("change")
            if t in ("cascade", "both", "blind"):
                for key, a in changes.items():
                    values[t + "_" + key + "_pct"] = a
        else:
            if m != 0 or curve[h] != row[t + "_price_ms"] or curve[h] > cap:
                raise ValueError("mispriced direct quota")
            ids = ranks[path.removesuffix("_capacity")][:, :h]
            gain = (y[ids, 2].astype(int) - y[ids, 0]).sum(1)
        acc = values["lf_pct"] + gain
        values[t + "_accuracy_pct"] = acc
        if t in policy.NESTED and (acc > values["slot_accuracy_pct"]).any():
            raise ValueError("nested policy exceeds its relaxed upper bound")
    for first, second in PAIRS:
        values[first + "_vs_" + second + "_pp"] = (
            values[first + "_accuracy_pct"] - values[second + "_accuracy_pct"]
        )
    values["oracle_gap_pp"] = (
        values["oracle_accuracy_pct"] - values["cascade_accuracy_pct"]
    )
    return values


def _summarize(values: dict, draws: np.ndarray) -> dict:
    keys = [key for key in values if key.endswith(INTERVALS)]
    samples = draws @ np.stack([values[key] for key in keys], axis=1)
    limits = np.asarray(np.percentile(samples, [2.5, 97.5], axis=0))
    result = {key: v.mean() for key, v in values.items()}
    for key, (lo, hi) in zip(keys, limits.T, strict=True):
        result[key + "_lo"], result[key + "_hi"] = lo, hi
    return result


def _pool(group: list, subset: str, draws: np.ndarray) -> dict:
    rows = [r for r, _ in group]
    weights = b._weights([r["hf"] for r in rows])
    summary = {k: rows[0][k] for k in KEYS}
    summary.update(
        subset=subset,
        n_hf=len(rows),
        possible=sum(r["both_possible"] for r in rows),
        active=sum(0 < r["cascade_h"] < r["cascade_m"] for r in rows),
        middle_only=sum(r["cascade_m"] > 0 and r["cascade_h"] == 0 for r in rows),
        all_promoted=sum(0 < r["cascade_m"] == r["cascade_h"] for r in rows),
    )
    for tag in policy.TAGS:
        for suffix in ("_m", "_h", "_price_ms"):
            key = tag + suffix
            summary[key] = weights @ [r[key] for r in rows]
    values = {
        key: weights @ np.stack([v[key] for _, v in group]) for key in group[0][1]
    }
    return {**summary, **_summarize(values, draws)}


def compare(test: policy.Sample, rows: list[dict], prices: dict) -> tuple[list, list]:
    """Score frozen single-partner policies and return detailed and pooled rows.

    Check complete 29-partner grids, counts, cost and upper bounds. Reuse
    the same whole-batch draws for each gate, budget and lineage.
    """
    grid = policy.grid(rows)
    idx = b.order(len(test.first)).reshape(-1, b.BATCH)
    first = policy.rank(test.first, idx)
    n = len(idx)
    draws = (
        np.random.default_rng(b.SEED).multinomial(
            n, np.full(n, 1 / n), size=b.PLAN["bootstrap_draws"]
        )
        / n
    )
    ranked = [_ranked(test, j, idx, first) for j in range(len(HF))]
    pooled, detail = [], []
    for scenario in policy.SCENARIOS:
        matrices = {h: policy.costs(prices[MF], prices[h], scenario) for h in HF}
        for cap in b.BUDGETS:
            group = []
            for j, h in enumerate(HF):
                row = grid[h, scenario, cap]
                y = test.correct[:, [0, 1, j + 2]]
                values = _values(y, ranked[j], row, (matrices[h], prices[h]))
                detail.append({**row, **_summarize(values, draws)})
                group.append((row, values))
            pooled.append(_pool(group, "all", draws))
            for subset, selected in (
                ("possible", [g for g in group if g[0]["both_possible"]]),
                (
                    "active",
                    [g for g in group if 0 < g[0]["cascade_h"] < g[0]["cascade_m"]],
                ),
            ):
                if selected:
                    pooled.append(_pool(selected, subset, draws))
    return detail, pooled


def verify_controls(root: Path, detail: list) -> int:
    """Match all Lite/Rescue counts, accuracy and direct oracle to the archived run."""
    source = root / PLAN["source"] / "by_partner.csv"
    if file_hash(source) != PLAN["partner_sha256"]:
        raise ValueError("changed control reference")
    with source.open() as f:
        ref = {
            (r["hf"], r["rule"], float(r["budget_lf"])): r for r in csv.DictReader(f)
        }
    checked = 0
    for row in detail:
        if row["scenario"] != "base":
            continue
        for rule, suffix in (("optimized", ""), ("capacity", "_capacity")):
            prior = ref[row["hf"], rule, row["budget_lf"]]
            for t in ("lite", "rescue"):
                if (
                    row[t + suffix + "_h"] != int(prior["k_" + t])
                    or abs(
                        row[t + suffix + "_accuracy_pct"]
                        - float(prior[t + "_accuracy_pct"])
                    )
                    > 1e-10
                    or abs(
                        row["direct_oracle_accuracy_pct"]
                        - float(prior[t + "_strict_oracle_pct"])
                    )
                    > 1e-10
                ):
                    raise ValueError(f"changed {rule} baseline for {row['hf']}")
            checked += 1
    if checked != len(HF) * len(b.BUDGETS) * 2:
        raise ValueError("control set incomplete")
    return checked
