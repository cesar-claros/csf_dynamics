"""Preselect timing operations and choose quotas using fresh whole-path p90s."""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np

from dynamics import fidelity_study as st
from dynamics import fidelity_three_stage_policy as p
from dynamics import fidelity_time_budget as b
from dynamics.fidelity_three_stage_model import HF, MF, Quota

PLAN = json.loads(b.DESIGN.with_name("fidelity_three_stage_live.json").read_text())
DIRECT = ("lite", "rescue")
PRIMARY = ("cascade", *DIRECT)
TAGS = (*PRIMARY, "mf", "both", "best_two", "flex")
WIDTH = b.BATCH + 1


@dataclass
class Search:
    """Development gains, fixed calibration operations and prior proxy choices."""

    gain: np.ndarray
    direct: dict[str, np.ndarray]
    operations: list[str]
    previous: dict


def _frontier(gain: np.ndarray, cost: np.ndarray, limit: float) -> set[tuple[int, int]]:
    """Keep each positive pair that could win at any archived price up to limit."""
    m, h = np.nonzero((cost <= limit) & (np.indices(cost.shape)[1] > 0))
    # Encode the tie break exactly using integers, with one digit per count.
    value = (gain[m, h] * (2 * WIDTH) - m - h) * WIDTH - h
    pairs: set[tuple[int, int]] = set()
    for mask in (m >= h, m > h):
        eligible = np.flatnonzero(mask)
        if not len(eligible):
            continue
        order = eligible[np.lexsort((-value[eligible], cost[m[eligible], h[eligible]]))]
        scores = value[order]
        keep = order[np.r_[True, scores[1:] > np.maximum.accumulate(scores)[:-1]]]
        pairs.update(zip(m[keep].tolist(), h[keep].tolist(), strict=True))
    return pairs


def _pairs(gain: np.ndarray, mid: np.ndarray, hf: np.ndarray, design: dict) -> set:
    if design["smoke"]:
        return {tuple(pair) for pair in PLAN["smoke_pairs"]}
    if design["exhaustive"]:
        return {(m, h) for m in range(1, WIDTH) for h in range(m + 1)}
    pairs = {(m, 0) for m in range(1, WIDTH)}
    limit = PLAN["dense_fixes"]
    pairs.update((a + h, h) for a in range(limit + 1) for h in range(1, limit + 1))
    for m in range(PLAN["coarse_step"], WIDTH, PLAN["coarse_step"]):
        pairs.update((m, h) for h in (1, m // 4, m // 2, 3 * m // 4, m))
    for s in p.SCENARIOS:
        matrix = p.costs(mid, hf, s)
        pairs.update(_frontier(gain, matrix, mid[0] * PLAN["shortlist_max_lf"]))
    return pairs


def op(tag: str, m: int, h: int) -> str:
    """Name a valid direct or nested operation, sharing LF for either bypass."""
    if tag in DIRECT:
        if m or not 0 <= h <= b.BATCH:
            raise ValueError("invalid direct count")
        return b.key(tag, h)
    Quota(m, h)
    return f"nested:{m}:{h}" if m else "LF"


def prepare(dev: p.Sample, prices: dict, partner: str, design: dict) -> Search:
    """Build each partner's entire timing schedule from out-of-fold data alone."""
    j = HF.index(partner)
    order = b.order(len(dev.first))
    first = p.rank(dev.first, order.reshape(-1, b.BATCH))
    y = dev.correct[:, [0, 1, j + 2]]
    gain = p.gains(first, dev.aware[:, j], y)
    target = y[:, 2].astype(int) - y[:, 0]
    direct = {
        t: b.prefix_gain(getattr(dev, t)[:, j], target, order).sum(0) for t in DIRECT
    }
    mid, hf = prices[MF], prices[partner]
    pairs = _pairs(gain, mid, hf, design)
    ops = [op("cascade", m, h) for m, h in sorted(pairs)]
    ops.extend(op(t, 0, k) for t in DIRECT for k in design["ks"])
    previous = {}
    if not design["smoke"]:
        matrix = p.costs(mid, hf, "base")
        for cap in b.BUDGETS:
            m, h = p.choose(gain, matrix <= mid[0] * cap)
            prev = {"cascade": (m, h, float(matrix[m, h]))}
            for t in DIRECT:
                eligible = np.flatnonzero(hf <= mid[0] * cap)
                k = int(eligible[np.argmax(direct[t][eligible])])
                prev[t] = (0, k, float(hf[k]))
            previous[cap] = prev
    return Search(gain, direct, ops, previous)


def measured(samples: dict, anchor: float) -> dict:
    """Map complete-operation samples to milliseconds. Missing entries stay infinite."""
    curves = {t: np.full(WIDTH, np.inf) for t in DIRECT}
    curves["cascade"] = np.full((WIDTH, WIDTH), np.inf)
    for curve in curves.values():
        curve.flat[0] = anchor
    for name, values in samples.items():
        tag, *counts = name.split(":")
        if tag == "nested":
            m, h = map(int, counts)
            Quota(m, h)
            if not m:
                raise ValueError("LF bypass is priced by the anchor")
            curves["cascade"][m, h] = b.p90(values)
        elif tag in DIRECT and len(counts) == 1 and 1 <= int(counts[0]) <= b.BATCH:
            curves[tag][int(counts[0])] = b.p90(values)
        else:
            raise ValueError(f"unknown calibration operation {name}")
    return curves


def choose(search: Search, prices: dict, partner: str) -> list[dict]:
    """Lock the best measured counts with development accuracy and cost alone."""
    matrix = prices["cascade"]
    ms, hs = np.indices(matrix.shape)
    result = []
    for cap in b.BUDGETS:
        limit = float(cap * matrix[0, 0])
        ok = matrix <= limit
        required = ok & (ms > hs) & (hs > 0)
        row = {
            "hf": partner,
            "lineage": st.LINEAGE[partner],
            "budget_lf": cap,
            "cap_ms": limit,
            "both_possible": bool(required.any()),
        }
        mid = p.choose(search.gain, ok & (hs == 0))
        nested = {
            "cascade": p.choose(search.gain, ok),
            "mf": mid,
            "both": p.choose(search.gain, required) if required.any() else mid,
        }
        for t, (m, h) in nested.items():
            row[t + "_m"] = m
            row[t + "_h"] = h
            row[t + "_price_ms"] = float(matrix[m, h])
            row[t + "_gain"] = int(search.gain[m, h])
        for t in DIRECT:
            valid = np.flatnonzero(prices[t] <= limit)
            h = int(valid[np.argmax(search.direct[t][valid])])
            row[t + "_m"] = 0
            row[t + "_h"] = h
            row[t + "_price_ms"] = float(prices[t][h])
            row[t + "_gain"] = int(search.direct[t][h])
        for tag, options in (
            ("best_two", (*DIRECT, "mf")),
            ("flex", (*DIRECT, "mf", "cascade")),
        ):
            winner = max(options, key=lambda t: row[t + "_gain"])
            row[tag + "_path"] = winner
            for suffix in ("_m", "_h", "_price_ms", "_gain"):
                row[tag + suffix] = row[winner + suffix]
        for t, (m, h, price) in search.previous.get(cap, {}).items():
            row["proxy_" + t + "_m"] = m
            row["proxy_" + t + "_h"] = h
            row["proxy_" + t + "_price_ms"] = price
        result.append(row)
    return result


def _paths(r: dict) -> dict:
    paths = {
        tag: op(r.get(tag + "_path", tag), r[tag + "_m"], r[tag + "_h"]) for tag in TAGS
    }
    for t in PRIMARY:
        key = "proxy_" + t
        if key + "_m" in r:
            paths[key] = op(t, r[key + "_m"], r[key + "_h"])
    return paths


def audit_ops(rows: list[dict]) -> list[str]:
    """Deduplicate the selected operations before collecting disjoint audit data."""
    return sorted({"LF", "HF", *(name for r in rows for name in _paths(r).values())})


def audit(rows: list[dict], times: dict) -> list[dict]:
    """Attach measured audit latencies and pass flags without changing any counts."""
    result = []
    for row in rows:
        r = row.copy()
        for tag, name in _paths(row).items():
            value = b.p90(times[name])
            r[tag + "_audit_p50_ms"] = float(np.median(times[name]))
            r[tag + "_audit_ms"] = value
            r[tag + "_pass"] = value <= r["cap_ms"]
        r["joint_pass"] = all(r[t + "_pass"] for t in PRIMARY)
        r["active"] = 0 < r["cascade_h"] < r["cascade_m"]
        result.append(r)
    return result
