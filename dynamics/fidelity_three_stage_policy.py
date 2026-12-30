"""Enumerate exact integer quota pairs and commit to out-of-fold choices."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from dynamics import fidelity_study as st
from dynamics import fidelity_time_budget as b
from dynamics.fidelity_three_stage_model import HF, INDEX, MF, PLAN, WEIGHTS, M

SCENARIOS = PLAN["scenarios"]
DIRECT = ("lite", "rescue", "lite_capacity", "rescue_capacity")
NESTED = ("cascade", "blind", "both", "mf")
PORTFOLIOS = ("best_two", "flex")
TAGS = NESTED + DIRECT + PORTFOLIOS
WIDTH = b.BATCH + 1


@dataclass
class Sample:
    """LF, MF and 29 HF correctness plus five aligned routing matrices."""

    correct: np.ndarray
    first: np.ndarray
    lite: np.ndarray
    rescue: np.ndarray
    aware: np.ndarray
    blind: np.ndarray

    def __post_init__(self) -> None:
        n = len(self.correct)
        if (
            not n
            or n % b.BATCH
            or self.correct.shape != (n, len(HF) + 2)
            or self.correct.dtype != np.bool_
            or self.first.shape != (n,)
            or not np.isfinite(self.first).all()
            or any(
                a.shape != (n, len(HF)) or not np.isfinite(a).all()
                for a in (self.lite, self.rescue, self.aware, self.blind)
            )
        ):
            raise ValueError("misaligned three-stage cases")


def sample(correct: np.ndarray, controls: dict, second: dict) -> Sample:
    """Drop MF from the partner panel and retain its own LF-to-MF priorities."""
    if correct.shape != (len(correct), len(st.MODELS)):
        raise ValueError("expected archived correctness in full panel order")
    return Sample(
        correct[:, [0, M + 1, *(i + 1 for i in INDEX)]],
        controls["lite"][:, M],
        controls["lite"][:, INDEX],
        controls["rescue"][:, INDEX],
        second["aware"],
        second["blind"],
    )


def rank(values: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """Return original row indices sorted stably within the provided subsets."""
    return np.take_along_axis(
        idx, np.argsort(-values[idx], axis=1, kind="stable"), axis=1
    )


def costs(middle: np.ndarray, high: np.ndarray, scenario: str) -> np.ndarray:
    """Estimate the serial cost matrix, with infinity for h>m and no double LF.

    Inputs are full single-head calibration curves including the common LF
    anchor. Raise ValueError if an incremental price cannot be determined.
    """
    if middle[0] != high[0] or any(
        v.shape != (WIDTH,) or not np.isfinite(v).all() or (v[1:] <= v[0]).any()
        for v in (middle, high)
    ):
        raise ValueError("invalid or mismatched calibration curves")
    scale, extra = SCENARIOS[scenario]
    delta = scale * (high - high[0])
    delta[1:] += extra
    matrix = middle[:, None] + delta[None, :]
    matrix[np.triu_indices(WIDTH, 1)] = np.inf
    return matrix


def gains(first: np.ndarray, second: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Total OOF change for every nested split on one original HF partner.

    y is ordered LF, MF, HF. first holds LF-selected indices in descending
    order. Rank only each MF prefix, including both endpoint policies.
    """
    middle = y[:, 1].astype(int) - y[:, 0]
    high = y[:, 2].astype(int) - y[:, 1]
    primary = middle[first].sum(0).cumsum()
    grid = np.zeros((WIDTH, WIDTH), dtype=np.int64)
    for m in range(1, WIDTH):
        ordered = rank(second, first[:, :m])
        grid[m, 0] = primary[m - 1]
        grid[m, 1 : m + 1] = primary[m - 1] + high[ordered].sum(0).cumsum()
    return grid


def choose(gain: np.ndarray, mask: np.ndarray) -> tuple[int, int]:
    """Maximize development correct count. Prefer fewer calls, then fewer HF."""
    m, h = np.nonzero(mask)
    if not len(m) or (h > m).any():
        raise ValueError("no valid nested plan")
    best = np.lexsort((m, h, m + h, -gain[m, h]))[0]
    return int(m[best]), int(h[best])


def _select(
    row: dict, matrices: dict, curves: dict, cost: np.ndarray, price: np.ndarray
) -> None:
    feasible = cost <= row["cap_ms"]
    ms, hs = np.indices(feasible.shape)
    strict = feasible & (hs > 0) & (ms > hs)
    row["both_possible"] = bool(strict.any())
    best = choose(matrices["aware"], feasible)
    mid = choose(matrices["aware"], feasible & (hs == 0))
    split = choose(matrices["aware"], strict) if strict.any() else mid
    choices = {"cascade": best, "blind": best, "both": split, "mf": mid}
    for tag, (m, h) in choices.items():
        grid = matrices["blind" if tag == "blind" else "aware"]
        row[tag + "_m"] = m
        row[tag + "_h"] = h
        row[tag + "_price_ms"] = float(cost[m, h])
        row[tag + "_gain"] = int(grid[m, h])
    possible = np.flatnonzero(price <= row["cap_ms"])
    for tag in DIRECT:
        curve = curves[tag.removesuffix("_capacity")]
        k = int(
            possible[-1]
            if tag.endswith("_capacity")
            else possible[np.argmax(curve[possible])]
        )
        row[tag + "_m"] = 0
        row[tag + "_h"] = k
        row[tag + "_price_ms"] = float(price[k])
        row[tag + "_gain"] = int(curve[k])
    for tag, options in (
        ("best_two", ("lite", "rescue", "mf")),
        ("flex", ("lite", "rescue", "mf", "cascade")),
    ):
        winner = max(options, key=lambda t: row[t + "_gain"])
        row[tag + "_path"] = winner
        for suffix in ("_m", "_h", "_price_ms", "_gain"):
            row[tag + suffix] = row[winner + suffix]


def freeze(dev: Sample, prices: dict) -> list[dict]:
    """Enumerate all policies from development data only for the 29 true HFs."""
    idx = b.order(len(dev.first))
    first = rank(dev.first, idx.reshape(-1, b.BATCH))
    result = []
    for j, hf in enumerate(HF):
        y = dev.correct[:, [0, 1, j + 2]]
        matrices = {
            t: gains(first, getattr(dev, t)[:, j], y) for t in ("aware", "blind")
        }
        target = y[:, 2].astype(int) - y[:, 0]
        curves = {
            t: b.prefix_gain(getattr(dev, t)[:, j], target, idx).sum(0)
            for t in ("lite", "rescue")
        }
        for scenario in SCENARIOS:
            matrix = costs(prices[MF], prices[hf], scenario)
            for cap in b.BUDGETS:
                row = {
                    "hf": hf,
                    "lineage": st.LINEAGE[hf],
                    "scenario": scenario,
                    "budget_lf": cap,
                    "cap_ms": float(prices[MF][0] * cap),
                }
                _select(row, matrices, curves, matrix, prices[hf])
                result.append(row)
    return result


def grid(rows: list[dict]) -> dict:
    """Index a complete policy grid. Reject missing, duplicate or foreign cells."""
    table = {(r["hf"], r["scenario"], r["budget_lf"]): r for r in rows}
    if len(table) != len(rows) or set(table) != {
        (h, s, m) for h in HF for s in SCENARIOS for m in b.BUDGETS
    }:
        raise ValueError("incomplete policy grid")
    return table


def development(dev: Sample, rows: list[dict]) -> list[dict]:
    """Summarize development OOF policy values and quotas with lineage weights."""
    table = grid(rows)
    summary = []
    for s in SCENARIOS:
        for m in b.BUDGETS:
            group = [table[h, s, m] for h in HF]
            row = {"scenario": s, "budget_lf": m}
            for tag in TAGS:
                gain = WEIGHTS @ [r[tag + "_gain"] for r in group]
                row[tag + "_accuracy_pct"] = (
                    100 * (dev.correct[:, 0].sum() + gain) / len(dev.first)
                )
                for k in ("_m", "_h"):
                    row[tag + k] = WEIGHTS @ [r[tag + k] for r in group]
            summary.append(row)
    return summary
