"""Replay LF confidence gates for the A16 development pilot and full panel.

All costs are torchvision forward proxies. A gate always pays for LF and replaces
its prediction with HF on the selected cases. Labels enter only after ordering.
"""

from __future__ import annotations

import csv
import json
from collections.abc import Iterator
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from dynamics.metrics import auroc

PLAN = json.loads(
    (Path(__file__).parent / "frozen" / "fidelity_pilot.json").read_text()
)
LF = PLAN["lf"]["id"]
HF = tuple(model["id"] for model in PLAN["hf"])
CSFS = tuple(PLAN["scores_in_tie_order"])
COST = {m["id"]: m["torchvision_ops"] for m in [PLAN["lf"], *PLAN["hf"]]}
TOL = 1e-12


def capacity(
    n: int, partner: str, multiple: float, *, costs: dict[str, float] | None = None
) -> int:
    """Return the largest feasible HF count for a budget in units of LF cost.

    Use exact decimal ratios before flooring. LF runs even at full escalation.
    """
    if n < 0 or multiple < 1:
        raise ValueError("the budget must cover LF on all cases")
    costs = COST if costs is None else costs
    ratio = Fraction(str(costs[LF])) / Fraction(str(costs[partner]))
    return min(n, int(n * (Fraction(str(multiple)) - 1) * ratio))


def prefix_counts(
    scores: np.ndarray, events: np.ndarray, calls: np.ndarray
) -> np.ndarray:
    """Expected selected event counts for each budget, score and event.

    Args:
        scores: Finite LF confidence matrix, cases by scores, least confident first
            after sorting.
        events: Boolean case by event matrix, independent of the ordering.
        calls: Vector of integer prefix lengths between zero and the sample size.

    Returns:
        Array of shape (budgets, scores, events). Linear interpolation between
        complete tied blocks gives the expectation under uniform tie breaking.

    Raises:
        ValueError: For misaligned rows, missing confidence or invalid counts.
    """
    n = len(scores)
    if (
        not n
        or scores.ndim != 2
        or not np.isfinite(scores).all()
        or events.ndim != 2
        or len(events) != n
        or calls.ndim != 1
        or calls.dtype.kind not in "iu"
        or np.any((calls < 0) | (calls > n))
    ):
        raise ValueError("invalid LF scores, event rows or HF counts")
    result = np.empty((len(calls), scores.shape[1], events.shape[1]))
    for s, column in enumerate(scores.T):
        order = np.argsort(column, kind="stable")
        values = column[order]
        edges = np.r_[0, np.flatnonzero(values[1:] != values[:-1]) + 1, n]
        sums = np.vstack([np.zeros(events.shape[1]), events[order].cumsum(axis=0)])
        for j, y in enumerate(sums[edges].T):
            result[:, s, j] = np.interp(calls, edges, y)
    return result


def best_index(values: np.ndarray) -> int:
    """First maximum in the frozen score order or increasing order of spend."""
    return int(np.flatnonzero(values >= values.max() - TOL)[0])


def _rows(
    partner: str,
    counts: np.ndarray,
    totals: np.ndarray,
    lf_count: int,
    hf_count: int,
    n: int,
    auc: np.ndarray,
    cap: int,
    ceiling: bool,
    costs: dict[str, float],
    frozen: list[int | str] | None,
) -> list[dict]:
    # counts includes both partners' compute capacities. Only this partner's
    # capacity and the prespecified rate grid are eligible for early stopping.
    allowed = {cap}
    if ceiling:
        allowed.update(
            n * q // 100 for q in PLAN["rate_percent"] if n * q // 100 <= cap
        )
    idx = np.flatnonzero(np.isin(counts, list(allowed)))
    if frozen is None:
        gains = (totals[idx, :, 1] - totals[idx, :, 2]) / n
        chosen = idx[[best_index(g) for g in gains.T]]
    else:
        # "capacity" must be recomputed at the new split size. Every smaller
        # development choice is a percentage of the new split, never a count.
        if len(frozen) != len(CSFS) or any(
            r != "capacity" and (not ceiling or r not in PLAN["rate_percent"])
            for r in frozen
        ):
            raise ValueError("invalid frozen operating points")
        calls = [cap if r == "capacity" else n * int(r) // 100 for r in frozen]
        if not set(calls) <= allowed:
            raise ValueError("frozen calls exceed budget")
        chosen = np.searchsorted(counts, calls)
    k = counts[chosen]
    missed, fixed, harmed = totals[chosen, np.arange(len(CSFS))].T
    lf, hf = lf_count / n, hf_count / n
    accuracy = (lf_count + fixed - harmed) / n
    random = (lf_count + (k / n) * (hf_count - lf_count)) / n
    fixes, harms = totals[-1, 0, 1:]
    forced_harms = 0 if ceiling else max(0, cap - (n - harms))
    oracle = (lf_count + min(cap, fixes) - forced_harms) / n
    if np.any(accuracy > oracle + TOL) or (
        not ceiling
        and cap in (0, n)
        and not np.allclose(accuracy, lf if cap == 0 else hf, atol=TOL, rtol=0)
    ):
        raise ArithmeticError("routing accuracy failed an endpoint or oracle check")
    ranks = rankdata(-np.round(accuracy, 12), method="average")
    return [
        {
            "hf": partner,
            "csf": name,
            "n": n,
            "capacity": cap,
            "calls": int(k[s]),
            "hf_rate": k[s] / n,
            "cost_lf_units": 1 + k[s] / n * costs[partner] / costs[LF],
            "lf_accuracy": lf,
            "hf_accuracy": hf,
            "accuracy": accuracy[s],
            "fixed": fixed[s] / n,
            "harmed": harmed[s] / n,
            "lf_errors_routed": missed[s] / n,
            "lf_error_auroc": auc[s],
            "gain_lf_pp": 100 * (accuracy[s] - lf),
            "random_accuracy": random[s],
            "gain_random_pp": 100 * (accuracy[s] - random[s]),
            "oracle_accuracy": oracle,
            "rank": ranks[s],
            "gap_best_pp": 100 * (accuracy.max() - accuracy[s]),
            "gain_msr_pp": 100 * (accuracy[s] - accuracy[CSFS.index("MSR")]),
        }
        for s, name in enumerate(CSFS)
    ]


def _choices(
    name: str, budget: float, groups: list[list[dict]], auc: np.ndarray
) -> list[dict]:
    """Select a common gate and two partner-specific gates on development data."""
    acc = np.array([[r["accuracy"] for r in group] for group in groups])
    shared = best_index(acc.mean(axis=0))
    winners = [best_index(a) for a in acc]
    choices = []
    for j, group in enumerate(groups):
        own, common = group[winners[j]], group[shared]
        baseline = group[best_index(auc)]
        choice = {
            "table": name,
            "budget": budget,
            "hf": HF[j],
            "partner_csf": own["csf"],
            "partner_calls": own["calls"],
            "partner_accuracy": own["accuracy"],
            "shared_csf": common["csf"],
            "shared_calls": common["calls"],
            "shared_accuracy": common["accuracy"],
            "partner_minus_shared_pp": 100 * (own["accuracy"] - common["accuracy"]),
            "msr_accuracy": group[CSFS.index("MSR")]["accuracy"],
            "lf_auroc_csf": baseline["csf"],
            "lf_auroc_accuracy": baseline["accuracy"],
        }
        if name.endswith("_exact"):
            capture = group[
                best_index(np.array([r["lf_errors_routed"] for r in group]))
            ]
            choice["lf_error_capture_csf"] = capture["csf"]
            choice["lf_error_capture_accuracy"] = capture["accuracy"]
            other = winners[1 - j]
            choice["other_partner_csf"] = CSFS[other]
            choice["own_minus_other_pp"] = 100 * (acc[j, winners[j]] - acc[j, other])
        choices.append(choice)
    return choices


def development_tables(
    scores: np.ndarray, lf_correct: np.ndarray, hf_correct: np.ndarray
) -> dict[str, list[dict]]:
    """Evaluate the frozen grid and select development policies for both partners.

    Args:
        scores: LF confidence in CSFS order, one row per case.
        lf_correct: Boolean vector of LF correctness, with successes and errors.
        hf_correct: Boolean matrix of HF correctness, one column per HF in order.

    Returns:
        Four long tables and choices. The shared CSF weights the two lineages
        equally. Under a ceiling each score can stop separately for each HF.

    Raises:
        ValueError: For invalid scores or correctness arrays.
    """
    tables: dict[str, list[dict]] = {"choices": []}
    for name, budget, groups, auc in budget_groups(
        scores, lf_correct, hf_correct, HF, COST
    ):
        tables.setdefault(name, []).extend(row for g in groups for row in g)
        tables["choices"].extend(_choices(name, budget, groups, auc))
    return tables


def budget_groups(
    scores: np.ndarray,
    lf_correct: np.ndarray,
    hf_correct: np.ndarray,
    partners: tuple[str, ...],
    costs: dict[str, float],
    frozen: dict[tuple[str, float, str], list[int | str]] | None = None,
) -> Iterator[tuple[str, float, list[list[dict]], np.ndarray]]:
    """Yield one budget at a time, ordered by HF and then CSF.

    With frozen operating points, test outcomes enter the reported metrics
    only. Without them the stopping policy is optimized on development cases.
    """
    n = len(lf_correct)
    if (
        scores.shape != (n, len(CSFS))
        or lf_correct.shape != (n,)
        or hf_correct.shape != (n, len(partners))
        or lf_correct.dtype != bool
        or hf_correct.dtype != bool
        or not lf_correct.any()
        or lf_correct.all()
    ):
        raise ValueError(
            "need aligned LF scores, LF successes and errors, and all partners"
        )
    rates = {q: [n * q // 100] * len(partners) for q in PLAN["rate_percent"]}
    compute = {
        m: [capacity(n, h, m, costs=costs) for h in partners]
        for m in PLAN["compute_multiples_of_lf"]
    }
    counts = np.unique([*rates.values(), *compute.values()])
    events = np.column_stack(
        [
            ~lf_correct,
            ~lf_correct[:, None] & hf_correct,
            lf_correct[:, None] & ~hf_correct,
        ]
    )
    selected = prefix_counts(scores, events, counts)
    auc = np.array([auroc(c[lf_correct], c[~lf_correct]) for c in scores.T])
    for kind, budgets in [("rate", rates), ("compute", compute)]:
        for stopping in (False, True):
            name = kind + ("_ceiling" if stopping else "_exact")
            for budget, caps in budgets.items():
                groups = []
                for j, (partner, cap) in enumerate(zip(partners, caps)):
                    totals = selected[:, :, [0, 1 + j, 1 + len(partners) + j]]
                    group = _rows(
                        partner,
                        counts,
                        totals,
                        int(lf_correct.sum()),
                        int(hf_correct[:, j].sum()),
                        n,
                        auc,
                        cap,
                        stopping,
                        costs,
                        None if frozen is None else frozen[name, budget, partner],
                    )
                    for row in group:
                        row["budget"] = budget
                        if kind == "compute":
                            row["hf_alone_feasible"] = (
                                costs[partner] <= budget * costs[LF]
                            )
                    groups.append(group)
                yield name, budget, groups, auc


def write_report(out: Path, tables: dict[str, list[dict]]) -> None:
    """Write CSVs and an exploratory summary for a completed development replay."""
    for name, rows in tables.items():
        with (out / f"{name}.csv").open("w", newline="") as file:
            columns = list(dict.fromkeys(k for r in rows for k in r))
            writer = csv.DictWriter(file, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)
    q = PLAN["primary_rate_percent"]
    rows = [r for r in tables["rate_exact"] if r["budget"] == q]
    exact = [c for c in tables["choices"] if c["table"] == "rate_exact"]
    primary = [c for c in exact if c["budget"] == q]
    lines = [
        "# A16 fidelity pilot on development images",
        "",
        (
            f"LF is {LF} at {rows[0]['lf_accuracy']:.2%} accuracy. "
            f"Each gate sends {rows[0]['calls']:,} of {rows[0]['n']:,} images to HF at {q}%."
        ),
        (
            "All choices and accuracies use the same development cases. "
            "The difference between chosen policies is optimistic. Test outcomes remain sealed."
        ),
        "",
        "## Partner and shared choices at the primary rate",
        "",
        "| HF | HF alone | Random | Partner CSF | Accuracy | Shared CSF | Accuracy | Difference (pp) |",
        "|---|---:|---:|---|---:|---|---:|---:|",
    ]
    for c in primary:
        r = next(r for r in rows if r["hf"] == c["hf"])
        lines.append(
            f"| {c['hf']} | {r['hf_accuracy']:.2%} | {r['random_accuracy']:.2%} "
            f"| {c['partner_csf']} | {c['partner_accuracy']:.2%} "
            f"| {c['shared_csf']} | {c['shared_accuracy']:.2%} "
            f"| {c['partner_minus_shared_pp']:+.3f} |"
        )
    gap = np.mean([c["partner_minus_shared_pp"] for c in primary])
    lines += [
        "",
        f"The mean difference across the two HF partners is {gap:+.3f} pp.",
        "",
        "## Exact HF rates",
        "",
        "At zero and full HF use all scores tie. The table covers the interior rates.",
        "",
        "| Rate | HF | MSR | Partner CSF | Accuracy | Shared CSF | Accuracy |",
        "|---:|---|---:|---|---:|---|---:|",
    ]
    for c in exact:
        if c["budget"] not in (0, 100):
            lines.append(
                f"| {c['budget']}% | {c['hf']} | {c['msr_accuracy']:.2%} "
                f"| {c['partner_csf']} | {c['partner_accuracy']:.2%} "
                f"| {c['shared_csf']} | {c['shared_accuracy']:.2%} |"
            )
    lines += [
        "",
        f"## All scores at {q}% HF use",
        "",
        "Fixes and harms use all development images as the denominator.",
        "",
        "| HF | CSF | Accuracy | Fixed | Harmed | vs MSR (pp) | vs random (pp) |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r['hf']} | {r['csf']} | {r['accuracy']:.3%} | {r['fixed']:.3%} "
            f"| {r['harmed']:.3%} | {r['gain_msr_pp']:+.3f} | {r['gain_random_pp']:+.3f} |"
        )
    (out / "summary.md").write_text("\n".join(lines) + "\n")
