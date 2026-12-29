"""Price two inference paths, audit four gates and evaluate a fixed-pair oracle."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from dynamics import fidelity_oracle as oracle
from dynamics import fidelity_study as st
from dynamics import fidelity_time_budget as b
from dynamics.fidelity_conditional_fit import CONTROLS, NAMES

RULES = ("capacity", "matched", "optimized")
PATHS = ("conditional", "lite")
DIFF = (*("vs_" + tag + "_pp" for tag in CONTROLS), "oracle_gap_pp")
EVENTS = (
    "accuracy_pct",
    "calls_pct",
    "fix_pct",
    "harm_pct",
    "called_both_correct_pct",
    "called_both_wrong_pct",
    "strict_oracle_pct",
    "strict_gap_pp",
    "ranking_missed_pp",
)


def calibration_ops(counts: list[int]) -> list[str]:
    """Interleave the two distinct gate architectures at every requested count."""
    return [b.key(NAMES[tag], k) for tag in PATHS for k in counts]


def _prices(times: dict, anchor: float) -> dict[str, np.ndarray]:
    prices = {tag: np.full(b.BATCH + 1, np.inf) for tag in PATHS}
    for tag, v in prices.items():
        v[0] = anchor
        for k in range(1, b.BATCH + 1):
            op = b.key(NAMES[tag], k)
            if op in times:
                v[k] = b.p90(times[op])
    return {tag: prices[tag if tag == "conditional" else "lite"] for tag in NAMES}


def choices(
    h: str, dev: tuple[dict, np.ndarray], times: dict, anchor: float
) -> list[dict]:
    """Lock three count policies from OOF scores, correctness and measured p90s."""
    scores, correct = dev
    prices = _prices(times, anchor)
    j = st.HF.index(h)
    target = correct[:, j + 1].astype(int) - correct[:, 0]
    order = b.order(len(target))
    gains = {t: b.prefix_gain(scores[t][:, j], target, order).sum(0) for t in NAMES}
    rows = []
    for m in b.BUDGETS:
        cap = anchor * m
        common = int(
            np.flatnonzero(np.logical_and.reduce([prices[t] <= cap for t in PATHS]))[-1]
        )
        for rule in RULES:
            row = {
                "hf": h,
                "lineage": st.LINEAGE[h],
                "budget_lf": m,
                "cap_ms": cap,
                "rule": rule,
            }
            for t in NAMES:
                feasible = np.flatnonzero(prices[t] <= cap)
                best = feasible[np.argmax(gains[t][feasible])]
                k = int(
                    {"capacity": feasible[-1], "optimized": best, "matched": common}[
                        rule
                    ]
                )
                row["k_" + t] = k
                row["price_" + t + "_ms"] = float(prices[t][k])
                row["oof_" + t + "_pp"] = 100 * int(gains[t][k]) / len(target)
            rows.append(row)
    return rows


def audit_ops(rows: list[dict]) -> list[str]:
    """Measure each live gate at every count selected for it, including bypass."""
    return [
        "LF",
        "HF",
        *(f"{op}:{name}" for op in ("gate", "prefix") for name in NAMES.values()),
        *(
            b.key(name, k)
            for t, name in NAMES.items()
            for k in sorted({r["k_" + t] for r in rows} - {0})
        ),
    ]


def audit(rows: list[dict], times: dict) -> list[dict]:
    """Add independent p90 checks to locked quotas without reselecting."""
    result = []
    for r in rows:
        row = r.copy()
        for tag, name in NAMES.items():
            observed = b.p90(times[b.key(name, r["k_" + tag])])
            row[f"audit_{tag}_ms"] = observed
            row["pass_" + tag] = observed <= r["cap_ms"]
        row["all_pass"] = all(row["pass_" + t] for t in NAMES)
        result.append(row)
    return result


def _outcomes(ranks: dict, row: dict, prices: dict) -> dict:
    ok = {t: prices[t] <= row["cap_ms"] for t in NAMES}
    reference = oracle._counts(*ranks["conditional"], 0, ok["conditional"] | ok["lite"])
    out = {
        key: reference[key]
        for key in (
            "lf_pct",
            "pair_oracle_pct",
            "pair_use_pct",
            "both_wrong_pct",
            "slot_oracle_pct",
            "strict_oracle_pct",
            "strict_use_pct",
        )
    }
    for t in NAMES:
        counts = oracle._counts(*ranks[t], row["k_" + t], ok[t])
        out.update({t + "_" + key: counts[key] for key in EVENTS})
    for t in CONTROLS:
        out[f"vs_{t}_pp"] = out["conditional_accuracy_pct"] - out[t + "_accuracy_pct"]
    out["oracle_gap_pp"] = out["strict_oracle_pct"] - out["conditional_accuracy_pct"]
    return out


def _pool(group: list[tuple], draws: np.ndarray, subset: str) -> dict:
    row = {k: group[0][0][k] for k in ("budget_lf", "cap_ms", "rule")}
    row.update(subset=subset, n_hf=len(group))
    w = b._weights([r["hf"] for r, _ in group])
    for t in NAMES:
        row["passes_" + t] = sum(r["pass_" + t] for r, _ in group)
    for key in group[0][1]:
        batch = w @ np.stack([v[key] for _, v in group])
        row[key] = batch.mean()
        if key in DIFF or key.endswith("_accuracy_pct") or key == "strict_oracle_pct":
            row[key + "_lo"], row[key + "_hi"] = b._interval(batch, draws)
    return row


def compare(
    correct: np.ndarray,
    scores: dict,
    policies: list[dict],
    records: dict,
    anchor: float,
) -> tuple[list[dict], list[dict]]:
    """Return per-partner and lineage-weighted metrics with paired batch intervals.

    Use the verified LF/HF outcomes, LF-only scores, policy lock, timings and
    LF anchor. Reject incomplete panels or choices outside the feasible set.
    """
    idx = b.order(len(correct)).reshape(-1, b.BATCH)
    n = len(idx)
    draws = (
        np.random.default_rng(b.SEED).multinomial(
            n, np.full(n, 1 / n), size=b.PLAN["bootstrap_draws"]
        )
        / n
    )
    groups = defaultdict(list)
    for j, h in enumerate(st.HF):
        prices = _prices(records[h]["calibration"], anchor)
        ranks = {
            t: oracle._ranked(correct[idx, 0], correct[idx, j + 1], scores[t][idx, j])
            for t in NAMES
        }
        for row in policies:
            if row["hf"] == h:
                groups[row["rule"], row["budget_lf"]].append(
                    (row, _outcomes(ranks, row, prices))
                )
    partners = []
    pooled = []
    for rule in RULES:
        for m in b.BUDGETS:
            group = groups[rule, m]
            if tuple(r["hf"] for r, _ in group) != st.HF:
                raise ValueError("incomplete or duplicated HF comparison")
            pooled.append(_pool(group, draws, "all"))
            valid = [item for item in group if item[0]["all_pass"]]
            if valid:
                pooled.append(_pool(valid, draws, "joint_audit"))
            rows = [
                {**r, **{k: v.mean() for k, v in values.items()}} for r, values in group
            ]
            for key in DIFF:
                batch = np.stack([values[key] for _, values in group])
                limits = np.percentile(draws @ batch.T, [2.5, 97.5], axis=0)
                for i, r in enumerate(rows):
                    r[key + "_lo"], r[key + "_hi"] = limits[:, i]
            partners.extend(rows)
    if len(partners) != len(policies):
        raise ValueError("unexpected policy")
    return partners, pooled


def _diagnostics(correct: np.ndarray, data: dict) -> tuple[list[dict], list[dict]]:
    error = ~correct[:, 0]
    detail = []
    summary = []
    for key in ("q", "rescue_q", *NAMES, "harm"):
        selected = ~error if key == "harm" else error
        labels = correct[selected, 1:]
        if key == "harm":
            labels = ~labels
        values = data[key][selected]
        rows = []
        for j, h in enumerate(st.HF):
            y = labels[:, j]
            p = values[:, j]
            metrics = {
                "rate": y.mean(),
                "auroc": roc_auc_score(y, p),
                "average_precision": average_precision_score(y, p),
            }
            if key not in NAMES:
                metrics["brier"] = np.mean((p - y) ** 2)
            rows.append(metrics)
            detail.append({"hf": h, "score": key, "n": len(p), **metrics})
        summary.append(
            {
                "score": key,
                "n": len(values),
                **{k: st.WEIGHTS @ [r[k] for r in rows] for k in rows[0]},
            }
        )
    return detail, summary


def _summary(pooled: list[dict], diagnostics: list[dict]) -> str:
    lines = [
        "# Direct conditional fidelity estimation",
        "",
        (
            "Exploratory ImageNet-1k test comparison. Each cap multiplies the original "
            "LF p90 per 100 inputs. Accuracy and HF usage are percentages. The oracle "
            "buys only affordable fixes using the union of both price curves."
        ),
        "",
        (
            "The primary contrast is FE-Conditional minus FE-Rescue at 2× capacity. "
            "Intervals use 2,000 paired resamples of whole batches and equal lineage "
            "weights. Joint pass counts refer to fresh audit p90s for all four gates."
        ),
        "",
    ]
    for rule in RULES:
        lines.extend(
            [
                f"## {rule.title()}",
                "",
                (
                    "| Cap | Conditional | Rescue | Lite | Direct | Oracle | "
                    "Conditional − Rescue, pp [95% CI] | Oracle gap, pp | Joint pass |"
                ),
                "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for r in pooled:
            if r["rule"] != rule or r["subset"] != "all":
                continue
            passing = sum(
                x["n_hf"]
                for x in pooled
                if x["rule"] == rule
                and x["subset"] == "joint_audit"
                and x["budget_lf"] == r["budget_lf"]
            )
            acc = " | ".join(f"{r[t + '_accuracy_pct']:.3f}" for t in NAMES)
            lines.append(
                f"| {r['budget_lf']:g}× | {acc} | {r['strict_oracle_pct']:.3f} | "
                f"{r['vs_rescue_pp']:+.3f} [{r['vs_rescue_pp_lo']:+.3f}, "
                f"{r['vs_rescue_pp_hi']:+.3f}] | {r['oracle_gap_pp']:.3f} | "
                f"{passing}/{r['n_hf']} |"
            )
        lines.append("")
    lines.extend(
        [
            "## Conditional diagnostics",
            "",
            (
                "q and rescue_q estimate corrections among LF errors. The four gain "
                "scores use the same subset. Harm uses HF mistakes among LF successes."
            ),
            "",
            "| Score | Cases | AUROC | Average precision | Brier |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for r in diagnostics:
        brier = f"{r['brier']:.4f}" if "brier" in r else ""
        lines.append(
            f"| {r['score']} | {r['n']} | {r['auroc']:.4f} | "
            f"{r['average_precision']:.4f} | {brier} |"
        )
    return "\n".join(lines) + "\n"


def evaluate(
    out: Path,
    correct: np.ndarray,
    data: dict,
    policies: list[dict],
    benchmark: tuple[dict, float],
) -> None:
    """Publish comparisons and diagnostic tables from frozen test outputs.

    Supply the output directory, boolean correctness, live LF-only test scores,
    audited policies and (timing records, LF anchor). Validate score integrity.
    """
    for tag in (*NAMES, "error", "q", "rescue_q", "harm"):
        values = data[tag]
        if values.shape != (len(correct), len(st.HF)) or not np.isfinite(values).all():
            raise ValueError(f"invalid test rows for {tag}")
        if tag not in NAMES and ((values < 0) | (values > 1)).any():
            raise ValueError(f"invalid probability for {tag}")
    e = data["error"]
    if not np.allclose(
        data["conditional"], e * data["q"] - (1 - e) * data["harm"], atol=1e-6, rtol=0
    ):
        raise ValueError("test priorities do not match conditional probabilities")
    partners, pooled = compare(correct, data, policies, *benchmark)
    detail, summary = _diagnostics(correct, data)
    for name, table in (
        ("by_partner", partners),
        ("pooled", pooled),
        ("diagnostics_by_partner", detail),
        ("diagnostics", summary),
    ):
        st.write_csv(out / f"{name}.csv", table)
    (out / "summary.md").write_text(_summary(pooled, summary))
