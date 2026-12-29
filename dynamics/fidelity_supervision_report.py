"""Equal-latency policies and paired test comparisons for the supervision ablation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from dynamics import fidelity_student as student
from dynamics import fidelity_study as st
from dynamics import fidelity_time_budget as b
from dynamics import fidelity_timing as timing

PLAN = json.loads(student.DESIGN.with_name("fidelity_supervision.json").read_text())
LITE, DIRECT = student.NAME, PLAN["direct"]
GATES = (LITE, DIRECT)
RULES = ("capacity", "matched_lite", "optimized")
Scores = tuple[np.ndarray, np.ndarray]


def _price_curve(raw: dict) -> dict[int, list[float]]:
    times = raw["calibration"]
    prices = {k: times[b.key(LITE, k)] for k in range(1, b.BATCH + 1)}
    if any(len(v) != b.PLAN["calibration_rounds"] for v in prices.values()):
        raise ValueError("incomplete archived FE-Lite timings")
    return prices


def choices(
    raw: dict, anchor: list[float], scores: Scores, correct: np.ndarray
) -> list[dict]:
    """Use one archived p90 curve for both models at each budget.

    scores holds out-of-fold priorities in LF archive order. The signed
    change in correctness determines which feasible count each gate prefers.
    Reject changes to the original capacity or FE-Lite stopping point.
    """
    h = raw["hf"]
    j = st.HF.index(h)
    gain = correct[:, j + 1].astype(int) - correct[:, 0]
    perm = b.order(len(gain))
    a, d = (b.prefix_gain(s[:, j], gain, perm).sum(0) for s in scores)
    prices = _price_curve(raw)
    base = b.p90(anchor)
    price = {0: base, **{k: b.p90(t) for k, t in prices.items()}}
    original = {r["budget_lf"]: r for r in raw["choices"] if r["gate"] == LITE}
    rows = []
    for m in b.BUDGETS:
        cap = base * m
        lite, capacity = b.choose(prices, a, cap)
        direct, _ = b.choose(prices, d, cap)
        prev = original[m]
        if (lite, capacity, cap) != (prev["k"], prev["capacity"], prev["cap_ms"]):
            raise ValueError(f"changed FE-Lite policy for {h} at {m}")
        for rule, ka, kd in zip(
            RULES, (capacity, lite, lite), (capacity, lite, direct), strict=True
        ):
            rows.append(
                {
                    "hf": h,
                    "lineage": st.LINEAGE[h],
                    "budget_lf": m,
                    "cap_ms": cap,
                    "rule": rule,
                    "capacity": capacity,
                    "k_lite": ka,
                    "k_direct": kd,
                    "price_lite_ms": price[ka],
                    "price_direct_ms": price[kd],
                    "oof_lite_pp": 100 * int(a[ka]) / len(gain),
                    "oof_direct_pp": 100 * int(d[kd]) / len(gain),
                }
            )
    return rows


def operations(rows: list[dict]) -> list[str]:
    """Audit both gates at every distinct positive quota used by either gate."""
    quotas = sorted({r[col] for r in rows for col in ("k_lite", "k_direct")} - {0})
    return [
        "LF",
        "HF",
        *(f"{op}:{g}" for g in GATES for op in ("gate", "prefix")),
        *(b.key(g, k) for g in GATES for k in quotas),
    ]


def audit(rows: list[dict], times: dict) -> list[dict]:
    """Attach live p50, p90 and budget status without changing either quota."""
    result = []
    for r in rows:
        row = r.copy()
        for suffix, g in zip(("lite", "direct"), GATES, strict=True):
            observed = times[b.key(g, r[f"k_{suffix}"])]
            p90 = b.p90(observed)
            row[f"p50_{suffix}_ms"] = float(np.median(observed))
            row[f"p90_{suffix}_ms"] = p90
            row[f"over_{suffix}"] = p90 > r["cap_ms"]
        row["both_pass"] = not (row["over_lite"] or row["over_direct"])
        result.append(row)
    return result


def overhead(h: str, times: dict) -> list[dict]:
    """Summarize isolated and paired incremental gate costs from live rounds."""
    lf = np.asarray(times["LF"])
    rows = []
    for g in GATES:
        isolated = times["gate:" + g]
        delta = np.asarray(times["prefix:" + g]) - lf
        rows.append(
            {
                "hf": h,
                "gate": g,
                "lf_p90_ms": b.p90(lf),
                "isolated_us_per_image": 1000 * np.median(isolated) / b.BATCH,
                "increment_p50_ms": np.median(delta),
                "increment_percent_lf": 100 * np.median(delta / lf),
            }
        )
    return rows


def _curves(sample: st.Sample, scores: Scores) -> dict:
    perm = b.order(len(sample.labels))
    low = sample.correct[:, 0]
    hits = low[perm].reshape(-1, b.BATCH).sum(1, keepdims=True)
    return {
        h: tuple(
            100
            * (
                hits
                + b.prefix_gain(
                    s[:, j], sample.correct[:, j + 1].astype(int) - low, perm
                )
            )
            / b.BATCH
            for s in scores
        )
        for j, h in enumerate(st.HF)
    }


def _paired(
    group: list[dict], curves: dict, draws: np.ndarray
) -> tuple[list[dict], list[dict]]:
    """Pool paired batch differences after computing each partner's two policies."""
    if tuple(r["hf"] for r in group) != st.HF:
        raise ValueError("missing or unordered HF partners")
    lite, direct, matched = [], [], []
    for r in group:
        a, d = curves[r["hf"]]
        lite.append(a[:, r["k_lite"]])
        direct.append(d[:, r["k_direct"]])
        matched.append(d[:, r["k_lite"]])
    x, y, at_lite = map(np.stack, (lite, direct, matched))
    delta = x - y
    limits = np.percentile(draws @ delta.T, [2.5, 97.5], axis=0)
    partner = []
    for i, r in enumerate(group):
        partner.append(
            {
                **r,
                "accuracy_lite_pct": x[i].mean(),
                "accuracy_direct_pct": y[i].mean(),
                "delta_pp": delta[i].mean(),
                "ci_lo": limits[0, i],
                "ci_hi": limits[1, i],
                "ranking_pp": (x[i] - at_lite[i]).mean(),
                "quota_pp": (at_lite[i] - y[i]).mean(),
            }
        )
    pooled = []
    subsets = {"all": list(range(len(group)))}
    if "both_pass" in group[0]:
        subsets["both_pass_audit"] = [i for i, r in enumerate(group) if r["both_pass"]]
    for subset, idx in subsets.items():
        row = {
            "rule": group[0]["rule"],
            "budget_lf": group[0]["budget_lf"],
            "cap_ms": group[0]["cap_ms"],
            "subset": subset,
            "n_hf": len(idx),
        }
        if idx:
            w = b._weights([st.HF[i] for i in idx])
            diff = w @ delta[idx]
            means = delta[idx].mean(1)
            lo, hi = b._interval(diff, draws)
            row.update(
                accuracy_lite_pct=(w @ x[idx]).mean(),
                accuracy_direct_pct=(w @ y[idx]).mean(),
                delta_pp=diff.mean(),
                ci_lo=lo,
                ci_hi=hi,
                ranking_pp=(w @ (x[idx] - at_lite[idx])).mean(),
                quota_pp=(w @ (at_lite[idx] - y[idx])).mean(),
                wins=int((means > 0).sum()),
                ties=int((means == 0).sum()),
                losses=int((means < 0).sum()),
            )
            for tag in ("lite", "direct"):
                row[f"mean_k_{tag}"] = w @ [group[i]["k_" + tag] for i in idx]
                if "both_pass" in group[0]:
                    row[f"over_{tag}"] = sum(group[i]["over_" + tag] for i in idx)
                    row[f"mean_p90_{tag}_ms"] = w @ [
                        group[i]["p90_" + tag + "_ms"] for i in idx
                    ]
        pooled.append(row)
    return partner, pooled


def _summary(out: Path, pooled: list[dict], costs: list[dict], fixed: dict) -> None:
    lines = [
        "# Does FE-23 supervision improve the same lightweight gate?",
        "",
        "Positive differences favor distilled FE-Lite over FE-Direct.",
        "The primary comparison uses the same largest affordable quota at 2× LF p90.",
        "Prices come from the archived FE-Lite cascade. Both live gates were audited.",
        "",
        "## Primary comparison and independent timing audit",
        "",
        "| Rule | Subset | Partners | Difference (pp) | Paired 95% interval |",
        "|---|---|---:|---:|---|",
    ]
    for r in pooled:
        if r["budget_lf"] == b.PLAN["primary_lf"]:
            value = (
                "{delta_pp:+.4f} | [{ci_lo:+.4f}, {ci_hi:+.4f}]".format(**r)
                if r["n_hf"]
                else "n/a | n/a"
            )
            lines.append(f"| {r['rule']} | {r['subset']} | {r['n_hf']} | {value} |")
    lines.extend(
        [
            "",
            "## All partners",
            "",
            "Accuracy is top-1 percent. Quotas and overrun counts list Lite first.",
            "",
            (
                "| Rule | LF × | Cap ms | Mean calls | Lite | Direct | "
                "Gap (pp) | 95% interval | Over cap |"
            ),
            "|---|---:|---:|---|---:|---:|---:|---|---|",
        ]
    )
    for r in pooled:
        if r["subset"] == "all":
            lines.append(
                (
                    "| {rule} | {budget_lf:g} | {cap_ms:.3f} | "
                    "{mean_k_lite:.2f} / {mean_k_direct:.2f} | "
                    "{accuracy_lite_pct:.4f} | {accuracy_direct_pct:.4f} | "
                    "{delta_pp:+.4f} | [{ci_lo:+.4f}, {ci_hi:+.4f}] | "
                    "{over_lite} / {over_direct} |"
                ).format(**r)
            )
    lines.extend(
        [
            "",
            "## Matched use and live gate costs",
            "",
            (
                "At exactly 20 calls, the gap is {delta_pp:+.4f} pp "
                "[{ci_lo:+.4f}, {ci_hi:+.4f}] without a latency constraint."
            ).format(**fixed),
            "",
        ]
    )
    for g in GATES:
        iso = np.median([r["isolated_us_per_image"] for r in costs if r["gate"] == g])
        lines.append(
            f"- {g} took {iso:.3f} µs/image in isolation, median over HF blocks."
        )
    lines.extend(
        [
            "",
            "The matched_lite rule gives both gates FE-Lite's original quota.",
            "The optimized rule lets each gate choose a feasible quota on development.",
            "Intervals resample paired test batches with the measured policies fixed.",
            "They are pointwise and conditional on this previously examined panel.",
        ]
    )
    (out / "summary.md").write_text("\n".join(lines) + "\n")


def evaluate(
    out: Path, test: st.Sample, scores: Scores, policies: list[dict], costs: list[dict]
) -> None:
    """Publish per-partner and pooled accuracy, using identical bootstrap draws.

    scores contains distilled and direct priorities in test archive order.
    policies and costs are the locked choices and independent audit results.
    """
    n = len(test.labels) // b.BATCH
    draws = (
        np.random.default_rng(b.SEED).multinomial(
            n, np.full(n, 1 / n), size=b.PLAN["bootstrap_draws"]
        )
        / n
    )
    curves = _curves(test, scores)
    rows: list[dict] = []
    pooled: list[dict] = []
    for rule in RULES:
        for m in b.BUDGETS:
            group = [r for r in policies if r["rule"] == rule and r["budget_lf"] == m]
            partners, summary = _paired(group, curves, draws)
            rows.extend(partners)
            pooled.extend(summary)
    fixed = [
        {
            "hf": h,
            "rule": "fixed20",
            "budget_lf": "",
            "cap_ms": "",
            "k_lite": 20,
            "k_direct": 20,
        }
        for h in st.HF
    ]
    equal, matched = _paired(fixed, curves, draws)
    perm = b.order(len(test.labels))
    for j, row in enumerate(equal):
        a, d = (s[perm, j] for s in scores)
        row["top20_overlap"] = timing._overlap(a, d)
    for name, table in (
        ("accuracy", rows),
        ("pooled", pooled),
        ("fixed20", equal),
        ("fixed20_pooled", matched),
    ):
        st.write_csv(out / f"{name}.csv", table)
    _summary(out, pooled, costs, matched[0])
