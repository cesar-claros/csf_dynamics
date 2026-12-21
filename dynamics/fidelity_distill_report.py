"""Compare four routing policies at measured latency and at matched HF use."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from dynamics import fidelity_estimation as fe
from dynamics import fidelity_study as st
from dynamics import fidelity_time_budget as b
from dynamics import fidelity_timing as timing
from dynamics import zoo_list
from dynamics.fidelity_student import GATES, NAME

Scores = dict[str, np.ndarray]


def priorities(baselines: np.ndarray, lite: np.ndarray) -> Scores:
    """Map each gate to an image-by-partner priority matrix.

    Select the three controls from the frozen baseline tensor. Raise ValueError
    if the student matrix is nonfinite or differs in shape.
    """
    scores = {g: baselines[:, :, fe.GATES.index(g)] for g in b.GATES}
    if lite.shape != scores["MSR"].shape or not np.isfinite(lite).all():
        raise ValueError("invalid student priorities")
    return {**scores, NAME: lite}


def decisions(
    h: str, development: tuple[Scores, np.ndarray], times: dict, anchor: list
) -> list[dict]:
    """Return quota choices for partner h from development priorities and outcomes.

    Compare the p90 of each measured cascade in times with the common anchor
    times each budget multiple. Invalid timing samples raise ValueError.
    """
    scores, correct = development
    j = st.HF.index(h)
    y = correct[:, j + 1].astype(int) - correct[:, 0]
    perm = b.order(len(y))
    base = b.p90(anchor)
    rows = []
    for g in GATES:
        gain = b.prefix_gain(scores[g][:, j], y, perm).sum(0)
        prices = {
            int(tag.split(":")[1]): v
            for tag, v in times.items()
            if tag.startswith(g + ":")
        }
        for multiple in b.BUDGETS:
            cap = base * multiple
            k, capacity = b.choose(prices, gain, cap)
            rows.append(
                {
                    "hf": h,
                    "lineage": st.LINEAGE[h],
                    "gate": g,
                    "budget_lf": multiple,
                    "cap_ms": cap,
                    "k": k,
                    "capacity": capacity,
                    "oof_gain_pp": 100 * int(gain[k]) / len(y),
                    "calibration_p90_ms": b.p90(prices[k]) if k else base,
                    "capacity_oof_gain_pp": 100 * int(gain[capacity]) / len(y),
                    "capacity_calibration_p90_ms": b.p90(prices[capacity])
                    if capacity
                    else base,
                }
            )
    return rows


def _overhead(h: str, times: dict) -> list[dict]:
    rows = []
    lf = np.asarray(times["LF"])
    for g in GATES:
        iso = times["gate:" + g]
        prefix = np.asarray(times["prefix:" + g])
        delta = prefix - lf
        rows.append(
            {
                "hf": h,
                "gate": g,
                "lf_ms": np.median(lf),
                "direct_hf_ms": np.median(times["HF"]),
                "isolated_p50_ms": np.median(iso),
                "isolated_p90_ms": b.p90(iso),
                "isolated_us_per_image": 1000 * np.median(iso) / b.BATCH,
                "lf_and_gate_ms": np.median(prefix),
                "increment_p50_ms": np.median(delta),
                "increment_p10_ms": np.percentile(delta, 10),
                "increment_p90_ms": np.percentile(delta, 90),
                "increment_percent_lf": 100 * np.median(delta / lf),
            }
        )
    return rows


def lock_policies(out: Path, records: dict) -> tuple[dict, list[dict]]:
    """Lock the raw partner records in out and return policies and gate overheads.

    Raises ValueError if timings or choices differ from an existing lock.
    """
    policies: list[dict] = []
    capacity: list[dict] = []
    overhead, curves = [], []
    for h, raw in records.items():
        policies.extend(b._audit(row, raw) for row in raw["choices"])
        capacity.extend(b._audit(b._full(row), raw) for row in raw["choices"])
        overhead.extend(_overhead(h, raw["calibration"]))
        for stage in ("calibration", "audit"):
            for name, times in sorted(raw[stage].items()):
                curves.append(
                    {
                        "hf": h,
                        "stage": stage,
                        "operation": name,
                        "n": len(times),
                        "p50_ms": np.median(times),
                        "p90_ms": b.p90(times),
                    }
                )
    locked = {
        "run": zoo_list.file_hash(out / "run.json"),
        "raw": {h: zoo_list.file_hash(out / "raw" / f"{h}.json") for h in records},
        "policies": policies,
        "full_capacity": capacity,
    }
    b.lock(out / "policy_lock.json", locked)
    for name, rows in (
        ("policies", policies),
        ("full_capacity_policies", capacity),
        ("overhead", overhead),
        ("latency", curves),
    ):
        st.write_csv(out / f"{name}.csv", rows)
    return locked, overhead


def _curves(sample: st.Sample, scores: Scores) -> dict:
    perm = b.order(len(sample.labels))
    low = sample.correct[:, 0]
    hits = low[perm].reshape(-1, b.BATCH).sum(1, keepdims=True)
    curves = {}
    for j, h in enumerate(st.HF):
        gain = sample.correct[:, j + 1].astype(int) - low
        for g in GATES:
            delta = b.prefix_gain(scores[g][:, j], gain, perm)
            curves[h, g] = 100 * (hits + delta) / b.BATCH
    return curves


def diagnostics(sample: st.Sample, scores: Scores, curves: dict) -> list[dict]:
    """Return partner-level agreement and accuracy at 20 calls per batch.

    Scores and batch accuracy curves must be computed on the same sample.
    """
    perm = b.order(len(sample.labels))
    rows = []
    for j, h in enumerate(st.HF):
        teacher, lite = (scores[g][perm, j] for g in ("FE-23", NAME))
        rows.append(
            {
                "hf": h,
                "lineage": st.LINEAGE[h],
                "teacher_rmse": np.sqrt(np.mean((teacher - lite) ** 2)),
                "teacher_spearman": spearmanr(teacher, lite).statistic,
                "teacher_top20_overlap": timing._overlap(teacher, lite),
                **{g + "_pct": curves[h, g][:, 20].mean() for g in GATES},
            }
        )
    return rows


def _accuracy(
    sample: st.Sample, curves: dict, policies: list[dict]
) -> tuple[list[dict], dict]:
    outcomes = {
        (r["hf"], r["gate"], r["budget_lf"]): curves[r["hf"], r["gate"]][:, r["k"]]
        for r in policies
    }
    lf = 100 * sample.correct[:, 0].mean()
    rows = []
    for r in policies:
        h, g, m = r["hf"], r["gate"], r["budget_lf"]
        acc = outcomes[h, g, m].mean()
        matched = curves[h, "MSR"][:, r["k"]].mean()
        rows.append(
            {
                **r,
                "accuracy_pct": acc,
                "gain_vs_lf_pp": acc - lf,
                "test_calls": r["k"] * len(outcomes[h, g, m]),
                "lf_pct": lf,
                "direct_hf_pct": 100 * sample.correct[:, st.HF.index(h) + 1].mean(),
                "matched_msr_pct": matched,
                "ranking_gain_vs_msr_pp": acc - matched,
                "quota_effect_vs_msr_pp": matched - outcomes[h, "MSR", m].mean(),
            }
        )
    return rows, outcomes


def _aggregate(
    rows: list[dict], outcomes: dict, draws: np.ndarray
) -> tuple[list[dict], list[dict], list[dict]]:
    data = {(r["hf"], r["gate"], r["budget_lf"]): r for r in rows}
    pooled, contrasts, partners = [], [], []
    for m in b.BUDGETS:
        values = {g: np.stack([outcomes[h, g, m] for h in st.HF]) for g in GATES}
        for g in GATES:
            group = [data[h, g, m] for h in st.HF]
            acc = st.WEIGHTS @ values[g]
            lo, hi = b._interval(acc, draws)
            pooled.append(
                {
                    "budget_lf": m,
                    "cap_ms": group[0]["cap_ms"],
                    "gate": g,
                    "accuracy_pct": acc.mean(),
                    "ci_lo": lo,
                    "ci_hi": hi,
                    "mean_k": st.WEIGHTS @ [r["k"] for r in group],
                    "mean_audit_p90_ms": st.WEIGHTS
                    @ [r["audit_p90_ms"] for r in group],
                    "bypass_count": sum(r["k"] == 0 for r in group),
                    "p50_over_count": sum(r["p50_over"] for r in group),
                    "p90_over_count": sum(r["p90_over"] for r in group),
                    "ranking_gain_vs_msr_pp": st.WEIGHTS
                    @ [r["ranking_gain_vs_msr_pp"] for r in group],
                    "quota_effect_vs_msr_pp": st.WEIGHTS
                    @ [r["quota_effect_vs_msr_pp"] for r in group],
                }
            )
        for g in b.GATES:
            label = f"{NAME} minus {g}"
            delta = values[NAME] - values[g]
            limits = np.percentile(draws @ delta.T, [2.5, 97.5], axis=0)
            both = []
            for j, h in enumerate(st.HF):
                a, c = data[h, NAME, m], data[h, g, m]
                passed = not (a["p90_over"] or c["p90_over"])
                if passed:
                    both.append(j)
                partners.append(
                    {
                        "hf": h,
                        "budget_lf": m,
                        "contrast": label,
                        "delta_pp": delta[j].mean(),
                        "ci_lo": limits[0, j],
                        "ci_hi": limits[1, j],
                        "both_pass": passed,
                        "k_a": a["k"],
                        "k_b": c["k"],
                    }
                )
            for subset, idx in (
                ("calibration", list(range(len(st.HF)))),
                ("both_pass_audit", both),
            ):
                row = {
                    "budget_lf": m,
                    "contrast": label,
                    "subset": subset,
                    "n_hf": len(idx),
                }
                if idx:
                    diff = b._weights([st.HF[i] for i in idx]) @ delta[idx]
                    lo, hi = b._interval(diff, draws)
                    row.update(delta_pp=diff.mean(), ci_lo=lo, ci_hi=hi)
                contrasts.append(row)
    return pooled, contrasts, partners


def _summary(
    out: Path,
    overhead: list[dict],
    diagnostic: list[dict],
    pooled: list[dict],
    contrasts: list[dict],
) -> None:
    lines = [
        "# Distilling FE-23 under GPU latency budgets",
        "",
        "The primary contrast is FE-Lite minus MSR at 2× the common LF p90.",
        "Accuracy differences are percentage points. Each batch contains 100 images.",
        "",
        "## Paired differences at 2× LF",
        "",
        "| Contrast | Subset | Partners | Difference | Paired 95% interval |",
        "|---|---|---:|---:|---|",
    ]
    for r in contrasts:
        if r["budget_lf"] == b.PLAN["primary_lf"]:
            estimate = (
                "{delta_pp:+.3f} | [{ci_lo:+.3f}, {ci_hi:+.3f}]".format(**r)
                if r["n_hf"]
                else "— | —"
            )
            lines.append(
                f"| {r['contrast']} | {r['subset']} | {r['n_hf']} | {estimate} |"
            )
    lines += [
        "",
        "## Measured cost and ranking quality",
        "",
        "Timings are medians across partners. Accuracy here fixes HF use at 20%.",
        "",
        "| Gate | Isolated µs/image | Increment as % of LF | Matched-use accuracy % |",
        "|---|---:|---:|---:|",
    ]
    for g in GATES:
        blocks = [r for r in overhead if r["gate"] == g]
        isolated = np.median([r["isolated_us_per_image"] for r in blocks])
        relative = np.median([r["increment_percent_lf"] for r in blocks])
        matched = st.WEIGHTS @ [r[g + "_pct"] for r in diagnostic]
        lines.append(f"| {g} | {isolated:.3f} | {relative:.2f} | {matched:.3f} |")
    overlap = st.WEIGHTS @ [r["teacher_top20_overlap"] for r in diagnostic]
    lines += [
        "",
        f"At 20 calls, student and teacher selections overlap by {100 * overlap:.2f}%.",
        "",
        "## Frozen policies on the test panel",
        "",
        "| LF × | Cap ms | Gate | Mean HF % | Accuracy % | p90 overruns (of 30) |",
        "|---:|---:|---|---:|---:|---:|",
    ]
    for r in pooled:
        lines.append(
            f"| {r['budget_lf']:g} | {r['cap_ms']:.3f} | {r['gate']} | "
            f"{r['mean_k']:.2f} | {r['accuracy_pct']:.3f} | {r['p90_over_count']} |"
        )
    lines += [
        "",
        "Calibration uses all 30 partners. Both p90s must pass for the audit subset.",
        "Inspect overrun counts and subset sizes when interpreting the differences.",
        "Accuracy and agreement weight lineages equally. Pointwise intervals resample",
        "paired test batches with fits, choices and measured times fixed.",
        "This follow-up reuses a previously examined panel. Timing covers",
        "GPU-resident inputs and excludes sensor acquisition.",
    ]
    (out / "summary.md").write_text("\n".join(lines) + "\n")


def evaluate(
    out: Path, sample: st.Sample, scores: Scores, locked: dict, overhead: list[dict]
) -> None:
    """Write test tables to out for both locked quota rules.

    Use the aligned test sample and scores to replay batch outcomes. The
    summary includes measured overheads from the same development run.
    """
    n = len(sample.labels) // b.BATCH
    rng = np.random.default_rng(b.SEED)
    draws = rng.multinomial(n, np.full(n, 1 / n), size=b.PLAN["bootstrap_draws"]) / n
    curves = _curves(sample, scores)
    diagnostic = diagnostics(sample, scores, curves)
    st.write_csv(out / "imitation_test.csv", diagnostic)
    for prefix, key in (("full_capacity_", "full_capacity"), ("", "policies")):
        rows, outcomes = _accuracy(sample, curves, locked[key])
        pooled, contrasts, deltas = _aggregate(rows, outcomes, draws)
        for name, table in (
            ("accuracy", rows),
            ("pooled", pooled),
            ("contrasts", contrasts),
            ("by_partner", deltas),
        ):
            st.write_csv(out / f"{prefix}{name}.csv", table)
        if not prefix:
            _summary(out, overhead, diagnostic, pooled, contrasts)
