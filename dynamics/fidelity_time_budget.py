"""Predeclared measured-cost choices, held-out accuracy replay and paired intervals."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from dynamics import fidelity_estimation as fe
from dynamics import fidelity_resampling as resampling
from dynamics import fidelity_study as st
from dynamics import zoo_list

DESIGN = fe.DESIGN.with_name("fidelity_timing.json")
PLAN = json.loads(DESIGN.read_text())
BATCH = PLAN["batch"]
GATES = tuple(PLAN["gates"])
SEED = PLAN["seed"]
BUDGETS = tuple(PLAN["budget_lf"])
PAIRS = (("FE-8", "MSR"), ("FE-23", "MSR"), ("FE-23", "FE-8"))


def lock(path: Path, value: dict) -> None:
    """Publish JSON atomically, refusing to replace a different completed result."""
    body = json.dumps(value, allow_nan=False, sort_keys=True, indent=2) + "\n"
    if path.exists():
        if path.read_text() != body:
            raise ValueError(f"changed {path}. Use another output folder for a new run")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".partial.json")
    tmp.write_text(body)
    tmp.replace(path)


def order(n: int) -> np.ndarray:
    """Use the same shuffled batch assignment for every partner and gate on a split."""
    return np.random.default_rng(SEED + n).permutation(n)


def prefix_gain(
    priority: np.ndarray, gain: np.ndarray, permutation: np.ndarray
) -> np.ndarray:
    """Signed change in correct predictions per batch for quotas zero through BATCH."""
    if len(priority) % BATCH or not np.isfinite(priority).all():
        raise ValueError("need finite priorities on whole batches")
    batches = permutation.reshape(-1, BATCH)
    idx = np.argsort(-priority[batches], axis=1, kind="stable")
    sorted_gain = np.take_along_axis(gain[batches], idx, axis=1)
    return np.pad(sorted_gain.cumsum(axis=1), ((0, 0), (1, 0)))


def p90(samples: list[float]) -> float:
    """Return the empirical 90th percentile of finite, positive batch times."""
    a = np.asarray(samples)
    if not len(a) or not np.isfinite(a).all() or a.min() <= 0:
        raise ValueError("invalid timings")
    return float(np.percentile(a, 90))


def choose(
    prices: dict[int, list[float]], gains: np.ndarray, cap: float
) -> tuple[int, int]:
    """Return the development optimum and largest feasible k, including LF bypass."""
    feasible = [0, *sorted(k for k, values in prices.items() if p90(values) <= cap)]
    return max(feasible, key=lambda k: gains[k]), feasible[-1]


def key(gate: str, k: int) -> str:
    """The zero-call action skips scoring, sorting and HF."""
    return f"{gate}:{k}" if k else "LF"


def decisions(
    hf: str,
    development: tuple[np.ndarray, np.ndarray],
    times: dict,
    anchor: list[float],
) -> list[dict]:
    """Fix quotas using calibration times and development OOF predictions only.

    development holds the original five-fold priority tensor and the aligned
    correctness matrix. Rates are integer calls per 100 real inputs.
    """
    priority, correct = development
    j = st.HF.index(hf)
    y = correct[:, j + 1].astype(int) - correct[:, 0]
    rows = []
    base = p90(anchor)
    for gate in GATES:
        gain = prefix_gain(priority[:, j, fe.GATES.index(gate)], y, order(len(y))).sum(
            0
        )
        prices = {
            int(tag.split(":")[1]): v
            for tag, v in times.items()
            if tag.startswith(gate + ":")
        }
        for multiple in BUDGETS:
            cap = base * multiple
            k, capacity = choose(prices, gain, cap)
            rows.append(
                {
                    "hf": hf,
                    "lineage": st.LINEAGE[hf],
                    "gate": gate,
                    "budget_lf": multiple,
                    "cap_ms": cap,
                    "k": k,
                    "capacity": capacity,
                    "oof_gain_pp": 100 * int(gain[k]) / len(y),
                    "calibration_p90_ms": p90(prices[k]) if k else base,
                    "capacity_oof_gain_pp": 100 * int(gain[capacity]) / len(y),
                    "capacity_calibration_p90_ms": p90(prices[capacity])
                    if capacity
                    else base,
                }
            )
    return rows


def _full(row: dict) -> dict:
    """Spend the largest measured affordable quota, ignoring the OOF stopping rule."""
    return {
        **row,
        "k": row["capacity"],
        "oof_gain_pp": row["capacity_oof_gain_pp"],
        "calibration_p90_ms": row["capacity_calibration_p90_ms"],
    }


def _audit(row: dict, raw: dict) -> dict:
    audit = raw["audit"]
    t = audit[key(row["gate"], row["k"])]
    cap = row["cap_ms"]
    return dict(
        **row,
        audit_p50_ms=float(np.median(t)),
        audit_p90_ms=p90(t),
        p50_over=bool(np.median(t) > cap),
        p90_over=p90(t) > cap,
        overrun_ms=max(0.0, p90(t) - cap),
        audit_fraction_over=float(np.mean(np.array(t) > cap)),
        direct_hf_p90_ms=p90(audit["HF"]),
        direct_hf_fits=p90(audit["HF"]) <= cap,
    )


def overhead(hf: str, times: dict) -> list[dict]:
    """Report paired LF increments and isolated gate time, including stable sorting."""
    lf = np.asarray(times["LF"])
    rows = []
    for gate in GATES:
        isolated = times["gate:" + gate]
        prefix = np.asarray(times["prefix:" + gate])
        delta = prefix - lf
        rows.append(
            {
                "hf": hf,
                "gate": gate,
                "lf_ms": np.median(lf),
                "direct_hf_ms": np.median(times["HF"]),
                "isolated_p50_ms": np.median(isolated),
                "isolated_p90_ms": p90(isolated),
                "isolated_us_per_image": 1000 * np.median(isolated) / BATCH,
                "lf_and_gate_ms": np.median(prefix),
                "increment_p50_ms": np.median(delta),
                "increment_p10_ms": np.percentile(delta, 10),
                "increment_p90_ms": np.percentile(delta, 90),
                "increment_percent_lf": 100 * np.median(delta / lf),
            }
        )
    return rows


def _accuracy(
    sample: st.Sample, priorities: np.ndarray, policies: list[dict]
) -> tuple[list[dict], dict]:
    perm = order(len(sample.labels))
    low = sample.correct[:, 0]
    lf_count = low[perm].reshape(-1, BATCH).sum(1)
    curves, outcomes = {}, {}
    rows = []
    for row in policies:
        h, g, k = row["hf"], row["gate"], row["k"]
        j = st.HF.index(h)
        high = sample.correct[:, j + 1]
        if (h, g) not in curves:
            gain = high.astype(int) - low
            curves[h, g] = prefix_gain(priorities[:, j, fe.GATES.index(g)], gain, perm)
        delta = curves[h, g][:, k]
        acc = 100 * (lf_count + delta) / BATCH
        outcomes[h, g, row["budget_lf"]] = acc
        rows.append(
            dict(
                **row,
                accuracy_pct=acc.mean(),
                gain_vs_lf_pp=100 * delta.mean() / BATCH,
                test_calls=k * len(acc),
                lf_pct=100 * low.mean(),
                direct_hf_pct=100 * high.mean(),
            )
        )
    # Accounting comparison only. MSR at another gate's k may exceed the cap.
    for r in rows:
        h = r["hf"]
        at_k = 100 * (lf_count + curves[h, "MSR"][:, r["k"]]).mean() / BATCH
        msr = outcomes[h, "MSR", r["budget_lf"]].mean()
        r.update(
            matched_msr_pct=at_k,
            ranking_gain_vs_msr_pp=r["accuracy_pct"] - at_k,
            quota_effect_vs_msr_pp=at_k - msr,
        )
    return rows, outcomes


def _weights(partners: list[str]) -> np.ndarray:
    return st.lineage_weights([st.LINEAGE[h] for h in partners])


def _interval(values: np.ndarray, draws: np.ndarray) -> tuple[float, float]:
    interval = np.asarray(np.percentile(draws @ values, [2.5, 97.5]))
    return float(interval[0]), float(interval[1])


def _aggregate(
    rows: list[dict], outcomes: dict
) -> tuple[list[dict], list[dict], list[dict]]:
    n = len(next(iter(outcomes.values())))
    rng = np.random.default_rng(SEED)
    draws = rng.multinomial(n, np.full(n, 1 / n), size=PLAN["bootstrap_draws"]) / n
    data = {(r["hf"], r["gate"], r["budget_lf"]): r for r in rows}
    pooled, contrasts, partner_deltas = [], [], []
    for b in BUDGETS:
        for g in GATES:
            group = [data[h, g, b] for h in st.HF]
            values = st.WEIGHTS @ np.stack([outcomes[h, g, b] for h in st.HF])
            lo, hi = _interval(values, draws)
            pooled.append(
                {
                    "budget_lf": b,
                    "cap_ms": group[0]["cap_ms"],
                    "gate": g,
                    "accuracy_pct": values.mean(),
                    "ci_lo": lo,
                    "ci_hi": hi,
                    "mean_k": st.WEIGHTS @ [r["k"] for r in group],
                    "mean_audit_p90_ms": st.WEIGHTS
                    @ [r["audit_p90_ms"] for r in group],
                    "bypass_count": sum(r["k"] == 0 for r in group),
                    "p50_over_count": sum(r["p50_over"] for r in group),
                    "p90_over_count": sum(r["p90_over"] for r in group),
                }
            )
        for a, c in PAIRS:
            both = [
                h
                for h in st.HF
                if not (data[h, a, b]["p90_over"] or data[h, c, b]["p90_over"])
            ]
            delta = {h: outcomes[h, a, b] - outcomes[h, c, b] for h in st.HF}
            label = f"{a} minus {c}"
            limits = np.percentile(
                draws @ np.column_stack(list(delta.values())), [2.5, 97.5], axis=0
            )
            for j, h in enumerate(st.HF):
                partner_deltas.append(
                    {
                        "hf": h,
                        "budget_lf": b,
                        "contrast": label,
                        "delta_pp": delta[h].mean(),
                        "ci_lo": limits[0, j],
                        "ci_hi": limits[1, j],
                        "both_pass": h in both,
                        "k_a": data[h, a, b]["k"],
                        "k_b": data[h, c, b]["k"],
                    }
                )
            for subset, partners in (
                ("calibration", list(st.HF)),
                ("both_pass_audit", both),
            ):
                summary = {
                    "budget_lf": b,
                    "contrast": label,
                    "subset": subset,
                    "n_hf": len(partners),
                }
                if partners:
                    values = _weights(partners) @ np.stack([delta[h] for h in partners])
                    lo, hi = _interval(values, draws)
                    summary.update(delta_pp=values.mean(), ci_lo=lo, ci_hi=hi)
                contrasts.append(summary)
    return pooled, contrasts, partner_deltas


def _summary(
    out: Path, overheads: list[dict], pooled: list[dict], contrasts: list[dict]
) -> None:
    lines = [
        "# Routing at Equal GPU Time Budgets",
        "",
        "Each batch contains 100 images. The common cap is a multiple of the LF-only p90.",
        "Gate time includes sorting. The increment pairs LF plus gate with plain LF in each round.",
        "The table shows the median over the 30 partner blocks.",
        "",
        "| Gate | Isolated µs/image | Increment ms/batch | Increment as % of LF |",
        "|---|---:|---:|---:|",
    ]
    for g in GATES:
        block = [r for r in overheads if r["gate"] == g]
        cols = ["isolated_us_per_image", "increment_p50_ms", "increment_percent_lf"]
        lines.append(
            "| "
            + g
            + " | "
            + " | ".join(f"{np.median([r[c] for r in block]):.3f}" for c in cols)
            + " |"
        )
    lines.extend(
        [
            "",
            "## Test accuracy and independent timing check",
            "",
            "| LF × | Cap ms | Gate | Mean HF % | Accuracy % | Audit p90 over cap (of 30) |",
            "|---:|---:|---|---:|---:|---:|",
        ]
    )
    for r in pooled:
        lines.append(
            "| {budget_lf:g} | {cap_ms:.3f} | {gate} | {mean_k:.2f} | {accuracy_pct:.3f} | {p90_over_count} |".format(
                **r
            )
        )
    lines.extend(
        [
            "",
            f"## Paired accuracy differences at {PLAN['primary_lf']}× LF latency",
            "",
            "| Contrast | Partners | Selection | Difference in pp | 95% interval |",
            "|---|---:|---|---:|---|",
        ]
    )
    for r in contrasts:
        if r["budget_lf"] == PLAN["primary_lf"] and r["n_hf"]:
            lines.append(
                "| {contrast} | {n_hf} | {subset} | {delta_pp:+.3f} | [{ci_lo:+.3f}, {ci_hi:+.3f}] |".format(
                    **r
                )
            )
    lines.extend(
        [
            "",
            "Accuracy replays the archived predictions and scores in shuffled batches.",
            "Intervals resample paired test batches, conditional on fits and measured policies.",
            "Calibration includes all partners. The audit subset includes only pairs whose two checked p90s fit.",
            "Check the overrun counts before interpreting a difference as achievable under the cap.",
            "Full results are in policies.csv, accuracy.csv, pooled.csv, contrasts.csv and by_partner.csv.",
        ]
    )
    (out / "summary.md").write_text("\n".join(lines) + "\n")


def report(source: Path, out: Path, model: dict, records: dict, smoke: bool) -> None:
    """Lock development choices before opening the 40k archive. Smoke stops at the lock."""
    policies: list[dict] = []
    full: list[dict] = []
    overheads: list[dict] = []
    curves: list[dict] = []
    for hf, raw in records.items():
        policies.extend(_audit(row, raw) for row in raw["choices"])
        full.extend(_audit(_full(row), raw) for row in raw["choices"])
        overheads.extend(overhead(hf, raw["calibration"]))
        for stage in ("calibration", "audit"):
            for name, t in raw[stage].items():
                curves.append(
                    {
                        "hf": hf,
                        "stage": stage,
                        "operation": name,
                        "n": len(t),
                        "p50_ms": np.median(t),
                        "p90_ms": p90(t),
                    }
                )
    lock(
        out / "policy_lock.json",
        {
            "run": zoo_list.file_hash(out / "run.json"),
            "raw": {h: zoo_list.file_hash(out / "raw" / f"{h}.json") for h in records},
            "policies": policies,
            "full_capacity": full,
        },
    )
    st.write_csv(out / "policies.csv", policies)
    st.write_csv(out / "overhead.csv", overheads)
    st.write_csv(out / "latency.csv", curves)
    if smoke:
        print("[timing] smoke complete on development only", out, flush=True)
        return
    if tuple(records) != st.HF:
        raise ValueError("incomplete HF panel")
    test = resampling.test_sample(source)
    priorities = fe.predict(model, test.scores)
    for prefix, selected in (("full_capacity_", full), ("", policies)):
        rows, outcomes = _accuracy(test, priorities, selected)
        pooled, contrasts, deltas = _aggregate(rows, outcomes)
        for name, table in (
            ("accuracy", rows),
            ("pooled", pooled),
            ("contrasts", contrasts),
            ("by_partner", deltas),
        ):
            st.write_csv(out / f"{prefix}{name}.csv", table)
        if not prefix:
            _summary(out, overheads, pooled, contrasts)
    print("[timing] complete", out / "summary.md", flush=True)
