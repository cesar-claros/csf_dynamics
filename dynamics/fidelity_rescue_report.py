"""Paired test comparisons and error-conditional diagnostics for FE-Rescue."""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from dynamics import fidelity_distillation as old
from dynamics import fidelity_oracle as oracle
from dynamics import fidelity_rescue as model
from dynamics import fidelity_study as st
from dynamics import fidelity_supervision as sup
from dynamics import fidelity_supervision_report as pair
from dynamics import fidelity_time_budget as b
from dynamics.zoo_list import file_hash

GATES = {
    "rescue": model.NAME,
    "lite": pair.LITE,
    "direct": pair.DIRECT,
    "constant": model.FLAT,
    "teacher": model.TEACHER,
}
EVENTS = (
    "accuracy_pct",
    "calls_pct",
    "fix_pct",
    "harm_pct",
    "called_both_correct_pct",
    "called_both_wrong_pct",
    "ranking_missed_pp",
    "strict_gap_pp",
)
BASE = (
    "lf_pct",
    "pair_oracle_pct",
    "pair_use_pct",
    "both_wrong_pct",
    "strict_oracle_pct",
    "strict_use_pct",
    "slot_oracle_pct",
)
DIFF = (
    "vs_lite_pp",
    "vs_direct_pp",
    "rescue_strict_gap_pp",
    "vs_constant_pp",
    "teacher_minus_rescue_pp",
    "extra_fixes_vs_lite_pp",
    "extra_shared_vs_lite_pp",
    "extra_harms_vs_lite_pp",
)
INTERVALS = (
    *DIFF,
    "rescue_accuracy_pct",
    "lite_accuracy_pct",
    "direct_accuracy_pct",
    "strict_oracle_pct",
)


def _diagnose(
    correct: np.ndarray, scores: dict, prob: dict
) -> tuple[list[dict], list[dict], list[dict]]:
    """Compare fixes with shared failures among LF mistakes, partner by partner."""
    error = ~correct[:, 0]
    y = correct[error, 1:]
    by_partner = []
    pooled = []
    profiles = []
    reference = np.broadcast_to(prob["prevalence"], y.shape)
    values = {
        **{g: v[error] for g, v in scores.items()},
        "Teacher q": prob["q"][error],
        "Compact q": prob["compact_q"][error],
        "Development rate": reference,
    }
    for name, a in values.items():
        items = []
        if not np.isfinite(a).all():
            raise ValueError("nonfinite test priorities")
        # Post-hoc descriptive check only. Sort separately within each partner's
        # LF errors. This never supplies cutoffs for the actual routing policy.
        if name != "Development rate":
            order = np.argsort(a, axis=0, kind="stable")
            ranked = np.take_along_axis(y, order, axis=0)
            for i, group in enumerate(np.array_split(ranked, 5), start=1):
                if group.size:
                    profiles.append(
                        {
                            "model": name,
                            "quintile": i,
                            "lf_errors": len(group),
                            "fix_rate": st.WEIGHTS @ group.mean(0),
                        }
                    )
        for j, h in enumerate(st.HF):
            hits = y[:, j]
            if not hits.any() or hits.all():
                raise ValueError("conditional evaluation needs fixes and shared errors")
            metrics = {
                "fix_rate": float(hits.mean()),
                "auroc": roc_auc_score(hits, a[:, j]),
                "average_precision": average_precision_score(hits, a[:, j]),
            }
            if name in ("Teacher q", "Compact q", "Development rate"):
                metrics["brier"] = float(np.mean((hits - a[:, j]) ** 2))
            items.append(metrics)
            by_partner.append(
                {
                    "model": name,
                    "hf": h,
                    "lf_errors": len(y),
                    "fixes": int(hits.sum()),
                    "shared": int((~hits).sum()),
                    **metrics,
                }
            )
        pooled.append(
            {
                "model": name,
                "lf_errors": len(y),
                **{k: st.WEIGHTS @ [v[k] for v in items] for k in items[0]},
            }
        )
    return by_partner, pooled, profiles


def _outcomes(ranked: dict, row: dict, prices: np.ndarray) -> dict:
    """Return one vector of counts per metric in the original batch order."""
    feasible = prices <= row["cap_ms"]
    if np.flatnonzero(feasible)[-1] != row["capacity"]:
        raise ValueError("changed capacity")
    values = {}
    for tag, name in GATES.items():
        # Diagnostics only have a matched-count interpretation at capacity.
        if tag in ("constant", "teacher") and row["rule"] != "capacity":
            continue
        k = row["capacity"] if tag in ("constant", "teacher") else row["k_" + tag]
        counts = oracle._counts(*ranked[name], k, feasible)
        if tag == "rescue":
            values.update({k: counts[k] for k in BASE})
        for field in EVENTS:
            values[f"{tag}_{field}"] = counts[field]
        if tag != "rescue":
            values[f"vs_{tag}_pp"] = (
                values["rescue_accuracy_pct"] - counts["accuracy_pct"]
            )
    if row["rule"] == "capacity":
        values["teacher_minus_rescue_pp"] = -values.pop("vs_teacher_pp")
    for key, metric in (
        ("fixes", "fix"),
        ("harms", "harm"),
        ("shared", "called_both_wrong"),
    ):
        values[f"extra_{key}_vs_lite_pp"] = (
            values[f"rescue_{metric}_pct"] - values[f"lite_{metric}_pct"]
        )
    return values


def _overlap(scores: dict, policies: list[dict]) -> list[dict]:
    """Post-hoc intersection divided by all calls, at identical full quotas."""
    batch = b.order(len(scores[model.NAME])).reshape(-1, b.BATCH)
    ranks = {}
    for gate in (model.NAME, pair.LITE, pair.DIRECT):
        order = np.argsort(-scores[gate][batch], axis=1, kind="stable")
        ranks[gate] = np.argsort(order, axis=1)
    locked = {
        (r["hf"], r["budget_lf"]): r["capacity"]
        for r in policies
        if r["rule"] == "capacity"
    }
    result = []
    for cap in b.BUDGETS:
        k = np.array([locked[h, cap] for h in st.HF])
        total = st.WEIGHTS @ k
        row = {"budget_lf": cap, "calls_per_100": total}
        selected = ranks[model.NAME] < k
        for tag in ("lite", "direct"):
            common = (selected & (ranks[GATES[tag]] < k)).sum(1).mean(0)
            row[f"shared_with_{tag}_pct"] = (
                100 * (st.WEIGHTS @ common) / total if total else None
            )
        result.append(row)
    return result


def _check(root: Path, rows: list[dict]) -> None:
    path = root / oracle.FOLDER / "by_partner.csv"
    if file_hash(path) != model.PLAN["oracle_csv_sha256"]:
        raise ValueError("expected the full archived supervision oracle table")
    with path.open() as stream:
        original = {
            (r["hf"], r["rule"], float(r["budget_lf"]), r["gate"]): r
            for r in csv.DictReader(stream)
            if r["study"] == "supervision"
        }
    for r in rows:
        for tag in ("lite", "direct"):
            a = original.pop((r["hf"], r["rule"], r["budget_lf"], GATES[tag]))
            for k in (*BASE, *EVENTS):
                field = k if k in BASE else tag + "_" + k
                if not np.isclose(float(a[k]), r[field], rtol=0, atol=1e-9):
                    raise ValueError(
                        f"baseline or oracle changed for {r['hf']}, {field}"
                    )
    if original:
        raise ValueError("some archived partners were skipped")


def _pool(group: list[tuple], draws: np.ndarray, subset: str) -> dict:
    first = group[0][0]
    weights = b._weights([r["hf"] for r, _ in group])
    result = {k: first[k] for k in ("rule", "budget_lf", "cap_ms")}
    result.update(subset=subset, n_hf=len(group))
    for name in group[0][1]:
        batches = weights @ np.stack([values[name] for _, values in group])
        result[name] = float(batches.mean())
        if name in INTERVALS:
            result[name + "_lo"], result[name + "_hi"] = b._interval(batches, draws)
    for tag in ("lite", "direct"):
        delta = [v[f"vs_{tag}_pp"].mean() for _, v in group]
        for key, n in (("wins", np.greater), ("ties", np.equal), ("losses", np.less)):
            result[f"{key}_vs_{tag}"] = int(n(delta, 0).sum())
    return result


def _compare(
    correct: np.ndarray, scores: dict, policies: list[dict], source: sup.Archive
) -> tuple[list[dict], list[dict]]:
    idx = b.order(len(correct)).reshape(-1, b.BATCH)
    low = correct[idx, 0]
    n = len(idx)
    draws = (
        np.random.default_rng(b.SEED).multinomial(
            n, np.full(n, 1 / n), size=b.PLAN["bootstrap_draws"]
        )
        / n
    )
    groups = defaultdict(list)
    for j, h in enumerate(st.HF):
        ranked = {
            g: oracle._ranked(low, correct[idx, j + 1], v[idx, j])
            for g, v in scores.items()
        }
        prices = oracle._prices(source, h, pair.LITE)
        for r in policies:
            if r["hf"] == h:
                groups[r["rule"], r["budget_lf"]].append(
                    (r, _outcomes(ranked, r, prices))
                )
    partners = []
    pooled = []
    for rule in pair.RULES:
        for m in b.BUDGETS:
            group = groups[rule, m]
            if tuple(r["hf"] for r, _ in group) != st.HF:
                raise ValueError("missing or duplicate HF decision")
            pooled.append(_pool(group, draws, "all"))
            passed = [item for item in group if item[0]["both_pass"]]
            if passed:
                pooled.append(_pool(passed, draws, "both_prior_audits"))
            rows = []
            for r, values in group:
                fields = (
                    "hf",
                    "lineage",
                    "rule",
                    "budget_lf",
                    "cap_ms",
                    "capacity",
                    "k_rescue",
                    "k_lite",
                    "k_direct",
                    "price_rescue_ms",
                    "both_pass",
                )
                rows.append(
                    {
                        **{k: r[k] for k in fields},
                        **{k: v.mean() for k, v in values.items()},
                    }
                )
            for k in DIFF:
                if k not in rows[0]:
                    continue
                values = np.stack([v[k] for _, v in group])
                limits = np.percentile(draws @ values.T, [2.5, 97.5], axis=0)
                for i, record in enumerate(rows):
                    record[k + "_lo"], record[k + "_hi"] = limits[:, i]
            partners.extend(rows)
    return partners, pooled


def _summary(pooled: list[dict], diagnostics: list[dict]) -> str:
    lines = [
        "# Conditional correction and routing with FE-Rescue",
        "",
        (
            "Exploratory evaluation on 40,000 previously examined test images. "
            "Positive differences favor FE-Rescue. The 2× full-capacity comparison "
            "with FE-Lite is primary. New latency estimates reuse the FE-Lite price "
            "curve for the same compiled architecture. No new live timing was taken."
        ),
        "",
        (
            "The oracle sees both outcomes and sends only fixes to its fixed HF model "
            "at measured affordable counts. The teacher is a quota-only diagnostic. "
            "Its cost is excluded from the deployable comparisons."
        ),
    ]
    for rule in pair.RULES:
        lines.extend(
            [
                "",
                f"## {rule.replace('_', ' ').title()}",
                "",
                (
                    "| Cap | Rescue / Lite / Direct calls | Rescue % | Lite % | "
                    "Direct % | Oracle % | Rescue minus Lite, pp [95% CI] | "
                    "Rescue minus Direct, pp [95% CI] |"
                ),
                "|---:|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for row in pooled:
            if row["rule"] != rule or row["subset"] != "all":
                continue
            calls = " / ".join(
                f"{row[k + '_calls_pct']:.2f}" for k in ("rescue", "lite", "direct")
            )
            gaps = " | ".join(
                f"{row[k]:+.3f} [{row[k + '_lo']:+.3f}, {row[k + '_hi']:+.3f}]"
                for k in ("vs_lite_pp", "vs_direct_pp")
            )
            lines.append(
                f"| {row['budget_lf']:g}× | {calls} | "
                f"{row['rescue_accuracy_pct']:.3f} | "
                f"{row['lite_accuracy_pct']:.3f} | {row['direct_accuracy_pct']:.3f} | "
                f"{row['strict_oracle_pct']:.3f} | {gaps} |"
            )
    lines.extend(
        [
            "",
            "## On LF mistakes only",
            "",
            (
                "Positive means HF corrects the mistake. Brier scores apply only to "
                "probability predictions. The deployed score ranks signed gains."
            ),
            "",
            "| Model | AUROC | Average precision | Brier |",
            "|---|---:|---:|---:|",
        ]
    )
    for r in diagnostics:
        brier = f"{r['brier']:.4f}" if "brier" in r else ""
        lines.append(
            f"| {r['model']} | {r['auroc']:.4f} | "
            f"{r['average_precision']:.4f} | {brier} |"
        )
    lines.extend(
        [
            "",
            "## Full-capacity checks",
            "",
            (
                "| Cap | Fixes | Shared errors called | Harms | Constant q % | "
                "Teacher % | Rescue minus constant q, pp [95% CI] |"
            ),
            "|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for r in pooled:
        if r["rule"] == "capacity" and r["subset"] == "all":
            lines.append(
                f"| {r['budget_lf']:g}× | {r['rescue_fix_pct']:.3f} | "
                f"{r['rescue_called_both_wrong_pct']:.3f} | "
                f"{r['rescue_harm_pct']:.3f} | "
                f"{r['constant_accuracy_pct']:.3f} | {r['teacher_accuracy_pct']:.3f} | "
                f"{r['vs_constant_pp']:+.3f} [{r['vs_constant_pp_lo']:+.3f}, "
                f"{r['vs_constant_pp_hi']:+.3f}] |"
            )
    lines.extend(
        [
            "",
            (
                "Counts are per 100 inputs. Metrics are averaged equally over "
                "lineages and within lineage. Intervals resample the original "
                "400 complete batches 2,000 times and are pointwise."
            ),
            "",
        ]
    )
    return "\n".join(lines)


def _export(out: Path) -> None:
    """Export only the FP32 inference weights and ordered HF identifiers."""
    head = model.load_student(out)
    conditional = model.load_student(out, conditional=True)
    params = {
        "hf": np.asarray(st.HF),
        "knots": head.knots,
        "coef": head.coef,
        "bias": head.bias,
        "conditional_coef": conditional.coef,
        "conditional_bias": conditional.bias,
    }
    path = out / "fe_rescue.npz"
    if not path.exists():
        temp = path.with_suffix(".partial.npz")
        np.savez_compressed(temp, **params)
        temp.replace(path)
    with np.load(path, allow_pickle=False) as stored:
        if any(not np.array_equal(stored[k], v) for k, v in params.items()):
            raise ValueError("deployment weights differ from the frozen model")


def evaluate(
    paths: tuple[Path, Path],
    source: sup.Archive,
    policies: list[dict],
    correct: np.ndarray,
    predictions: tuple[dict, dict],
) -> None:
    """Evaluate frozen priorities on aligned outcomes and write separate reports.

    paths holds the archive root and output directory. predictions contains
    LF-only priority and probability matrices. Reject changed comparisons.
    """
    root, out = paths
    scores, prob = predictions
    partners, pooled = _compare(correct, scores, policies, source)
    _check(root, partners)
    by_hf, diagnostics, profiles = _diagnose(correct, scores, prob)
    spec = {"policy_sha256": file_hash(out / "policy_lock.json")}
    test = out / "test"
    arrays = {"priority": scores[model.NAME], "constant": scores[model.FLAT], **prob}
    if not test.is_dir():
        old._save(test, spec, {"n": len(correct)}, arrays)
    prior = old._read(test, spec)
    for key, values in arrays.items():
        if not np.allclose(prior[key], values, rtol=1e-7, atol=1e-8):
            raise ValueError(f"changed predictions for {key}")
    for name, table in (
        ("by_partner", partners),
        ("pooled", pooled),
        ("conditional_by_partner", by_hf),
        ("conditional", diagnostics),
        ("conditional_quintiles", profiles),
        ("selection_overlap", _overlap(scores, policies)),
    ):
        st.write_csv(out / f"{name}.csv", table)
    _export(out)
    (out / "summary.md").write_text(_summary(pooled, diagnostics))
