"""Development policies and fixed-policy evaluation for the 30-partner A16 study."""

from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from dynamics import fidelity as f

PANEL = json.loads(
    (Path(__file__).parent / "frozen" / "fidelity_panel.json").read_text()
)
PANEL_HASH = hashlib.sha256(json.dumps(PANEL, sort_keys=True).encode()).hexdigest()
HF = tuple(entry["id"] for entry in PANEL["hf"])
MODELS = (f.LF, *HF)
LINEAGE = {e["id"]: e["lineage"] for e in PANEL["hf"]}
COST = {f.LF: f.COST[f.LF], **{e["id"]: e["torchvision_ops"] for e in PANEL["hf"]}}
PRIMARY = f.PLAN["primary_rate_percent"]
RATES = f.PLAN["rate_percent"]
PAIRS = PANEL["matched_pairs"]
FOLDER = "fidelity_panel"


def lineage_weights(groups: list[str]) -> np.ndarray:
    """Equal mass per lineage, divided equally among partners in that lineage."""
    counts = Counter(groups)
    return np.array([1 / (len(counts) * counts[g]) for g in groups])


WEIGHTS = lineage_weights([LINEAGE[h] for h in HF])


@dataclass
class Sample:
    """Data in the verified case order. Correctness columns follow MODELS."""

    scores: np.ndarray
    labels: np.ndarray
    correct: np.ndarray


@dataclass
class Results:
    """All cells, frozen decisions, their performance and weighted summaries."""

    tables: dict[str, list[dict]]
    policies: list[dict]
    performance: list[dict]
    pooled: list[dict]
    scores: list[dict]


def write_csv(path: Path, rows: list[dict]) -> None:
    """Publish a complete CSV, preserving optional fields across budget types."""
    partial = path.with_suffix(".partial.csv")
    with partial.open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=list(dict.fromkeys(k for r in rows for k in r))
        )
        writer.writeheader()
        writer.writerows(rows)
    partial.replace(path)


def write_tables(folder: Path, results: Results) -> None:
    """Save the full grid, evaluated policies and weighted score summaries."""
    for name, rows in results.tables.items():
        write_csv(folder / f"{name}.csv", rows)
    write_csv(folder / "policies.csv", results.performance)
    write_csv(folder / "pooled.csv", results.pooled)
    write_csv(folder / "scores.csv", results.scores)


def _points(group: list[dict]) -> list[str | int]:
    """Encode capacity separately from the smaller percentage-grid alternatives."""
    return [
        "capacity"
        if r["calls"] == r["capacity"]
        else next(q for q in RATES if r["n"] * q // 100 == r["calls"])
        for r in group
    ]


def _choose(
    name: str, budget: float, groups: list[list[dict]], acc: np.ndarray, auc: np.ndarray
) -> list[dict]:
    """Only development calls this function. All inputs share the frozen CSF order."""
    shared = f.CSFS[f.best_index(WEIGHTS @ acc)]
    decisions = []
    for h, group, values in zip(HF, groups, acc, strict=True):
        decision = {
            "table": name,
            "budget": budget,
            "hf": h,
            "partner_csf": f.CSFS[f.best_index(values)],
            "shared_csf": shared,
            "lf_auroc_csf": f.CSFS[f.best_index(auc)],
        }
        if name.endswith("ceiling"):
            decision["operating_points"] = _points(group)
        else:
            captured = np.array([r["lf_errors_routed"] for r in group])
            decision["lf_capture_csf"] = f.CSFS[f.best_index(captured)]
        decisions.append(decision)
    return decisions


def _evaluate(policy: dict, group: list[dict]) -> dict:
    rows = {r["csf"]: r for r in group}
    own, shared = rows[policy["partner_csf"]], rows[policy["shared_csf"]]
    h = own["hf"]
    result = {k: v for k, v in policy.items() if k != "operating_points"}
    result.update(
        lineage=LINEAGE[h],
        weight=float(WEIGHTS[HF.index(h)]),
        capacity=own["capacity"],
        partner_calls=own["calls"],
        shared_calls=shared["calls"],
        partner_accuracy=own["accuracy"],
        shared_accuracy=shared["accuracy"],
        partner_minus_shared_pp=100 * (own["accuracy"] - shared["accuracy"]),
        msr_accuracy=rows["MSR"]["accuracy"],
        lf_auroc_accuracy=rows[policy["lf_auroc_csf"]]["accuracy"],
        lf_accuracy=own["lf_accuracy"],
        hf_accuracy=own["hf_accuracy"],
        random_accuracy=own["random_accuracy"],
        oracle_accuracy=own["oracle_accuracy"],
    )
    if "lf_capture_csf" in policy:
        result["lf_capture_accuracy"] = rows[policy["lf_capture_csf"]]["accuracy"]
    if "hf_alone_feasible" in own:
        result["hf_alone_feasible"] = own["hf_alone_feasible"]
    return result


def evaluate(sample: Sample, frozen: list[dict] | None = None) -> Results:
    """Fit all policies on development or apply a complete immutable set to test.

    The frozen path uses test labels for outcomes and descriptive hindsight
    metrics only. It cannot change either a CSF or its stopping point.

    Raises:
        ValueError: For duplicate, missing or unexpected frozen decisions.
    """
    lookup = {(r["table"], r["budget"], r["hf"]): r for r in frozen or []}
    points = None
    if frozen is not None:
        if len(lookup) != len(frozen):
            raise ValueError("duplicate frozen policy")
        points = {
            k: r.get("operating_points", ["capacity"] * len(f.CSFS))
            for k, r in lookup.items()
        }
        for k, r in lookup.items():
            if k[0].endswith("ceiling") and "operating_points" not in r:
                raise ValueError("missing frozen operating points")
    result = Results({}, [], [], [], [])
    correct = sample.correct
    try:
        for name, budget, groups, auc in f.budget_groups(
            sample.scores, correct[:, 0], correct[:, 1:], HF, COST, points
        ):
            acc = np.array([[r["accuracy"] for r in g] for g in groups])
            if frozen is None:
                chosen = _choose(name, budget, groups, acc, auc)
            else:
                chosen = [lookup.pop((name, budget, h)) for h in HF]
            result.policies.extend(chosen)
            performance = []
            for policy, group in zip(chosen, groups, strict=True):
                for row in group:
                    row["lineage"] = LINEAGE[row["hf"]]
                result.tables.setdefault(name, []).extend(group)
                performance.append(_evaluate(policy, group))
            result.performance.extend(performance)
            best = float(WEIGHTS @ acc.max(axis=1))
            pooled = {
                "table": name,
                "budget": budget,
                "shared_csf": chosen[0]["shared_csf"],
                "hindsight_gain_pp": 100 * (best - (WEIGHTS @ acc).max()),
            }
            for field in performance[0]:
                if field.endswith("_accuracy") or field in (
                    "partner_calls",
                    "shared_calls",
                    "partner_minus_shared_pp",
                ):
                    pooled[field] = float(
                        WEIGHTS @ np.array([r[field] for r in performance])
                    )
            result.pooled.append(pooled)
            if name == "rate_exact" and budget in (0, 100):
                continue
            for s, csf in enumerate(f.CSFS):
                group_scores = [g[s] for g in groups]
                result.scores.append(
                    {
                        "table": name,
                        "budget": budget,
                        "csf": csf,
                        **{
                            key: float(
                                WEIGHTS @ np.array([r[key] for r in group_scores])
                            )
                            for key in (
                                "accuracy",
                                "rank",
                                "gap_best_pp",
                                "gain_msr_pp",
                            )
                        },
                    }
                )
    except KeyError as exc:
        raise ValueError(f"missing or inconsistent panel policy {exc}") from exc
    if lookup:
        raise ValueError("unexpected frozen policies")
    return result
