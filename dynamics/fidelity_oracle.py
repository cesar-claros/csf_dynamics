"""Replay locked routing policies against label-aware oracles on CPU.

Use the full distillation archive and, when present, the supervision archive.
See FIDELITY_ORACLE.md for the post-hoc protocol and output definitions.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np

from dynamics import fidelity_distill_report as distill
from dynamics import fidelity_distillation as old
from dynamics import fidelity_estimation as fe
from dynamics import fidelity_study as st
from dynamics import fidelity_supervision as sup
from dynamics import fidelity_supervision_report as paired
from dynamics import fidelity_time_budget as b
from dynamics import fidelity_timing as timing
from dynamics.zoo_list import file_hash

DESIGN = b.DESIGN.with_name("fidelity_oracle.json")
FOLDER = "fidelity_oracle"
INTERVALS = (
    "accuracy_pct",
    "pair_oracle_pct",
    "pair_use_pct",
    "pair_gap_pp",
    "matched_gap_pp",
    "slot_oracle_pct",
    "slot_gap_pp",
    "strict_oracle_pct",
    "strict_use_pct",
    "strict_gap_pp",
    "fix_pct",
    "harm_pct",
    "non_improving_pct",
    "budget_limited_pp",
    "stopping_pp",
    "ranking_missed_pp",
)
Vectors = dict[str, np.ndarray]


def _ranked(
    low: np.ndarray, high: np.ndarray, priority: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Sort two aligned correctness matrices once per partner and gate."""
    if (
        low.shape != high.shape
        or low.shape != priority.shape
        or not np.isfinite(priority).all()
    ):
        raise ValueError("invalid batch priorities or alignment")
    order = np.argsort(-priority, axis=1, kind="stable")
    return np.take_along_axis(low, order, axis=1), np.take_along_axis(
        high, order, axis=1
    )


def _counts(
    low: np.ndarray, high: np.ndarray, k: int, affordable: np.ndarray
) -> Vectors:
    """Measure each ranked batch separately. Zero is the unscored LF bypass."""
    width = low.shape[1]
    if (
        affordable.shape != (width + 1,)
        or not affordable[0]
        or not 0 <= k <= width
        or not affordable[k]
    ):
        raise ValueError("missing LF bypass or unaffordable locked quota")
    capacity = np.flatnonzero(affordable)[-1]
    lf = low.sum(1)
    fixable = (~low & high).sum(1)
    selected_low, selected_high = low[:, :k], high[:, :k]
    fixes = (~selected_low & selected_high).sum(1)
    harms = (selected_low & ~selected_high).sum(1)
    actual = lf + fixes - harms
    matched = np.minimum(fixable, k)
    slots = np.minimum(fixable, capacity)
    # A smaller batch can cost more. Only the strict oracle requires the
    # exact number of useful calls to have passed the calibration cap.
    best_quota = np.maximum.accumulate(np.arange(width + 1) * affordable)
    strict = best_quota[fixable]
    values = {
        "lf_pct": lf,
        "hf_pct": high.sum(1),
        "both_wrong_pct": width - lf - fixable,
        "pair_oracle_pct": lf + fixable,
        "pair_use_pct": fixable,
        "perfect_pct": np.full_like(lf, width),
        "perfect_use_pct": width - lf,
        "perfect_slot_pct": lf + np.minimum(width - lf, capacity),
        "perfect_strict_pct": lf + best_quota[width - lf],
        "perfect_strict_use_pct": best_quota[width - lf],
        "calls_pct": np.full_like(lf, k),
        "fix_pct": fixes,
        "harm_pct": harms,
        "called_both_correct_pct": (selected_low & selected_high).sum(1),
        "called_both_wrong_pct": (~selected_low & ~selected_high).sum(1),
        "non_improving_pct": k - fixes,
        "accuracy_pct": actual,
        "pair_gap_pp": lf + fixable - actual,
        "matched_oracle_pct": lf + matched,
        "matched_use_pct": matched,
        "matched_gap_pp": lf + matched - actual,
        "slot_oracle_pct": lf + slots,
        "slot_use_pct": slots,
        "slot_gap_pp": lf + slots - actual,
        "strict_oracle_pct": lf + strict,
        "strict_use_pct": strict,
        "strict_gap_pp": lf + strict - actual,
        "budget_limited_pp": fixable - slots,
        "stopping_pp": slots - matched,
        "ranking_missed_pp": matched - fixes,
    }
    return {name: v * (100.0 / width) for name, v in values.items()}


def _supervision(root: Path, source: sup.Archive) -> tuple[np.ndarray, list[dict]]:
    """Verify the original locks with the CPU replay, redirecting writes to scratch."""
    folder = root / sup.FOLDER
    if not (folder / "test/manifest.json").is_file():
        raise ValueError(f"complete the full FE-Direct run in {folder} first")
    with tempfile.TemporaryDirectory() as tmp:
        scratch = Path(tmp)
        for name in ("direct", "raw", "test"):
            shutil.copytree(folder / name, scratch / name)
        for name in ("run.json", "policy_lock.json"):
            shutil.copyfile(folder / name, scratch / name)
        args = argparse.Namespace(out_root=root, smoke=False, replay=True)
        sup._run(args, scratch, timing._design(False), {}, source)
        lock = scratch / "policy_lock.json"
        data = old._read(scratch / "test", {"policy_sha256": file_hash(lock)})
        return data["priority"], json.loads(lock.read_text())["policies"]


def _policies(lock: dict, supervision: list[dict]) -> list[dict]:
    rows = []
    for rule, key in (("capacity", "full_capacity"), ("optimized", "policies")):
        for p in lock[key]:
            rows.append({**p, "study": "distillation", "rule": rule})
    for p in supervision:
        for gate, suffix in zip(paired.GATES, ("lite", "direct"), strict=True):
            rows.append(
                {
                    **p,
                    "study": "supervision",
                    "gate": gate,
                    "k": p[f"k_{suffix}"],
                    "p90_over": p[f"over_{suffix}"],
                }
            )
    return rows


def _prices(source: sup.Archive, h: str, gate: str) -> np.ndarray:
    times = source.raw[h]["calibration"]
    price_gate = paired.LITE if gate == paired.DIRECT else gate
    return np.array(
        [b.p90(source.anchor)]
        + [b.p90(times[b.key(price_gate, k)]) for k in range(1, b.BATCH + 1)]
    )


def _summary(values: Vectors, draws: np.ndarray | None = None) -> dict:
    result: dict = {name: float(v.mean()) for name, v in values.items()}
    calls = result["calls_pct"]
    result["fix_share_of_calls_pct"] = (
        100 * result["fix_pct"] / calls if calls else None
    )
    if draws is not None:
        for name in INTERVALS:
            lo, hi = b._interval(values[name], draws)
            result[name + "_lo"] = lo
            result[name + "_hi"] = hi
    return result


def _evaluate(
    correct: np.ndarray, scores: Vectors, policies: list[dict], source: sup.Archive
) -> tuple[list[dict], list[dict]]:
    batches = b.order(len(correct)).reshape(-1, b.BATCH)
    low = correct[batches, 0]
    by_gate = defaultdict(list)
    for row in policies:
        by_gate[row["hf"], row["gate"]].append(row)
    groups: dict[tuple, dict[str, Vectors]] = defaultdict(dict)
    overruns: dict[tuple, int] = defaultdict(int)
    partners = []
    for (h, gate), rows in by_gate.items():
        j = st.HF.index(h)
        ranked = _ranked(low, correct[batches, j + 1], scores[gate][batches, j])
        prices = _prices(source, h, gate)
        for row in rows:
            m, cap = row["budget_lf"], row["cap_ms"]
            affordable = prices <= cap
            if (
                cap != prices[0] * m
                or row["capacity"] != np.flatnonzero(affordable)[-1]
            ):
                raise ValueError(f"changed calibration for {h}, {gate} at {m}")
            key = row["study"], row["rule"], gate, m
            if h in groups[key]:
                raise ValueError("duplicate policy")
            values = _counts(*ranked, row["k"], affordable)
            groups[key][h] = values
            overruns[key] += row["p90_over"]
            fields = (
                "study",
                "rule",
                "gate",
                "budget_lf",
                "cap_ms",
                "hf",
                "lineage",
                "k",
                "capacity",
                "p90_over",
            )
            partners.append({**{f: row[f] for f in fields}, **_summary(values)})

    n = len(batches)
    draws = (
        np.random.default_rng(b.SEED).multinomial(
            n, np.full(n, 1 / n), size=b.PLAN["bootstrap_draws"]
        )
        / n
    )
    pooled = []
    for key, partners_by_hf in groups.items():
        study, rule, gate, m = key
        if set(partners_by_hf) != set(st.HF):
            raise ValueError(f"incomplete panel {key}")
        # Preserve common batch IDs across all models and across each paired gap.
        weighted = {
            name: st.WEIGHTS @ np.stack([partners_by_hf[h][name] for h in st.HF])
            for name in partners_by_hf[st.HF[0]]
        }
        pooled.append(
            {
                "study": study,
                "rule": rule,
                "gate": gate,
                "budget_lf": m,
                "cap_ms": b.p90(source.anchor) * m,
                "audit_overruns": overruns[key],
                **_summary(weighted, draws),
            }
        )
    return partners, pooled


def _check_replay(root: Path, partners: list[dict], direct: bool) -> None:
    """Cross-check the independent replay against every published gate accuracy."""
    expected = {}
    folder = root / sup.PLAN["source"]
    for rule, file in (
        ("capacity", "full_capacity_accuracy.csv"),
        ("optimized", "accuracy.csv"),
    ):
        with (folder / file).open() as stream:
            for row in csv.DictReader(stream):
                key = (
                    "distillation",
                    rule,
                    row["gate"],
                    float(row["budget_lf"]),
                    row["hf"],
                )
                expected[key] = float(row["accuracy_pct"])
    if direct:
        with (root / sup.FOLDER / "accuracy.csv").open() as stream:
            for row in csv.DictReader(stream):
                for gate, tag in zip(paired.GATES, ("lite", "direct"), strict=True):
                    key = (
                        "supervision",
                        row["rule"],
                        gate,
                        float(row["budget_lf"]),
                        row["hf"],
                    )
                    expected[key] = float(row[f"accuracy_{tag}_pct"])
    for p in partners:
        key = p["study"], p["rule"], p["gate"], p["budget_lf"], p["hf"]
        if key not in expected or not np.isclose(
            expected.pop(key), p["accuracy_pct"], rtol=0, atol=1e-9
        ):
            raise ValueError(f"could not reproduce accuracy for {key}")
    if expected:
        raise ValueError("missing policy results")


def _analyze(root: Path, out: Path, require_direct: bool) -> None:
    from dynamics import fidelity_oracle_report as report

    direct = (root / sup.FOLDER).exists()
    if require_direct and not direct:
        raise ValueError(f"missing full FE-Direct archive at {root / sup.FOLDER}")
    sources = (st.FOLDER, sup.PLAN["source"], sup.FOLDER)
    if out.resolve() == root.resolve() or any(
        out.resolve().is_relative_to((root / name).resolve()) for name in sources
    ):
        raise ValueError("use a separate oracle output directory")
    source = sup._archive(root, timing._design(False))
    folder = root / sup.PLAN["source"]
    lock = sup._checked(folder / "policy_lock.json", sup.PLAN["policy_sha256"])
    sup._checked(folder / "test/manifest.json", sup.PLAN["test_manifest_sha256"])
    lite = old._read(folder / "test", {"policy_sha256": sup.PLAN["policy_sha256"]})
    sample = b.resampling.test_sample(root / st.FOLDER)
    model, _, _ = fe.load_frozen(folder / "fit")
    scores = distill.priorities(fe.predict(model, sample.scores), lite["priority"])
    paired_rows: list[dict] = []
    if direct:
        scores[paired.DIRECT], paired_rows = _supervision(root, source)
    partners, pooled = _evaluate(
        sample.correct, scores, _policies(lock, paired_rows), source
    )
    _check_replay(root, partners, direct)
    out.mkdir(exist_ok=True, parents=True)
    st.write_csv(out / "by_partner.csv", partners)
    st.write_csv(out / "pooled.csv", pooled)
    shutil.copyfile(DESIGN, out / "protocol.json")
    report.write(out, pooled, partners)
    print(f"[oracle] verified {len(partners)} accuracies, wrote {out / 'summary.md'}")


def main() -> None:
    """Run the CPU comparison. Reject incomplete or mismatched archives."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-root", type=Path, default=Path("runs"))
    parser.add_argument("--out", type=Path, help="Separate oracle output directory")
    parser.add_argument(
        "--require-direct",
        action="store_true",
        help="Fail unless the full FE-Direct run is present",
    )
    args = parser.parse_args()
    _analyze(args.out_root, args.out or args.out_root / FOLDER, args.require_direct)


if __name__ == "__main__":
    main()
