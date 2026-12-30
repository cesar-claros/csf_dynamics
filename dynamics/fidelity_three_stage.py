"""Fit and replay ResNet-18 → ResNet-34 → HF from verified CPU archives."""

from __future__ import annotations

import argparse
import fcntl
import json
import tempfile
from pathlib import Path

import numpy as np
import torch

from dynamics import fidelity_conditional_fit as base
from dynamics import fidelity_conditional_report as previous
from dynamics import fidelity_distillation as old
from dynamics import fidelity_estimation as fe
from dynamics import fidelity_hybrid_fit as hybrid
from dynamics import fidelity_rescue as rescue
from dynamics import fidelity_student as student
from dynamics import fidelity_study as st
from dynamics import fidelity_supervision as sup
from dynamics import fidelity_three_stage_model as model
from dynamics import fidelity_three_stage_policy as policy
from dynamics import fidelity_three_stage_report as report
from dynamics import fidelity_time_budget as b
from dynamics import fidelity_timing as timing
from dynamics import heads
from dynamics.fidelity_three_stage_model import HF, MF, PLAN, M
from dynamics.zoo_list import file_hash

FOLDER = "fidelity_three_stage"


def _save(path: Path, spec: dict, arrays: dict, checks: dict) -> None:
    with tempfile.TemporaryDirectory(dir=path.parent) as temp:
        stage = Path(temp) / "stage"
        stage.mkdir()
        data = stage / "data.npz"
        np.savez_compressed(data, hf=np.asarray(HF), **arrays)
        b.lock(
            stage / "manifest.json",
            {"spec": spec, "sha256": file_hash(data), "checks": checks},
        )
        stage.rename(path)


def _read(path: Path, spec: dict) -> dict:
    meta = json.loads((path / "manifest.json").read_text())
    data = path / "data.npz"
    if meta["spec"] != spec or meta["sha256"] != file_hash(data):
        raise ValueError(f"changed inputs or file in {path}")
    with np.load(data, allow_pickle=False) as f:
        if tuple(f["hf"]) != HF:
            raise ValueError("invalid 29-partner order")
        return dict(f)


def _middle(root: Path, split: str, source: st.Sample) -> np.ndarray:
    path = root / st.FOLDER / split
    with (
        np.load(path / (MF + ".npz"), allow_pickle=False) as mid,
        np.load(path / (PLAN["lf"] + ".npz"), allow_pickle=False) as low,
    ):
        decision = mid["prediction"]
        if (
            not np.array_equal(mid["ids"], low["ids"])
            or not np.array_equal(mid["labels"], source.labels)
            or not np.array_equal(decision == source.labels, source.correct[:, 1 + M])
        ):
            raise ValueError("unmatched MF decisions")
    return decision


def _development(
    root: Path, out: Path, replay: bool
) -> tuple[policy.Sample, dict, dict]:
    source = sup._archive(root, timing._design(False))
    direct, _ = rescue._development(root, source)
    folder = root / PLAN["source"]
    run = sup._checked(folder / "run.json", PLAN["run_sha256"])
    sup._checked(folder / "fit/manifest.json", run["fit"])
    sup._checked(folder / "policy_lock.json", PLAN["policy_sha256"])
    data = old._read(folder / "fit", base._spec())
    if not np.array_equal(data["fold"], source.fold):
        raise ValueError("different development split")
    controls = {"lite": source.oof, "rescue": data["rescue_oof"]}
    full = {**controls, "direct": direct["oof"], "conditional": data["oof"]}
    raw, anchor = hybrid._records(root, source, full)
    prices = {
        h: previous._prices(record["calibration"], anchor)["lite"]
        for h, record in raw.items()
    }
    spec = {
        "plan": PLAN,
        "lite": sup.PLAN["policy_sha256"],
        "direct": rescue.PLAN["direct_manifest_sha256"],
        "basis": student.PLAN,
        "code": {
            Path(f).name: file_hash(Path(f)) for f in (model.__file__, student.__file__)
        },
    }
    fit = out / "fit"
    if not fit.exists():
        if replay or (out / "policy_lock.json").exists() or (out / "test").exists():
            raise ValueError("missing development fit")
        decisions = _middle(root, "development", source.dev)
        result = model.train(
            direct["inputs"], data["logits"], decisions, source.dev.correct, source.fold
        )
        result.update(
            first_knots=source.lite.knots,
            first_coef=source.lite.coef[:, M],
            first_bias=source.lite.bias[M],
        )
        _save(fit, spec, result, {"n": len(decisions), "folds": 5})
    saved = _read(fit, spec)
    if not np.array_equal(saved["fold"], source.fold):
        raise ValueError("changed second-stage folds")
    second = {key: saved[key + "_oof"] for key in ("aware", "blind")}
    return policy.sample(source.dev.correct, controls, second), prices, saved


def _mask(priority: np.ndarray, rows: list[dict]) -> np.ndarray:
    """Union of MF purchases, never an input to an individual routing score."""
    policy.grid(rows)
    k = max(r[t + "_m"] for r in rows for t in policy.NESTED)
    idx = b.order(len(priority)).reshape(-1, b.BATCH)
    purchased = np.zeros(len(priority), dtype=bool)
    purchased[policy.rank(priority, idx)[:, :k]] = True
    return purchased


def _second(
    params: dict, data: dict, decision: np.ndarray, paid: np.ndarray
) -> tuple[dict, dict]:
    """Offline evaluation of paid rows with single-partner parity checks."""
    n = len(paid)
    first = data["lite"][:, M]
    z, x = torch.from_numpy(data["logits"]), torch.from_numpy(data["features"])
    ids = np.flatnonzero(paid)
    second = {t: np.zeros((n, len(HF)), dtype=np.float32) for t in ("aware", "blind")}
    if len(ids):
        used = torch.from_numpy(decision[ids])
        reference = model.predict(params, z[ids], x[ids], used)
        for t, output in second.items():
            output[ids] = reference[t]
    # The online API stages a single partner. Check its kernel on all rows
    # of the first 3 batches of purchases, including each partner's column.
    check = ids[: 3 * b.BATCH]
    errors = []
    for j, h in enumerate(HF):
        gate = model.Cascade(params, h, z.device)
        if len(check):
            pred = gate.second(z[check], x[check], torch.from_numpy(decision[check]))
            errors.append(
                float(np.max(np.abs(pred.numpy() - second["aware"][check, j])))
            )
    idx = b.order(n)
    gate = model.Cascade(params, HF[0], z.device)
    actual = torch.cat(
        [gate.first(z[r], x[r]) for r in idx.reshape(-1, b.BATCH)]
    ).numpy()
    overlap = timing._overlap(first[idx], actual)
    diff = max(errors, default=0.0)
    if (
        overlap < b.PLAN["min_top20_overlap"]
        or not diff <= student.PLAN["max_priority_atol"]
    ):
        raise ValueError(f"inconsistent gate replay {overlap}, {diff}")
    return second, {
        "max_abs": diff,
        "first_top20_overlap": overlap,
        "paid_union": len(ids),
    }


def _test(args: argparse.Namespace, params: dict, rows: list[dict]) -> policy.Sample:
    out, root = args.out, args.out_root
    spec = {"policy_sha256": file_hash(out / "policy_lock.json")}
    folder = root / PLAN["source"] / "test"
    sup._checked(folder / "manifest.json", PLAN["test_manifest_sha256"])
    data = old._read(folder, {"policy_sha256": PLAN["policy_sha256"]})
    controls = {k: sup._scores(data[k], fe.N_TEST) for k in ("lite", "rescue")}
    paid = _mask(controls["lite"][:, M], rows)
    test = b.resampling.test_sample(root / st.FOLDER)
    decisions = _middle(root, "test", test)
    second, checks = _second(params, data, decisions, paid)
    target = out / "test"
    arrays = {**second, "paid_union": paid}
    if not target.exists():
        if args.replay:
            raise ValueError("missing three-stage test data")
        _save(target, spec, arrays, checks)
    saved = _read(target, spec)
    if any(not np.array_equal(v, saved[k]) for k, v in arrays.items()):
        raise ValueError("three-stage test outputs changed")
    return policy.sample(test.correct, controls, second)


def _write(out: Path, detail: list, pooled: list, checked: int) -> None:
    st.write_csv(out / "pooled.csv", pooled)
    st.write_csv(out / "by_partner.csv", detail)
    lines = [
        "# ResNet-18 to ResNet-34 to 29 HF partners",
        "",
        (
            "Exploratory CPU replay. Quotas use estimated serial costs from separate "
            "A100 curves. No new GPU timing."
        ),
        (
            "The primary cascade can stop at MF. Active counts require 0 < h < m. "
            "Direct controls use development-selected stopping."
        ),
        f"Matched {checked} archived partner, budget and rule combinations.",
        "",
        (
            "| Cap | Active | MF calls | HF calls | Cascade | Lite | Rescue "
            "| MF only | Direct oracle | Nested oracle | Cascade − Lite, pp [95% CI] |"
        ),
        "|---:" * 11 + "|",
    ]
    summary = []
    for r in pooled:
        if r["subset"] != "all":
            continue
        for t in (*policy.TAGS, "oracle", "direct_oracle"):
            row = {k: r[k] for k in report.KEYS}
            key = t + "_accuracy_pct"
            row.update(
                policy=t,
                middle_calls=r.get(t + "_m", 0),
                high_calls=r[t + "_h"],
                accuracy_pct=r[key],
                lo=r[key + "_lo"],
                hi=r[key + "_hi"],
                price_ms=r.get(t + "_price_ms", ""),
            )
            summary.append(row)
        if r["scenario"] == "base":
            k = "cascade_vs_lite_pp"
            nums = [
                f"{r[t + '_accuracy_pct']:.3f}"
                for t in ("cascade", "lite", "rescue", "mf", "direct_oracle", "oracle")
            ]
            desc = f"{r[k]:+.3f} [{r[k + '_lo']:+.3f}, {r[k + '_hi']:+.3f}]"
            lines.append(
                f"| {r['budget_lf']:g}× | {r['active']}/29 | "
                f"{r['cascade_m']:.3f} | {r['cascade_h']:.3f} | "
                + " | ".join(nums)
                + f" | {desc} |"
            )
    st.write_csv(out / "budget_summary.csv", summary)
    (out / "summary.md").write_text("\n".join(lines) + "\n")


@torch.inference_mode()
def _run(args: argparse.Namespace) -> None:
    out = args.out
    lock = out / "policy_lock.json"
    if (args.replay or (out / "test").exists()) and not lock.exists():
        raise ValueError("missing three-stage lock")
    dev, prices, params = _development(args.out_root, out, args.replay)
    rows = policy.freeze(dev, prices)
    digests = {
        Path(p).name: file_hash(Path(p))
        for p in (
            __file__,
            model.__file__,
            policy.__file__,
            report.__file__,
            b.__file__,
            report.oracle.__file__,
        )
    }
    manifest = {
        "fit": file_hash(out / "fit/manifest.json"),
        "plan": PLAN,
        "timing": b.PLAN,
        "code": digests,
        "policies": rows,
    }
    b.lock(lock, manifest)
    st.write_csv(out / "policies.csv", rows)
    st.write_csv(out / "development.csv", policy.development(dev, rows))
    print("[three-stage] fit and policies locked before test access", flush=True)
    if args.freeze_only:
        return
    test = _test(args, params, rows)
    detail, pooled = report.compare(test, rows, prices)
    checked = report.verify_controls(args.out_root, detail)
    _write(out, detail, pooled, checked)
    print("[three-stage] complete", out / "summary.md", flush=True)


def main() -> None:
    """Run a fresh study, freeze development only or require a saved replay."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-root", type=Path, default=Path("runs"))
    parser.add_argument("--out", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--freeze-only", action="store_true", help="Stop before test access"
    )
    mode.add_argument(
        "--replay", action="store_true", help="Require existing locked results"
    )
    args = parser.parse_args()
    args.out = args.out or args.out_root / FOLDER
    out = args.out.resolve()
    inputs = (st.FOLDER, sup.FOLDER, sup.PLAN["source"], PLAN["source"])
    if (
        out == args.out_root.resolve()
        or any(out.is_relative_to((args.out_root / key).resolve()) for key in inputs)
        or (out.exists() and any(out.iterdir()) and not (out / ".three_stage").exists())
    ):
        parser.error("use a separate output directory or an existing three-stage run")
    if args.replay and not (out / "policy_lock.json").exists():
        parser.error("missing frozen study")
    out.mkdir(exist_ok=True, parents=True)
    with (out / ".three_stage").open("a") as handle, heads.exact():
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _run(args)


if __name__ == "__main__":
    main()
