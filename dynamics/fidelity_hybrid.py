"""Train FE-Hybrid and replay archived outcomes. Use --live on an A100 for timing.

See FIDELITY_HYBRID.md. The default CPU analysis does not measure Hybrid latency.
"""

from __future__ import annotations

import argparse
import fcntl
import json
from pathlib import Path

import numpy as np
import torch

from dynamics import fidelity_distillation as old
from dynamics import fidelity_estimation as fe
from dynamics import fidelity_hybrid_fit as fit
from dynamics import fidelity_hybrid_model as model
from dynamics import fidelity_hybrid_report as report
from dynamics import fidelity_hybrid_timing as live
from dynamics import fidelity_student as student
from dynamics import fidelity_study as st
from dynamics import fidelity_supervision as sup
from dynamics import fidelity_time_budget as b
from dynamics import fidelity_timing as timing
from dynamics import heads
from dynamics import plot_fidelity_hybrid as plots
from dynamics.fidelity_hybrid_model import PLAN
from dynamics.zoo_list import file_hash

FOLDER = "fidelity_hybrid"


def _score_device(head: model.Model, data: dict) -> np.ndarray:
    """Evaluate the same per-partner kernel as the live audit on cached LF rows."""
    device = timing.DEVICE
    scores = np.empty_like(data["lite"])
    idx = b.order(len(scores)).reshape(-1, b.BATCH)
    gates = [model.Gate(head, j, device) for j in range(model.H)]
    for ids in idx:
        z = torch.as_tensor(data["logits"][ids], device=device)
        x = torch.as_tensor(data["features"][ids], device=device)
        scores[ids] = torch.stack([gate(z, x) for gate in gates], 1).cpu().numpy()
    return scores


def _check_scores(values: np.ndarray, expected: np.ndarray) -> dict:
    sup._scores(values, len(expected))
    idx = b.order(len(expected))
    top = min(timing._overlap(values[idx, j], expected[idx, j]) for j in range(model.H))
    error = float(np.abs(values - expected).max())
    if error > student.PLAN["max_priority_atol"] or top < b.PLAN["min_top20_overlap"]:
        raise ValueError("hybrid test priorities differ from frozen reference")
    return {"max_abs": error, "min_top20_overlap": top}


def _test(args: argparse.Namespace, head: model.Model) -> tuple[np.ndarray, dict]:
    """Only enter after locking every policy. No new base-model test pass."""
    out, root = args.out, args.out_root
    spec = {"policy_sha256": file_hash(out / "policy_lock.json")}
    folder = root / PLAN["source"] / "test"
    sup._checked(folder / "manifest.json", PLAN["test_manifest_sha256"])
    data = old._read(folder, {"policy_sha256": PLAN["policy_sha256"]})
    sample = b.resampling.test_sample(root / st.FOLDER)
    for key in (*report.CONTROLS, "error", "q", "harm"):
        sup._scores(data[key], fe.N_TEST)
    e, q, harm = data["error"], data["q"], data["harm"]
    if not np.allclose(data["conditional"], e * q - (1 - e) * harm, rtol=0, atol=1e-6):
        raise ValueError("inconsistent conditional gain")
    expected = model.predict((data["lite"], data["conditional"], q), head.params)
    idx = b.order(len(expected))
    parity = fit.check_cpu(
        head,
        data["logits"][idx],
        data["features"][idx],
        expected[idx],
    )
    target = out / "test"
    if not target.exists():
        if args.replay:
            raise ValueError("missing frozen hybrid test priorities")
        values = _score_device(head, data) if args.live else expected
        checks = {"cpu_gate": parity, "priority": _check_scores(values, expected)}
        old._save(target, spec, checks, {"hybrid": values})
    cached = old._read(target, spec)["hybrid"]
    _check_scores(cached, expected)
    scores = {"hybrid": cached, **{t: data[t] for t in report.CONTROLS}}
    return sample.correct, scores


def _lock(
    args: argparse.Namespace, dev: fit.Development, entries: dict, design: dict
) -> tuple[list[dict], dict]:
    out = args.out
    hardware = None
    if args.live:
        hardware = (
            json.loads((out / "run.json").read_text())["hardware"]
            if args.replay
            else timing._hardware()
        )
        if hardware["gpu"] != dev.gpu:
            raise ValueError(f"expected {dev.gpu} for live timing")
    run = {
        "fit": file_hash(out / "fit/manifest.json"),
        "source": PLAN["policy_sha256"],
        "design": design,
        "pricing": report.LIVE if args.live else report.PROXY,
        "anchor_ms": dev.anchor,
        "hardware": hardware,
        "code": {
            Path(p).name: file_hash(Path(p))
            for p in (
                __file__,
                report.__file__,
                live.__file__,
                report.oracle.__file__,
                timing.__file__,
                b.__file__,
            )
        },
    }
    b.lock(out / "run.json", run)
    if args.live:
        rows, curves, hashes = live.measure(args, dev, entries, run)
    else:
        rows = [r for h in st.HF for r in report.choices(dev, h)]
        curves = {h: report.prices(dev, h) for h in st.HF}
        hashes = {}
    lock = {
        "run": file_hash(out / "run.json"),
        "fit": run["fit"],
        "raw": hashes,
        "policies": rows,
    }
    b.lock(out / "policy_lock.json", lock)
    st.write_csv(out / "policies.csv", rows)
    return rows, curves


def _development(out: Path, dev: fit.Development, policies: list[dict]) -> None:
    baseline = 100 * dev.correct[:, 0].mean()
    rows = []
    for rule in report.base.RULES:
        for m in b.BUDGETS:
            group = [r for r in policies if r["rule"] == rule and r["budget_lf"] == m]
            if tuple(r["hf"] for r in group) != st.HF:
                raise ValueError("missing development quota")
            row = {"rule": rule, "budget_lf": m, "pricing": group[0]["pricing"]}
            for t in report.NAMES:
                calls = [r["k_" + t] for r in group]
                gain = [r[f"oof_{t}_pp"] for r in group]
                row[t + "_calls_pct"] = st.WEIGHTS @ calls
                row[t + "_accuracy_pct"] = baseline + st.WEIGHTS @ gain
            rows.append(row)
    st.write_csv(out / "development.csv", rows)


@torch.inference_mode()
def _run(args: argparse.Namespace, entries: dict, design: dict) -> None:
    out, root = args.out, args.out_root
    locked = (out / "policy_lock.json").is_file()
    if (args.replay or (out / "test").exists()) and not locked:
        raise ValueError("missing hybrid policy lock")
    if (locked or any((out / "raw").glob("*.json"))) and not (
        out / "run.json"
    ).exists():
        raise ValueError("missing hybrid run manifest")
    dev = fit.prepare(root, out, args.replay, args.fit_from)
    policies, curves = _lock(args, dev, entries, design)
    if args.smoke:
        print("[hybrid] development smoke complete", out, flush=True)
        return
    _development(out, dev, policies)
    print("[hybrid] all weights and policies locked", out, flush=True)
    if args.freeze_only:
        return
    correct, scores = _test(args, dev.hybrid)
    detail, pooled = report.compare(correct, scores, policies, curves)
    checked = report.verify_controls(root, detail)
    report.publish(out, detail, pooled, checked)
    plots.draw(out)
    print("[hybrid] complete", out / "summary.md", flush=True)


def main() -> None:
    """Run the archive analysis, a separate live benchmark or a locked replay."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-root", type=Path, default=Path("runs"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--fit-from", type=Path, help="Reuse a locked Hybrid fit")
    parser.add_argument("--live", action="store_true", help="Use the A100 timing study")
    parser.add_argument("--smoke", action="store_true", help="Two-partner live check")
    parser.add_argument("--imagenet-dir", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--replay", action="store_true", help="Require a completed run")
    mode.add_argument("--freeze-only", action="store_true", help="Stop before test")
    mode.add_argument("--check", action="store_true", help="Live GPU preflight only")
    args = parser.parse_args()
    if args.workers < 0:
        parser.error("workers must be nonnegative")
    args.live = args.live or args.smoke or args.check
    suffix = "_smoke" if args.smoke else "_live" if args.live else ""
    root = args.out_root
    args.out = args.out or root / (FOLDER + suffix)
    out = args.out.resolve()
    if out == root.resolve() or any(
        out.is_relative_to((root / name).resolve())
        for name in (PLAN["source"], st.FOLDER, sup.PLAN["source"], sup.FOLDER)
    ):
        parser.error("use a separate FE-Hybrid output directory")
    if out.is_dir() and any(out.iterdir()):
        if not (out / ".hybrid").exists():
            parser.error("use an empty directory or a previous FE-Hybrid run")
        if (
            args.fit_from
            and (out / "fit").exists()
            and file_hash(out / "fit/data.npz")
            != file_hash(args.fit_from / "fit/data.npz")
        ):
            parser.error("the requested fit differs from the saved fit")
    design = timing._design(args.smoke)
    with heads.exact():
        entries = {}
        if args.live and not args.replay:
            entries = timing._preflight(args, design)
            run = sup._checked(root / PLAN["source"] / "run.json", PLAN["run_sha256"])
            if timing._hardware()["gpu"] != run["hardware"]["gpu"]:
                parser.error("use the original GPU type")
        if args.check:
            sup._checked(
                root / PLAN["source"] / "policy_lock.json", PLAN["policy_sha256"]
            )
            print("[hybrid] preflight complete", flush=True)
            return
        if args.replay and not (out / "policy_lock.json").is_file():
            parser.error("no locked FE-Hybrid run in the requested directory")
        out.mkdir(exist_ok=True, parents=True)
        with (out / ".hybrid").open("a") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            _run(args, entries, design)


if __name__ == "__main__":
    main()
