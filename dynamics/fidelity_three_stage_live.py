"""Time ResNet-18 → ResNet-34 → HF, FE-Lite and FE-Rescue with fresh caps."""

from __future__ import annotations

import argparse
import fcntl
import json
import tempfile
from pathlib import Path

import numpy as np
import torch

from dynamics import fidelity_estimation as fe
from dynamics import fidelity_study as st
from dynamics import fidelity_three_stage as offline
from dynamics import fidelity_three_stage_benchmark as bench
from dynamics import fidelity_three_stage_budget as budget
from dynamics import fidelity_three_stage_model as model
from dynamics import fidelity_three_stage_policy as policy
from dynamics import fidelity_three_stage_results as results
from dynamics import fidelity_time_budget as b
from dynamics import fidelity_timing as timing
from dynamics import heads, zoo
from dynamics.zoo_list import file_hash

FOLDER = "fidelity_three_stage_live"


def _design(smoke: bool, exhaustive: bool) -> dict:
    design = timing._design(smoke)
    if not smoke:
        design["partners"] = list(model.HF)
    design["exhaustive"] = exhaustive
    design["mode"] = "smoke" if smoke else "exhaustive" if exhaustive else "screened"
    return design


def _test(args: argparse.Namespace, params: dict, rows: list[dict]) -> policy.Sample:
    """Use the original paired decisions after every block and policy is locked."""
    results.grid(rows)
    out, root = args.out, args.out_root
    key = {"policy_sha256": file_hash(out / "policy_lock.json")}
    folder = root / model.PLAN["source"] / "test"
    offline.sup._checked(folder / "manifest.json", model.PLAN["test_manifest_sha256"])
    data = offline.old._read(folder, {"policy_sha256": model.PLAN["policy_sha256"]})
    controls = {t: offline.sup._scores(data[t], fe.N_TEST) for t in budget.DIRECT}
    priority = controls["lite"][:, model.M]
    order = b.order(fe.N_TEST).reshape(-1, b.BATCH)
    k = max(
        (r[t + "_m"] for t in ("cascade", "both") for r in rows if r[t + "_h"] > 0),
        default=0,
    )
    mask = np.zeros(fe.N_TEST, dtype=bool)
    mask[policy.rank(priority, order)[:, :k]] = True
    test = b.resampling.test_sample(root / st.FOLDER)
    mf = offline._middle(root, "test", test)
    target = out / "test"
    if not target.exists():
        if args.replay:
            raise ValueError("missing locked test scores")
        second, checks = offline._second(params, data, mf, mask)
        offline._save(target, key, {**second, "paid_union": mask}, checks)
    saved = offline._read(target, key)
    if not np.array_equal(mask, saved["paid_union"]):
        raise ValueError("changed union of test purchases")
    return policy.sample(test.correct, controls, saved)


def _metadata(out: Path, design: dict, hardware: dict) -> dict:
    modules = (
        __file__,
        bench.__file__,
        budget.__file__,
        results.__file__,
        offline.__file__,
        model.__file__,
        policy.__file__,
        results.base.__file__,
        results.base.oracle.__file__,
        offline.student.__file__,
        timing.__file__,
        b.__file__,
        heads.__file__,
        zoo.__file__,
        offline.sup.__file__,
        b.resampling.__file__,
    )
    return {
        "code": {Path(f).name: file_hash(Path(f)) for f in modules},
        "fit": file_hash(out / "fit/manifest.json"),
        "design": design,
        "plan": budget.PLAN,
        "routing": model.PLAN,
        "timing": b.PLAN,
        "hardware": hardware,
    }


def _reference(
    args: argparse.Namespace, design: dict, inputs: tuple, locked: bool
) -> tuple:
    out = args.out
    path = out / "run.json"
    params, entries = inputs
    raw = out / "raw"
    if not path.exists() and (locked or raw.exists()):
        raise ValueError("missing run manifest for saved measurements")
    run = json.loads(path.read_text()) if path.exists() else {}
    hardware = run["hardware"] if args.replay else timing._hardware()
    spec = _metadata(out, design, hardware)
    if run and any(run.get(k) != v for k, v in spec.items()):
        raise ValueError("different code, fit, design or hardware. Use fresh output")
    state = None if locked else bench.setup(args, entries, design, params)
    if run:
        anchor = run["anchor"]
    elif state is not None:
        anchor = state.anchor
    else:
        raise ValueError("missing initial LF timings")
    if len(anchor) != design["anchor"]:
        raise ValueError("incomplete LF anchor")
    ref = b.p90(anchor)
    b.lock(path, {**spec, "anchor": anchor, "anchor_ms": ref})
    print(
        f"[three-stage] {design['mode']} search, common LF p90 {ref:.3f} ms", flush=True
    )
    return state, ref, file_hash(path)


def _search(dev: policy.Sample, proxy: dict, design: dict) -> dict:
    searches = {h: budget.prepare(dev, proxy, h, design) for h in design["partners"]}
    counts = [len(s.operations) for s in searches.values()]
    print(
        f"[three-stage] {len(counts)} partners, {sum(counts):,} calibration paths "
        f"({min(counts)}–{max(counts)} per partner), "
        f"{sum(counts) * design['calibration']:,} timed batches before audit",
        flush=True,
    )
    return searches


def _run(args: argparse.Namespace, entries: dict, design: dict) -> None:
    out = args.out
    lock = out / "policy_lock.json"
    locked = lock.is_file()
    if not locked and (args.replay or (out / "test").exists()):
        raise ValueError("missing policy lock")
    dev, proxy, params = offline._development(
        args.out_root, out, locked or (out / "run.json").exists()
    )
    searches = _search(dev, proxy, design)
    state, anchor, digest = _reference(args, design, (params, entries), locked)
    policies, latency = [], []
    curves, hashes = {}, {}
    for i, (hf, search) in enumerate(searches.items(), 1):
        print(f"[three-stage] {i}/{len(searches)} {hf}", flush=True)
        session = bench.Session(out / "raw" / hf, digest, design, state, hf)
        rows, curves[hf], hashes[hf], table = bench.measure(session, search, anchor)
        policies.extend(rows)
        latency.extend(table)
        del session
    b.lock(
        lock,
        {
            "run": digest,
            "fit": file_hash(out / "fit/manifest.json"),
            "plan": model.PLAN,
            "policies": policies,
            "raw": hashes,
        },
    )
    st.write_csv(out / "policies.csv", policies)
    st.write_csv(out / "latency.csv", latency)
    if design["smoke"]:
        print("[three-stage] development smoke complete", out, flush=True)
        return
    print("[three-stage] all 174 policies locked before test replay", flush=True)
    test = _test(args, params, policies)
    detail, pooled = results.compare(test, policies, curves)
    results.publish(out, detail, pooled, design["mode"])
    from dynamics import plot_fidelity_three_stage_live as plots

    plots.draw(out)
    print("[three-stage] complete", out / "summary.md", flush=True)


def _destination(args: argparse.Namespace) -> Path:
    root = args.out_root
    name = FOLDER
    if args.exhaustive:
        name += "_exhaustive"
    elif args.smoke:
        name = "fidelity_three_stage_smoke"
    out = (args.out or root / name).resolve()
    sources = (
        st.FOLDER,
        offline.sup.FOLDER,
        offline.sup.PLAN["source"],
        model.PLAN["source"],
        offline.FOLDER,
    )
    if out == root.resolve() or any(
        out.is_relative_to((root / k).resolve()) for k in sources
    ):
        raise ValueError("use a separate output directory")
    if (
        out.exists()
        and any(out.iterdir())
        and not (out / ".three_stage_live").is_file()
    ):
        raise ValueError("use an empty directory or a previous live run")
    if args.replay and not (out / "policy_lock.json").exists():
        raise ValueError("replay needs an existing policy lock")
    return out


@torch.inference_mode()
def main() -> None:
    """Run preflight, development smoke, full GPU measurement or CPU replay."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-root", type=Path, default=Path("runs"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--imagenet-dir", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--exhaustive",
        action="store_true",
        help="Time all count pairs in a separate run (much longer)",
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="GPU and archive preflight")
    mode.add_argument(
        "--plan", action="store_true", help="CPU development schedule only"
    )
    mode.add_argument(
        "--smoke", action="store_true", help="Two partners, no test access"
    )
    mode.add_argument("--live", action="store_true", help="All 29 HF models on GPU")
    mode.add_argument("--replay", action="store_true", help="Rebuild tables on CPU")
    args = parser.parse_args()
    if args.workers < 0 or (args.smoke and args.exhaustive):
        parser.error("need nonnegative workers and a fixed smoke grid")
    design = _design(args.smoke, args.exhaustive)
    with heads.exact():
        entries = {}
        if not (args.replay or args.plan):
            check = {**design, "partners": [model.MF, *design["partners"]]}
            entries = timing._preflight(args, check)
            source = args.out_root / model.PLAN["source"]
            run = offline.sup._checked(source / "run.json", model.PLAN["run_sha256"])
            if timing._hardware()["gpu"] != run["hardware"]["gpu"]:
                parser.error(f"requires {run['hardware']['gpu']}")
        if args.check or args.plan:
            if args.check:
                _, dev, _ = timing.pilot.panel_sets(args.imagenet_dir)
                panel = args.out_root / st.FOLDER
                if dev.ids != timing.panel._saved_cases(panel, "development").ids:
                    raise ValueError("development images changed")
            with tempfile.TemporaryDirectory() as folder:
                sample, proxy, _ = offline._development(
                    args.out_root, Path(folder), False
                )
                _search(sample, proxy, design)
            print("[three-stage] preflight complete", flush=True)
            return
        args.out = _destination(args)
        args.out.mkdir(parents=True, exist_ok=True)
        with (args.out / ".three_stage_live").open("a") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            _run(args, entries, design)


if __name__ == "__main__":
    main()
