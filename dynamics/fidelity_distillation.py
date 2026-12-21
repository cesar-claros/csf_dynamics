"""Distill FE-23 and compare four gates at equal GPU latency on A16.

See FIDELITY_DISTILLATION.md. Run once on an exclusive GPU, then replay on CPU.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import shutil
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from dynamics import fidelity_distill_report as report
from dynamics import fidelity_estimation as fe
from dynamics import fidelity_panel as panel
from dynamics import fidelity_pilot as pilot
from dynamics import fidelity_student as student
from dynamics import fidelity_study as st
from dynamics import fidelity_time_budget as b
from dynamics import fidelity_timing as timing
from dynamics import heads, zoo, zoo_list

NAME = student.NAME
hash_file = zoo_list.file_hash


def _teacher(source: Path, out: Path, replay: bool) -> tuple[dict, str]:
    """Prefer the original verified fit, otherwise reconstruct on development."""
    previous = source.parent / "fidelity_timing" / "fit" / "frozen"
    if not replay and not (out / "fit").exists() and previous.is_dir():
        with tempfile.TemporaryDirectory(dir=out) as tmp:
            stage = Path(tmp) / "fit"
            shutil.copytree(previous, stage / "frozen")
            timing._fit(source, Path(tmp), True)
            stage.rename(out / "fit")
        print("[distill] reused original timing fit", flush=True)
    return timing._fit(source, out, replay)


def _extract(
    args: argparse.Namespace,
    entry: dict,
    sample: st.Sample,
    model: student.Student | None = None,
) -> tuple[np.ndarray, dict]:
    """Collect development inputs or test priorities in verified archive order."""
    split = "development" if model is None else "test"
    source = args.out_root / st.FOLDER
    _, dev, test = pilot.panel_sets(args.imagenet_dir)
    cases = dev if model is None else test
    if cases.ids != panel._saved_cases(source, split).ids or not np.array_equal(
        cases.labels, sample.labels
    ):
        raise ValueError(f"{split} image order differs from panel")
    with np.load(source / split / f"{pilot.LF}.npz", allow_pickle=False) as z:
        archived = z["prediction"]
    low, transform = zoo.load_model(entry)
    lf = timing._resnet18(low.to(timing.DEVICE).eval())
    gates = (
        []
        if model is None
        else [student.Gate(model, j, timing.DEVICE) for j in range(len(st.HF))]
    )
    print(f"[distill] extracting LF {split} on {len(cases.ids)} images", flush=True)
    indices = b.order(len(cases.ids)).reshape(-1, b.BATCH)
    data = Subset(cases.dataset(transform), indices.ravel().tolist())
    loader = DataLoader(data, batch_size=b.BATCH, num_workers=args.workers)
    width = len(gates) if gates else student.FEATURES + student.SUMMARIES
    result = np.empty((len(cases.ids), width), dtype=np.float32)
    prediction = np.empty_like(archived)
    msr = np.empty(len(cases.ids))
    for idx, (images, labels) in zip(indices, loader, strict=True):
        if not np.array_equal(labels.numpy(), sample.labels[idx]):
            raise ValueError(f"misaligned {split} loader")
        z, x = lf(images.to(timing.DEVICE))
        prediction[idx] = z.argmax(1).cpu().numpy()
        msr[idx] = z.softmax(1).amax(1).cpu().numpy()
        # Test uses exactly the same FP32 one-head operation as the timed route.
        values = (
            torch.stack([gate(z, x) for gate in gates], 1)
            if gates
            else student.inputs(z, x)
        )
        result[idx] = values.cpu().numpy()
    checks = {
        "n": len(result),
        "lf_mismatches": int(np.sum(prediction != archived)),
        "max_msr_error": float(np.max(np.abs(msr - sample.scores[:, 0]))),
    }
    if (
        not np.isfinite(result).all()
        or not np.isfinite(msr).all()
        or checks["lf_mismatches"] > len(result) * student.PLAN["max_lf_disagreement"]
        or checks["max_msr_error"] > student.PLAN["max_msr_error"]
    ):
        raise ValueError(f"LF parity failed on {split} {checks}")
    print(f"[distill] {split} parity {checks}", flush=True)
    return result, checks


def _save(folder: Path, spec: dict, checks: dict, arrays: dict) -> None:
    """Publish arrays and provenance together so an interrupted fit can restart."""
    with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
        stage = Path(tmp) / "stage"
        stage.mkdir()
        path = stage / "data.npz"
        np.savez_compressed(path, hf=np.array(st.HF), **arrays)
        b.lock(
            stage / "manifest.json",
            {"spec": spec, "checks": checks, "sha256": hash_file(path)},
        )
        stage.rename(folder)


def _read(folder: Path, spec: dict) -> dict:
    info = json.loads((folder / "manifest.json").read_text())
    path = folder / "data.npz"
    if info["spec"] != spec or info["sha256"] != hash_file(path):
        raise ValueError(f"changed inputs or data in {folder}")
    with np.load(path, allow_pickle=False) as z:
        if z["hf"].tolist() != list(st.HF):
            raise ValueError("changed HF head order")
        return dict(z)


@dataclass
class Fit:
    """Training state needed for measurement and quota selection."""

    teacher: dict
    model: student.Student
    dev: st.Sample
    scores: report.Scores

    @property
    def development(self) -> tuple[report.Scores, np.ndarray]:
        """Return aligned OOF priorities and correctness for quota selection."""
        return self.scores, self.dev.correct


def _fit(
    args: argparse.Namespace, out: Path, spec: dict, teacher: dict, entries: dict
) -> Fit:
    dev, fold = fe.pilot._development(args.out_root / st.FOLDER)
    with np.load(out / "fit" / "frozen" / "validation.npz", allow_pickle=False) as z:
        targets = z["priority"]
    folder = out / "student"
    if not folder.exists():
        if args.replay or (out / "run.json").exists():
            raise ValueError("missing frozen student")
        x, checks = _extract(args, entries[pilot.LF], dev)
        print("[distill] cross-fitting student and inner FE-23 teachers", flush=True)
        model, oof = student.distill(x, dev, fold, targets[:, :, fe.FE])
        _save(
            folder,
            spec,
            checks,
            {"knots": model.knots, "coef": model.coef, "bias": model.bias, "oof": oof},
        )
    data = _read(folder, spec)
    model = student.Student(data["knots"], data["coef"], data["bias"])
    scores = report.priorities(targets, data["oof"])
    st.write_csv(
        out / "imitation_oof.csv",
        report.diagnostics(dev, scores, report._curves(dev, scores)),
    )
    return Fit(teacher, model, dev, scores)


def _verify_student(setup: timing.Setup, model: student.Student) -> dict:
    """Compare the deployed head with the CPU validation implementation."""
    pairs = [setup.lf(images) for images in setup.images[:3]]
    x = torch.cat([student.inputs(z, f) for z, f in pairs]).cpu().numpy()
    expected = model.predict(x)
    overlap = {}
    for j, h in enumerate(st.HF):
        gate = student.Gate(model, j, timing.DEVICE)
        value = torch.cat([gate(z, f) for z, f in pairs]).cpu().numpy()
        if not np.isfinite(value).all() or not np.allclose(
            expected[:, j],
            value,
            atol=student.PLAN["max_priority_atol"],
            rtol=student.PLAN["max_priority_rtol"],
        ):
            raise ValueError(f"{h} student prediction parity failed")
        overlap[h] = timing._overlap(expected[:, j], value)
    if min(overlap.values()) < b.PLAN["min_top20_overlap"]:
        raise ValueError(f"student route parity failed {overlap}")
    return overlap


def _operations(design: dict) -> list[str]:
    return [
        *timing._operations(design),
        f"gate:{NAME}",
        f"prefix:{NAME}",
        *(b.key(NAME, k) for k in design["ks"]),
    ]


def _block(setup: timing.Setup, entry: dict, fit: Fit, run: dict) -> dict:
    h = entry["id"]
    j = st.HF.index(h)
    design = run["spec"]["design"]
    offset = design["calibration"]
    seed = b.SEED + 2 * j
    high, _ = zoo.load_model(entry)
    gates = {**setup.gates(h), NAME: student.Gate(fit.model, j, timing.DEVICE)}
    pair = timing.Cascade(setup.lf, high.to(timing.DEVICE).eval(), gates, setup.bank)
    pred = torch.cat([pair.run("HF", x) for x in setup.images[:3]])
    mismatch = timing._check_predictions(setup.source, h, pred)
    torch.cuda.reset_peak_memory_stats(timing.DEVICE)
    times = timing._measure(
        pair, setup.images[:offset], _operations(design), design["warmups"], seed
    )
    choices = report.decisions(h, fit.development, times, run["anchor"])
    audit = timing._measure(
        pair,
        setup.images[offset:],
        timing._audit_ops(choices),
        design["warmups"],
        seed + 1,
    )
    return {
        "hf": h,
        "calibration": times,
        "audit": audit,
        "choices": choices,
        "hf_mismatches": mismatch,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(timing.DEVICE),
    }


def _verify_block(raw: dict, run: dict, fit: Fit, h: str) -> None:
    design = run["spec"]["design"]
    expected = report.decisions(h, fit.development, raw["calibration"], run["anchor"])
    if raw["hf"] != h or raw["choices"] != expected:
        raise ValueError(f"changed decisions for {h}")
    # JSON lock files sort keys. Restore the column order used by fresh runs.
    raw["choices"] = expected
    for stage, names in (
        ("calibration", _operations(design)),
        ("audit", timing._audit_ops(expected)),
    ):
        if set(raw[stage]) != set(names):
            raise ValueError(f"incomplete {stage} for {h}")
        for values in raw[stage].values():
            if len(values) != design[stage]:
                raise ValueError(f"wrong repeat count for {h}")
            b.p90(values)


def _resume(out: Path, spec: dict, fit: Fit) -> tuple[dict, dict]:
    path = out / "run.json"
    if not path.exists():
        if any((out / "raw").glob("*.json")):
            raise ValueError("missing timing manifest")
        return {}, {}
    run = json.loads(path.read_text())
    if run["spec"] != spec or len(run["anchor"]) != spec["design"]["anchor"]:
        raise ValueError("changed code, fit, hardware or protocol. Use a new --out")
    b.p90(run["anchor"])
    digest = hash_file(path)
    records = {}
    for h in spec["design"]["partners"]:
        raw = out / "raw" / f"{h}.json"
        if raw.exists():
            block = json.loads(raw.read_text())
            if block["run_sha256"] != digest:
                raise ValueError(f"unmatched timing run for {h}")
            _verify_block(block, run, fit, h)
            records[h] = block
    return run, records


def _benchmark(
    args: argparse.Namespace, out: Path, spec: dict, entries: dict, fit: Fit
) -> dict:
    run, records = _resume(out, spec, fit)
    design = spec["design"]
    partners = design["partners"]
    missing = [h for h in partners if h not in records]
    if not missing:
        return records
    if args.replay or (out / "policy_lock.json").exists():
        raise ValueError(f"incomplete timing run, missing {missing}")
    setup = timing._prepare(args, design, entries, fit.teacher)
    parity = setup.verify(fit.dev)
    parity["student"] = _verify_student(setup, fit.model)
    anchor = timing._anchor(setup, design)
    if not run:
        run = {"spec": spec, "parity": parity, "anchor": anchor}
        b.lock(out / "run.json", run)
    print(
        f"[distill] min student overlap {min(parity['student'].values()):.3f}, "
        f"LF p90 {b.p90(run['anchor']):.3f} ms, current {b.p90(anchor):.3f} ms",
        flush=True,
    )
    for h in missing:
        print(f"[distill] {len(records) + 1}/{len(partners)} {h}", flush=True)
        start = time.monotonic()
        raw = _block(setup, entries[h], fit, run)
        raw.update(
            seconds=time.monotonic() - start,
            run_sha256=hash_file(out / "run.json"),
            session_lf_p90_ms=b.p90(anchor),
        )
        _verify_block(raw, run, fit, h)
        b.lock(out / "raw" / f"{h}.json", raw)
        records[h] = raw
        print(f"[distill] saved {h} in {raw['seconds']:.1f}s", flush=True)
    return {h: records[h] for h in partners}


def _spec(design: dict, digest: str, hardware: dict) -> dict:
    modules = [
        __file__,
        student.__file__,
        report.__file__,
        timing.__file__,
        b.__file__,
        timing.live.__file__,
        timing.live.scores.__file__,
        zoo_list.__file__,
        fe.__file__,
        b.resampling.__file__,
        pilot.__file__,
        panel.__file__,
        heads.__file__,
        zoo.__file__,
        timing.paper_api.__file__,
    ]
    return {
        "design": design,
        "plan": student.PLAN,
        "timing": b.PLAN,
        "fit_sha256": digest,
        "hardware": hardware,
        "code": {Path(p).name: hash_file(Path(p)) for p in modules},
    }


@torch.inference_mode()
def _run(args: argparse.Namespace, out: Path, design: dict, entries: dict) -> None:
    source = args.out_root / st.FOLDER
    lock = out / "policy_lock.json"
    if (args.replay or (out / "test").exists()) and not lock.is_file():
        raise ValueError("missing development policy lock")
    teacher, digest = _teacher(source, out, args.replay)
    hardware = (
        json.loads((out / "run.json").read_text())["spec"]["hardware"]
        if args.replay
        else timing._hardware()
    )
    spec = _spec(design, digest, hardware)
    fit = _fit(args, out, spec, teacher, entries)
    run_spec = {**spec, "student_sha256": hash_file(out / "student" / "manifest.json")}
    records = _benchmark(args, out, run_spec, entries, fit)
    if list(records) != design["partners"] or (
        not args.smoke and tuple(records) != st.HF
    ):
        raise ValueError("incomplete HF panel")
    locked, overhead = report.lock_policies(out, records)
    if args.smoke:
        print("[distill] smoke complete on development only", out, flush=True)
        return
    print("[distill] policies locked, evaluating test", flush=True)
    test = b.resampling.test_sample(source)
    test_spec = {"policy_sha256": hash_file(lock)}
    folder = out / "test"
    if not folder.exists():
        if args.replay:
            raise ValueError("missing test priorities, resume the GPU run")
        priorities, checks = _extract(args, entries[pilot.LF], test, fit.model)
        _save(folder, test_spec, checks, {"priority": priorities})
    lite = _read(folder, test_spec)["priority"]
    scores = report.priorities(fe.predict(teacher, test.scores), lite)
    report.evaluate(out, test, scores, locked, overhead)
    print("[distill] complete", out / "summary.md", flush=True)


def main() -> None:
    """Validate inputs, run a development smoke test, benchmark or replay."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--imagenet-dir", type=Path)
    parser.add_argument(
        "--out-root", type=Path, default=Path("runs"), help="Parent of fidelity_panel"
    )
    parser.add_argument("--out", type=Path, help="Separate destination for a new run")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Two HF models and four quotas on development only",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--check", action="store_true", help="Check CUDA, images, checkpoints and panel"
    )
    mode.add_argument(
        "--replay",
        action="store_true",
        help="Recompute reports on CPU from a complete run",
    )
    args = parser.parse_args()
    design = timing._design(args.smoke)
    folder = "fidelity_distillation_smoke" if args.smoke else "fidelity_distillation"
    out = args.out or args.out_root / folder
    if args.workers < 0:
        parser.error("--workers must be nonnegative")
    protected = {
        args.out_root.resolve() / f
        for f in (st.FOLDER, "fidelity_timing", "fidelity_timing_smoke")
    }
    if out.resolve() == args.out_root.resolve() or protected.intersection(
        (out.resolve(), *out.resolve().parents)
    ):
        parser.error("keep outputs separate from the original experiments")
    with heads.exact():
        entries = {} if args.replay else timing._preflight(args, design)
        if args.check:
            pilot.panel_sets(args.imagenet_dir)
            fe.pilot._development(args.out_root / st.FOLDER)
            if (args.out_root / "fidelity_timing" / "fit" / "frozen").is_dir():
                timing._fit(
                    args.out_root / st.FOLDER, args.out_root / "fidelity_timing", True
                )
            print("[distill] check complete", flush=True)
            return
        if args.replay and not out.is_dir():
            parser.error(f"missing results folder {out}")
        out.mkdir(parents=True, exist_ok=True)
        with (out / ".running").open("a") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            _run(args, out, design, entries)


if __name__ == "__main__":
    main()
