"""Compare distilled FE-Lite with the identical head trained on signed outcomes.

See FIDELITY_SUPERVISION.md. Original panel and distillation artifacts are read-only.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from dynamics import fidelity_distillation as old
from dynamics import fidelity_estimation as fe
from dynamics import fidelity_pilot as pilot
from dynamics import fidelity_student as student
from dynamics import fidelity_study as st
from dynamics import fidelity_supervision_report as report
from dynamics import fidelity_time_budget as b
from dynamics import fidelity_timing as timing
from dynamics import heads, zoo
from dynamics.fidelity_supervision_report import GATES, PLAN
from dynamics.zoo_list import file_hash

FOLDER = "fidelity_supervision"


@dataclass
class Archive:
    """Verified development inputs from the original distillation run."""

    dev: st.Sample
    fold: np.ndarray
    lite: student.Student
    oof: np.ndarray
    anchor: list[float]
    raw: dict
    hardware: dict


def _checked(path: Path, digest: str) -> dict:
    if file_hash(path) != digest:
        raise ValueError(f"changed original artifact {path}")
    return json.loads(path.read_text())


def _scores(a: np.ndarray, n: int) -> np.ndarray:
    if a.shape != (n, len(st.HF)) or not np.isfinite(a).all():
        raise ValueError("nonfinite or misaligned student priorities")
    return a


def _head(data: dict) -> student.Student:
    return student.Student(data["knots"], data["coef"], data["bias"])


def _archive(root: Path, design: dict) -> Archive:
    """Validate the full-run anchors, teacher, student and raw price files."""
    folder = root / PLAN["source"]
    run = _checked(folder / "run.json", PLAN["run_sha256"])
    lock = _checked(folder / "policy_lock.json", PLAN["policy_sha256"])
    spec = run["spec"].copy()
    student_hash = spec.pop("student_sha256")
    if (
        lock["run"] != PLAN["run_sha256"]
        or file_hash(folder / "student/manifest.json") != student_hash
        or spec
        != old._spec(timing._design(False), spec["fit_sha256"], spec["hardware"])
    ):
        raise ValueError("different distillation protocol, code or student")
    # The original validation file checks parity of regenerated LF inputs.
    _, digest = timing._fit(root / st.FOLDER, folder, True)
    if digest != spec["fit_sha256"]:
        raise ValueError("teacher fit differs from original run")
    dev, fold = fe.pilot._development(root / st.FOLDER)
    data = old._read(folder / "student", spec)
    raw = {}
    for h in design["partners"]:
        r = _checked(folder / "raw" / f"{h}.json", lock["raw"][h])
        if r["hf"] != h or r["run_sha256"] != lock["run"]:
            raise ValueError(f"unmatched timings for {h}")
        raw[h] = r
    return Archive(
        dev,
        fold,
        _head(data),
        _scores(data["oof"], fe.N_DEV),
        run["anchor"],
        raw,
        spec["hardware"],
    )


def train_direct(
    x: np.ndarray, correct: np.ndarray, fold: np.ndarray
) -> tuple[student.Student, np.ndarray]:
    """Fit the original student on realized HF-minus-LF correctness.

    Use packed LF inputs x, panel-order correctness and the original fold IDs.
    Return the full refit and excluded-fold priorities, rejecting invalid splits.
    No teacher predictions enter this fit.
    """
    if (
        correct.shape != (len(x), len(st.MODELS))
        or correct.dtype != np.bool_
        or fold.shape != (len(x),)
        or not np.array_equal(np.unique(fold), np.arange(fe.pilot.PLAN["folds"]))
    ):
        raise ValueError("invalid correctness matrix or development folds")
    target = correct[:, 1:].astype(np.float64) - correct[:, :1]
    oof = np.empty(target.shape, dtype=np.float32)
    for k in np.unique(fold):
        held = fold == k
        fitted = student.fit(x[~held], target[~held])
        oof[held] = fitted.predict(x[held])
    return student.fit(x, target), oof


def _check_inputs(x: np.ndarray, lite: student.Student, root: Path) -> dict:
    """Verify the LF representation by reproducing the original head on development."""
    path = root / PLAN["source"] / "fit/frozen/validation.npz"
    with np.load(path, allow_pickle=False) as z:
        reconstructed = student.fit(x, z["priority"][:, :, fe.FE])
    atol = student.PLAN["max_priority_atol"]
    rtol = student.PLAN["max_priority_rtol"]
    a, d = lite.predict(x), reconstructed.predict(x)
    if not np.allclose(
        lite.knots, reconstructed.knots, atol=atol, rtol=rtol
    ) or not np.allclose(a, d, atol=atol, rtol=rtol):
        raise ValueError(
            "regenerated LF inputs do not reproduce the frozen FE-Lite fit"
        )
    return {"max_refit_difference": float(np.max(np.abs(a - d)))}


def _fit(
    args: argparse.Namespace, out: Path, source: Archive, spec: dict, entries: dict
) -> tuple[student.Student, np.ndarray]:
    folder = out / "direct"
    if not folder.exists():
        if args.replay or (out / "run.json").exists():
            raise ValueError("missing frozen direct student")
        x, checks = old._extract(args, entries[pilot.LF], source.dev)
        checks.update(_check_inputs(x, source.lite, args.out_root))
        print(f"[supervision] LF checks {checks}", flush=True)
        direct, oof = train_direct(x, source.dev.correct, source.fold)
        # Retain the packed LF rows for subsequent development-only comparisons.
        old._save(
            folder,
            spec,
            checks,
            {
                "knots": direct.knots,
                "coef": direct.coef,
                "bias": direct.bias,
                "oof": oof,
                "inputs": x,
                "fold": source.fold,
            },
        )
    data = old._read(folder, spec)
    if not np.array_equal(data["fold"], source.fold):
        raise ValueError("stored development split changed")
    return _head(data), _scores(data["oof"], len(source.fold))


def _prepare(
    args: argparse.Namespace, entries: dict, models: tuple, design: dict
) -> tuple:
    """Stage the original audit batches without building a teacher feature bank."""
    _, dev, _ = pilot.panel_sets(args.imagenet_dir)
    panel = args.out_root / st.FOLDER
    if dev.ids != old.panel._saved_cases(panel, "development").ids:
        raise ValueError("development image order differs from panel")
    low, transform = zoo.load_model(entries[pilot.LF])
    lf = timing._resnet18(low.to(timing.DEVICE).eval())
    offset = b.PLAN["calibration_rounds"]
    images = timing._batches(dev, transform, offset + design["audit"], args.workers)
    setup = SimpleNamespace(lf=lf, images=images, source=panel)
    pred = torch.cat([lf(x)[0].argmax(1) for x in images[:3]])
    mismatch = timing._check_predictions(panel, pilot.LF, pred)
    overlap = {
        g: min(old._verify_student(setup, m).values())
        for g, m in zip(GATES, models, strict=True)
    }
    current = timing._anchor(setup, {**design, "calibration": offset})
    session = {
        "current_lf_p90_ms": b.p90(current),
        "lf_mismatches": mismatch,
        "min_top20_overlap": overlap,
    }
    print(f"[supervision] live parity and LF timing {session}", flush=True)
    return setup, session


def _block(
    setup: SimpleNamespace,
    entry: dict,
    models: tuple,
    operations: list[str],
    design: dict,
) -> dict:
    h = entry["id"]
    j = st.HF.index(h)
    high, _ = zoo.load_model(entry)
    gates = {
        g: student.Gate(m, j, timing.DEVICE) for g, m in zip(GATES, models, strict=True)
    }
    pair = timing.Cascade(setup.lf, high.to(timing.DEVICE).eval(), gates, None)
    prediction = torch.cat([pair.run("HF", x) for x in setup.images[:3]])
    mismatch = timing._check_predictions(setup.source, h, prediction)
    images = setup.images[b.PLAN["calibration_rounds"] :]
    times = timing._measure(
        pair, images, operations, design["warmups"], b.SEED + 1000 + j
    )
    return {"hf": h, "hf_mismatches": mismatch, "audit": times}


def _verify_block(
    raw: dict, h: str, digest: str, operations: list[str], repeats: int
) -> None:
    if (
        raw["hf"] != h
        or raw["run_sha256"] != digest
        or set(raw["audit"]) != set(operations)
    ):
        raise ValueError(f"incomplete or unmatched timing block for {h}")
    for values in raw["audit"].values():
        if len(values) != repeats:
            raise ValueError(f"invalid audit length for {h}")
        b.p90(values)


def _benchmark(
    args: argparse.Namespace, out: Path, entries: dict, models: tuple, run: dict
) -> dict:
    digest = file_hash(out / "run.json")
    design = run["spec"]["design"]
    setup = None
    session = {}
    records: dict[str, dict] = {}
    for h in design["partners"]:
        ops = report.operations(run["choices"][h])
        path = out / "raw" / f"{h}.json"
        if path.is_file():
            raw = json.loads(path.read_text())
        else:
            if args.replay or (out / "policy_lock.json").exists():
                raise ValueError(f"missing locked audit block for {h}")
            if setup is None:
                setup, session = _prepare(args, entries, models, design)
            start = time.monotonic()
            print(
                f"[supervision] {len(records) + 1}/{len(design['partners'])} "
                f"{h}, {len(ops)} operations",
                flush=True,
            )
            raw = _block(setup, entries[h], models, ops, design)
            raw.update(
                session=session, run_sha256=digest, seconds=time.monotonic() - start
            )
        _verify_block(raw, h, digest, ops, design["audit"])
        b.lock(path, raw)
        records[h] = raw
    return records


def _lock(out: Path, run: dict, records: dict) -> tuple[list[dict], list[dict]]:
    policies: list[dict] = []
    costs: list[dict] = []
    rows = []
    for h, raw in records.items():
        times = raw["audit"]
        policies.extend(report.audit(run["choices"][h], times))
        costs.extend(report.overhead(h, times))
        for op, samples in sorted(times.items()):
            rows.append(
                {
                    "hf": h,
                    "operation": op,
                    "n": len(samples),
                    "p50_ms": np.median(samples),
                    "p90_ms": b.p90(samples),
                }
            )
    b.lock(
        out / "policy_lock.json",
        {
            "run": file_hash(out / "run.json"),
            "raw": {h: file_hash(out / "raw" / f"{h}.json") for h in records},
            "policies": policies,
        },
    )
    for name, table in (("policies", policies), ("overhead", costs), ("latency", rows)):
        st.write_csv(out / f"{name}.csv", table)
    return policies, costs


def _test(
    args: argparse.Namespace, out: Path, entries: dict, direct: student.Student
) -> tuple[st.Sample, report.Scores]:
    digest = file_hash(out / "policy_lock.json")
    folder = args.out_root / PLAN["source"] / "test"
    _checked(folder / "manifest.json", PLAN["test_manifest_sha256"])
    lite = old._read(folder, {"policy_sha256": PLAN["policy_sha256"]})
    sample = b.resampling.test_sample(args.out_root / st.FOLDER)
    spec = {"policy_sha256": digest}
    folder = out / "test"
    if not folder.exists():
        if args.replay:
            raise ValueError("missing test scores, resume the GPU run")
        values, checks = old._extract(args, entries[pilot.LF], sample, direct)
        old._save(folder, spec, checks, {"priority": values})
    saved = old._read(folder, spec)
    return sample, (
        _scores(lite["priority"], fe.N_TEST),
        _scores(saved["priority"], fe.N_TEST),
    )


@torch.inference_mode()
def _run(
    args: argparse.Namespace, out: Path, design: dict, entries: dict, source: Archive
) -> None:
    if (args.replay or (out / "test").exists()) and not (
        out / "policy_lock.json"
    ).exists():
        raise ValueError("missing policy lock")
    hardware = (
        json.loads((out / "run.json").read_text())["spec"]["hardware"]
        if args.replay
        else timing._hardware()
    )
    spec = {
        "design": design,
        "plan": PLAN,
        "hardware": hardware,
        "code": {Path(p).name: file_hash(Path(p)) for p in (__file__, report.__file__)},
    }
    direct, oof = _fit(args, out, source, spec, entries)
    choices = {
        h: report.choices(
            source.raw[h], source.anchor, (source.oof, oof), source.dev.correct
        )
        for h in design["partners"]
    }
    run = {
        "spec": spec,
        "anchor_ms": b.p90(source.anchor),
        "fit": file_hash(out / "direct/manifest.json"),
        "choices": choices,
    }
    b.lock(out / "run.json", run)
    print(
        f"[supervision] choices frozen at archived LF p90 {run['anchor_ms']:.4f} ms",
        flush=True,
    )
    records = _benchmark(args, out, entries, (source.lite, direct), run)
    policies, costs = _lock(out, run, records)
    if args.smoke:
        print("[supervision] smoke complete on development only", out, flush=True)
        return
    if tuple(records) != st.HF:
        raise ValueError("incomplete supervision panel")
    print("[supervision] audit locked, evaluating test", flush=True)
    test, scores = _test(args, out, entries, direct)
    report.evaluate(out, test, scores, policies, costs)
    print("[supervision] complete", out / "summary.md", flush=True)


def main() -> None:
    """Check inputs, audit live heads or replay the completed experiment on CPU."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-root", type=Path, default=Path("runs"), help="Parent of both source runs"
    )
    parser.add_argument("--out", type=Path, help="Separate destination for a new run")
    parser.add_argument("--imagenet-dir", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--smoke", action="store_true", help="Two HF partners, development only"
    )
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--check", action="store_true", help="Validate GPU and source files only"
    )
    modes.add_argument(
        "--replay", action="store_true", help="CPU replay of a completed experiment"
    )
    args = parser.parse_args()
    out = args.out or args.out_root / (FOLDER + "_smoke" if args.smoke else FOLDER)
    if args.workers < 0:
        parser.error("--workers must be nonnegative")
    if out.resolve() == args.out_root.resolve() or any(
        (args.out_root / name).resolve() in (out.resolve(), *out.resolve().parents)
        for name in (
            st.FOLDER,
            PLAN["source"],
            PLAN["source"] + "_smoke",
            "fidelity_timing",
        )
    ):
        parser.error("keep the ablation outputs separate from prior experiments")
    design = timing._design(args.smoke)
    # Both modes use the full 100-point price curves, never the smoke estimates.
    design["ks"] = list(range(1, b.BATCH + 1))
    design["calibration"] = b.PLAN["calibration_rounds"]
    with heads.exact():
        source = _archive(args.out_root, design)
        entries = {}
        if not args.replay:
            entries = timing._preflight(args, design)
            if timing._hardware()["gpu"] != source.hardware["gpu"]:
                parser.error(
                    f"shared timings require the original GPU {source.hardware['gpu']}"
                )
            if not args.smoke:
                for name in ("manifest.json", "data.npz"):
                    path = args.out_root / PLAN["source"] / "test" / name
                    if not path.is_file():
                        raise FileNotFoundError(path)
        if args.check:
            pilot.panel_sets(args.imagenet_dir)
            print("[supervision] check complete", flush=True)
            return
        if args.replay and not (out / "run.json").is_file():
            parser.error(f"missing result manifest in {out}")
        out.mkdir(exist_ok=True, parents=True)
        with (out / ".running").open("a") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            _run(args, out, design, entries, source)


if __name__ == "__main__":
    main()
