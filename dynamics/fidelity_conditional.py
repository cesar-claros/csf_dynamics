"""Fit direct conditional FE heads, measure equal-latency cascades and compare.

See FIDELITY_CONDITIONAL.md. Only the development fit and replay can run on CPU.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from dynamics import fidelity_conditional_fit as train
from dynamics import fidelity_conditional_model as model
from dynamics import fidelity_conditional_report as report
from dynamics import fidelity_distillation as old
from dynamics import fidelity_estimation as fe
from dynamics import fidelity_panel as panel
from dynamics import fidelity_pilot as pilot
from dynamics import fidelity_rescue as rescue
from dynamics import fidelity_student as student
from dynamics import fidelity_study as st
from dynamics import fidelity_supervision as sup
from dynamics import fidelity_time_budget as b
from dynamics import fidelity_timing as timing
from dynamics import heads, zoo
from dynamics import plot_fidelity_conditional as plots
from dynamics.fidelity_conditional_fit import NAMES, Fit
from dynamics.zoo_list import file_hash

FOLDER = "fidelity_conditional"


def _verify_gate(setup: SimpleNamespace, fit: Fit) -> dict:
    """Compare deployed conditional probabilities and routes to the CPU fit."""
    pairs = [setup.lf(x) for x in setup.images[:3]]
    packed = torch.cat([student.inputs(z, x) for z, x in pairs]).cpu().numpy()
    logits = torch.cat([z for z, _ in pairs]).cpu().numpy()
    gains, prob = fit.conditional.predict(packed, logits)
    overlaps = []
    maximum = 0.0
    for j, h in enumerate(st.HF):
        gate = model.Gate(fit.conditional, j, timing.DEVICE)
        outputs = [gate.score(z, x) for z, x in pairs]
        values = torch.cat([gain for gain, _ in outputs]).cpu().numpy()
        p = torch.cat([p for _, p in outputs]).cpu().numpy()
        delta = np.column_stack(
            (values - gains[:, j], p - prob[:, [0, 1 + j, 1 + model.H + j]])
        )
        if (
            not np.isfinite(delta).all()
            or np.max(np.abs(delta)) > student.PLAN["max_priority_atol"]
        ):
            raise ValueError(f"conditional CPU/device mismatch for {h}")
        maximum = max(maximum, float(np.abs(delta).max()))
        overlaps.append(timing._overlap(gains[:, j], values))
    if min(overlaps) < b.PLAN["min_top20_overlap"]:
        raise ValueError("conditional top-20 parity failed")
    return {"max_abs": maximum, "min_overlap": min(overlaps)}


def _block(
    setup: SimpleNamespace, entry: dict, fit: Fit, run: dict, correct: np.ndarray
) -> dict:
    h = entry["id"]
    j = st.HF.index(h)
    design = run["design"]
    gates = {
        NAMES[t]: student.Gate(head, j, timing.DEVICE)
        for t, head in fit.controls.items()
    }
    gates[model.NAME] = model.Gate(fit.conditional, j, timing.DEVICE)
    high, _ = zoo.load_model(entry)
    pair = timing.Cascade(setup.lf, high.to(timing.DEVICE).eval(), gates, None)
    pred = torch.cat([pair.run("HF", x) for x in setup.images[:3]])
    mismatch = timing._check_predictions(setup.source, h, pred)
    seed = b.SEED + 2000 + 2 * j
    warm = design["warmups"]
    cal = timing._measure(
        pair,
        setup.images[: design["calibration"]],
        report.calibration_ops(design["ks"]),
        warm,
        seed,
    )
    rows = report.choices(h, (fit.scores, correct), cal, run["anchor_ms"])
    audit = timing._measure(
        pair, setup.images[-design["audit"] :], report.audit_ops(rows), warm, seed + 1
    )
    return {
        "hf": h,
        "hf_mismatches": mismatch,
        "calibration": cal,
        "choices": rows,
        "audit": audit,
    }


def _verify(
    raw: dict, run: dict, h: str, digest: str, dev: tuple[dict, np.ndarray]
) -> None:
    design = run["design"]
    if raw["hf"] != h or raw["run_sha256"] != digest:
        raise ValueError(f"unmatched block for {h}")
    for stage, ops in (
        ("calibration", report.calibration_ops(design["ks"])),
        ("audit", report.audit_ops(raw["choices"])),
    ):
        if set(raw[stage]) != set(ops):
            raise ValueError(f"missing {stage} operations for {h}")
        for samples in raw[stage].values():
            if len(samples) != design[stage]:
                raise ValueError(f"incomplete {stage} for {h}")
            b.p90(samples)
    rows = report.choices(h, dev, raw["calibration"], run["anchor_ms"])
    if rows != raw["choices"]:
        raise ValueError(f"changed policy for {h}")
    raw["choices"] = rows


def _benchmark(
    args: argparse.Namespace, entries: dict, source: sup.Archive, fit: Fit, run: dict
) -> dict:
    out = args.out
    digest = file_hash(out / "run.json")
    design = run["design"]
    setup = None
    session = {}
    records = {}
    for i, h in enumerate(design["partners"], 1):
        path = out / "raw" / f"{h}.json"
        if path.exists():
            raw = json.loads(path.read_text())
        else:
            if args.replay or (out / "policy_lock.json").exists():
                raise ValueError(f"missing locked timing block for {h}")
            if setup is None:
                pair = (fit.controls["lite"], fit.controls["direct"])
                setup, session = sup._prepare(args, entries, pair, design)
                session["rescue"] = min(
                    old._verify_student(setup, fit.controls["rescue"]).values()
                )
                session["conditional"] = _verify_gate(setup, fit)
                print("[conditional] parity", session, flush=True)
            print(f"[conditional] {i}/{len(design['partners'])} {h}", flush=True)
            start = time.monotonic()
            raw = _block(setup, entries[h], fit, run, source.dev.correct)
            raw.update(
                run_sha256=digest, session=session, seconds=time.monotonic() - start
            )
        _verify(raw, run, h, digest, (fit.scores, source.dev.correct))
        b.lock(path, raw)
        records[h] = raw
    return records


def _lock(out: Path, records: dict) -> list[dict]:
    policies = []
    latency = []
    overhead = []
    for h, record in records.items():
        times = record["audit"]
        policies.extend(report.audit(record["choices"], times))
        for stage in ("calibration", "audit"):
            for op, t in sorted(record[stage].items()):
                latency.append(
                    {
                        "hf": h,
                        "stage": stage,
                        "operation": op,
                        "n": len(t),
                        "p50_ms": np.median(t),
                        "p90_ms": b.p90(t),
                    }
                )
        for name in NAMES.values():
            delta = np.asarray(times["prefix:" + name]) - times["LF"]
            overhead.append(
                {
                    "hf": h,
                    "gate": name,
                    "lf_p90_ms": b.p90(times["LF"]),
                    "isolated_us_per_image": np.median(times["gate:" + name])
                    * 1000
                    / b.BATCH,
                    "increment_p50_ms": np.median(delta),
                    "increment_percent_lf": np.median(delta / times["LF"]) * 100,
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
    for name, table in (
        ("policies", policies),
        ("latency", latency),
        ("overhead", overhead),
    ):
        st.write_csv(out / f"{name}.csv", table)
    return policies


def _score_batch(fit: Fit) -> list[tuple]:
    """Stage the four partner-specific paths for collecting aligned priorities."""
    device = timing.DEVICE
    return [
        (
            model.Gate(fit.conditional, j, device),
            {t: student.Gate(head, j, device) for t, head in fit.controls.items()},
            student.Gate(fit.rescue_q, j, device),
        )
        for j in range(model.H)
    ]


def _extract(
    args: argparse.Namespace, entry: dict, fit: Fit, sample: st.Sample
) -> dict:
    """Run LF once per test batch. Preserve raw inputs for subsequent comparisons."""
    source = args.out_root / st.FOLDER
    _, _, cases = pilot.panel_sets(args.imagenet_dir)
    if cases.ids != panel._saved_cases(source, "test").ids or not np.array_equal(
        sample.labels, cases.labels
    ):
        raise ValueError("test image order changed")
    low, transform = zoo.load_model(entry)
    lf = timing._resnet18(low.to(timing.DEVICE).eval())
    n = len(cases.ids)
    order = b.order(n).reshape(-1, b.BATCH)
    loader = DataLoader(
        Subset(cases.dataset(transform), order.ravel().tolist()),
        batch_size=b.BATCH,
        num_workers=args.workers,
    )
    gates = _score_batch(fit)
    keys = (*NAMES, "error", "q", "harm", "rescue_q")
    result = {k: np.empty((n, model.H), np.float32) for k in keys}
    result["features"] = np.empty((n, student.FEATURES), np.float32)
    result["logits"] = np.empty((n, model.CLASSES), np.float32)
    for i, (idx, (images, labels)) in enumerate(zip(order, loader, strict=True), 1):
        if not np.array_equal(labels.numpy(), sample.labels[idx]):
            raise ValueError("misaligned LF test labels")
        z, x = lf(images.to(timing.DEVICE))
        result["features"][idx] = x.cpu().numpy()
        result["logits"][idx] = z.cpu().numpy()
        batch = []
        for conditional, controls, diagnostic in gates:
            gain, p = conditional.score(z, x)
            values = {t: gate(z, x) for t, gate in controls.items()}
            values.update(
                conditional=gain,
                error=p[:, 0],
                q=p[:, 1],
                harm=p[:, 2],
                rescue_q=torch.sigmoid(diagnostic(z, x)),
            )
            batch.append(torch.stack([values[k] for k in keys]))
        for k, a in zip(keys, torch.stack(batch, dim=2).cpu().numpy(), strict=True):
            result[k][idx] = a
        if i % 50 == 0:
            print(f"[conditional] test LF {i}/{len(order)}", flush=True)
    return result


def _references(root: Path, fit: Fit) -> dict:
    def read(name: str, manifest: str, digest: str) -> np.ndarray:
        path = root / name / "test"
        sup._checked(path / "manifest.json", manifest)
        return sup._scores(
            old._read(path, {"policy_sha256": digest})["priority"], fe.N_TEST
        )

    lite = read(
        sup.PLAN["source"], sup.PLAN["test_manifest_sha256"], sup.PLAN["policy_sha256"]
    )
    direct = read(
        sup.FOLDER,
        rescue.PLAN["direct_test_sha256"],
        rescue.PLAN["supervision_policy_sha256"],
    )
    return {
        "lite": lite,
        "direct": direct,
        "rescue": rescue._apply(rescue._stack(lite, direct), fit.mapping),
    }


def _parity(root: Path, fit: Fit, sample: st.Sample, values: dict) -> dict:
    logits = values["logits"]
    if (
        logits.shape != (fe.N_TEST, model.CLASSES)
        or values["features"].shape != (fe.N_TEST, student.FEATURES)
        or not np.isfinite(logits).all()
        or not np.isfinite(values["features"]).all()
    ):
        raise ValueError("invalid LF test cache")
    with np.load(
        root / st.FOLDER / "test" / f"{pilot.LF}.npz", allow_pickle=False
    ) as f:
        mismatch = int(np.sum(logits.argmax(1) != f["prediction"]))
    msr = torch.from_numpy(logits).softmax(1).amax(1).numpy()
    error = float(np.abs(sample.scores[:, 0] - msr).max())
    if (
        mismatch > len(msr) * student.PLAN["max_lf_disagreement"]
        or error > student.PLAN["max_msr_error"]
    ):
        raise ValueError(f"LF test parity failed, mismatches {mismatch}, MSR {error}")
    checks = {"lf_mismatches": mismatch, "max_msr_error": error}
    order = b.order(len(msr))
    for tag, expected in _references(root, fit).items():
        actual = sup._scores(values[tag], fe.N_TEST)
        minimum = min(
            timing._overlap(a, c)
            for a, c in zip(actual[order].T, expected[order].T, strict=True)
        )
        if minimum < b.PLAN["min_top20_overlap"]:
            raise ValueError(f"{tag} live and archived test priorities disagree")
        checks[tag + "_overlap"] = minimum
        checks[tag + "_max_abs"] = float(np.max(np.abs(actual - expected)))
    return checks


def _test(args: argparse.Namespace, entries: dict, fit: Fit) -> tuple[st.Sample, dict]:
    spec = {"policy_sha256": file_hash(args.out / "policy_lock.json")}
    sample = b.resampling.test_sample(args.out_root / st.FOLDER)
    folder = args.out / "test"
    if not folder.exists():
        if args.replay:
            raise ValueError("missing test archive, resume on the HPC")
        data = _extract(args, entries[pilot.LF], fit, sample)
        checks = _parity(args.out_root, fit, sample, data)
        print("[conditional] test checks", checks, flush=True)
        old._save(folder, spec, checks, data)
        del data
    data = old._read(folder, spec)
    if args.replay:
        _parity(args.out_root, fit, sample, data)
    return sample, data


@torch.inference_mode()
def _run(
    args: argparse.Namespace, entries: dict, source: sup.Archive, design: dict
) -> None:
    out = args.out
    if (args.replay or (out / "test").exists()) and not (
        out / "policy_lock.json"
    ).exists():
        raise ValueError("missing locked benchmark")
    if (
        args.replay
        or (out / "policy_lock.json").exists()
        or any((out / "raw").glob("*.json"))
    ) and not (out / "run.json").exists():
        raise ValueError("missing timing manifest")
    fit = train.prepare(args.out_root, out, source, args.lf_checkpoint, args.replay)
    train.export(out, fit.conditional)
    if args.fit_only:
        plots.draw(out, "development")
        print("[conditional] development fit complete", out, flush=True)
        return
    hardware = (
        json.loads((out / "run.json").read_text())["hardware"]
        if args.replay
        else timing._hardware()
    )
    run = {
        "design": design,
        "anchor_ms": b.p90(source.anchor),
        "hardware": hardware,
        "fit": file_hash(out / "fit/manifest.json"),
        "timing": b.PLAN,
        "code": {
            Path(f).name: file_hash(Path(f))
            for f in (__file__, report.__file__, report.oracle.__file__)
        },
    }
    b.lock(out / "run.json", run)
    records = _benchmark(args, entries, source, fit, run)
    policies = _lock(out, records)
    if args.smoke:
        print("[conditional] smoke complete on development only", out, flush=True)
        return
    if tuple(records) != st.HF:
        raise ValueError("incomplete HF panel")
    print("[conditional] all policies locked, opening test data", flush=True)
    sample, values = _test(args, entries, fit)
    report.evaluate(out, sample.correct, values, policies, (records, run["anchor_ms"]))
    for rule in ("development", *report.RULES):
        plots.draw(out, rule)
    print("[conditional] complete", out / "summary.md", flush=True)


def main() -> None:
    """Fit, validate, run or replay the conditional comparison from the CLI."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-root", type=Path, default=Path("runs"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--imagenet-dir", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--lf-checkpoint",
        type=Path,
        help="Verified ResNet-18 weights for CPU reconstruction",
    )
    parser.add_argument(
        "--smoke", action="store_true", help="Development only, two partners"
    )
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--check", action="store_true", help="GPU, dataset and archive preflight"
    )
    modes.add_argument("--fit-only", action="store_true", help="CPU development fit")
    modes.add_argument(
        "--replay", action="store_true", help="CPU replay of a completed run"
    )
    args = parser.parse_args()
    root = args.out_root
    args.out = args.out or root / (FOLDER + "_smoke" if args.smoke else FOLDER)
    if args.workers < 0:
        parser.error("workers must be nonnegative")
    destination = args.out.resolve()
    if destination == root.resolve() or any(
        destination.is_relative_to((root / name).resolve())
        for base in (
            st.FOLDER,
            sup.PLAN["source"],
            sup.FOLDER,
            rescue.FOLDER,
            report.oracle.FOLDER,
            "fidelity_timing",
        )
        for name in (base, base + "_smoke")
    ):
        parser.error("choose a separate output directory for the conditional study")
    design = timing._design(args.smoke)
    entries = {}
    with heads.exact():
        source = sup._archive(root, timing._design(False))
        if not (args.fit_only or args.replay):
            entries = timing._preflight(args, design)
            if timing._hardware()["gpu"] != source.hardware["gpu"]:
                parser.error(f"expected original GPU {source.hardware['gpu']}")
            if not args.smoke:
                for name in (sup.PLAN["source"], sup.FOLDER):
                    for file in ("manifest.json", "data.npz"):
                        path = root / name / "test" / file
                        if not path.is_file():
                            raise FileNotFoundError(path)
        if args.check:
            rescue._development(root, source)
            pilot.panel_sets(args.imagenet_dir)
            print("[conditional] check complete", flush=True)
            return
        if args.replay and not (args.out / "run.json").is_file():
            parser.error("no completed conditional benchmark to replay")
        args.out.mkdir(parents=True, exist_ok=True)
        with (args.out / ".running").open("a") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            _run(args, entries, source, design)


if __name__ == "__main__":
    main()
