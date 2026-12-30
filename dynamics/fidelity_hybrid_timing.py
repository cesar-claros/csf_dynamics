"""Optional fresh timing of FE-Hybrid with an independent five-gate audit."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from dynamics import fidelity_conditional_model as conditional
from dynamics import fidelity_hybrid_fit as fit
from dynamics import fidelity_hybrid_model as model
from dynamics import fidelity_hybrid_report as report
from dynamics import fidelity_student as student
from dynamics import fidelity_study as st
from dynamics import fidelity_supervision as sup
from dynamics import fidelity_time_budget as b
from dynamics import fidelity_timing as timing
from dynamics import zoo
from dynamics.zoo_list import file_hash


def _audit_ops(rows: list[dict]) -> list[str]:
    return [
        "LF",
        "HF",
        *(
            f"{key}:{name}"
            for key in ("gate", "prefix")
            for name in report.NAMES.values()
        ),
        *(
            b.key(name, k)
            for tag, name in report.NAMES.items()
            for k in sorted({r["k_" + tag] for r in rows} - {0})
        ),
    ]


def _prepare(
    args: argparse.Namespace, entries: dict, dev: fit.Development, design: dict
) -> tuple[SimpleNamespace, dict]:
    pair = dev.controls["lite"], dev.controls["direct"]
    setup, info = sup._prepare(args, entries, pair, design)
    zs, xs = zip(*(setup.lf(x) for x in setup.images[:3]), strict=True)
    logits, features = torch.cat(zs), torch.cat(xs)
    packed = student.inputs(logits, features).cpu().numpy()
    gain, probs = dev.hybrid.head.predict(packed, logits.cpu().numpy())
    reference = model.predict(
        (dev.hybrid.lite.predict(packed), gain, probs[:, 1 : model.H + 1]),
        dev.hybrid.params,
    )
    info["hybrid"] = fit.parity(dev.hybrid, logits, features, reference)
    return setup, info


def _block(
    setup: SimpleNamespace, entry: dict, dev: fit.Development, design: dict
) -> dict:
    h = entry["id"]
    j = st.HF.index(h)
    device = timing.DEVICE
    gates = {
        report.NAMES[t]: student.Gate(head, j, device)
        for t, head in dev.controls.items()
    }
    gates[model.NAME] = model.Gate(dev.hybrid, j, device)
    gates[conditional.NAME] = conditional.Gate(dev.hybrid.head, j, device)
    high, _ = zoo.load_model(entry)
    pair = timing.Cascade(setup.lf, high.to(device).eval(), gates, None)
    pred = torch.cat([pair.run("HF", x) for x in setup.images[:3]])
    mismatch = timing._check_predictions(setup.source, h, pred)
    seed = b.SEED + 3000 + 2 * j
    calibration = timing._measure(
        pair,
        setup.images[: design["calibration"]],
        [b.key(model.NAME, k) for k in design["ks"]],
        design["warmups"],
        seed,
    )
    rows = report.choices(dev, h, calibration)
    audit = timing._measure(
        pair,
        setup.images[-design["audit"] :],
        _audit_ops(rows),
        design["warmups"],
        seed + 1,
    )
    return {
        "hf": h,
        "calibration": calibration,
        "choices": rows,
        "audit": audit,
        "hf_mismatches": mismatch,
    }


def _verify(
    raw: dict, dev: fit.Development, design: dict, hf: str, digest: str
) -> None:
    if raw["hf"] != hf or raw["run_sha256"] != digest:
        raise ValueError(f"unmatched measurement for {hf}")
    for stage, ops in (
        ("calibration", [b.key(model.NAME, k) for k in design["ks"]]),
        ("audit", _audit_ops(raw["choices"])),
    ):
        if set(raw[stage]) != set(ops):
            raise ValueError(f"missing or unexpected {stage} operations for {hf}")
        for samples in raw[stage].values():
            if len(samples) != design[stage]:
                raise ValueError(f"incomplete {stage} measurement")
            b.p90(samples)
    rows = report.choices(dev, hf, raw["calibration"])
    if rows != raw["choices"]:
        raise ValueError(f"changed quotas for {hf}")
    raw["choices"] = rows


def _audit(raw: dict) -> list[dict]:
    times = raw["audit"]
    policies = []
    for row in raw["choices"]:
        r = row.copy()
        for t, name in report.NAMES.items():
            observed = b.p90(times[b.key(name, r["k_" + t])])
            r["audit_" + t + "_ms"] = observed
            r["pass_" + t] = observed <= r["cap_ms"]
        r["all_pass"] = all(r["pass_" + t] for t in report.NAMES)
        policies.append(r)
    return policies


def _tables(out: Path, records: dict) -> None:
    times, overhead = [], []
    for hf, raw in records.items():
        for stage in ("calibration", "audit"):
            for op, values in sorted(raw[stage].items()):
                times.append(
                    {
                        "hf": hf,
                        "stage": stage,
                        "operation": op,
                        "n": len(values),
                        "p50_ms": np.median(values),
                        "p90_ms": b.p90(values),
                    }
                )
        audit = raw["audit"]
        for name in report.NAMES.values():
            delta = np.asarray(audit["prefix:" + name]) - audit["LF"]
            overhead.append(
                {
                    "hf": hf,
                    "gate": name,
                    "lf_p90_ms": b.p90(audit["LF"]),
                    "isolated_us_per_image": np.median(audit["gate:" + name])
                    * 1000
                    / b.BATCH,
                    "increment_p50_ms": np.median(delta),
                    "increment_percent_lf": np.median(delta / audit["LF"]) * 100,
                }
            )
    st.write_csv(out / "latency.csv", times)
    st.write_csv(out / "overhead.csv", overhead)


def measure(
    args: argparse.Namespace, dev: fit.Development, entries: dict, run: dict
) -> tuple[list[dict], dict, dict]:
    """Time or replay Hybrid and audit all five gates on held-out batches.

    Return audited policies, path prices and digests. Reject invalid sessions,
    incomplete locked runs and any change to a completed configuration.
    """
    out, design = args.out, run["design"]
    digest = file_hash(out / "run.json")
    setup = None
    info: dict = {}
    records, curves, hashes = {}, {}, {}
    policies = []
    for i, hf in enumerate(design["partners"], 1):
        path = out / "raw" / (hf + ".json")
        if path.exists():
            raw = json.loads(path.read_text())
        else:
            if args.replay or (out / "policy_lock.json").exists():
                raise ValueError(f"missing locked measurement for {hf}")
            if setup is None:
                setup, info = _prepare(args, entries, dev, design)
            print(f"[hybrid] timing {i}/{len(design['partners'])} {hf}", flush=True)
            start = time.monotonic()
            raw = _block(setup, entries[hf], dev, design)
            raw.update(
                run_sha256=digest, session=info, seconds=time.monotonic() - start
            )
        _verify(raw, dev, design, hf, digest)
        b.lock(path, raw)
        hashes[hf] = file_hash(path)
        policies.extend(_audit(raw))
        curves[hf] = report.prices(dev, hf, raw["calibration"])
        records[hf] = raw
    _tables(out, records)
    return policies, curves, hashes
