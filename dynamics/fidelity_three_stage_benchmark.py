"""Measure real three-stage and direct GPU paths in resumable randomized blocks."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import Tensor, nn

from dynamics import fidelity_conditional_fit as conditional
from dynamics import fidelity_distillation as old
from dynamics import fidelity_pilot as pilot
from dynamics import fidelity_student as student
from dynamics import fidelity_study as st
from dynamics import fidelity_supervision as sup
from dynamics import fidelity_three_stage_budget as budget
from dynamics import fidelity_three_stage_model as model
from dynamics import fidelity_time_budget as b
from dynamics import fidelity_timing as timing
from dynamics import zoo
from dynamics.zoo_list import file_hash


@dataclass
class Pair(timing.Cascade):
    """One direct pair plus ResNet-34 and one deployed nested routing head."""

    middle: nn.Module
    gate: model.Cascade
    quotas: dict[str, model.Quota]

    def run(
        self, name: str, images: Tensor, cached: tuple[Tensor, Tensor] | None = None
    ) -> Tensor:
        """Return final class IDs from fresh forwards on resident inputs."""
        if name not in self.quotas:
            return super().run(name, images, cached)
        return self.gate(
            self.lf(images),
            self.quotas[name],
            lambda ids: self.middle(images.index_select(0, ids)).argmax(1),
            lambda ids: self.hf(images.index_select(0, ids)).argmax(1),
        )


def _heads(root: Path) -> dict:
    # offline._development has already verified both manifests against their locks.
    folder = root / sup.PLAN["source"] / "student"
    spec = json.loads((folder / "manifest.json").read_text())["spec"]
    lite = sup._head(old._read(folder, spec))
    data = old._read(root / model.PLAN["source"] / "fit", conditional._spec())
    rescue = student.Student(
        data["rescue_knots"], data["rescue_gain_coef"], data["rescue_gain_bias"]
    )
    return {"lite": lite, "rescue": rescue}


def setup(
    args: argparse.Namespace, entries: dict, design: dict, params: dict
) -> SimpleNamespace:
    """Stage disjoint development batches and validate both LF and MF classifiers."""
    root = args.out_root
    panel = root / st.FOLDER
    _, dev, _ = pilot.panel_sets(args.imagenet_dir)
    if dev.ids != old.panel._saved_cases(panel, "development").ids:
        raise ValueError("development image order changed")
    low, transform = zoo.load_model(entries[pilot.LF])
    middle, _ = zoo.load_model(entries[model.MF])
    device = timing.DEVICE
    state = SimpleNamespace(
        lf=timing._resnet18(low.to(device).eval()),
        middle=middle.to(device).eval(),
        source=panel,
        heads=_heads(root),
        params=params,
        entries=entries,
        images=timing._batches(
            dev, transform, design["calibration"] + design["audit"], args.workers
        ),
    )
    batch = state.images[:3]
    zs, xs = zip(*(state.lf(x) for x in batch), strict=True)
    mid = torch.cat([state.middle(x).argmax(1) for x in batch])
    low_ids = torch.cat([z.argmax(1) for z in zs])
    state.session = {
        "lf_mismatches": timing._check_predictions(panel, pilot.LF, low_ids),
        "mf_mismatches": timing._check_predictions(panel, model.MF, mid),
        "direct_overlap": {
            t: min(old._verify_student(state, head).values())
            for t, head in state.heads.items()
        },
    }
    z, x = torch.cat(zs), torch.cat(xs)
    expected = model.predict(params, z.cpu(), x.cpu(), mid.cpu())["aware"]
    state.reference = (zs, xs, mid.split(b.BATCH), expected)
    state.anchor = timing._anchor(state, design)
    state.session["current_lf_p90_ms"] = b.p90(state.anchor)
    print("[three-stage] live parity and LF reference", state.session, flush=True)
    return state


def _pair(state: SimpleNamespace, hf: str, operations: list[str]) -> tuple[Pair, dict]:
    device = timing.DEVICE
    high, _ = zoo.load_model(state.entries[hf])
    gates = {
        t: student.Gate(head, st.HF.index(hf), device)
        for t, head in state.heads.items()
    }
    quotas = {
        name: model.Quota(*map(int, name.split(":")[1:]))
        for name in operations
        if name.startswith("nested:")
    }
    gate = model.Cascade(state.params, hf, device)
    pair = Pair(
        state.lf, high.to(device).eval(), gates, None, state.middle, gate, quotas
    )
    pred = torch.cat([pair.run("HF", x) for x in state.images[:3]])
    mismatch = timing._check_predictions(state.source, hf, pred)
    zs, xs, ms, expected = state.reference
    first = student.Gate(state.heads["lite"], model.M, device)
    second = []
    for z, x, m in zip(zs, xs, ms, strict=True):
        if not torch.equal(gate.first(z, x), first(z, x)):
            raise ValueError("first gate differs from FE-Lite to ResNet-34")
        second.append(gate.second(z, x, m))
    reference = expected[:, model.HF.index(hf)]
    observed = torch.cat(second).cpu().numpy()
    error = float(np.abs(reference - observed).max())
    overlap = timing._overlap(reference, observed)
    if (
        not error <= student.PLAN["max_priority_atol"]
        or overlap < b.PLAN["min_top20_overlap"]
    ):
        raise ValueError(f"changed second gate for {hf}: {error}, {overlap}")
    return pair, {
        **state.session,
        "hf_mismatches": mismatch,
        "second_max_abs": error,
        "second_top20_overlap": overlap,
    }


def _blocks(search: budget.Search, hf: str) -> list[list[str]]:
    ops = search.operations.copy()
    np.random.default_rng(b.SEED + 4000 + model.HF.index(hf)).shuffle(ops)
    size = budget.PLAN["block_size"]
    return [ops[i : i + size] for i in range(0, len(ops), size)]


def _validate(block: dict, spec: dict, operations: list[str]) -> dict:
    if block["spec"] != spec or set(block["samples"]) != set(operations):
        raise ValueError(f"wrong timing block {spec}")
    for samples in block["samples"].values():
        if len(samples) != spec["rounds"]:
            raise ValueError("incomplete timing block")
        b.p90(samples)
    return block["samples"]


@dataclass
class Session:
    """Shared execution state for one partner, with lazy loading for replay."""

    folder: Path
    run: str
    design: dict
    state: SimpleNamespace | None
    partner: str
    pair: Pair | None = None
    checks: dict | None = None

    def block(
        self, stage: str, index: int, ops: list[str], parent: str
    ) -> tuple[dict, str]:
        """Read or measure one block. Reject a mismatch in mode, schedule or fit."""
        path = self.folder / f"{stage}_{index:03d}.json"
        seed = b.SEED + 5000 + 1000 * model.HF.index(self.partner) + index
        if stage == "audit":
            seed += 500
        spec = {
            "run": self.run,
            "parent": parent,
            "hf": self.partner,
            "stage": stage,
            "index": index,
            "seed": seed,
            "rounds": self.design[stage],
        }
        if path.is_file():
            block = json.loads(path.read_text())
        else:
            if self.state is None or (
                stage == "calibration" and (self.folder / "choices.json").exists()
            ):
                raise ValueError(f"missing locked block {path}")
            if self.pair is None:
                self.pair, self.checks = _pair(self.state, self.partner, self.state.ops)
            start = time.time()
            offset = 0 if stage == "calibration" else self.design["calibration"]
            images = self.state.images[offset : offset + spec["rounds"]]
            samples = timing._measure(
                self.pair, images, ops, self.design["warmups"], seed
            )
            block = {
                "spec": spec,
                "samples": samples,
                "session": self.checks,
                "started_unix": start,
                "seconds": time.time() - start,
            }
            _validate(block, spec, ops)
            b.lock(path, block)
        return _validate(block, spec, ops), file_hash(path)


def measure(
    session: Session, search: budget.Search, anchor: float
) -> tuple[list, dict, dict, list]:
    """Collect one partner's calibration, lock choices and audit separately."""
    folder = session.folder
    if session.state is not None:
        session.state.ops = search.operations
    choices = folder / "choices.json"
    if not choices.exists() and (
        session.state is None or (folder / "audit_000.json").exists()
    ):
        raise ValueError("missing locked calibration choices")
    samples, hashes = {}, {}
    blocks = _blocks(search, session.partner)
    for i, ops in enumerate(blocks):
        if session.state is not None:
            print(
                f"[three-stage] {session.partner} block {i + 1}/{len(blocks)}, "
                f"{len(ops)} operations",
                flush=True,
            )
        values, digest = session.block("calibration", i, ops, session.run)
        hashes[str(i)] = digest
        samples.update(values)
    curves = budget.measured(samples, anchor)
    rows = budget.choose(search, curves, session.partner)
    b.lock(choices, {"run": session.run, "raw": hashes, "policies": rows})
    chosen = file_hash(choices)
    ops = budget.audit_ops(rows)
    if not set(ops).issubset(set(search.operations) | {"LF", "HF"}):
        raise ValueError("selected an unmeasured operation")
    audit, digest = session.block("audit", 0, ops, chosen)
    table = []
    for stage, times in (("calibration", samples), ("audit", audit)):
        for name, values in sorted(times.items()):
            table.append(
                {
                    "hf": session.partner,
                    "stage": stage,
                    "operation": name,
                    "n": len(values),
                    "p50_ms": np.median(values),
                    "p90_ms": b.p90(values),
                }
            )
    return (
        budget.audit(rows, audit),
        curves,
        {"choices": chosen, "audit": digest},
        table,
    )
