"""Load verified development archives and freeze FE-Hybrid weights."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from dynamics import fidelity_conditional as original
from dynamics import fidelity_conditional_fit as base
from dynamics import fidelity_conditional_model as conditional
from dynamics import fidelity_distillation as old
from dynamics import fidelity_hybrid_model as model
from dynamics import fidelity_rescue as rescue
from dynamics import fidelity_student as student
from dynamics import fidelity_study as st
from dynamics import fidelity_supervision as sup
from dynamics import fidelity_time_budget as b
from dynamics import fidelity_timing as timing
from dynamics.fidelity_hybrid_model import PLAN
from dynamics.zoo_list import file_hash


@dataclass
class Development:
    """Hybrid, controls, held-out development scores and original timing blocks."""

    hybrid: model.Model
    controls: dict
    scores: dict
    correct: np.ndarray
    raw: dict
    anchor: float
    gpu: str


def _records(root: Path, source: sup.Archive, scores: dict) -> tuple[dict, float]:
    folder = root / PLAN["source"]
    run = sup._checked(folder / "run.json", PLAN["run_sha256"])
    lock = sup._checked(folder / "policy_lock.json", PLAN["policy_sha256"])
    if (
        run["design"] != timing._design(False)
        or run["timing"] != b.PLAN
        or run["anchor_ms"] != b.p90(source.anchor)
        or lock["run"] != PLAN["run_sha256"]
        or run["hardware"]["gpu"] != source.hardware["gpu"]
    ):
        raise ValueError("different conditional timing design")
    raw = {}
    for h in st.HF:
        record = sup._checked(folder / "raw" / f"{h}.json", lock["raw"][h])
        original._verify(record, run, h, lock["run"], (scores, source.dev.correct))
        raw[h] = record
    return raw, run["anchor_ms"]


def parity(
    head: model.Model,
    logits: torch.Tensor,
    features: torch.Tensor,
    reference: np.ndarray,
) -> dict:
    """Compare each deployed gate to reference priorities in whole LF batches.

    Pass inputs in matching order. Raise ValueError for score or top-20 drift.
    """
    if len(logits) != len(features) or len(logits) % b.BATCH:
        raise ValueError("invalid LF batch alignment")
    sup._scores(reference, len(logits))
    actual = np.empty_like(reference)
    for j in range(model.H):
        gate = model.Gate(head, j, logits.device)
        actual[:, j] = (
            torch.cat(
                [
                    gate(z, x)
                    for z, x in zip(
                        logits.split(b.BATCH), features.split(b.BATCH), strict=True
                    )
                ]
            )
            .cpu()
            .numpy()
        )
    maximum = float(np.abs(actual - reference).max())
    overlap = min(
        timing._overlap(x, y) for x, y in zip(actual.T, reference.T, strict=True)
    )
    if (
        not np.isfinite(maximum)
        or maximum > student.PLAN["max_priority_atol"]
        or overlap < b.PLAN["min_top20_overlap"]
    ):
        raise ValueError(f"hybrid parity failed, error {maximum}, overlap {overlap}")
    return {"max_abs": maximum, "min_top20_overlap": overlap}


def _reference(head: model.Model, packed: np.ndarray, logits: np.ndarray) -> np.ndarray:
    gain, p = head.head.predict(packed, logits)
    scores = (head.lite.predict(packed), gain, p[:, 1 : model.H + 1])
    return model.predict(scores, head.params)


def check_cpu(
    head: model.Model, logits: np.ndarray, features: np.ndarray, archived: np.ndarray
) -> dict:
    """Check fused vs separate CPU paths, then compare the archived rankings."""
    z, x = torch.from_numpy(logits), torch.from_numpy(features)
    reference = _reference(head, student.inputs(z, x).numpy(), logits)
    checks = parity(head, z, x, reference)
    overlap = min(
        timing._overlap(v, a) for v, a in zip(reference.T, archived.T, strict=True)
    )
    if overlap < b.PLAN["min_top20_overlap"]:
        raise ValueError("inconsistent archived priority ranking")
    checks["archive_overlap"] = overlap
    checks["archive_max_abs"] = float(np.max(np.abs(reference - archived)))
    return checks


def prepare(
    root: Path, out: Path, replay: bool, fit_from: Path | None = None
) -> Development:
    """Freeze under out or validate an existing fit against root's archives.

    Replay rejects missing, incompatible and changed fits. This stage never
    opens the test priorities or outcomes.
    """
    source = sup._archive(root, timing._design(False))
    direct, _ = rescue._development(root, source)
    folder = root / PLAN["source"]
    run = sup._checked(folder / "run.json", PLAN["run_sha256"])
    sup._checked(folder / "fit/manifest.json", run["fit"])
    data = old._read(folder / "fit", base._spec())
    if not np.array_equal(data["fold"], source.fold):
        raise ValueError("changed conditional split")
    scores = {
        "lite": source.oof,
        "rescue": data["rescue_oof"],
        "conditional": data["oof"],
        "direct": direct["oof"],
    }
    for v in scores.values():
        sup._scores(v, len(source.fold))
    raw, anchor = _records(root, source, scores)
    controls = {
        "lite": source.lite,
        "direct": sup._head(direct),
        "rescue": student.Student(
            data["rescue_knots"], data["rescue_gain_coef"], data["rescue_gain_bias"]
        ),
    }
    spec = {
        "plan": PLAN,
        "lite": sup.PLAN["policy_sha256"],
        "direct": rescue.PLAN["direct_manifest_sha256"],
        "code": {
            Path(f).name: file_hash(Path(f))
            for f in (__file__, model.__file__, student.__file__)
        },
    }
    fit = out / "fit"
    if not fit.exists():
        if replay or (out / "policy_lock.json").exists() or (out / "run.json").exists():
            raise ValueError("missing locked hybrid fit")
        if fit_from is None:
            params, oof = model.train(source, direct["inputs"], data)
            head = model.Model(
                source.lite,
                conditional.Model(data["knots"], data["coef"], data["bias"]),
                params,
            )
        else:
            head = model.load_model(fit_from)
            retained = old._read(fit_from / "fit", spec)
            if not np.array_equal(retained["fold"], source.fold):
                raise ValueError("different residual folds")
            oof = retained["oof"]
        packed = direct["inputs"]
        checks = check_cpu(
            head,
            data["logits"],
            packed[:, : student.FEATURES],
            _reference(head, packed, data["logits"]),
        )
        old._save(fit, spec, checks, {**head.arrays(), "oof": oof, "fold": source.fold})
    saved = old._read(fit, spec)
    if not np.array_equal(saved["fold"], source.fold):
        raise ValueError("changed residual folds")
    scores["hybrid"] = sup._scores(saved["oof"], len(source.fold))
    return Development(
        model.restore(saved),
        controls,
        scores,
        source.dev.correct,
        raw,
        anchor,
        source.hardware["gpu"],
    )
