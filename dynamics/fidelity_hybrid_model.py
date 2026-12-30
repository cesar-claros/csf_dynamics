"""Cross-fitted FE-Lite residuals from LF-only conditional estimates."""

from __future__ import annotations

import itertools
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from dynamics import fidelity_conditional_model as conditional
from dynamics import fidelity_distillation as old
from dynamics import fidelity_student as student
from dynamics import fidelity_study as st
from dynamics import fidelity_supervision as sup
from dynamics import fidelity_time_budget as b
from dynamics.zoo_list import file_hash

PLAN = json.loads(b.DESIGN.with_name("fidelity_hybrid.json").read_text())
NAME = PLAN["gate"]
H = len(st.HF)
Inputs = tuple[np.ndarray, np.ndarray, np.ndarray]


def _validate(inputs: Inputs) -> None:
    n = len(inputs[0])
    if not n or any(a.shape != (n, H) or not np.isfinite(a).all() for a in inputs):
        raise ValueError("need aligned finite Lite, gain and q matrices")
    if np.any((inputs[2] < 0) | (inputs[2] > 1)):
        raise ValueError("invalid correction probability")


def fit(inputs: Inputs, correct: np.ndarray) -> np.ndarray:
    """Return FP32 residual parameters per partner from out-of-fold inputs.

    Supply Lite, conditional gain and q, plus LF/HF correctness in panel order.
    Raise ValueError for incomplete, misaligned or invalid development data.
    """
    _validate(inputs)
    lite, gain, q = (a.astype(float) for a in inputs)
    if correct.shape != (len(q), H + 1) or correct.dtype != np.bool_:
        raise ValueError("need paired boolean LF and HF correctness")
    target = correct[:, 1:].astype(float) - correct[:, :1] - lite
    center = q.mean(0)
    x = np.stack((gain - lite, q - center, lite * (q - center)), axis=-1)
    mean, scale = x.mean(0), x.std(0)
    scale[np.ptp(x, axis=0) == 0] = 1.0
    z = ((x - mean) / scale).transpose(1, 0, 2)
    left = z.transpose(0, 2, 1) / len(q)
    gram = left @ z + PLAN["ridge"] * np.eye(3)
    rhs = left @ (target - target.mean(0)).T[..., None]
    slopes = np.linalg.solve(gram, rhs)[..., 0] / scale
    bias = target.mean(0) - (mean * slopes).sum(1)
    return np.column_stack((center, bias, slopes)).astype(np.float32)


def _combine(lite: Tensor, gain: Tensor, q: Tensor, params: Tensor) -> Tensor:
    center, offset, contrast, correction, interaction = params.unbind(-1)
    return (
        lite
        + offset
        + contrast * (gain - lite)
        + (correction + interaction * lite) * (q - center)
    )


def predict(inputs: Inputs, params: np.ndarray) -> np.ndarray:
    """Apply locked coefficients to aligned scores. Reject invalid matrices."""
    _validate(inputs)
    if params.shape != (H, 5) or not np.isfinite(params).all():
        raise ValueError("invalid residual parameters")
    lite, gain, q = (torch.as_tensor(a, dtype=torch.float32) for a in inputs)
    result = _combine(lite, gain, q, torch.as_tensor(params, dtype=torch.float32))
    return sup._scores(result.numpy(), len(lite))


def _inner(source: sup.Archive, packed: np.ndarray, logits: np.ndarray) -> np.ndarray:
    """Generate training scores for each outer fit without its labels.

    Holding out i and j together yields the same two base fits for both
    directions. Predict both folds once, never training on either.
    """
    y, x, folds = source.dev.correct, source.dev.scores, source.fold
    data = np.full((5, 3, len(y), H), np.nan, dtype=np.float32)
    for i, j in itertools.combinations(range(5), 2):
        print(f"[hybrid] development, excluding folds {i} and {j}", flush=True)
        valid = (folds == i) | (folds == j)
        train = ~valid
        gain = y[train, 1:].astype(float) - y[train, :1]
        soft = student.teacher_oof(x[train], gain, folds[train])
        lite = student.fit(packed[train], soft).predict(packed[valid])
        head = conditional.fit(packed[train], logits[train], y[train])
        priority, prob = head.predict(packed[valid], logits[valid])
        pred = np.stack((lite, priority, prob[:, 1 : H + 1]))
        for outer, held in ((i, j), (j, i)):
            data[outer][:, folds == held] = pred[:, folds[valid] == held]
    return data


def train(
    source: sup.Archive, packed: np.ndarray, base: dict
) -> tuple[np.ndarray, np.ndarray]:
    """Fit final and nested OOF residuals from checked development archives.

    Pass the original student archive, packed LF inputs and conditional fit.
    Reject changed folds or inconsistent feature bases.
    """
    folds = source.fold
    if not np.array_equal(folds, base["fold"]) or not np.array_equal(
        np.unique(folds), np.arange(5)
    ):
        raise ValueError("need the five aligned development folds")
    if not np.array_equal(source.lite.knots, base["knots"]):
        raise ValueError("different Lite and conditional bases")
    features = source.oof, base["oof"], base["oof_q"]
    correct = source.dev.correct
    params = fit(features, correct)
    inner = _inner(source, packed, base["logits"])
    oof = np.empty_like(source.oof, dtype=np.float32)
    for i in range(5):
        valid = folds == i
        lite, gain, q = inner[i][:, ~valid]
        local = fit((lite, gain, q), correct[~valid])
        a, c, p = features
        oof[valid] = predict((a[valid], c[valid], p[valid]), local)
    return params, oof


@dataclass(frozen=True)
class Model:
    """Frozen Lite, conditional and residual weights sharing one LF feature basis."""

    lite: student.Student
    head: conditional.Model
    params: np.ndarray

    def __post_init__(self) -> None:
        if (
            not np.array_equal(self.lite.knots, self.head.knots)
            or self.params.shape != (H, 5)
            or self.params.dtype != np.float32
            or not np.isfinite(self.params).all()
        ):
            raise ValueError("invalid hybrid weights or feature basis")

    def arrays(self) -> dict:
        """Return portable weights in the frozen partner order, without images."""
        return {
            "params": self.params,
            "knots": self.lite.knots,
            "lite_coef": self.lite.coef,
            "lite_bias": self.lite.bias,
            "coef": self.head.coef,
            "bias": self.head.bias,
        }


def restore(data: dict) -> Model:
    """Build a hybrid model from verified FP32 arrays, checking basis and shapes."""
    return Model(
        student.Student(data["knots"], data["lite_coef"], data["lite_bias"]),
        conditional.Model(data["knots"], data["coef"], data["bias"]),
        data["params"],
    )


def load_model(out: Path) -> Model:
    """Load a completed run's deployed weights. Reject policy or fit changes."""
    lock = json.loads((out / "policy_lock.json").read_text())
    manifest = out / "fit/manifest.json"
    if file_hash(manifest) != lock["fit"]:
        raise ValueError("changed hybrid fit")
    spec = json.loads(manifest.read_text())["spec"]
    if spec["plan"] != PLAN:
        raise ValueError("different hybrid design")
    return restore(old._read(out / "fit", spec))


class Gate:
    """Evaluate one Lite score and three conditional logits in one linear layer."""

    def __init__(self, model: Model, j: int, device: torch.device) -> None:
        if not 0 <= j < H:
            raise ValueError("invalid HF partner")
        lite, head = model.lite, model.head
        indices = [0, j + 1, H + j + 1]
        weights = np.empty((4, conditional.WIDTH), np.float32)
        weights[0] = np.pad(lite.coef[:, j], (0, conditional.CLASSES))
        weights[1:] = head.coef[:, indices].T
        self.weight = torch.as_tensor(weights, device=device)
        self.bias = torch.as_tensor(
            np.r_[lite.bias[j], head.bias[indices]], device=device
        )
        self.knots = torch.as_tensor(head.knots, device=device)
        self.params = torch.as_tensor(model.params[j], device=device)

    def __call__(self, logits: Tensor, features: Tensor, bank: object = None) -> Tensor:
        """Return one priority per image from the same LF pass. No bank is read."""
        x = conditional._basis(student.inputs(logits, features), logits, self.knots)
        scores = torch.nn.functional.linear(x, self.weight, self.bias)
        prob = torch.sigmoid(scores[:, 1:])
        return _combine(
            scores[:, 0], conditional._gain(prob).flatten(), prob[:, 1], self.params
        )
