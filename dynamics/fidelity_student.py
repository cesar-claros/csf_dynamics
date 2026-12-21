"""Cross-fit a compact signed-gain student of the frozen FE-23 teacher."""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import torch
from scipy.linalg import solve
from torch import Tensor

from dynamics import fidelity_estimation as fe
from dynamics import fidelity_study as st
from dynamics import fidelity_time_budget as budget

DESIGN = budget.DESIGN.with_name("fidelity_distillation.json")
PLAN = json.loads(DESIGN.read_text())
NAME = PLAN["student"]
GATES = (*budget.GATES, NAME)
FEATURES = PLAN["features"]
SUMMARIES = 13
WIDTH = FEATURES + SUMMARIES * (1 + len(PLAN["knots"]))


def inputs(logits: Tensor, features: Tensor) -> Tensor:
    """Pack 512 pooled features and 13 summaries from the same LF forward.

    Both inputs are FP32 matrices in batch order. The output has 525 columns.
    """
    top = logits.topk(8, dim=1).values
    return torch.cat(
        (
            features,
            logits.softmax(1).amax(1, keepdim=True),
            top,
            top[:, :1] - top[:, 1:3],
            features.norm(dim=1, keepdim=True),
            features.mean(1, keepdim=True),
        ),
        dim=1,
    )


def _basis(x: Tensor, knots: Tensor) -> Tensor:
    hinges = (x[:, FEATURES:, None] - knots).relu_().flatten(1)
    return torch.cat((x, hinges), dim=1)


@dataclass(frozen=True)
class Student:
    """Packed FP32 model in panel order, with scaling absorbed into the head."""

    knots: np.ndarray
    coef: np.ndarray
    bias: np.ndarray

    def __post_init__(self) -> None:
        for a, shape in (
            (self.knots, (SUMMARIES, len(PLAN["knots"]))),
            (self.coef, (WIDTH, len(st.HF))),
            (self.bias, (len(st.HF),)),
        ):
            if a.shape != shape or a.dtype != np.float32 or not np.isfinite(a).all():
                raise ValueError("invalid student parameters")

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Score packed LF rows for all partners on CPU during cross-fitting."""
        basis = _basis(torch.from_numpy(x), torch.from_numpy(self.knots))
        return (
            basis @ torch.from_numpy(self.coef) + torch.from_numpy(self.bias)
        ).numpy()


class Gate:
    """One deployed partner, with no teacher or data bank on the serving path."""

    def __init__(self, model: Student, j: int, device: torch.device) -> None:
        """Stage only the shared knots and partner j's parameters on device."""
        self.knots = torch.as_tensor(model.knots, device=device).contiguous()
        self.coef = torch.as_tensor(model.coef[:, j].copy(), device=device)
        self.bias = torch.as_tensor(model.bias[j], device=device)

    def __call__(self, logits: Tensor, features: Tensor, bank: object = None) -> Tensor:
        """Return one signed priority per LF row. The cascade's bank is unused."""
        basis = _basis(inputs(logits, features), self.knots)
        return torch.addmv(self.bias, basis, self.coef)


def fit(x: np.ndarray, teacher: np.ndarray) -> Student:
    """Fit all 30 heads together from packed LF rows and continuous FE-23 targets.

    Pass the FP32 matrix from inputs and a teacher column for each HF model.
    Returns the packed model with fitted knots, slopes and intercepts.
    Raises ValueError when rows, partner columns or input values are invalid.
    """
    if (
        x.shape != (len(x), FEATURES + SUMMARIES)
        or x.dtype != np.float32
        or teacher.shape != (len(x), len(st.HF))
        or not len(x)
        or not np.isfinite(x).all()
        or not np.isfinite(teacher).all()
    ):
        raise ValueError("invalid LF inputs or teacher priorities")
    knots = np.quantile(x[:, FEATURES:], PLAN["knots"], axis=0).T.astype(np.float32)
    a = _basis(torch.from_numpy(x), torch.from_numpy(knots)).numpy().astype(float)
    center, scale = a.mean(0), a.std(0)
    scale[scale == 0] = 1
    a -= center
    a /= scale
    mean = teacher.mean(0)
    penalty = np.full(WIDTH, PLAN["summary_penalty"])
    penalty[:FEATURES] = PLAN["feature_penalty"]
    gram = a.T @ a / len(a)
    gram[np.diag_indices(WIDTH)] += penalty
    coef = solve(gram, a.T @ (teacher - mean) / len(a), assume_a="pos") / scale[:, None]
    bias = mean - center @ coef
    return Student(knots, coef.astype(np.float32), bias.astype(np.float32))


def teacher_oof(scores: np.ndarray, gain: np.ndarray, fold: np.ndarray) -> np.ndarray:
    """Predict each row's gain using only rows assigned to other folds.

    Scores contain the 23 archived LF CSFs. The returned columns follow the
    same HF order as the signed correctness differences in gain.
    """
    fixed = budget.PLAN["penalties"]["FE-23"]
    penalties = fe.pilot.PENALTIES
    pair = (penalties.index(fixed["shared"]), penalties.index(fixed["residual"]))
    target = np.empty_like(gain, dtype=float)
    for k in np.unique(fold):
        train = fold != k
        path = fe.pilot._ridge_path(fe.pilot._basis(scores, train), gain, train)
        target[~train] = fe.pilot._predict(path, pair)
    return target


def distill(
    x: np.ndarray, dev: st.Sample, fold: np.ndarray, teacher: np.ndarray
) -> tuple[Student, np.ndarray]:
    """Return the full refit and nested OOF student priorities for quota selection.

    Packed features x, fold indices and targets must follow dev's image order.
    Raises ValueError for invalid folds, LF inputs or teacher targets.

    The frozen five-fold teacher scores are valid targets for the final fit.
    Slicing them for an outer validation split would leak outer-fold outcomes
    into other folds' targets, so the inner teacher is rebuilt from scratch.
    """
    if fold.shape != (len(x),) or not np.array_equal(
        np.unique(fold), np.arange(fe.pilot.PLAN["folds"])
    ):
        raise ValueError("need the original five development folds")
    gain = dev.correct[:, 1:].astype(np.int8) - dev.correct[:, :1]
    oof = np.empty_like(gain, dtype=np.float32)
    for k in np.unique(fold):
        train = fold != k
        target = teacher_oof(dev.scores[train], gain[train], fold[train])
        oof[~train] = fit(x[train], target).predict(x[~train])
    return fit(x, teacher), oof
