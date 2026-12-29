"""Direct conditional logits for the gain from switching to a fixed HF partner."""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

from dynamics import fidelity_rescue as rescue
from dynamics import fidelity_student as student
from dynamics import fidelity_study as st

DESIGN = rescue.DESIGN.with_name("fidelity_conditional.json")
PLAN = json.loads(DESIGN.read_text())
NAME = PLAN["gate"]
CLASSES = PLAN["classes"]
WIDTH = student.WIDTH + CLASSES
H = len(st.HF)


def _basis(packed: Tensor, logits: Tensor, knots: Tensor) -> Tensor:
    return torch.cat((student._basis(packed, knots), logits), dim=1)


def _gain(p: Tensor) -> Tensor:
    error = p[:, :1]
    q, harm = p[:, 1:].chunk(2, dim=1)
    return error * q - (1 - error) * harm


@dataclass(frozen=True)
class Model:
    """Inference weights for LF error, H conditional fixes and H conditional harms.

    Store slopes with standardization absorbed. Reject malformed or nonfinite
    FP32 parameters. Conditional columns follow the frozen HF panel order.
    """

    knots: np.ndarray
    coef: np.ndarray
    bias: np.ndarray

    def __post_init__(self) -> None:
        for a, shape in (
            (self.knots, (student.SUMMARIES, len(student.PLAN["knots"]))),
            (self.coef, (WIDTH, 1 + 2 * H)),
            (self.bias, (1 + 2 * H,)),
        ):
            if a.shape != shape or a.dtype != np.float32 or not np.isfinite(a).all():
                raise ValueError("invalid conditional model parameters")

    def predict(
        self, packed: np.ndarray, logits: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return all gains and probabilities given student.inputs and raw logits."""
        x = _basis(*(torch.from_numpy(v) for v in (packed, logits, self.knots)))
        p = torch.sigmoid(x @ torch.from_numpy(self.coef) + torch.from_numpy(self.bias))
        return _gain(p).numpy(), p.numpy()


class Gate:
    """Evaluate only three logits on device for the fixed partner index j."""

    def __init__(self, model: Model, j: int, device: torch.device) -> None:
        if not 0 <= j < H:
            raise ValueError("invalid HF partner")
        indices = [0, 1 + j, 1 + H + j]
        self.knots = torch.as_tensor(model.knots, device=device)
        self.weight = torch.as_tensor(model.coef[:, indices].T.copy(), device=device)
        self.bias = torch.as_tensor(model.bias[indices], device=device)

    def score(self, logits: Tensor, features: Tensor) -> tuple[Tensor, Tensor]:
        """Return signed gain and the three probabilities from the same LF pass."""
        x = _basis(student.inputs(logits, features), logits, self.knots)
        p = torch.sigmoid(torch.nn.functional.linear(x, self.weight, self.bias))
        return _gain(p).flatten(), p

    def __call__(self, logits: Tensor, features: Tensor, bank: object = None) -> Tensor:
        """Rank by expected accuracy gain. The existing cascade passes a null bank."""
        return self.score(logits, features)[0]


def _conditional_logits(x: np.ndarray, correct: np.ndarray) -> np.ndarray:
    """Use the correct denominator and labels for each of the three BCE losses."""
    wrong = ~correct[:, 0]
    high = correct[:, 1:]
    if not wrong.any() or wrong.all():
        raise ValueError("need LF errors and successes")
    return np.column_stack(
        (
            rescue._logistic(x, wrong[:, None]),
            rescue._logistic(x[wrong], high[wrong]),
            rescue._logistic(x[~wrong], ~high[~wrong]),
        )
    )


def fit(packed: np.ndarray, logits: np.ndarray, correct: np.ndarray) -> Model:
    """Fit a direct conditional model on the supplied training partition.

    Inputs are aligned packed student inputs, raw LF logits and boolean LF/HF
    correctness columns. Raise ValueError on invalid inputs or missing events.
    """
    n = len(packed)
    if (
        not n
        or packed.shape != (n, student.FEATURES + student.SUMMARIES)
        or logits.shape != (n, CLASSES)
        or correct.shape != (n, H + 1)
        or correct.dtype != np.bool_
        or any(
            a.dtype != np.float32 or not np.isfinite(a).all() for a in (packed, logits)
        )
    ):
        raise ValueError("invalid or misaligned conditional inputs")
    knots = np.quantile(
        packed[:, student.FEATURES :], student.PLAN["knots"], axis=0
    ).T.astype(np.float32)
    x = (
        _basis(*(torch.from_numpy(v) for v in (packed, logits, knots)))
        .numpy()
        .astype(float)
    )
    mean, scale = x.mean(0), x.std(0)
    scale[scale == 0] = 1
    # Rescaling by sqrt(lambda_block/lambda_solver) gives exactly the desired
    # block penalty in standardized coordinates with the existing logistic solver.
    penalties = np.full(WIDTH, PLAN["summary_penalty"])
    penalties[: student.FEATURES] = PLAN["feature_penalty"]
    penalties[student.WIDTH :] = PLAN["logit_penalty"]
    scale *= np.sqrt(penalties / rescue.PLAN["logistic_penalty"])
    x -= mean
    x /= scale
    theta = _conditional_logits(np.column_stack((x, np.ones(n))), correct)
    coef = theta[:-1] / scale[:, None]
    bias = theta[-1] - mean @ coef
    return Model(knots, coef.astype(np.float32), bias.astype(np.float32))


def train(
    packed: np.ndarray, logits: np.ndarray, correct: np.ndarray, fold: np.ndarray
) -> tuple[Model, np.ndarray, np.ndarray]:
    """Produce excluded-fold gain scores and refit on all development cases.

    Pass the same inputs as fit and the archived fold indices. Fail if the
    original five folds are incomplete or a fold has missing training events.
    """
    if (
        fold.shape != (len(packed),)
        or not np.array_equal(np.unique(fold), np.arange(5))
        or len(logits) != len(packed)
        or len(correct) != len(packed)
    ):
        raise ValueError("need five aligned development folds")
    oof = np.empty((len(fold), H), dtype=np.float32)
    correction = np.empty_like(oof)
    for i in range(5):
        print(f"[conditional] development fold {i + 1}/5", flush=True)
        held = fold == i
        model = fit(packed[~held], logits[~held], correct[~held])
        oof[held], probabilities = model.predict(packed[held], logits[held])
        correction[held] = probabilities[:, 1 : H + 1]
    print("[conditional] fitting all development rows", flush=True)
    return fit(packed, logits, correct), oof, correction
