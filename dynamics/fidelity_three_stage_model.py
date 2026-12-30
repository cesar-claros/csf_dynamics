"""Train second-stage priorities and serve a nested LF to MF to HF cascade."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from scipy.linalg import solve
from torch import Tensor

from dynamics import fidelity_student as student
from dynamics import fidelity_study as st
from dynamics import fidelity_time_budget as b
from dynamics.zoo_list import file_hash

PLAN = json.loads(b.DESIGN.with_name("fidelity_three_stage.json").read_text())
MF = PLAN["middle"]
M = st.HF.index(MF)
HF = tuple(h for h in st.HF if h != MF)
INDEX = [st.HF.index(h) for h in HF]
WEIGHTS = b._weights(list(HF))
EXTRA = 11
WIDTH = student.WIDTH + EXTRA
H = len(HF)
if st.MODELS[0] != PLAN["lf"] or H != 29:
    raise ValueError("unexpected three-stage model panel")


def _signals(logits: Tensor, decision: Tensor) -> Tensor:
    """Compatibility features for already purchased ResNet-34 decisions."""
    if decision.shape != (len(logits),):
        raise ValueError("one MF class per purchased row required")
    columns = decision.long()[:, None]
    v = logits.gather(1, columns)
    prob = logits.softmax(1)
    msr = prob.amax(1, keepdim=True)
    gap = logits.amax(1, keepdim=True) - v
    rank = 1 + (logits > v).sum(1, keepdim=True)
    logrank = rank.float().log()
    return torch.cat(
        (
            v,
            prob.gather(1, columns),
            gap,
            logrank,
            logrank * msr,
            gap * msr,
            *(rank <= i for i in (1, 2, 3, 5, 10)),
        ),
        1,
    )


def _ridge(x: np.ndarray, gain: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fit all partners in one solve and absorb scaling into FP32 coefficients."""
    a = x.astype(float)
    mean, scale = a.mean(0), a.std(0)
    scale[scale == 0] = 1
    a -= mean
    a /= scale
    penalty = np.full(x.shape[1], PLAN["summary_penalty"])
    penalty[: student.FEATURES] = PLAN["feature_penalty"]
    penalty[student.WIDTH :] = PLAN["middle_penalty"]
    gram = a.T @ a / len(a)
    gram[np.diag_indices_from(gram)] += penalty
    bias = gain.mean(0)
    coef = solve(gram, a.T @ (gain - bias) / len(a), assume_a="pos") / scale[:, None]
    return coef.astype(np.float32), (bias - mean @ coef).astype(np.float32)


def _fit(
    packed: np.ndarray, extra: np.ndarray, gain: np.ndarray, keep: np.ndarray
) -> tuple[dict, np.ndarray]:
    knots = np.quantile(
        packed[keep, student.FEATURES :], student.PLAN["knots"], axis=0
    ).T.astype(np.float32)
    base = student._basis(torch.from_numpy(packed), torch.from_numpy(knots)).numpy()
    x = np.column_stack((base, extra))
    params = {"knots": knots}
    for name, values in (("aware", x), ("blind", base)):
        coef, bias = _ridge(values[keep], gain[keep])
        params[name + "_coef"] = coef
        params[name + "_bias"] = bias
    return params, x


def _score(params: dict, x: np.ndarray) -> dict:
    return {
        t: x[:, : len(params[t + "_coef"])] @ params[t + "_coef"] + params[t + "_bias"]
        for t in ("aware", "blind")
    }


def train(
    packed: np.ndarray,
    logits: np.ndarray,
    decisions: np.ndarray,
    correct: np.ndarray,
    fold: np.ndarray,
) -> dict:
    """Return full heads and excluded-fold priorities for both second gates.

    Inputs are aligned packed LF features, LF logits, MF top-1 IDs, original
    31-column correctness and the five archived fold assignments. Raise
    ValueError for invalid dimensions, types, decisions or folds.
    """
    n = len(packed)
    if (
        not n
        or packed.shape != (n, student.FEATURES + student.SUMMARIES)
        or logits.shape != (n, 1000)
        or decisions.shape != (n,)
        or not np.issubdtype(decisions.dtype, np.integer)
        or decisions.min() < 0
        or decisions.max() >= 1000
        or correct.shape != (n, len(st.MODELS))
        or correct.dtype != np.bool_
        or fold.shape != (n,)
        or not np.array_equal(np.unique(fold), np.arange(5))
        or any(
            a.dtype != np.float32 or not np.isfinite(a).all() for a in (packed, logits)
        )
    ):
        raise ValueError("invalid three-stage development inputs")
    gain = correct[:, 1:][:, INDEX].astype(float) - correct[:, [M + 1]]
    extra = _signals(torch.from_numpy(logits), torch.from_numpy(decisions)).numpy()
    oof = {t + "_oof": np.empty((n, H), np.float32) for t in ("aware", "blind")}
    for k in range(5):
        held = fold == k
        params, x = _fit(packed, extra, gain, ~held)
        for t, prediction in _score(params, x[held]).items():
            oof[t + "_oof"][held] = prediction
    full, _ = _fit(packed, extra, gain, np.ones(n, dtype=bool))
    return {**full, **oof, "fold": fold}


def predict(params: dict, logits: Tensor, features: Tensor, middle: Tensor) -> dict:
    """Score only queried rows from aligned LF tensors and MF classes on CPU."""
    x = student._basis(
        student.inputs(logits, features), torch.from_numpy(params["knots"])
    )
    return _score(params, torch.cat((x, _signals(logits, middle)), 1).numpy())


@dataclass(frozen=True)
class Quota:
    """Nested integer counts (middle, high) per batch of 100."""

    middle: int
    high: int

    def __post_init__(self) -> None:
        if (
            not all(isinstance(v, int) for v in (self.middle, self.high))
            or not 0 <= self.high <= self.middle <= b.BATCH
        ):
            raise ValueError("need 0 <= high <= middle <= batch")


class Cascade:
    """Two lightweight gates. Only the chosen HF partner's weights are staged."""

    def __init__(self, params: dict, partner: str, device: torch.device) -> None:
        """Stage the two FP32 heads. Reject MF or unknown partners."""
        j = HF.index(partner)

        def tensor(x: np.ndarray) -> Tensor:
            return torch.as_tensor(x, device=device).contiguous()

        self.first_knots = tensor(params["first_knots"])
        self.first_coef = tensor(params["first_coef"])
        self.first_bias = tensor(params["first_bias"])
        self.knots = tensor(params["knots"])
        self.coef = tensor(params["aware_coef"][:, j])
        self.bias = tensor(params["aware_bias"][j])

    def first(self, z: Tensor, x: Tensor) -> Tensor:
        """Return the FE-Lite priority from LF logits and pooled features."""
        a = student._basis(student.inputs(z, x), self.first_knots)
        return torch.addmv(self.first_bias, a, self.first_coef)

    def second(self, z: Tensor, x: Tensor, mf: Tensor) -> Tensor:
        """Score escalation using only selected LF inputs and paid MF answers."""
        a = student._basis(student.inputs(z, x), self.knots)
        return torch.addmv(self.bias, torch.cat((a, _signals(z, mf)), 1), self.coef)

    @torch.inference_mode()
    def __call__(
        self,
        lf: tuple[Tensor, Tensor],
        quota: Quota,
        middle: Callable[[Tensor], Tensor],
        high: Callable[[Tensor], Tensor],
    ) -> Tensor:
        """Predict from a full LF batch and two callbacks accepting original indices.

        Each callback returns top-1 IDs for exactly the supplied rows in order.
        No callback runs at zero count. Raise ValueError on misalignment.
        """
        z, x = lf
        if len(z) != b.BATCH or len(x) != len(z):
            raise ValueError("expected one full aligned LF batch")
        result = z.argmax(1)
        if not quota.middle:
            return result
        ids = self.first(z, x).argsort(descending=True, stable=True)[: quota.middle]
        mf = middle(ids)
        if mf.shape != ids.shape:
            raise ValueError("invalid MF responses")
        result[ids] = mf.long()
        if quota.high:
            score = self.second(z[ids], x[ids], mf)
            subset = ids[score.argsort(descending=True, stable=True)[: quota.high]]
            response = high(subset)
            if response.shape != subset.shape:
                raise ValueError("invalid HF responses")
            result[subset] = response.long()
        return result


def load_model(out: Path, partner: str, device: torch.device) -> Cascade:
    """Restore one deployed cascade from a frozen run. Reject altered files."""
    meta = out / "fit/manifest.json"
    lock = json.loads((out / "policy_lock.json").read_text())
    path = out / "fit/data.npz"
    if (
        lock["fit"] != file_hash(meta)
        or lock["plan"] != PLAN
        or json.loads(meta.read_text())["sha256"] != file_hash(path)
    ):
        raise ValueError("inconsistent three-stage fit")
    with np.load(path, allow_pickle=False) as f:
        if tuple(f["hf"]) != HF:
            raise ValueError("changed HF panel")
        return Cascade(
            {k: f[k] for k in f.files if not k.endswith("_oof")}, partner, device
        )
