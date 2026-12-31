"""One ResNet-18 forward and nested development fits for two-stage acquisition."""

from __future__ import annotations

import itertools
import json

import numpy as np
import torch
from scipy.linalg import solve
from torch import Tensor
from torchvision.models.resnet import ResNet

from dynamics import fidelity_student as student
from dynamics import fidelity_study as st
from dynamics import fidelity_time_budget as budget

PLAN = json.loads(budget.DESIGN.with_name("fidelity_spatial.json").read_text())
ARMS = ("pooled", "spatial", "intermediate", "combined")
SPATIAL = (
    "first_sd",
    "second_sd",
    "margin_sd",
    "min_margin",
    "second_wins",
    "any_rival_wins",
    "winner_diversity",
    "first_concentration",
    "second_concentration",
    "overlap",
    "margin_concentration",
)
ENERGY = ("mean", "cv", "peak_share", "concentration")
CHANNELS = 128 + 256
H = len(st.HF)


def _shares(x: Tensor) -> Tensor:
    return x / x.sum(-1, keepdim=True).clamp_min(1e-12)


def _energy(feature_map: Tensor) -> Tensor:
    """Summarize the spatial distribution of channel RMS activation."""
    energy = feature_map.square().mean(1).flatten(1).sqrt()
    mean = energy.mean(1)
    share = _shares(energy)
    cv = energy.std(1, correction=0) / mean.clamp_min(1e-12)
    return torch.stack((mean, cv, share.amax(1), share.square().sum(1)), 1)


def _spatial(evidence: Tensor, local: Tensor) -> Tensor:
    """Extract per-image descriptors from five class maps in global rank order."""
    first, second = local[:, 0], local[:, 1]
    margin = first - second
    winner = local.argmax(1)
    frequency = winner[:, None] == torch.arange(5, device=local.device)[None, :, None]
    diversity = 1 - frequency.float().mean(2).square().sum(1)
    p, q = _shares(evidence[:, :2].abs()).unbind(1)
    return torch.stack(
        (
            first.std(1, correction=0),
            second.std(1, correction=0),
            margin.std(1, correction=0),
            margin.amin(1),
            (margin < 0).float().mean(1),
            (winner != 0).float().mean(1),
            diversity,
            p.square().sum(1),
            q.square().sum(1),
            (p * q).sqrt().sum(1),
            _shares(margin.abs()).square().sum(1),
        ),
        1,
    )


def forward(
    model: ResNet, images: Tensor
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Run a frozen ResNet-18 on a batch. Return logits, pooled inputs, two
    evidence blocks and the per-image top-five projection discrepancy.
    """
    if model.training or model.fc.bias is None:
        raise ValueError("need an eval-mode ResNet-18 with classifier bias")
    stem = model.maxpool(model.relu(model.bn1(model.conv1(images))))
    second = model.layer2(model.layer1(stem))
    third = model.layer3(second)
    final = model.layer4(third)
    pooled = model.avgpool(final).flatten(1)
    logits = model.fc(pooled)
    values, ids = logits.topk(5, dim=1)
    evidence = torch.bmm(model.fc.weight[ids], final.flatten(2))
    local = evidence + model.fc.bias[ids].unsqueeze(2)
    error = (values - local.mean(2)).abs().amax(1)
    middle = torch.cat(
        (second.mean((2, 3)), third.mean((2, 3)), _energy(second), _energy(third)), 1
    )
    return (
        logits,
        student.inputs(logits, pooled),
        _spatial(evidence, local),
        middle,
        error,
    )


def _inner(
    packed: np.ndarray, csfs: np.ndarray, gain: np.ndarray, fold: np.ndarray
) -> np.ndarray:
    """Each fit excluding i and j serves both directions of the inner split."""
    result = np.full((5, len(fold), H), np.nan, dtype=np.float32)
    for i, j in itertools.combinations(range(5), 2):
        held = (fold == i) | (fold == j)
        train = ~held
        soft = student.teacher_oof(csfs[train], gain[train], fold[train])
        lite = student.fit(packed[train], soft)
        pred = lite.predict(packed[held])
        result[i, fold == j] = pred[fold[held] == j]
        result[j, fold == i] = pred[fold[held] == i]
    return result


def _correction(
    x: np.ndarray, train: np.ndarray, y: np.ndarray, channels: int
) -> np.ndarray:
    """Predict signed residuals on the held-out rows with partial pooling."""
    a = x[train].astype(float)
    mean, scale = a.mean(0), a.std(0)
    scale[np.ptp(a, axis=0) == 0] = 1
    a = (a - mean) / scale
    valid = (x[~train].astype(float) - mean) / scale
    penalty = np.full(x.shape[1], PLAN["summary_penalty"])
    penalty[:channels] = PLAN["channel_penalty"]
    gram = a.T @ a / len(a)
    intercept = y.mean(0)
    rhs = a.T @ (y - intercept) / len(a)
    shared = rhs @ st.WEIGHTS
    diag = np.diag(penalty)
    pooled = solve(gram + diag, shared, assume_a="pos")
    deviations = solve(
        gram + PLAN["deviation_multiplier"] * diag,
        rhs - shared[:, None],
        assume_a="pos",
    )
    return intercept + valid @ (pooled[:, None] + deviations)


def crossfit(
    sample: st.Sample,
    fold: np.ndarray,
    packed: np.ndarray,
    lite: np.ndarray,
    blocks: dict,
) -> dict[str, np.ndarray]:
    """Return four LF-only priority matrices for the original excluded folds.

    Provide aligned development cases, fold IDs, packed LF inputs, archived
    out-of-fold Lite scores and both spatial feature blocks. Reject drift in
    the five folds, model roster, dimensions or numerical values.
    """
    n = len(fold)
    spatial, middle = blocks["spatial"], blocks["intermediate"]
    if (
        fold.shape != (n,)
        or not np.array_equal(np.unique(fold), np.arange(5))
        or packed.shape != (n, student.FEATURES + student.SUMMARIES)
        or lite.shape != (n, H)
        or sample.correct.shape != (n, H + 1)
        or sample.scores.shape != (n, 23)
        or spatial.shape != (n, len(SPATIAL))
        or middle.shape != (n, CHANNELS + 2 * len(ENERGY))
        or not all(np.isfinite(x).all() for x in (packed, lite, spatial, middle))
    ):
        raise ValueError("invalid development folds, panel or features")
    gain = sample.correct[:, 1:].astype(float) - sample.correct[:, :1]
    inner = _inner(packed, sample.scores, gain, fold)
    summaries = packed[:, student.FEATURES :]
    inputs = {
        "pooled": summaries,
        "spatial": np.column_stack((summaries, spatial)),
        "intermediate": np.column_stack((middle, summaries)),
        "combined": np.column_stack((middle, summaries, spatial)),
    }
    scores = {name: np.empty((n, H), dtype=np.float32) for name in ARMS}
    for i in range(5):
        train = fold != i
        residual = gain[train] - inner[i, train]
        for name, x in inputs.items():
            channels = CHANNELS if name in ("intermediate", "combined") else 0
            correction = _correction(x, train, residual, channels)
            scores[name][~train] = lite[~train] + correction
    return scores
