"""Conditional event definitions, held-out training, fusion and replay checks."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from scipy.special import expit

from dynamics import fidelity_oracle as oracle
from dynamics import fidelity_rescue as rescue
from dynamics import fidelity_rescue_report as report
from dynamics import fidelity_student as student
from dynamics import fidelity_study as st


def _sample() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(139)
    scores = rng.normal(size=(480, 3))
    lf = np.arange(len(scores)) % 2 == 0
    high = np.where(lf, scores[:, 1] > 0, scores[:, 0] > 0)
    return scores, np.column_stack((lf, high, ~high))


def test_conditional_targets_are_disjoint_and_have_signed_utility() -> None:
    x, y = _sample()
    original = rescue._fit_teacher(x, y)
    lf = y[:, 0]
    y[lf, 1:] = ~y[lf, 1:]
    other = rescue._fit_teacher(x, y)
    np.testing.assert_array_equal(original["rescue"], other["rescue"])
    np.testing.assert_array_equal(original["error"], other["error"])
    assert not np.allclose(original["harm"], other["harm"])
    y[~lf, 1:] = ~y[~lf, 1:]
    both = rescue._fit_teacher(x, y)
    np.testing.assert_array_equal(both["harm"], other["harm"])
    assert not np.allclose(both["rescue"], other["rescue"])
    out = rescue._predict_teacher(original, x)
    e, q, r = out["error_probability"], out["q"], out["harm_given_correct"]
    assert np.mean((q[~lf, 0] > 0.5) == (x[~lf, 0] > 0)) > 0.95
    np.testing.assert_allclose(out["gain"], e * q - (1 - e) * r)
    np.testing.assert_allclose(e * q + e * (1 - q) + (1 - e) * r + (1 - e) * (1 - r), 1)
    with pytest.raises(ValueError, match="need LF"):
        rescue._fit_teacher(x[lf], y[lf])


def test_crossfit_never_uses_excluded_labels() -> None:
    x, y = _sample()
    fold = np.arange(len(x)) % 5
    a = rescue._crossfit(x, y, fold)
    y[fold == 3] = ~y[fold == 3]
    d = rescue._crossfit(x, y, fold)
    for key in ("gain", "q_logit", "flat"):
        np.testing.assert_array_equal(a[key][fold == 3], d[key][fold == 3])
        assert not np.allclose(a[key][fold != 3], d[key][fold != 3])


def test_affine_projection_is_one_deployed_head() -> None:
    rng = torch.Generator().manual_seed(913)
    logits = torch.randn(140, 12, generator=rng)
    features = torch.randn(140, 512, generator=rng).relu()
    x = student.inputs(logits, features).numpy()
    random = np.random.default_rng(918)

    def fit() -> student.Student:
        return student.fit(x, random.normal(size=(len(x), len(st.HF))))

    a, d = fit(), fit()
    z = rescue._stack(a.predict(x), d.predict(x))
    mapping = rescue._project(z, random.normal(size=(len(x), len(st.HF))))
    compiled = rescue._fuse((a, d), mapping)
    predicted = rescue._apply(z, mapping)
    matrix, offset = mapping
    np.testing.assert_array_equal(
        compiled.coef, (np.column_stack((a.coef, d.coef)) @ matrix).astype("float32")
    )
    np.testing.assert_array_equal(
        compiled.bias, (np.r_[a.bias, d.bias] @ matrix + offset).astype("float32")
    )
    tol = student.PLAN["max_priority_atol"]
    np.testing.assert_allclose(compiled.predict(x), predicted, atol=tol)
    gate = student.Gate(compiled, 7, torch.device("cpu"))
    np.testing.assert_allclose(
        gate(logits, features).numpy(), predicted[:, 7], atol=tol
    )
    d.knots[0, 0] += 1
    with pytest.raises(ValueError, match="identical"):
        rescue._fuse((a, d), mapping)


def test_discrimination_excludes_lf_successes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(st, "HF", ("partner",))
    monkeypatch.setattr(st, "WEIGHTS", np.ones(1))
    correct = np.array([[0, 1], [0, 0], [1, 1], [1, 0]], bool)
    priority = np.array([[1.0], [-1.0], [-100.0], [100.0]])
    prob = {
        "prevalence": np.array([0.5]),
        "q": expit(priority),
        "compact_q": expit(priority),
    }
    by, pooled, profiles = report._diagnose(correct, {"gate": priority}, prob)
    assert by[0]["lf_errors"] == 2 and by[0]["fixes"] == by[0]["shared"] == 1
    assert pooled[0]["auroc"] == 1 and pooled[0]["average_precision"] == 1
    assert pooled[-1]["auroc"] == 0.5 and pooled[-1]["brier"] == 0.25
    assert [r["fix_rate"] for r in profiles if r["model"] == "gate"] == [0, 1]
    assert all(r["model"] != "Development rate" for r in profiles)


def test_strict_oracle_and_gate_quota_accounting() -> None:
    low = np.array([[False, False, True, True]])
    high = np.array([[True, False, False, True]])
    ranks = {
        g: oracle._ranked(low, high, np.zeros_like(low, dtype=float))
        for g in report.GATES.values()
    }
    row = {
        "k_rescue": 1,
        "k_lite": 2,
        "k_direct": 3,
        "rule": "optimized",
        "capacity": 3,
        "cap_ms": 3,
    }
    v = report._outcomes(ranks, row, np.array([1, 1, 2, 3, 9]))
    assert v["strict_oracle_pct"].item() == 75 and v["strict_use_pct"].item() == 25
    assert v["vs_lite_pp"].item() == 0 and v["vs_direct_pp"].item() == 25
    assert v["extra_shared_vs_lite_pp"].item() == -25
    assert "teacher_minus_rescue_pp" not in v
    with pytest.raises(ValueError, match="changed capacity"):
        report._outcomes(ranks, row, np.ones(5))


def test_overlap_uses_ratio_of_pooled_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(st, "HF", ("small", "large"))
    monkeypatch.setattr(st, "WEIGHTS", np.array([0.5, 0.5]))
    monkeypatch.setattr(report.b, "BUDGETS", (1, 2))
    a = np.arange(100).reshape(-1, 1) * np.ones((1, 2))
    scores = {
        rescue.NAME: a,
        report.pair.LITE: a,
        report.pair.DIRECT: a * np.array([-1, 1]),
    }
    rows = [
        {"hf": h, "rule": "capacity", "budget_lf": m, "capacity": (m - 1) * k}
        for m in (1, 2)
        for h, k in zip(st.HF, (1, 3))
    ]
    zero, active = report._overlap(scores, rows)
    assert zero["shared_with_lite_pct"] is None
    assert active["shared_with_lite_pct"] == 100
    assert active["shared_with_direct_pct"] == 75
