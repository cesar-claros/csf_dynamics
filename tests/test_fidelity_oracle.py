"""Check the post-hoc routing bounds, cost model and archived comparisons."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from dynamics import fidelity_oracle as oracle
from dynamics import fidelity_study as st
from dynamics import fidelity_time_budget as b


def test_call_types_and_perfect_fallback() -> None:
    low = np.array([[0, 1, 1, 0]], dtype=bool)
    high = np.array([[1, 0, 1, 0]], dtype=bool)
    values = oracle._counts(low, high, 4, np.ones(5, dtype=bool))
    for name in ("fix", "harm", "called_both_correct", "called_both_wrong"):
        assert values[name + "_pct"].item() == 25
    assert values["non_improving_pct"].item() == 75
    assert values["accuracy_pct"].item() == 50
    assert values["pair_oracle_pct"].item() == 75
    assert values["pair_use_pct"].item() == 25
    assert values["perfect_pct"].item() == 100
    assert values["perfect_use_pct"].item() == 50
    assert values["strict_oracle_pct"].item() == 75


def test_zero_budget_and_no_borrowing_between_batches() -> None:
    low = np.zeros((2, 4), dtype=bool)
    high = np.array([[1, 1, 1, 1], [0, 0, 0, 0]], dtype=bool)
    bypass = oracle._counts(low, high, 0, np.arange(5) == 0)
    assert oracle._summary(bypass)["fix_share_of_calls_pct"] is None
    assert not bypass["perfect_strict_pct"].any()
    assert not bypass["slot_gap_pp"].any()
    values = oracle._counts(low, high, 1, np.arange(5) <= 2)
    np.testing.assert_array_equal(values["strict_use_pct"], [50, 0])
    np.testing.assert_array_equal(values["perfect_strict_use_pct"], [50, 50])
    assert values["matched_oracle_pct"].mean() == 12.5
    assert values["stopping_pp"].mean() == 12.5
    assert values["budget_limited_pp"].mean() == 25


def test_nonmonotone_prices_can_preclude_a_smaller_quota() -> None:
    low = np.zeros((1, 4), dtype=bool)
    high = np.array([[1, 1, 0, 0]], dtype=bool)
    affordable = np.array([True, True, False, True, False])
    r = oracle._counts(low, high, 3, affordable)
    # The gate gets two fixes plus one neutral call at affordable k=3.
    # Only k=1 is both affordable and free of neutral calls.
    assert r["slot_oracle_pct"].item() == 50
    assert r["strict_oracle_pct"].item() == 25
    assert r["strict_gap_pp"].item() == -25
    with pytest.raises(ValueError, match="unaffordable"):
        oracle._counts(low, high, 2, affordable)


def test_rank_and_gap_identity_reproduce_original_prefixes() -> None:
    rng = np.random.default_rng(123)
    low, high = rng.random((2, 500)) > 0.3
    priority = rng.integers(0, 4, size=500).astype(float)
    perm = b.order(len(low))
    batches = perm.reshape(-1, b.BATCH)
    ranked = oracle._ranked(low[batches], high[batches], priority[batches])
    original = b.prefix_gain(priority, high.astype(int) - low, perm)
    for k in (0, 3, 18, 100):
        r = oracle._counts(*ranked, k, np.ones(b.BATCH + 1, dtype=bool))
        np.testing.assert_array_equal(r["accuracy_pct"] - r["lf_pct"], original[:, k])
        np.testing.assert_allclose(
            100 - r["accuracy_pct"],
            r["both_wrong_pct"]
            + r["budget_limited_pp"]
            + r["stopping_pp"]
            + r["ranking_missed_pp"]
            + r["harm_pct"],
        )
        np.testing.assert_allclose(
            r["matched_gap_pp"], r["ranking_missed_pp"] + r["harm_pct"]
        )
    with pytest.raises(ValueError, match="invalid batch"):
        oracle._ranked(*ranked, np.full_like(priority[batches], np.nan))


def test_supervision_pays_lite_prices_and_keeps_separate_decisions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    h = st.HF[0]
    prices = {b.key("FE-Lite", k): [1.5 if k < 3 else 4] for k in range(1, 101)}
    source = SimpleNamespace(anchor=[1], raw={h: {"calibration": prices}})
    monkeypatch.setattr(st, "HF", (h,))
    monkeypatch.setattr(st, "WEIGHTS", np.ones(1))
    rows = oracle._policies(
        {"full_capacity": [], "policies": []},
        [
            {
                "hf": h,
                "lineage": st.LINEAGE[h],
                "rule": "optimized",
                "budget_lf": 2,
                "cap_ms": 2,
                "capacity": 2,
                "k_lite": 2,
                "k_direct": 1,
                "over_lite": False,
                "over_direct": True,
            }
        ],
    )
    good = np.zeros((200, 1), dtype=bool)
    good[b.order(200)[:2]] = True
    correct = np.hstack((~good, good))
    scores = {"FE-Lite": good.astype(float), "FE-Direct": -good.astype(float)}
    _, (lite, direct) = oracle._evaluate(correct, scores, rows, source)
    assert lite["strict_oracle_pct"] == direct["strict_oracle_pct"] == 100
    assert lite["calls_pct"] == 2 and direct["calls_pct"] == 1
    assert lite["audit_overruns"] == 0 and direct["audit_overruns"] == 1
    assert direct["strict_gap_pp"] == 2
    assert direct["strict_gap_pp_lo"] == 1
    assert direct["strict_gap_pp_hi"] == 3
    with pytest.raises(ValueError, match="duplicate"):
        oracle._evaluate(correct, scores, rows * 2, source)


def test_fail_closed_for_missing_direct_and_inputs_as_output(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="missing full FE-Direct"):
        oracle._analyze(tmp_path, tmp_path / oracle.FOLDER, True)
    with pytest.raises(ValueError, match="separate"):
        oracle._analyze(tmp_path, tmp_path / st.FOLDER / "inside", False)
    (tmp_path / oracle.sup.FOLDER).mkdir()
    with pytest.raises(ValueError, match="complete the full"):
        oracle._supervision(tmp_path, SimpleNamespace())
