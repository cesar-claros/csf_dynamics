"""Small deterministic checks of the paired pilot analysis. No HPC files required."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import spearmanr

from dynamics import analyze_fidelity as af
from dynamics import fidelity as f


def test_ties_and_strict_reversals() -> None:
    acc = np.full((2, len(f.CSFS)), 0.4)
    flat = af.agreement(acc)
    assert flat["spearman"] is None and flat["comparable_pairs"] == 0
    assert flat["partner_over_shared_pp"] == 0
    acc[:, :3] = [[0.7, 0.7, 0.6], [0.6, 0.7, 0.8]]
    info = af.agreement(acc)
    assert info["strict_reversals"] == 2
    assert info["comparable_pairs"] == 2 + 3 * (len(f.CSFS) - 3)
    assert info["spearman"] == pytest.approx(spearmanr(*acc).statistic)
    assert info["r50_leaders"] == "MSR / MLS"
    assert info["vit_leaders"] == "Energy"
    assert info["shared_leaders"] == "MLS / Energy"
    assert info["partner_over_shared_pp"] == pytest.approx(5)
    stats = af.sensitivity(acc[None, None])
    assert np.allclose(stats["first_share"].sum(axis=-1), 1)
    assert np.allclose(stats["first_share"][0, 0, :3], [0.5, 0.5, 0])
    assert np.allclose(stats["rank"][0, 0, 0, :3], [1.5, 1.5, 3])


def test_stratified_draws_match_direct_routing() -> None:
    # One repeated confidence level crosses the cutoff. Class rows are interleaved.
    labels = np.array([0, 1, 0, 1, 0, 1])
    scores = np.column_stack([np.zeros(6), [1, 3, 0, 3, 0, 2]])
    correct = np.array(
        [[0, 1, 1], [1, 0, 1], [1, 0, 1], [0, 0, 1], [0, 1, 1], [0, 1, 1]], dtype=bool
    )
    cases = af.Cases(scores, correct, labels)
    rates = np.array([0, 50, 100])
    actual = af.resample(cases, rates, 15, seed=41)
    rng = np.random.default_rng(41)
    for draw in actual:
        idx = np.vstack(
            [np.flatnonzero(labels == c)[rng.integers(3, size=3)] for c in (0, 1)]
        ).ravel()
        lf, r, v = correct[idx].T
        assert np.allclose(draw[0], lf.mean())
        assert np.allclose(draw[2], np.array([r.mean(), v.mean()])[:, None])
        for s in range(2):
            x = scores[idx, s]
            cut = np.sort(x)[2]
            below, tied = x < cut, x == cut
            p = below + tied * ((3 - below.sum()) / tied.sum())
            for h, hf in enumerate((r, v)):
                expected = ((1 - p) * lf + p * hf).mean()
                assert draw[1, h, s] == pytest.approx(expected)
    with pytest.raises(ValueError, match="balanced"):
        af.resample(af.Cases(scores, correct, np.array([0, 0, 0, 0, 0, 1])), rates, 2)


def test_crossover_excludes_agreement_and_shared_calls() -> None:
    scores = np.array([[0, 0], [1, 3], [3, 1], [2, 2]])
    correct = np.array([[0, 0, 1], [0, 1, 0], [0, 0, 1], [1, 1, 1]], dtype=bool)
    cases = af.Cases(scores, correct, np.array([0, 0, 1, 1]))
    a = np.array([[0.5, 0.25], [0.5, 0.75]])
    result = af.crossover(cases, 50, a, np.stack([a, a[:, ::-1]]))
    assert result["strict_crossover"]
    assert result["shared_calls"] == result["distinct_calls_each"] == 1
    assert result["a_only_r50_right_vit_wrong"] == 1
    assert result["b_only_vit_right_r50_wrong"] == 1
    assert result["difference_of_differences_pp"] == 50
    assert result["bootstrap_same_strict_direction"] == 0.5


def test_tables_keep_partner_order_and_detect_edits(tmp_path: Path) -> None:
    scores = np.tile(np.arange(10)[:, None], (1, len(f.CSFS)))
    scores[:4, 1] = [2, 3, 0, 1]
    lf = np.arange(10) >= 4
    hf = np.column_stack([np.arange(10) < 2, np.arange(10) // 2 == 1])
    tables = f.development_tables(scores, lf, hf)
    f.write_report(tmp_path, tables)
    for name, rows in tables.items():
        af._check_csv(tmp_path / f"{name}.csv", rows)
    csv_path = tmp_path / "rate_exact.csv"
    bad = [dict(r) for r in tables["rate_exact"]]
    bad[0]["accuracy"] += 0.01
    with pytest.raises(ValueError, match="accuracy"):
        af._check_csv(csv_path, bad)
    curves = af._grids(tables, tmp_path)
    assert curves["rate_exact"].shape == (10, 2, 23)
    assert curves["compute_ceiling"].shape == (6, 2, 23)
    with (tmp_path / "paired_scores.csv").open() as fp:
        paired = list(csv.DictReader(fp))
    assert len(paired) == 736
    mls = next(
        r
        for r in paired
        if r["table"] == "rate_exact" and r["budget"] == "20" and r["csf"] == "MLS"
    )
    assert float(mls["places_gained_on_vit"]) == 22
    assert float(mls["vit_accuracy_pct"]) == 80
