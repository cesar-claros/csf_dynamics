"""Hybrid regression, fold isolation, serving, budgets and full panel replay."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from dynamics import fidelity_conditional_model as conditional
from dynamics import fidelity_distillation as old
from dynamics import fidelity_hybrid as runner
from dynamics import fidelity_hybrid_fit as fit
from dynamics import fidelity_hybrid_model as model
from dynamics import fidelity_hybrid_report as report
from dynamics import fidelity_hybrid_timing as live
from dynamics import fidelity_student as student
from dynamics import fidelity_study as st
from dynamics import fidelity_time_budget as b
from dynamics.zoo_list import file_hash


def _model() -> model.Model:
    rng = np.random.default_rng(444)
    knots = np.zeros((13, len(student.PLAN["knots"])), dtype=np.float32)

    def values(*shape: int) -> np.ndarray:
        return rng.normal(0.0, 0.01, shape).astype(np.float32)

    lite = student.Student(knots, values(student.WIDTH, model.H), values(model.H))
    n = 1 + model.H * 2
    head = conditional.Model(knots, values(conditional.WIDTH, n), values(n))
    return model.Model(lite, head, values(model.H, 5))


def test_fit_learns_signed_residual_and_falls_back_to_lite() -> None:
    rng = np.random.default_rng(9)
    q = rng.random((1000, model.H))
    y = np.zeros((len(q), model.H + 1), bool)
    y[:, 1:] = q > 0.5
    lite = rng.normal(0, 0.025, q.shape)
    inputs = lite, lite, q
    params = model.fit(inputs, y)
    assert (params[:, 3] > 0).all()
    score = model.predict(inputs, params)
    assert np.mean((score - y[:, 1:]) ** 2) < 0.1
    np.testing.assert_allclose(
        model.predict(inputs, np.zeros_like(params)), lite, atol=1e-7
    )
    constant = model.fit((lite, lite, np.zeros_like(q)), y)
    np.testing.assert_array_equal(constant[:, 2:], 0)
    with pytest.raises(ValueError, match="probability"):
        model.fit((lite, lite, q + 1), y)
    with pytest.raises(ValueError, match="aligned"):
        model.fit((lite[:-1], lite, q), y)
    with pytest.raises(ValueError, match="boolean"):
        model.fit(inputs, y.astype(int))


def test_inner_fits_exclude_both_validation_folds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fold = np.repeat(np.arange(5), 10)
    x = fold[:, None].astype(float)
    y = np.ones((len(x), model.H + 1), bool)
    held_counts = []

    def teacher(a: np.ndarray, gain: np.ndarray, ids: np.ndarray) -> np.ndarray:
        np.testing.assert_array_equal(a[:, 0], ids)
        assert len(set(ids)) == 3
        return gain

    def lite(a: np.ndarray, soft: np.ndarray) -> SimpleNamespace:
        assert len(soft) == len(a)

        def predict(z: np.ndarray) -> np.ndarray:
            assert not set(a[:, 0]).intersection(z[:, 0])
            return np.full((len(z), model.H), a[:, 0].mean())

        return SimpleNamespace(predict=predict)

    def head(a: np.ndarray, z: np.ndarray, c: np.ndarray) -> SimpleNamespace:
        held_counts.append(len(a))
        assert np.array_equal(a, z)

        def predict(v: np.ndarray, _: np.ndarray) -> tuple:
            assert not set(a[:, 0]).intersection(v[:, 0])
            return np.full((len(v), model.H), a[:, 0].mean()), np.full(
                (len(v), 2 * model.H + 1), c[:, 1].mean()
            )

        return SimpleNamespace(predict=predict)

    monkeypatch.setattr(student, "teacher_oof", teacher)
    monkeypatch.setattr(student, "fit", lite)
    monkeypatch.setattr(conditional, "fit", head)
    source = SimpleNamespace(
        dev=SimpleNamespace(correct=y, scores=x),
        fold=fold,
        lite=SimpleNamespace(knots=x),
        oof=np.zeros((len(x), model.H)),
    )
    y[fold == 1, 1] = False
    data = model._inner(source, x, x)
    assert held_counts == [30] * 10
    assert np.all(data[1, 2, fold != 1] == 1)
    for i in range(5):
        assert np.isnan(data[i][:, fold == i]).all()
        for j in range(5):
            if j != i:
                np.testing.assert_allclose(data[i, :2, fold == j], (10 - i - j) / 3)
    base = {
        "oof": source.oof,
        "oof_q": source.oof,
        "knots": x,
        "logits": x,
        "fold": fold,
    }
    params, scores = model.train(source, x, base)
    # Changing held labels affects the final refit but cannot affect those
    # same rows' excluded-fold scores.
    y[fold == 1, 1] = True
    updated, after = model.train(source, x, base)
    assert not np.array_equal(updated, params)
    np.testing.assert_array_equal(scores[fold == 1], after[fold == 1])
    with pytest.raises(ValueError, match="fold"):
        model.train(source, x, dict(base, fold=fold[::-1]))


def test_fused_gate_and_weight_export(tmp_path: Path) -> None:
    head = _model()
    spec = {"plan": model.PLAN}
    old._save(tmp_path / "fit", spec, {}, head.arrays())
    lock = {"fit": file_hash(tmp_path / "fit/manifest.json")}
    b.lock(tmp_path / "policy_lock.json", lock)
    restored = model.load_model(tmp_path)
    generator = torch.Generator().manual_seed(54)
    z = torch.randn(100, 1000, generator=generator)
    x = torch.randn(100, 512, generator=generator)
    packed = student.inputs(z, x).numpy()
    reference = fit._reference(head, packed, z.numpy())
    checks = fit.check_cpu(restored, z.numpy(), x.numpy(), reference)
    assert checks["max_abs"] < 1e-5
    assert checks["archive_overlap"] == 1
    with pytest.raises(ValueError, match="partner"):
        model.Gate(head, model.H, z.device)
    with pytest.raises(ValueError, match="ranking"):
        fit.check_cpu(head, z.numpy(), x.numpy(), -reference)
    (tmp_path / "fit/manifest.json").write_text("{}")
    with pytest.raises(ValueError, match="changed"):
        model.load_model(tmp_path)


def _dev() -> fit.Development:
    curves = {
        b.key(report.NAMES[t], k): [ms] * 3
        for t, values in (
            ("conditional", [1.1, 2.8, 1.9]),
            ("lite", [1.1, 1.9, 2.6]),
        )
        for k, ms in enumerate(values, 1)
    }
    rng = np.random.default_rng(41)
    correct = np.ones((400, model.H + 1), bool)
    values = rng.random((len(correct), model.H))
    scores = {k: values for k in report.NAMES}
    return fit.Development(
        _model(),
        {},
        scores,
        correct,
        {h: {"calibration": curves} for h in st.HF},
        1.0,
        "cpu",
    )


def test_nonmonotone_prices_ties_and_live_audit() -> None:
    dev = _dev()
    h = st.HF[0]
    rows = {r["rule"]: r for r in report.choices(dev, h) if r["budget_lf"] == 2}
    assert rows["capacity"]["k_hybrid"] == 3
    assert rows["capacity"]["k_lite"] == 2
    assert rows["matched"]["k_hybrid"] == 1
    assert rows["optimized"]["k_hybrid"] == 0
    assert rows["capacity_plus_0.25ms"]["k_hybrid"] == 1
    assert rows["capacity_plus_0.25ms"]["k_lite"] == 2
    assert "all_pass" not in rows["capacity"]
    assert rows["capacity"]["pricing"] == report.PROXY
    prices = {b.key(model.NAME, 1): [2.1] * 3}
    choices = report.choices(dev, h, prices)
    ops = live._audit_ops(choices)
    raw = {
        "hf": h,
        "choices": choices,
        "calibration": prices,
        "run_sha256": "digest",
        "audit": {op: [1.0] * 3 for op in ops},
    }
    design = {"ks": [1], "calibration": 3, "audit": 3}
    raw["audit"][b.key(model.NAME, 1)] = [4.1] * 3
    live._verify(raw, dev, design, h, "digest")
    audited = live._audit(raw)
    assert all(r["k_hybrid"] == 0 for r in audited if r["budget_lf"] == 2)
    assert not all(r["all_pass"] for r in audited)
    assert all(r["pass_lite"] for r in audited)
    raw["choices"][0]["k_hybrid"] = 1
    with pytest.raises(ValueError, match="changed quotas"):
        live._verify(raw, dev, design, h, "digest")
    raw["calibration"].clear()
    with pytest.raises(ValueError, match="calibration"):
        live._verify(raw, dev, design, h, "digest")


@pytest.mark.parametrize("measured", [False, True])
def test_panel_replays_oracle_and_intervals(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, measured: bool
) -> None:
    monkeypatch.setitem(b.PLAN, "bootstrap_draws", 40)
    dev = _dev()
    dev.correct[::4, 0] = False
    dev.correct[::8, 1:] = False
    curves, policies = {}, []
    samples = {b.key(model.NAME, 1): [1.1] * 3} if measured else None
    for hf in st.HF:
        curves[hf] = report.prices(dev, hf, samples)
        rows = report.choices(dev, hf, samples)
        if measured:
            rows = live._audit(
                {
                    "choices": rows,
                    "audit": {op: [1.0] * 3 for op in live._audit_ops(rows)},
                }
            )
        policies.extend(rows)
    runner._development(tmp_path, dev, policies)
    detail, pooled = report.compare(dev.correct, dev.scores, policies, curves)
    report.publish(tmp_path, detail, pooled, 540)
    with (tmp_path / "by_partner.csv").open() as f:
        assert len(list(csv.DictReader(f))) == 540
    assert (tmp_path / "sensitivity_pooled.csv").exists() != measured
    assert (tmp_path / "summary.md").exists()
    for r in pooled:
        assert r["n_hf"] == 30
        assert r["hybrid_accuracy_pct"] == pytest.approx(
            r["lf_pct"] + r["hybrid_fix_pct"] - r["hybrid_harm_pct"]
        )
        assert r["strict_oracle_pct"] == pytest.approx(
            r["lf_pct"] + r["strict_use_pct"]
        )
        if r["rule"] == "matched":
            for t in report.CONTROLS:
                for suffix in ("", "_lo", "_hi"):
                    assert r["vs_" + t + "_pp" + suffix] == 0
        if r["rule"] == "capacity" and r["budget_lf"] == 2:
            assert r["strict_use_pct"] == pytest.approx(3)
            assert r["hybrid_calls_pct"] == pytest.approx(1 if measured else 3)
    assert len(pooled) == 36
    with pytest.raises(ValueError, match="grid"):
        report.compare(dev.correct, dev.scores, policies[:-1], curves)
    args = argparse.Namespace(out=tmp_path, out_root=tmp_path, replay=True)
    with pytest.raises(ValueError, match="policy lock"):
        runner._run(args, {}, {})


def test_output_protection(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import sys

    for dest in (
        tmp_path,
        tmp_path / "fidelity_conditional" / "nested",
        tmp_path / "old",
    ):
        dest.mkdir(exist_ok=True, parents=True)
        (dest / "keep").write_text("unchanged")
        monkeypatch.setattr(
            sys, "argv", ["hybrid", "--out-root", str(tmp_path), "--out", str(dest)]
        )
        with pytest.raises(SystemExit):
            runner.main()
        assert (dest / "keep").read_text() == "unchanged"


def test_device_score_order_and_audit_replay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dev = _dev()
    monkeypatch.setattr(live.timing, "DEVICE", torch.device("cpu"))
    rng = np.random.default_rng(27)
    z = rng.normal(size=(200, 1000)).astype(np.float32)
    x = rng.normal(size=(200, 512)).astype(np.float32)
    packed = student.inputs(torch.from_numpy(z), torch.from_numpy(x))
    expected = fit._reference(dev.hybrid, packed.numpy(), z)
    values = runner._score_device(
        dev.hybrid, {"logits": z, "features": x, "lite": expected}
    )
    assert runner._check_scores(values, expected)["min_top20_overlap"] == 1
    with pytest.raises(ValueError, match="differ"):
        runner._check_scores(values[::-1], expected)
    design = live.timing._design(True)
    args = argparse.Namespace(out=tmp_path, replay=True)
    run = {"design": design}
    b.lock(tmp_path / "run.json", run)
    for hf in design["partners"]:
        times = {b.key(model.NAME, k): [1.5] * 3 for k in design["ks"]}
        rows = report.choices(dev, hf, times)
        raw = {
            "hf": hf,
            "choices": rows,
            "calibration": times,
            "run_sha256": file_hash(tmp_path / "run.json"),
            "audit": {op: [1.0] * 3 for op in live._audit_ops(rows)},
        }
        b.lock(tmp_path / "raw" / (hf + ".json"), raw)
    audited, costs, digests = live.measure(args, dev, {}, run)
    assert len(audited) == 36 and len(digests) == 2
    assert len(costs) == 2 and (tmp_path / "overhead.csv").exists()
    assert all(r["all_pass"] for r in audited)
    with (tmp_path / "overhead.csv").open() as f:
        assert len(list(csv.DictReader(f))) == 10
