"""Direct conditional fits, inference parity and equal-budget policies."""

from __future__ import annotations

import csv
import json
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from dynamics import fidelity_conditional as runner
from dynamics import fidelity_conditional_model as model
from dynamics import fidelity_conditional_report as report
from dynamics import fidelity_student as student
from dynamics import fidelity_study as st
from dynamics import fidelity_time_budget as b
from dynamics.fidelity_conditional_fit import NAMES


def test_conditional_fit_splits_labels_by_lf_outcome() -> None:
    rng = np.random.default_rng(187)
    x = np.column_stack((rng.normal(size=(300, 3)), np.ones(300)))
    low = x[:, 0] > 0
    high = np.where(low, x[:, 1] < 0, x[:, 2] > 0)
    y = np.column_stack((low, high, ~high))
    theta = model._conditional_logits(x, y)
    assert theta.shape == (4, 5)
    np.testing.assert_array_equal(
        theta[:, 1:3], model.rescue._logistic(x[~low], y[~low, 1:])
    )
    np.testing.assert_array_equal(
        theta[:, 3:], model.rescue._logistic(x[low], ~y[low, 1:])
    )
    y[low, 1:] = ~y[low, 1:]
    other = model._conditional_logits(x, y)
    np.testing.assert_array_equal(theta[:, :3], other[:, :3])
    assert not np.allclose(theta[:, 3:], other[:, 3:])
    with pytest.raises(ValueError, match="LF errors"):
        model._conditional_logits(x[low], y[low])


def test_fold_exclusion(monkeypatch: pytest.MonkeyPatch) -> None:
    fold = np.arange(100) % 5
    x = np.zeros((100, 2))
    y = np.ones((100, model.H + 1), bool)

    def fake_fit(
        packed: np.ndarray, logits: np.ndarray, correct: np.ndarray
    ) -> SimpleNamespace:
        mean = correct[:, 1:].mean(0)

        def predict(a: np.ndarray, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            v = np.tile(mean, (len(a), 1))
            return v, np.column_stack((v[:, :1], v, v))

        return SimpleNamespace(predict=predict)

    monkeypatch.setattr(model, "fit", fake_fit)
    y[fold == 1, 2] = False
    _, gain, q = model.train(x, x, y, fold)
    np.testing.assert_array_equal(gain, q)
    assert np.all(gain[fold == 1] == 1)
    assert np.all(gain[fold != 1, 1] == 0.75)
    with pytest.raises(ValueError, match="folds"):
        model.train(x, x, y, fold % 4)


def _model() -> model.Model:
    rng = np.random.default_rng(9)
    theta = rng.normal(0, 0.005, size=(model.WIDTH, 1 + 2 * model.H))
    return model.Model(
        np.zeros((13, 13), np.float32),
        theta.astype(np.float32),
        np.zeros(theta.shape[1], np.float32),
    )


def test_gate_matches_batch_and_uses_full_logits() -> None:
    head = _model()
    generator = torch.Generator().manual_seed(39)
    z = torch.randn(100, 1000, generator=generator)
    features = torch.randn(100, 512, generator=generator).relu()
    packed = student.inputs(z, features).numpy()
    gain, prob = head.predict(packed, z.numpy())
    for j in (0, 8, 29):
        gate = model.Gate(head, j, z.device)
        v, p = gate.score(z, features)
        np.testing.assert_allclose(
            p.numpy(), prob[:, [0, j + 1, j + 1 + model.H]], atol=1e-6
        )
        np.testing.assert_allclose(v.numpy(), gain[:, j], atol=1e-6)
        e, q, r = p.T
        torch.testing.assert_close(gate(z, features), e * q - (1 - e) * r)
        torch.testing.assert_close(
            e * q + e * (1 - q) + (1 - e) * r + (1 - e) * (1 - r), torch.ones_like(e)
        )
    # Swap two non-top logits, leaving all feature and logit summaries unchanged.
    idx = z[0].argsort()[:2]
    other = z.clone()
    other[0, idx] = z[0, idx.flip(0)]
    np.testing.assert_allclose(
        student.inputs(other, features).numpy(), packed, atol=1e-6
    )
    assert not np.allclose(head.predict(packed, other.numpy())[0][0], gain[0])
    with pytest.raises(ValueError, match="partner"):
        model.Gate(head, -1, z.device)


def _prices() -> dict:
    return {
        b.key(NAMES[t], k): [ms] * 3
        for t, values in (("conditional", [1.1, 2.5, 1.8]), ("lite", [1.1, 1.7, 2.5]))
        for k, ms in enumerate(values, 1)
    }


def test_count_intersection_audit_and_nonmonotone_oracles() -> None:
    y = np.ones((100, 1 + len(st.HF)), bool)
    scores = {t: np.zeros(y[:, 1:].shape) for t in NAMES}
    h = st.HF[0]
    rows = report.choices(h, (scores, y), _prices(), 1.0)
    cap, match, best = [r for r in rows if r["budget_lf"] == 2]
    assert cap["k_conditional"] == 3 and cap["k_rescue"] == 2
    assert all(match["k_" + t] == 1 and best["k_" + t] == 0 for t in NAMES)
    assert all(r["k_lite"] == r["k_direct"] for r in rows)
    times = {op: [1.0] * 3 for op in report.audit_ops(rows)}
    times[b.key(model.NAME, 3)] = [10.0] * 3
    result = report.audit([cap], times)[0]
    assert not result["all_pass"] and result["pass_lite"]
    assert result["k_conditional"] == 3 and "all_pass" not in cap
    low = np.ones((1, 100), bool)
    low[:, :2] = False
    ranks = {tag: (low, np.ones_like(low)) for tag in NAMES}
    values = report._outcomes(ranks, cap, report._prices(_prices(), 1.0))
    assert values["conditional_strict_oracle_pct"].item() == 99
    assert values["lite_strict_oracle_pct"].item() == 100
    assert values["strict_oracle_pct"].item() == 100
    assert values["conditional_fix_pct"].item() == 2
    assert values["oracle_gap_pp"].item() == 0
    assert values["conditional_strict_gap_pp"].item() == -1


def test_full_panel_replay_and_locks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rng = np.random.default_rng(93)
    n = 400
    correct = rng.random((n, 1 + model.H)) > 0.35
    p = {k: rng.random((n, model.H)) for k in ("error", "q", "harm", "rescue_q")}
    e = p["error"]
    gain = e * p["q"] - (1 - e) * p["harm"]
    data = {**p, **{t: gain for t in NAMES}}
    monkeypatch.setitem(b.PLAN, "bootstrap_draws", 40)
    run = {"design": {"ks": [1, 2, 3], "calibration": 3, "audit": 3}, "anchor_ms": 1.0}
    b.lock(tmp_path / "run.json", run)
    records = {}
    for h in st.HF:
        rows = report.choices(h, (data, correct), _prices(), 1.0)
        raw = {
            "hf": h,
            "choices": rows,
            "calibration": _prices(),
            "run_sha256": "expected",
            "audit": {op: [1.0] * 3 for op in report.audit_ops(rows)},
        }
        runner._verify(raw, run, h, "expected", (data, correct))
        records[h] = raw
        b.lock(tmp_path / "raw" / (h + ".json"), raw)
    policies = runner._lock(tmp_path, records)
    assert len(policies) == 540
    report.evaluate(tmp_path, correct, data, policies, (records, 1.0))
    runner.plots.draw(tmp_path, "capacity")
    assert (tmp_path / "capacity.png").is_file()
    with (tmp_path / "pooled.csv").open() as f:
        pooled = list(csv.DictReader(f))
    assert len(pooled) == 36
    for r in pooled:
        assert int(r["n_hf"]) == 30
        if r["rule"] == "matched":
            for suffix in ("", "_lo", "_hi"):
                assert float(r["vs_lite_pp" + suffix]) == 0
    with (tmp_path / "by_partner.csv").open() as f:
        by = list(csv.DictReader(f))
    assert len(by) == 540
    for r in by:
        assert float(r["conditional_accuracy_pct"]) == pytest.approx(
            float(r["lf_pct"])
            + float(r["conditional_fix_pct"])
            - float(r["conditional_harm_pct"])
        )
    # A sorted JSON reload must leave decisions and CSV column order intact.
    h = st.HF[0]
    restored = json.loads((tmp_path / "raw" / (h + ".json")).read_text())
    runner._verify(restored, run, h, "expected", (data, correct))
    assert list(restored["choices"][0]) == list(records[h]["choices"][0])
    restored["choices"][0]["k_lite"] = 1
    with pytest.raises(ValueError, match="changed policy"):
        runner._verify(restored, run, h, "expected", (data, correct))
    with pytest.raises(ValueError, match="priorities"):
        report.evaluate(
            tmp_path,
            correct,
            {**data, "conditional": gain + 1},
            policies,
            (records, 1.0),
        )


def _fixture() -> runner.Fit:
    params = _model()
    head = student.Student(
        params.knots,
        params.coef[: student.WIDTH, 1 : 1 + model.H],
        params.bias[1 : 1 + model.H],
    )
    return runner.Fit(
        params,
        {k: head for k in report.CONTROLS},
        head,
        {k: np.zeros((300, model.H)) for k in NAMES},
        (np.zeros((2 * model.H, model.H)), np.zeros(model.H)),
    )


def test_live_scores_restore_test_order_and_all_heads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    timing = runner.timing
    monkeypatch.setattr(timing, "DEVICE", torch.device("cpu"))
    generator = torch.Generator().manual_seed(41)
    z = torch.randn(300, 1000, generator=generator)
    x = torch.randn(300, 512, generator=generator).relu()
    labels = z.argmax(1)
    cases = SimpleNamespace(
        ids=list(range(300)),
        labels=labels.tolist(),
        dataset=lambda transform: torch.utils.data.TensorDataset(
            torch.arange(300), labels
        ),
    )
    monkeypatch.setattr(runner.pilot, "panel_sets", lambda path: (None, None, cases))
    monkeypatch.setattr(runner.panel, "_saved_cases", lambda *args: cases)
    monkeypatch.setattr(
        runner.zoo, "load_model", lambda entry: (torch.nn.Identity(), None)
    )
    monkeypatch.setattr(timing, "_resnet18", lambda low: lambda i: (z[i], x[i]))
    fit = _fixture()
    args = Namespace(out_root=tmp_path, imagenet_dir=tmp_path, workers=0)
    sample = st.Sample(
        np.zeros((300, 23)), labels.numpy(), np.ones((300, model.H + 1), bool)
    )
    result = runner._extract(args, {}, fit, sample)
    np.testing.assert_array_equal(result["logits"], z.numpy())
    np.testing.assert_array_equal(result["features"], x.numpy())
    packed = student.inputs(z, x).numpy()
    gain, prob = fit.conditional.predict(packed, z.numpy())
    np.testing.assert_allclose(result["conditional"], gain, atol=1e-6)
    np.testing.assert_allclose(result["q"], prob[:, 1 : 1 + model.H], atol=1e-6)
    np.testing.assert_allclose(result["harm"], prob[:, 1 + model.H :], atol=1e-6)
    for tag in report.CONTROLS:
        np.testing.assert_allclose(
            result[tag], fit.controls[tag].predict(packed), atol=1e-6
        )
    cases.ids.reverse()
    monkeypatch.setattr(
        runner.panel,
        "_saved_cases",
        lambda *args: SimpleNamespace(ids=list(range(300))),
    )
    with pytest.raises(ValueError, match="image order"):
        runner._extract(args, {}, fit, sample)


def test_smoke_exercises_cascade_resume_and_no_test_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    timing = runner.timing
    fit = _fixture()
    design = timing._design(True)
    source = SimpleNamespace(
        anchor=[1.0], dev=SimpleNamespace(correct=np.ones((300, 31), bool))
    )
    entries = {h: {"id": h} for h in design["partners"]}
    args = Namespace(
        out=tmp_path,
        out_root=tmp_path,
        smoke=True,
        replay=False,
        fit_only=False,
        lf_checkpoint=None,
    )
    generator = torch.Generator().manual_seed(834)
    images = [torch.randn(100, 1512, generator=generator) for _ in range(6)]
    setup = SimpleNamespace(
        lf=lambda x: (x[:, :1000], x[:, 1000:]), images=images, source=tmp_path
    )

    def measure(
        pair: runner.timing.Cascade,
        batches: list[torch.Tensor],
        operations: list[str],
        warmups: int,
        seed: int,
    ) -> dict:
        batch = batches[0]
        for op in operations:
            assert pair.run(op, batch, pair.lf(batch)).shape == (100,)
        return {op: [1.1] * len(batches) for op in operations}

    monkeypatch.setattr(timing, "DEVICE", torch.device("cpu"))
    monkeypatch.setattr(timing, "_hardware", lambda: {"gpu": "test"})
    monkeypatch.setattr(timing, "_measure", measure)
    monkeypatch.setattr(timing, "_check_predictions", lambda *args: 0)
    monkeypatch.setattr(
        runner.zoo, "load_model", lambda entry: (torch.nn.Identity(), None)
    )
    monkeypatch.setattr(runner.sup, "_prepare", lambda *args: (setup, {}))
    monkeypatch.setattr(runner.train, "prepare", lambda *args: fit)
    b.lock(tmp_path / "fit" / "manifest.json", {})
    runner._run(args, entries, source, design)
    assert not (tmp_path / "test").exists()
    before = (tmp_path / "policies.csv").read_bytes()
    args.replay = True
    runner._run(args, {}, source, design)
    assert (tmp_path / "policies.csv").read_bytes() == before
    block = tmp_path / "raw" / (design["partners"][0] + ".json")
    raw = json.loads(block.read_text())
    raw["audit"]["LF"][0] = 0.9
    block.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="changed"):
        runner._run(args, {}, source, design)
