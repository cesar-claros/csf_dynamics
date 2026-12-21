"""Numerical and experimental controls for the GPU time-budget study."""

from pathlib import Path

import numpy as np
import pytest
import torch

from dynamics import fidelity_estimation as fe
from dynamics import fidelity_live as live
from dynamics import fidelity_study as st
from dynamics import fidelity_time_budget as budget
from dynamics import fidelity_timing as timing
from dynamics import scores


def test_online_scores_match_original_panel_recipes() -> None:
    rng = torch.Generator().manual_seed(109)
    train, x = torch.randn(420, 48, generator=rng).split([400, 20])
    w = torch.randn(10, 48, generator=rng) / 5
    b = torch.randn(10, generator=rng)
    y = torch.arange(10).repeat(40)
    logits, z = train @ w.T + b, x @ w.T + b
    expected, errors = scores.all_scores(train, y, logits, w, b, x, z, 10)
    assert not errors
    ref = {"feature": train, "labels": y, "logits": logits}
    with torch.inference_mode():
        bank = live.FeatureBank(ref, w, b, torch.device("cpu"))
        values = live.scores23(z, x, bank)
    assert values.shape == (len(x), 23)
    for j, name in enumerate(scores.ALL_CSFS):
        np.testing.assert_allclose(
            values[:, j], expected[name], rtol=1e-7, atol=1e-8, err_msg=name
        )


def test_single_deployed_head_matches_all_heads() -> None:
    rng = np.random.default_rng(0)
    z = torch.randn(9, 10, dtype=torch.double)
    x = rng.normal(size=(len(z), 23))
    x[:, :8] = live.scores8(z)
    knots = np.array([0.1, 0.5])
    d = len(x[0]) * (len(knots) + 1)
    shape = (len(st.HF), len(fe.GATES))
    coef = rng.normal(size=(d, *shape))
    coef[8 * 3 :, :, fe.GATES.index("FE-8")] = 0
    model = {
        "reference": np.sort(np.repeat(x, 2, axis=0), axis=0),
        "knots": knots,
        "scale": rng.uniform(0.2, 2, d),
        "center": rng.normal(size=d),
        "coef": coef,
        "intercept": rng.normal(size=shape),
        "gates": np.array(fe.GATES),
        "csfs": np.array(scores.ALL_CSFS),
        "hf": np.array(st.HF),
    }
    target = fe.predict(model, x)
    for name in budget.GATES:
        for h in [0, 29]:
            gate = live.Gate(model, h, name, torch.device("cpu"))
            actual = (
                gate.project(torch.tensor(x))
                if name == "FE-23"
                else gate(z, torch.empty(0), None)
            )
            np.testing.assert_allclose(
                actual, target[:, h, fe.GATES.index(name)], atol=1e-12
            )


def test_prefixes_preserve_batch_quotas_ties_and_harms() -> None:
    priority = np.r_[np.arange(100), np.full(100, 200)]
    gain = np.zeros(200, dtype=np.int8)
    gain[[99, 101]] = 1
    gain[[98, 100]] = -1
    curves = budget.prefix_gain(priority, gain, np.arange(200))
    assert curves.shape == (2, 101)
    assert curves[:, :3].tolist() == [[0, 1, 0], [0, -1, 0]]
    assert (curves[:, -1] == 0).all()


def test_decision_uses_measured_cascade_not_fraction_or_gate_only() -> None:
    # k=1 is slower than k=2. k=3 has an over-budget tail. Equal gains prefer k=2.
    prices: dict[int, list[float]] = {
        1: [3.0] * 5,
        2: [1.9] * 5,
        3: [1, 1, 1, 1, 4],
        4: [2.0] * 5,
    }
    gain = np.array([0, 10, 5, 12, 5])
    assert budget.choose(prices, gain, 1) == (0, 0)
    assert budget.choose(prices, gain, 2) == (2, 4)
    assert budget.choose(prices, -gain, 2) == (0, 4)
    with pytest.raises(ValueError):
        budget.choose({1: [float("nan")]}, gain, 1)


def test_live_cascade_calls_hf_only_on_selected_rows() -> None:
    calls = []

    def lf(x):
        return x, x

    def hf(x):
        calls.append(x.clone())
        return x.flip(1)

    z = torch.tensor([[1.0, 0], [0.0, 2.0], [0.2, 0.0], [0.0, 0.2]])
    gate = live.Gate({}, 0, "MSR", torch.device("cpu"))
    cascade = timing.Cascade(lf, hf, {"MSR": gate}, None)
    assert cascade.run("LF", z).tolist() == [0, 1, 0, 1]
    assert calls == []
    assert cascade.run("MSR:1", z).tolist() == [0, 1, 1, 1]
    torch.testing.assert_close(calls[0], z[2:3])
    assert cascade.run("MSR:4", z).tolist() == [1, 0, 1, 0]


def test_lock_is_idempotent_and_rejects_changes(tmp_path: Path) -> None:
    path = tmp_path / "lock.json"
    budget.lock(path, {"k": 5})
    budget.lock(path, {"k": 5})
    with pytest.raises(ValueError):
        budget.lock(path, {"k": 6})


def test_timer_interleaves_and_excludes_warmups(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = []
    syncs = []

    class Recorder:
        def lf(self, x):
            return x, x

        def run(self, name, x, cached):
            calls.append((name, int(x[0])))
            return x

    monkeypatch.setattr(torch.cuda, "synchronize", lambda dev: syncs.append(dev))
    actions = ["gate:MSR", "prefix:MSR", "LF", "HF", "MSR:7"]
    batches = [torch.tensor([i]) for i in range(5)]
    times = timing._measure(Recorder(), batches, actions, 2, 9)  # type: ignore[arg-type]
    assert len(calls) == 7 * len(actions)
    assert all(len(t) == 5 and min(t) > 0 for t in times.values())
    assert len(syncs) >= 2 * 5 * len(actions)
    for i in range(len(batches)):
        block = calls[(2 + i) * len(actions) : (3 + i) * len(actions)]
        assert set(block) == {(name, i) for name in actions}


def _fake_dev() -> tuple[np.ndarray, np.ndarray]:
    n = 200
    priorities = np.zeros((n, len(st.HF), len(fe.GATES)))
    correct = np.ones((n, len(st.MODELS)), dtype=bool)
    correct[:, 0] = False
    return priorities, correct


def test_resume_one_block_and_audit_has_no_effect_on_choice(tmp_path: Path) -> None:
    design = timing._design(True)
    spec = {"design": design}
    first = design["partners"][0]
    run: dict = {"spec": spec, "anchor": [1.0] * 3}
    dev = _fake_dev()
    budget.lock(tmp_path / "run.json", run)
    times = {k: [1.7] * 3 for k in timing._operations(design)}
    choices = budget.decisions(first, dev, times, run["anchor"])
    audit = {k: [2.1] * 3 for k in timing._audit_ops(choices)}
    raw = {
        "hf": first,
        "calibration": times,
        "audit": audit,
        "choices": choices,
        "run_sha256": timing.zoo_list.file_hash(tmp_path / "run.json"),
    }
    budget.lock(tmp_path / "raw" / f"{first}.json", raw)
    _, blocks = timing._load(tmp_path, spec, dev)
    assert list(blocks) == [first]
    row = next(r for r in choices if r["budget_lf"] == 2)
    checked = budget._audit(row, blocks[first])
    assert checked["p90_over"] and checked["k"] == 100
    with pytest.raises(ValueError, match="changed"):
        timing._load(tmp_path, {"design": timing._design(False)}, dev)
    del raw["calibration"]["LF"]
    with pytest.raises(ValueError, match="incomplete"):
        timing._verify_block(raw, run, dev, first)


def test_report_locks_before_test_and_pools_paired_differences(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import csv

    dev = _fake_dev()
    sample = st.Sample(np.zeros((200, 23)), np.zeros(200), dev[1])

    def held_out(_source):
        assert (tmp_path / "policy_lock.json").is_file()
        return sample

    monkeypatch.setattr(budget.resampling, "test_sample", held_out)
    monkeypatch.setattr(fe, "predict", lambda model, x: dev[0])
    times = {k: [1.0] * 3 for k in timing._operations(timing._design(True))}
    for g, price in zip(budget.GATES, [2.5, 1.5, 3.5], strict=True):
        for k in [1, 20, 50, 100]:
            times[budget.key(g, k)] = [price] * 3
    records = {}
    budget.lock(tmp_path / "run.json", {"simulated": True})
    for h in st.HF:
        choices = budget.decisions(h, dev, times, [1.0] * 3)
        records[h] = {"choices": choices, "calibration": times, "audit": times}
        budget.lock(tmp_path / "raw" / f"{h}.json", records[h])
    budget.report(tmp_path, tmp_path, {}, records, False)
    with (tmp_path / "accuracy.csv").open() as fp:
        rows = list(csv.DictReader(fp))
    assert len(rows) == 30 * 3 * 6
    assert all(int(r["test_calls"]) == 2 * int(r["k"]) for r in rows)
    with (tmp_path / "contrasts.csv").open() as fp:
        difference = next(
            r
            for r in csv.DictReader(fp)
            if float(r["budget_lf"]) == 2 and r["contrast"] == "FE-8 minus MSR"
        )
    for key in ("delta_pp", "ci_lo", "ci_hi"):
        assert float(difference[key]) == pytest.approx(100.0)


def test_early_stopping_and_full_capacity_are_separately_audited() -> None:
    dev = _fake_dev()
    # LF is always correct and HF always wrong, even when all 100 calls fit.
    dev[1][:, 0] = True
    dev[1][:, 1:] = False
    times = {k: [1.5] * 3 for k in timing._operations(timing._design(True))}
    choices = budget.decisions(st.HF[0], dev, times, [1.0] * 3)
    selected = next(row for row in choices if row["budget_lf"] == 2)
    assert selected["k"] == 0
    full = budget._full(selected)
    assert full["k"] == 100 and full["oof_gain_pp"] == -100
    assert set(timing._audit_ops(choices)) == {
        "LF",
        "HF",
        "MSR:100",
        "FE-8:100",
        "FE-23:100",
    }


def test_matched_msr_decomposition() -> None:
    rng = np.random.default_rng(100)
    priority, correct = _fake_dev()
    priority[:] = rng.normal(size=priority.shape)
    correct[:] = rng.integers(0, 2, correct.shape)
    sample = st.Sample(np.zeros((200, 23)), np.zeros(200), correct)
    rows, _ = budget._accuracy(
        sample,
        priority,
        [
            {"hf": st.HF[0], "gate": g, "k": k, "budget_lf": 2}
            for g, k in zip(budget.GATES, [41, 33, 20], strict=True)
        ],
    )
    for r in rows:
        net = r["accuracy_pct"] - rows[0]["accuracy_pct"]
        assert net == pytest.approx(
            r["ranking_gain_vs_msr_pp"] + r["quota_effect_vs_msr_pp"]
        )
