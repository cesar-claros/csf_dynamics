"""Split, budget, pairing and restart checks for direct student supervision."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from dynamics import fidelity_estimation as fe
from dynamics import fidelity_student as student
from dynamics import fidelity_study as st
from dynamics import fidelity_supervision as run
from dynamics import fidelity_supervision_report as report
from dynamics import fidelity_time_budget as b
from dynamics import fidelity_timing as timing


def _inputs() -> np.ndarray:
    rng = torch.Generator().manual_seed(949)
    return student.inputs(
        torch.randn(200, 12, generator=rng), torch.randn(200, 512, generator=rng).relu()
    ).numpy()


def test_signed_outcomes_and_excluded_fold() -> None:
    x = _inputs()
    n = len(x)
    fold = np.arange(n) % 5
    correct = np.random.default_rng(6).random((n, len(st.MODELS))) > 0.28
    gain = correct[:, 1:].astype(float) - correct[:, :1]
    assert set(np.unique(gain)) == {-1.0, 0.0, 1.0}
    model, first = run.train_direct(x, correct, fold)
    expected = student.fit(x, gain)
    for key in ("coef", "bias", "knots"):
        np.testing.assert_array_equal(getattr(expected, key), getattr(model, key))
    held = fold == 2
    correct[held] = ~correct[held]
    changed, second = run.train_direct(x, correct, fold)
    np.testing.assert_array_equal(first[held], second[held])
    assert not np.allclose(first[~held], second[~held])
    assert not np.allclose(model.predict(x), changed.predict(x))
    with pytest.raises(ValueError, match="folds"):
        run.train_direct(x, correct, fold % 4)


def _fixture(h: str) -> tuple[dict, np.ndarray, np.ndarray]:
    # Five fixes per batch. Every other switch spoils an LF prediction.
    correct = np.zeros((200, len(st.MODELS)), dtype=bool)
    good = np.arange(200) % 100 < 5
    correct[b.order(200), 0] = ~good
    correct[b.order(200), 1:] = good[:, None]
    signs = correct[:, 1:].astype(float) - correct[:, :1]
    raw = {
        "hf": h,
        "calibration": {
            b.key(report.LITE, k): [1.9 if k in (5, 8) else 5.0] * 25
            for k in range(1, 101)
        },
        "choices": [
            {
                "gate": report.LITE,
                "budget_lf": m,
                "cap_ms": m,
                "k": 5 if m >= 2 else 0,
                "capacity": 8 if m >= 2 else 0,
            }
            for m in b.BUDGETS
        ],
    }
    return raw, correct, signs


def test_shared_prices_hold_k_fixed_and_allow_independent_stopping() -> None:
    raw, correct, lite = _fixture(st.HF[0])
    rows = report.choices(raw, [1.0], (lite, -lite), correct)
    assert len(rows) == 18
    focus = [r for r in rows if r["budget_lf"] == 2]
    assert [(r["k_lite"], r["k_direct"]) for r in focus] == [(8, 8), (5, 5), (5, 0)]
    assert all(
        r["price_direct_ms"] <= r["cap_ms"] and r["price_lite_ms"] <= r["cap_ms"]
        for r in rows
    )
    ops = report.operations(rows)
    for gate in report.GATES:
        assert b.key(gate, 8) in ops and b.key(gate, 5) in ops
        assert f"{gate}:0" not in ops
    times = {op: [1.0 if op == "LF" else 2.05] * 3 for op in ops}
    audited = report.audit(focus, times)
    assert audited[2]["p90_direct_ms"] == 1.0
    assert not any(r["both_pass"] for r in audited)
    assert all(r["k_lite"] == x["k_lite"] for r, x in zip(audited, focus, strict=True))
    raw["choices"][-1]["capacity"] = 7
    with pytest.raises(ValueError, match="changed FE-Lite"):
        report.choices(raw, [1.0], (lite, -lite), correct)


def test_paired_estimates_follow_sign_and_reweight_the_audit_subset() -> None:
    curves = {}
    group = []
    for h in st.HF:
        vit = st.LINEAGE[h] == "vit"
        lite = np.zeros((2, 101))
        direct = np.zeros_like(lite)
        lite[:, 2] = [10, 20] if vit else 0
        direct[:, 1] = 2
        curves[h] = (lite, direct)
        group.append(
            {
                "hf": h,
                "rule": "optimized",
                "budget_lf": 2,
                "cap_ms": 2.0,
                "k_lite": 2,
                "k_direct": 1,
                "both_pass": vit,
                "over_lite": not vit,
                "over_direct": False,
                "p90_lite_ms": 1.0 if vit else 2.5,
                "p90_direct_ms": 1.0,
            }
        )
    _, (all_h, passed) = report._paired(group, curves, np.eye(2))
    assert all_h["ranking_pp"] == pytest.approx(3.0)
    assert all_h["quota_pp"] == pytest.approx(-2.0)
    assert all_h["delta_pp"] == pytest.approx(1.0)
    assert all_h["ci_lo"] == pytest.approx(0.05)
    assert all_h["ci_hi"] == pytest.approx(1.95)
    assert passed["n_hf"] == 3 and passed["delta_pp"] == pytest.approx(13)
    for r in group:
        r["both_pass"] = False
    _, (_, empty) = report._paired(group, curves, np.eye(2))
    assert empty["n_hf"] == 0 and "delta_pp" not in empty


def _table(path: Path) -> list[dict]:
    with path.open() as handle:
        return list(csv.DictReader(handle))


@pytest.mark.parametrize("smoke", [True, False])
def test_interruption_test_lock_and_replay(
    tmp_path: Path, smoke: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    args = argparse.Namespace(out_root=tmp_path, smoke=smoke, replay=False)
    out = tmp_path / "trial"
    out.mkdir()
    design = timing._design(smoke)
    entries = {h: {"id": h} for h in st.MODELS}
    x = _inputs()
    _, correct, oof = _fixture(st.HF[0])
    dev = st.Sample(np.zeros((200, 23)), np.arange(200), correct)
    lite = student.fit(x, oof)
    source = run.Archive(
        dev,
        np.arange(200) % 5,
        lite,
        oof,
        [1.0],
        {h: _fixture(h)[0] for h in design["partners"]},
        {"gpu": "test"},
    )
    before = tmp_path / run.PLAN["source"]
    fit = before / "fit/frozen"
    fit.mkdir(parents=True)
    np.savez(
        fit / "validation.npz",
        priority=np.repeat(oof[:, :, None], len(fe.GATES), axis=2),
    )
    if not smoke:
        run.old._save(
            before / "test",
            {"policy_sha256": run.PLAN["policy_sha256"]},
            {},
            {"priority": lite.predict(x)},
        )
        monkeypatch.setitem(
            run.PLAN,
            "test_manifest_sha256",
            run.file_hash(before / "test/manifest.json"),
        )
    seen: list[Path] = []
    sessions: list[int] = []

    def extract(
        args: argparse.Namespace,
        entry: dict,
        sample: st.Sample,
        model: student.Student | None = None,
    ) -> tuple[np.ndarray, dict]:
        assert not args.replay
        if model is None:
            assert not seen
            return x, {}
        assert seen
        return model.predict(x), {}

    def test_sample(path: Path) -> st.Sample:
        assert not smoke
        assert (out / "policy_lock.json").is_file()
        assert len(list((out / "raw").glob("*.json"))) == len(st.HF)
        seen.append(path)
        return dev

    def prepare(*_: object) -> tuple:
        setup = SimpleNamespace(
            lf=None, images=[torch.ones(2, 2)] * (25 + design["audit"]), source=tmp_path
        )
        return setup, {}

    def measure(
        pair: timing.Cascade, images: list, ops: list, warmups: int, seed: int
    ) -> dict:
        assert pair.bank is None and set(pair.gates) == set(report.GATES)
        assert len(images) == design["audit"]
        assert (out / "run.json").exists()
        sessions.append(seed)
        if len(sessions) == 2:
            raise InterruptedError
        return {op: [1.95] * len(images) for op in ops}

    monkeypatch.setattr(timing, "DEVICE", torch.device("cpu"))
    monkeypatch.setattr(timing, "_hardware", lambda: source.hardware)
    monkeypatch.setattr(timing, "_check_predictions", lambda *_: 0)
    monkeypatch.setattr(timing, "_measure", measure)
    monkeypatch.setattr(run, "_prepare", prepare)
    monkeypatch.setattr(run.zoo, "load_model", lambda _: (torch.nn.Identity(), None))
    monkeypatch.setattr(run.old, "_extract", extract)
    monkeypatch.setattr(b.resampling, "test_sample", test_sample)
    monkeypatch.setattr(fe, "N_TEST", 200)
    with pytest.raises(InterruptedError):
        run._run(args, out, design, entries, source)
    assert not seen and not (out / "policy_lock.json").exists()
    run._run(args, out, design, entries, source)
    assert sessions[0] != sessions[1] == sessions[2]
    assert len(sessions) == 1 + len(design["partners"])
    if smoke:
        assert not seen and not (out / "test").exists()
        assert len(_table(out / "policies.csv")) == 36
    else:
        assert len(seen) == 1
        assert len(_table(out / "accuracy.csv")) == 540
        assert len(_table(out / "pooled.csv")) == 36
        assert len(_table(out / "fixed20.csv")) == 30
        assert (out / "summary.md").is_file()
    outputs = {p.name: run.file_hash(p) for p in out.glob("*.csv")}
    args.replay = True
    run._run(args, out, design, {}, source)
    assert outputs == {p.name: run.file_hash(p) for p in out.glob("*.csv")}
    with (out / "direct/data.npz").open("ab") as fp:
        fp.write(b"changed")
    with pytest.raises(ValueError, match="changed inputs"):
        run._run(args, out, design, {}, source)
