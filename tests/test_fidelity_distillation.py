"""CPU tests for the lightweight student, split isolation and four-gate runner."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch.utils.data import TensorDataset

from dynamics import fidelity_distill_report as report
from dynamics import fidelity_distillation as run
from dynamics import fidelity_estimation as fe
from dynamics import fidelity_pilot as pilot
from dynamics import fidelity_student as student
from dynamics import fidelity_study as st
from dynamics import fidelity_time_budget as b
from dynamics import fidelity_timing as timing


def _inputs(n: int) -> tuple[torch.Tensor, torch.Tensor]:
    rng = torch.Generator().manual_seed(923)
    return torch.randn(n, 12, generator=rng), torch.randn(n, 512, generator=rng).relu()


def _sample(n: int) -> st.Sample:
    rng = np.random.default_rng(14)
    return st.Sample(
        rng.normal(size=(n, 23)),
        np.arange(n) % 10,
        rng.random((n, len(st.MODELS))) > 0.25,
    )


def test_single_head_uses_both_views_of_lf_without_reference_bank() -> None:
    z, f = _inputs(600)
    x = student.inputs(z, f).numpy()
    target = (0.4 - x[:, 512:513] - x[:, :1] / 10) * np.linspace(-1, 1, len(st.HF))
    model = student.fit(x, target)
    ref = model.predict(x)
    assert ref.shape == target.shape
    assert (ref.min() < 0 < ref.max()) and np.mean((ref - target) ** 2) < np.var(
        target
    ) / 4
    for j in (0, len(st.HF) - 1):
        gate = student.Gate(model, j, torch.device("cpu"))
        actual = gate(z, f)
        assert actual.dtype == torch.float32
        np.testing.assert_allclose(actual, ref[:, j], atol=1e-5)
        assert not torch.equal(actual, gate(z.flip(0), f))
        assert not torch.equal(actual, gate(z, f.flip(0)))
        assert gate.coef.numel() + gate.bias.numel() + gate.knots.numel() == 864
    x[0, 0] = np.nan
    with pytest.raises(ValueError, match="invalid LF"):
        student.fit(x, target)


def test_student_routes_the_highest_predicted_gains(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    z, f = _inputs(300)
    monkeypatch.setattr(timing, "DEVICE", torch.device("cpu"))
    model = student.fit(
        student.inputs(z, f).numpy(), _sample(300).correct[:, 1:].astype(float)
    )
    gate = student.Gate(model, 0, timing.DEVICE)

    def lf(i: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return z[i], f[i]

    batches = list(torch.arange(len(z)).split(b.BATCH))
    setup = SimpleNamespace(lf=lf, images=batches)
    assert min(run._verify_student(setup, model).values()) >= 0.95
    cascade = timing.Cascade(lf, lambda i: z[i].roll(1, 1), {student.NAME: gate}, None)
    selected = gate(z[:100], f[:100]).argsort(descending=True, stable=True)[:20]
    expected = z[:100].argmax(1)
    expected[selected] = (expected[selected] + 1) % z.shape[1]
    torch.testing.assert_close(cascade.run(f"{student.NAME}:20", batches[0]), expected)


def test_outer_fold_cannot_influence_its_student_targets() -> None:
    dev = _sample(200)
    x = student.inputs(*_inputs(200)).numpy()
    fold = np.arange(200) % 5
    labels = np.zeros((len(x), len(st.HF)))
    model, first = student.distill(x, dev, fold, labels)
    assert np.all(model.predict(x) == 0)
    assert first.std() > 0
    held = fold == 0
    dev.correct[held] = ~dev.correct[held]
    dev.scores[held] *= -1
    changed, second = student.distill(x, dev, fold, labels + 0.25)
    assert np.all(changed.predict(x) == 0.25)
    np.testing.assert_array_equal(first[held], second[held])
    assert not np.allclose(first[~held], second[~held])


def test_extract_restores_order_and_checks_lf(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    z, f = _inputs(200)
    sample = _sample(len(z))
    sample.scores[:, 0] = z.softmax(1).amax(1)
    cases = SimpleNamespace(
        ids=list(range(len(z))),
        labels=sample.labels,
        dataset=lambda _: TensorDataset(
            torch.arange(len(z)), torch.tensor(sample.labels)
        ),
    )
    args = argparse.Namespace(out_root=tmp_path, imagenet_dir=tmp_path, workers=0)
    monkeypatch.setattr(pilot, "panel_sets", lambda _: (None, cases, cases))
    monkeypatch.setattr(run.panel, "_saved_cases", lambda *_: cases)
    monkeypatch.setattr(run.zoo, "load_model", lambda _: (torch.nn.Identity(), None))
    monkeypatch.setattr(timing, "DEVICE", torch.device("cpu"))
    monkeypatch.setattr(timing, "_resnet18", lambda _: lambda idx: (z[idx], f[idx]))
    for split in ("development", "test"):
        path = tmp_path / st.FOLDER / split
        path.mkdir(parents=True)
        np.savez(path / f"{pilot.LF}.npz", prediction=z.argmax(1).numpy())
    x, checks = run._extract(args, {}, sample)
    assert checks["lf_mismatches"] == 0
    np.testing.assert_allclose(x, student.inputs(z, f), atol=1e-5)
    model = student.fit(x, sample.correct[:, 1:].astype(float))
    test, _ = run._extract(args, {}, sample, model)
    np.testing.assert_allclose(test, model.predict(x), atol=1e-5)
    sample.scores[0, 0] += 0.1
    with pytest.raises(ValueError, match="LF parity"):
        run._extract(args, {}, sample)


def test_identical_control_choices_and_unequal_gate_costs() -> None:
    n = 200
    correct = np.ones((n, len(st.MODELS)), dtype=bool)
    correct[:, 0] = False
    original = np.zeros((n, len(st.HF), len(fe.GATES)))
    scores = report.priorities(original, original[:, :, fe.MSR])
    h = st.HF[0]
    names = run._operations(timing._design(False))
    assert len(set(names)) == len(names) == 410
    times = {name: [2.1 if student.NAME in name else 1.8] * 3 for name in names}
    rows = report.decisions(h, (scores, correct), times, [1.0])
    assert rows[:18] == b.decisions(h, (original, correct), times, [1.0])
    assert report._overhead(h, times)[:3] == b.overhead(h, times)
    assert [r["k"] for r in rows if r["budget_lf"] == 2] == [100, 100, 100, 0]
    assert all(r["calibration_p90_ms"] <= r["cap_ms"] for r in rows)


def test_paired_contrasts_count_fixes_and_harms() -> None:
    sample = _sample(200)
    fixes = np.zeros(200, dtype=bool)
    fixes[b.order(200).reshape(-1, 100)[:, :20]] = True
    sample.correct[:, 0] = ~fixes
    sample.correct[:, 1:] = fixes[:, None]
    scores = {
        g: np.broadcast_to(
            (fixes if g == student.NAME else ~fixes)[:, None].astype(float),
            (200, len(st.HF)),
        )
        for g in student.GATES
    }
    policies = [
        {
            "hf": h,
            "gate": g,
            "k": 20,
            "budget_lf": m,
            "cap_ms": m,
            "p50_over": False,
            "p90_over": False,
            "audit_p90_ms": 1.0,
        }
        for m in b.BUDGETS
        for h in st.HF
        for g in student.GATES
    ]
    rows, outcomes = report._accuracy(sample, report._curves(sample, scores), policies)
    pooled, comparisons, _ = report._aggregate(rows, outcomes, np.eye(2))
    for cell in pooled:
        lite = cell["gate"] == student.NAME
        assert cell["accuracy_pct"] == pytest.approx(100 if lite else 60)
        assert cell["ranking_gain_vs_msr_pp"] == pytest.approx(40 if lite else 0)
        assert cell["quota_effect_vs_msr_pp"] == 0
    for effect in comparisons:
        assert effect["delta_pp"] == pytest.approx(40)
        assert effect["ci_lo"] == effect["ci_hi"] == pytest.approx(40)


def _rows(path: Path) -> list[dict]:
    with path.open() as stream:
        return list(csv.DictReader(stream))


@pytest.mark.parametrize("smoke", [True, False])
def test_resume_lock_before_test_and_cpu_replay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, smoke: bool
) -> None:
    args = argparse.Namespace(out_root=tmp_path, replay=False, smoke=smoke)
    out = tmp_path / "experiment"
    folder = out / "fit" / "frozen"
    folder.mkdir(parents=True)
    design = timing._design(True)
    if not smoke:
        design.update(smoke=False, partners=list(st.HF))
    entries = {h: {"id": h} for h in st.MODELS}
    dev = _sample(200)
    fold = np.arange(200) % 5
    x = student.inputs(*_inputs(200)).numpy()
    teacher = np.random.default_rng(9).normal(size=(200, len(st.HF), len(fe.GATES)))
    np.savez(folder / "validation.npz", priority=teacher)
    checked = []
    blocks = []

    def test_sample(source: Path) -> st.Sample:
        assert not smoke and (out / "policy_lock.json").is_file()
        assert len(list((out / "raw").glob("*.json"))) == len(st.HF)
        checked.append(source)
        return dev

    def extract(
        args: argparse.Namespace,
        entry: dict,
        sample: st.Sample,
        model: student.Student | None = None,
    ) -> tuple[np.ndarray, dict]:
        assert not args.replay
        if model is not None:
            assert checked
            return model.predict(x), {}
        assert not checked
        return x, {}

    def setup(*_: object) -> SimpleNamespace:
        return SimpleNamespace(
            verify=lambda _: {},
            lf=None,
            bank=None,
            source=tmp_path,
            gates=lambda h: dict.fromkeys(b.GATES),
            images=[torch.ones(1, 2)] * 6,
        )

    def measure(
        pair: timing.Cascade,
        batches: list[torch.Tensor],
        operations: list[str],
        warmups: int,
        seed: int,
    ) -> dict:
        assert set(pair.gates) == set(student.GATES)
        assert len(batches) == 3
        if "gate:MSR" in operations:
            blocks.append(seed)
            if len(blocks) == 2:
                raise InterruptedError
            return {op: [1.75] * 3 for op in operations}
        return {op: [2.5] * 3 for op in operations}

    monkeypatch.setattr(run, "_teacher", lambda *_: ({}, "fixture"))
    monkeypatch.setattr(run, "_extract", extract)
    monkeypatch.setattr(run, "_verify_student", lambda *_: {"test": 1})
    monkeypatch.setattr(fe.pilot, "_development", lambda _: (dev, fold))
    monkeypatch.setattr(fe, "predict", lambda *_: teacher)
    monkeypatch.setattr(b.resampling, "test_sample", test_sample)
    monkeypatch.setattr(timing, "DEVICE", torch.device("cpu"))
    monkeypatch.setattr(timing, "_hardware", lambda: {"cpu": True})
    monkeypatch.setattr(timing, "_prepare", setup)
    monkeypatch.setattr(timing, "_anchor", lambda *_: [1.0] * 3)
    monkeypatch.setattr(timing, "_check_predictions", lambda *_: 0)
    monkeypatch.setattr(timing, "_measure", measure)
    monkeypatch.setattr(run.zoo, "load_model", lambda _: (torch.nn.Identity(), None))
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda _: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda _: 0)
    with pytest.raises(InterruptedError):
        run._run(args, out, design, entries)
    assert not checked and not (out / "policy_lock.json").exists()
    run._run(args, out, design, entries)
    assert len(blocks) == len(design["partners"]) + 1
    assert blocks[0] != blocks[1] == blocks[2]
    assert (out / "policy_lock.json").exists()
    if smoke:
        assert not checked and not (out / "test").exists()
        assert len(_rows(out / "policies.csv")) == 48
    else:
        assert len(checked) == 1
        assert len(_rows(out / "accuracy.csv")) == 720
        assert len(_rows(out / "full_capacity_accuracy.csv")) == 720
        rows = _rows(out / "contrasts.csv")
        assert len(rows) == 36
        assert any(
            r["subset"] == "both_pass_audit"
            and r["budget_lf"] == "2"
            and r["n_hf"] == "0"
            for r in rows
        )
        assert all(
            float(r["delta_pp"]) == 0.0
            for r in rows
            if r["budget_lf"] == "1" and r["n_hf"] != "0"
        )
        assert (out / "summary.md").is_file()
    digests = {p.name: run.hash_file(p) for p in out.glob("*.csv")}
    args.replay = True
    run._run(args, out, design, {})
    assert digests == {p.name: run.hash_file(p) for p in out.glob("*.csv")}
    path = out / "raw" / (design["partners"][0] + ".json")
    changed = json.loads(path.read_text())
    changed["choices"][0]["k"] += 1
    path.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="changed decisions"):
        run._run(args, out, design, {})
    (out / "student" / "data.npz").write_bytes(b"invalid")
    with pytest.raises(ValueError, match="changed inputs"):
        run._run(args, out, design, {})
