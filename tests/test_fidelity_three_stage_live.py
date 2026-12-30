"""CPU tests of live inference, frozen selection, independent audits and replay."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import Tensor, nn

from dynamics import fidelity_student as student
from dynamics import fidelity_three_stage as offline
from dynamics import fidelity_three_stage_benchmark as bench
from dynamics import fidelity_three_stage_budget as budget
from dynamics import fidelity_three_stage_live as live
from dynamics import fidelity_three_stage_model as model
from dynamics import fidelity_three_stage_policy as p
from dynamics import fidelity_three_stage_results as results
from dynamics import fidelity_time_budget as b
from dynamics import fidelity_timing as timing


def _model() -> dict:
    v = np.zeros(student.WIDTH, np.float32)
    v[0] = 1
    w = np.zeros((model.WIDTH, model.H), np.float32)
    w[student.WIDTH + 2] = 1
    knots = np.zeros((13, 13), np.float32)
    return {
        "first_knots": knots,
        "first_coef": v,
        "first_bias": np.float32(0),
        "knots": knots,
        "aware_coef": w,
        "aware_bias": np.zeros(model.H, np.float32),
        "blind_coef": w[: student.WIDTH],
        "blind_bias": np.zeros(model.H, np.float32),
    }


class _Forward(nn.Module):
    def __init__(self, classes: int) -> None:
        super().__init__()
        self.classes = classes
        self.calls: list[list[int]] = []

    def forward(self, x: Tensor) -> Tensor:
        self.calls.append(x[:, 0].tolist())
        z = torch.zeros(len(x), 1000)
        z[:, self.classes] = 1
        return z


def test_real_deployed_gate_times_only_requested_subsets() -> None:
    calls = []

    def low(x: Tensor) -> tuple[Tensor, Tensor]:
        calls.append(x[:, 0].tolist())
        logits = torch.zeros((100, 1000))
        logits[:, 0] = 1
        logits[:, 1] = x[:, 0] / 100
        return logits, x

    def direct(z: Tensor, x: Tensor, bank: object) -> Tensor:
        return -x[:, 0]

    mid, hi = _Forward(1), _Forward(2)
    x = torch.zeros((100, 512))
    x[:, 0] = torch.arange(100)
    gate = model.Cascade(_model(), model.HF[0], x.device)
    pair = bench.Pair(
        low,
        hi,
        {"lite": direct, "rescue": direct},
        None,
        mid,
        gate,
        {"nested:5:2": model.Quota(5, 2), "nested:4:0": model.Quota(4, 0)},
    )
    assert not pair.run("LF", x).any()
    assert mid.calls == hi.calls == []
    pred = pair.run("nested:5:2", x)
    assert mid.calls == [[99, 98, 97, 96, 95]]
    assert hi.calls == [[95, 96]]
    assert pred.tolist() == [0] * 95 + [2, 2, 1, 1, 1]
    assert pair.run("nested:4:0", x).tolist() == [0] * 96 + [1] * 4
    assert len(hi.calls) == 1
    for t in budget.DIRECT:
        assert pair.run(t + ":3", x).tolist() == [2] * 3 + [0] * 97
    assert len(calls) == 5 and len(mid.calls) == 2 and len(hi.calls) == 3


def _dev() -> p.Sample:
    rng = np.random.default_rng(1024)
    n = 200
    y = rng.random((n, 31)) < 0.65
    ranks = rng.normal(size=(n, 29))
    return p.Sample(y, rng.random(n), ranks, -ranks, ranks, -ranks)


def test_setup_and_gate_parity_on_resident_batches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    args = argparse.Namespace(out_root=tmp_path, imagenet_dir=tmp_path, workers=0)
    design = live._design(True, False)
    params = _model()
    weights = np.stack([params["first_coef"]] * 30, axis=1)
    head = student.Student(
        params["first_knots"], weights, np.zeros(30, dtype=np.float32)
    )
    hf = design["partners"][0]
    entries = {bench.pilot.LF: 0, model.MF: 1, hf: 2}
    cases = SimpleNamespace(ids=["dev"])
    images = [torch.rand(100, 512) for _ in range(6)]
    monkeypatch.setattr(timing, "DEVICE", torch.device("cpu"))
    monkeypatch.setattr(
        bench, "_heads", lambda root: dict.fromkeys(budget.DIRECT, head)
    )
    monkeypatch.setattr(bench.pilot, "panel_sets", lambda root: (None, cases, None))
    monkeypatch.setattr(bench.old.panel, "_saved_cases", lambda *_: cases)
    monkeypatch.setattr(bench.zoo, "load_model", lambda i: (_Forward(i), None))
    monkeypatch.setattr(timing, "_batches", lambda *_: images)
    monkeypatch.setattr(timing, "_anchor", lambda *_: [10.0] * 3)
    monkeypatch.setattr(timing, "_resnet18", lambda layer: lambda x: (layer(x), x))
    monkeypatch.setattr(timing, "_check_predictions", lambda *_: 0)
    state = bench.setup(args, entries, design, params)
    pair, checks = bench._pair(state, hf, ["nested:20:5", "lite:30", "rescue:30"])
    assert checks["second_top20_overlap"] == 1.0
    assert pair.run("nested:20:5", images[0]).bincount().tolist() == [80, 15, 5]
    assert pair.run("lite:30", images[0]).bincount().tolist() == [70, 0, 30]
    assert pair.run("rescue:30", images[0]).bincount().tolist() == [70, 0, 30]


def _proxy() -> dict:
    return {h: 10 + np.arange(101) * 0.28 for h in (model.MF, *model.HF)}


def test_frontier_keeps_every_winner_and_exhaustive_is_complete() -> None:
    rng = np.random.default_rng(0)
    gain = rng.integers(-5, 9, (101, 101))
    matrix = rng.integers(10, 48, (101, 101)).astype(float)
    matrix[np.triu_indices(101, 1)] = np.inf
    kept = budget._frontier(gain, matrix, 44.0)
    m, h = np.indices(matrix.shape)
    for cap in range(10, 45):
        for allowed in ((h > 0), (h > 0) & (h < m)):
            assert p.choose(gain, (matrix <= cap) & allowed) in kept
    hf = model.HF[2]
    for exhaustive in (False, True):
        d = live._design(False, exhaustive)
        s = budget.prepare(_dev(), _proxy(), hf, d)
        names = set(s.operations)
        assert len(names) == len(s.operations)
        assert (len(names) == 5350) if exhaustive else (len(names) < 5350)
        assert all(
            budget.op(t, m, h) in names | {"LF"}
            for prev in s.previous.values()
            for t, (m, h, _) in prev.items()
        )
        assert {"nested:20:19", "nested:40:20", "nested:100:0"} <= names
    assert len(d["partners"]) == 29 and model.MF not in d["partners"]


def test_measured_selection_separate_prices_bypass_and_audit_miss() -> None:
    hf = model.HF[0]
    s = budget.prepare(_dev(), _proxy(), hf, live._design(True, False))
    s.gain.fill(0)
    s.gain[5, 2] = 10
    s.gain[4, 1] = 1000  # deliberately unmeasured
    for a in s.direct.values():
        a[:] = np.arange(101)
    samples = {
        "nested:5:2": [18.0],
        "lite:1": [12.0],
        "rescue:1": [12.0],
        "lite:2": [21.0],
        "rescue:2": [18.0],
    }
    curves = budget.measured(samples, 10.0)
    assert np.isinf(curves["cascade"][4, 1])
    rows = budget.choose(s, curves, hf)
    assert rows[0]["cascade_m"] == 0
    r = rows[3]
    assert (r["cascade_m"], r["cascade_h"]) == (5, 2)
    assert r["lite_h"] == 1 and r["rescue_h"] == 2
    times = {name: [10.0] for name in budget.audit_ops(rows)}
    times["nested:5:2"] = [23.0]
    audited = budget.audit(rows, times)
    assert not audited[3]["joint_pass"] and audited[4]["joint_pass"]
    assert audited[3]["cascade_h"] == 2 and "joint_pass" not in rows[3]
    assert audited[0]["cascade_audit_ms"] == 10.0
    with pytest.raises(ValueError):
        budget.measured({"nested:5:6": [17.0]}, 10.0)
    with pytest.raises(ValueError):
        budget.measured({"lite:0": [10.0]}, 10.0)
    with pytest.raises(ValueError):
        budget.measured({"rescue:1": [np.nan]}, 10.0)


def test_oracle_grid_reports_unmeasured_opportunity() -> None:
    hf = model.HF[0]
    sample = _dev()
    s = budget.prepare(sample, _proxy(), hf, live._design(True, False))
    curves = budget.measured({"nested:2:0": [15.0], "rescue:3": [16.0]}, 10.0)
    row = budget.choose(s, curves, hf)[3]
    idx = np.arange(200).reshape(2, 100)
    ranks = results.base._ranked(sample, 0, idx, idx)
    y = np.zeros((200, 3), bool)
    y[:4, 2] = True
    val = results._values(y, ranks, row, curves)
    assert val["direct_oracle_accuracy_pct"].tolist() == [3, 0]
    assert val["oracle_accuracy_pct"].tolist() == [0, 0]
    assert val["oracle_grid_uncertain_pct"].tolist() == [100, 0]
    assert val["oracle_grid_max_extra_pp"].tolist() == [4, 0]
    row["lite_price_ms"] = 1
    with pytest.raises(ValueError, match="mispriced"):
        results._values(y, ranks, row, curves)


def test_checkpoint_resume_and_disjoint_audit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    design = live._design(True, False)
    hf = design["partners"][0]
    search = budget.prepare(_dev(), _proxy(), hf, design)
    state = SimpleNamespace(images=list(range(6)))
    calls = []
    monkeypatch.setitem(budget.PLAN, "block_size", 12)
    monkeypatch.setattr(bench, "_pair", lambda *_: (object(), {}))

    def measure(
        pair: object, batches: list, operations: list, warmups: int, seed: int
    ) -> dict:
        calls.append(batches)
        if len(calls) == 2:
            raise RuntimeError("interrupt")
        return {k: [11.0] * 3 for k in operations}

    monkeypatch.setattr(timing, "_measure", measure)
    session = bench.Session(tmp_path, "run", design, state, hf)
    with pytest.raises(RuntimeError, match="interrupt"):
        bench.measure(session, search, 10.0)
    assert (tmp_path / "calibration_000.json").exists()
    original = bench.measure(session, search, 10.0)
    assert calls == [[0, 1, 2]] * 3 + [[3, 4, 5]]
    replay = bench.Session(tmp_path, "run", design, None, hf)
    assert bench.measure(replay, search, 10.0)[0] == original[0]
    assert len(calls) == 4
    path = tmp_path / "calibration_000.json"
    raw = json.loads(path.read_text())
    next(iter(raw["samples"].values())).pop()
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="incomplete"):
        bench.measure(replay, search, 10.0)


def test_smoke_keeps_test_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    args = argparse.Namespace(out=tmp_path, out_root=tmp_path, replay=False)

    def development(*args: object) -> tuple:
        fit = tmp_path / "fit"
        fit.mkdir(exist_ok=True)
        (fit / "manifest.json").write_text("{}")
        return _dev(), _proxy(), {}

    monkeypatch.setattr(offline, "_development", development)
    monkeypatch.setattr(timing, "_hardware", lambda: {"gpu": "cpu-test"})
    monkeypatch.setattr(
        bench,
        "setup",
        lambda *_: SimpleNamespace(anchor=[10.0] * 3, images=list(range(6))),
    )
    monkeypatch.setattr(bench, "_pair", lambda *_: (object(), {}))
    monkeypatch.setattr(
        timing,
        "_measure",
        lambda pair, images, ops, warmups, seed: {op: [14.0] * 3 for op in ops},
    )
    monkeypatch.setattr(live, "_test", lambda *_: pytest.fail("smoke read test cases"))
    live._run(args, {}, live._design(True, False))
    assert not (tmp_path / "test").exists()
    lock = json.loads((tmp_path / "policy_lock.json").read_text())
    assert len(lock["policies"]) == 12
    assert set(lock["raw"]) == {"vit_b_32-v1", "resnet50-v1"}


def test_output_isolation(tmp_path: Path) -> None:
    args = argparse.Namespace(
        out_root=tmp_path, out=None, replay=False, smoke=False, exhaustive=False
    )
    assert live._destination(args) == tmp_path / live.FOLDER
    args.exhaustive = True
    assert live._destination(args).name.endswith("_exhaustive")
    for name in ("fidelity_panel", "fidelity_conditional", "fidelity_three_stage"):
        args.out = tmp_path / name / "child"
        with pytest.raises(ValueError, match="separate"):
            live._destination(args)


@pytest.mark.skipif(
    not Path("runs/fidelity_three_stage/by_partner.csv").exists(),
    reason="requires offline archive",
)
@torch.inference_mode()
def test_complete_replay_with_offline_prices_as_fixture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Recover the CPU comparison using a known price surface in a scratch folder."""
    root = Path("runs")
    out = tmp_path / "fixture"
    out.mkdir()
    args = argparse.Namespace(out=out, out_root=root, replay=False)
    dev, proxy, params = offline._development(root, out, False)
    monkeypatch.setattr(offline, "_development", lambda *_: (dev, proxy, params))
    controls = bench._heads(root)
    assert np.array_equal(controls["lite"].coef[:, model.M], params["first_coef"])
    anchor = proxy[model.MF][0]
    design = live._design(False, False)
    state = SimpleNamespace(images=list(range(50)), anchor=[float(anchor)] * 100)
    monkeypatch.setattr(timing, "_hardware", lambda: {"gpu": "test fixture"})
    monkeypatch.setattr(bench, "setup", lambda *_: state)
    monkeypatch.setattr(bench, "_pair", lambda s, hf, ops: (hf, {}))

    def fake_times(hf: str, batches: list, ops: list, warmups: int, seed: int) -> dict:
        prices = p.costs(proxy[model.MF], proxy[hf], "base")
        result = {}
        for name in ops:
            if name.startswith("nested:"):
                _, m, h = name.split(":")
                value = prices[int(m), int(h)]
            elif name == "LF":
                value = anchor
            elif name == "HF":
                value = proxy[hf][100]
            else:
                value = proxy[hf][int(name.split(":")[1])]
            result[name] = [float(value)] * len(batches)
        return result

    monkeypatch.setattr(timing, "_measure", fake_times)
    monkeypatch.setitem(b.PLAN, "bootstrap_draws", 25)
    live._run(args, {}, design)
    with (root / offline.FOLDER / "by_partner.csv").open() as f:
        source = {
            (r["hf"], r["budget_lf"]): r
            for r in csv.DictReader(f)
            if r["scenario"] == "base"
        }
    with (out / "by_partner.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 174
    for r in rows:
        previous = source[r["hf"], r["budget_lf"]]
        assert r["joint_pass"] == "True"
        for tag in budget.TAGS:
            for suffix in ("_m", "_h", "_accuracy_pct"):
                assert r[tag + suffix] == previous[tag + suffix]
        assert float(r["oracle_accuracy_pct"]) <= float(previous["oracle_accuracy_pct"])
    digest = live.file_hash(out / "pooled.csv")
    args.replay = True
    monkeypatch.setattr(
        timing, "_measure", lambda *_: pytest.fail("replay timed a path")
    )
    live._run(args, {}, design)
    assert digest == live.file_hash(out / "pooled.csv")
    assert (out / "figures/overview.png").is_file()
