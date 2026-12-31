"""CPU checks of the spatial screen and its development-only accounting."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from torchvision.models import resnet18

from dynamics import fidelity_spatial as runner
from dynamics import fidelity_spatial_model as model
from dynamics import fidelity_spatial_report as report
from dynamics import fidelity_study as st
from dynamics import fidelity_time_budget as budget


@torch.inference_mode()
def test_resnet_maps_reproduce_logits_and_channel_dimensions() -> None:
    net = resnet18(weights=None).eval()
    images = torch.randn(2, 3, 224, 224, generator=torch.Generator().manual_seed(9))
    logits, packed, spatial, middle, error = model.forward(net, images)
    torch.testing.assert_close(logits, net(images))
    assert packed.shape == (2, 525)
    assert spatial.shape == (2, 11) and middle.shape == (2, 392)
    assert torch.isfinite(spatial).all() and torch.isfinite(middle).all()
    assert error.max() < model.PLAN["max_projection_error"]
    with pytest.raises(ValueError, match="eval"):
        model.forward(net.train(), images)


def test_local_votes_and_constant_maps() -> None:
    evidence = torch.zeros((2, 5, 4))
    evidence[0, 0] = torch.tensor([4.0, 3.0, 0.0, 0.0])
    evidence[0, 1] = torch.tensor([0.0, 0.0, 1.0, 2.0])
    desc = model._spatial(evidence, evidence)
    r = dict(zip(model.SPATIAL, desc[0].tolist(), strict=True))
    assert r["overlap"] == 0
    assert r["second_wins"] == r["any_rival_wins"] == r["winner_diversity"] == 0.5
    assert r["min_margin"] == -2
    assert torch.isfinite(desc).all()
    assert torch.equal(model._energy(torch.zeros((1, 3, 4, 4))), torch.zeros(1, 4))


def test_nested_training_excludes_outer_labels_and_uses_both_blocks() -> None:
    rng = np.random.default_rng(1)
    n = 100
    fold = np.arange(n) % 5
    scores = rng.normal(size=(n, 23))
    sample = st.Sample(scores, np.arange(n), rng.random((n, 31)) < 0.7)
    packed = rng.normal(size=(n, 525)).astype("f")
    lite = rng.normal(size=(n, 30)).astype("f")
    blocks = {
        "spatial": rng.normal(size=(n, 11)),
        "intermediate": rng.normal(size=(n, 392)),
    }
    result = model.crossfit(sample, fold, packed, lite, blocks)
    sample.correct[fold == 0] ^= True
    rebuilt = model.crossfit(sample, fold, packed, lite, blocks)
    for tag in model.ARMS:
        assert np.array_equal(result[tag][fold == 0], rebuilt[tag][fold == 0])
        assert not np.array_equal(result[tag][fold != 0], rebuilt[tag][fold != 0])
        if tag != "combined":
            assert not np.allclose(result[tag], result["combined"])
    with pytest.raises(ValueError, match="folds"):
        model.crossfit(sample, fold * 0, packed, lite, blocks)


@pytest.mark.parametrize("k", [0, 1, 20, 65, 100])
@pytest.mark.parametrize("shortlist", [False, True])
def test_fixed_quota_and_label_bound(k: int, shortlist: bool) -> None:
    rng = np.random.default_rng(10)
    y = rng.random((4, 100, 2)) < 0.6
    ranks = {tag: rng.random((4, 100)).argsort(1) for tag in report.GATES}
    data = report._events(y, ranks, k, shortlist)
    for i, truth in enumerate(y):
        gain = truth[:, 1].astype(int) - truth[:, 0]
        low = int(truth[:, 0].sum())
        bound = low + sum(sorted(gain, reverse=True)[:k])
        for tag, rank in ranks.items():
            pool = list(range(100))
            if shortlist and tag in model.ARMS:
                pool = sorted(pool, key=lambda j: ranks["lite"][i, j])[: 2 * k]
            take = sorted(pool, key=lambda j: rank[i, j])[:k]
            assert data[tag]["accuracy_pct"][i] == low + gain[take].sum()
            assert data[tag]["oracle_pct"][i] == bound
            assert data[tag]["fix_pct"][i] == (gain[take] > 0).sum()
            assert data[tag]["harm_pct"][i] == (gain[take] < 0).sum()


def test_batches_never_mix_outer_folds() -> None:
    fold = np.arange(10000) % 5
    separated, original = report._batches(fold)
    assert np.all(fold[separated] == fold[separated[:, :1]])
    assert np.array_equal(np.sort(separated.ravel()), np.arange(len(fold)))
    assert np.array_equal(original.ravel(), budget.order(len(fold)))


def _fixture(n: int) -> runner.Development:
    rng = np.random.default_rng(31)
    sample = st.Sample(rng.random((n, 23)), np.arange(n), rng.random((n, 31)) < 0.65)
    controls = {tag: np.zeros((n, 30)) for tag in report.CONTROLS}
    quotas = {}
    for j, h in enumerate(st.HF):
        gain = sample.correct[:, j + 1].astype(int) - sample.correct[:, 0]
        indices = budget.order(n).reshape(-1, 100)
        for b in budget.BUDGETS:
            k = int(20 * (b - 1))
            pp = float(gain[indices[:, :k]].sum() / len(indices))
            quotas[h, b] = {
                "hf": h,
                "budget_lf": b,
                "k_lite": k,
                "oof_lite_pp": pp,
                "oof_rescue_pp": pp,
            }
    return runner.Development(
        sample,
        np.arange(n) % 5,
        rng.random((n, 525)).astype("f"),
        controls,
        quotas,
        np.zeros(n, dtype=int),
    )


def test_preflight_and_feature_checks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dev = _fixture(100)
    args = argparse.Namespace(out_root=tmp_path, imagenet_dir=tmp_path)
    folder = tmp_path / st.FOLDER / "development"
    folder.mkdir(parents=True)
    (folder / "manifest.json").write_text(
        json.dumps({"models": {runner.pilot.LF: {"weights_sha256": "weight"}}})
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(runner.pilot, "roster", lambda _: [{"model": "resnet18"}])
    monkeypatch.setattr(runner.pilot, "weight_hash", lambda _: "weight")
    cases = runner.pilot.Cases(tmp_path, ["case.png"] * 100, list(range(100)))
    monkeypatch.setattr(runner.panel, "_saved_cases", lambda *_: cases)
    with pytest.raises(FileNotFoundError):
        runner._preflight(args, dev)
    (tmp_path / "val").mkdir()
    (tmp_path / "val/case.png").touch()
    assert runner._preflight(args, dev)[1].root == tmp_path / "val"
    ids = np.arange(5)
    dev.sample.scores[:, 0] = dev.packed[:, 512]
    values = (
        torch.zeros(5, 1000),
        torch.from_numpy(dev.packed[ids]),
        torch.zeros(5, 11),
        torch.zeros(5, 392),
        torch.zeros(5),
    )
    assert runner._check_batch(dev, ids, torch.arange(5), values)["mismatches"] == 0
    with pytest.raises(ValueError, match="misaligned"):
        runner._check_batch(dev, ids, torch.ones(5), values)
    with pytest.raises(ValueError, match="parity"):
        runner._check_batch(dev, ids, torch.arange(5), (*values[:-1], torch.ones(5)))


@torch.inference_mode()
def test_smoke_extract_alignment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Substitute small CPU images for the GPU data path, with the real LF code."""
    dev = _fixture(500)
    net = resnet18(weights=None).eval()
    images = torch.randn(500, 3, 32, 32, generator=torch.Generator().manual_seed(11))
    dataset = torch.utils.data.TensorDataset(images, torch.arange(500))
    cases = runner.pilot.Cases(tmp_path, [], [])
    monkeypatch.setattr(cases, "dataset", lambda _: dataset)
    monkeypatch.setattr(runner, "_preflight", lambda *_: ({}, cases))
    monkeypatch.setattr(runner.zoo, "load_model", lambda _: (net, None))
    monkeypatch.setattr(runner.timing, "_hardware", dict)
    monkeypatch.setattr(runner.timing, "DEVICE", torch.device("cpu"))
    logits, packed, spatial, middle, _ = model.forward(net, images)
    dev.lf = logits.argmax(1).numpy()
    dev.packed = packed.numpy()
    dev.sample.scores[:, 0] = dev.packed[:, 512]
    args = argparse.Namespace(smoke=True, workers=0)
    blocks, stats = runner._extract(args, dev)
    ids = np.sort(budget.order(500)[:300])
    assert stats["n"] == 300 and stats["mismatches"] == 0
    assert np.array_equal(ids, blocks["index"])
    assert np.allclose(blocks["spatial"], spatial[ids].numpy(), atol=1e-5)
    assert np.allclose(blocks["intermediate"], middle[ids].numpy(), atol=1e-5)


def test_pipeline_resume_and_replay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dev = _fixture(500)
    output = tmp_path / "screen"
    output.mkdir()
    args = argparse.Namespace(out_root=tmp_path, smoke=False, replay=True)
    monkeypatch.setattr(runner, "_spec", lambda *_: {"fixture": True})
    with pytest.raises(ValueError, match="missing saved features"):
        runner._run(args, output, dev)
    args.replay = False
    blocks = {
        "index": np.arange(500),
        "spatial": np.zeros((500, 11)),
        "intermediate": np.zeros((500, 392)),
    }
    monkeypatch.setattr(runner, "_extract", lambda *_: (blocks, {}))
    runner._run(args, output, dev)
    original = (output / "pooled.csv").read_bytes()
    for suffix in ("png", "svg"):
        assert (output / f"comparison.{suffix}").stat().st_size > 1000
    with (output / "by_partner.csv").open() as f:
        assert sum(1 for _ in csv.DictReader(f)) == 30 * 3 * 7 * 7
    with (output / "by_fold.csv").open() as f:
        assert sum(1 for _ in csv.DictReader(f)) == 5 * 2 * 7 * 7
    args.replay = True
    monkeypatch.setattr(
        runner, "_extract", lambda *_: pytest.fail("GPU work on replay")
    )
    runner._run(args, output, dev)
    assert original == (output / "pooled.csv").read_bytes()
    (output / "features/data.npz").write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed inputs"):
        runner._run(args, output, dev)


@pytest.mark.skipif(
    not Path("runs/fidelity_conditional/fit/data.npz").is_file(),
    reason="optional real development archives",
)
def test_archived_controls_with_constant_new_features(tmp_path: Path) -> None:
    """Keep real control scores and quotas. Constant added columns convey no signal."""
    dev = runner._archives(Path("runs"))
    assert len(dev.quotas) == 180 and len(dev.fold) == 10000
    blocks = {
        "spatial": np.zeros((10000, 11), dtype="f"),
        "intermediate": np.zeros((10000, 392), dtype="f"),
    }
    fitted = model.crossfit(
        dev.sample, dev.fold, dev.packed, dev.controls["lite"], blocks
    )
    for tag in model.ARMS:
        assert np.allclose(fitted[tag], fitted["pooled"], atol=1e-6)
    report.write(
        tmp_path, dev.sample.correct, dev.fold, {**dev.controls, **fitted}, dev.quotas
    )
    with (tmp_path / "pooled.csv").open() as f:
        rows = {
            r["gate"]: r
            for r in csv.DictReader(f)
            if r["mode"] == "legacy"
            and float(r["calls"]) == pytest.approx(11.9988095238)
        }
    assert float(rows["lite"]["accuracy_pct"]) == pytest.approx(71.57288095238)
    assert float(rows["rescue"]["accuracy_pct"]) == pytest.approx(71.59272619048)
