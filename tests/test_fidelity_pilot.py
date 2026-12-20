"""Offline checks of A16 development routing. No pretrained weights or ImageNet."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from torchvision import models, transforms

from dynamics import fidelity as f
from dynamics import fidelity_pilot as pilot
from dynamics import zoo
from dynamics.build_class_sets import list_hash
from dynamics.scores import ALL_CSFS


def test_pilot_models_and_positions() -> None:
    assert [e["id"] for e in pilot.roster()] == [
        "resnet18-v1",
        "resnet50-v1",
        "vit_b_32-v1",
    ]
    assert f.CSFS == ALL_CSFS and len(f.CSFS) == 23
    labels = np.repeat(np.arange(1000), 50)
    dev = pilot.development_indices(labels)
    assert len(dev) == 10000 and np.array_equal(dev, zoo.standin_indices(labels))
    with pytest.raises(ValueError, match="split"):
        pilot.development_indices(labels[:-1])


def test_forward_budget_is_maximal() -> None:
    with pytest.raises(ValueError, match="cover LF"):
        f.capacity(10000, f.HF[0], 0.9)
    assert [f.capacity(10000, h, 2) for h in f.HF] == [4436, 4114]
    assert [f.capacity(40000, h, 2) for h in f.HF] == [17745, 16457]
    for h in f.HF:
        for m in f.PLAN["compute_multiples_of_lf"]:
            k = f.capacity(10000, h, m)
            allowance = 10000 * (m - 1) * f.COST[f.LF]
            assert k * f.COST[h] <= allowance + 1e-10
            assert k == 10000 or (k + 1) * f.COST[h] > allowance


def _inclusion(column: np.ndarray, k: int) -> np.ndarray:
    if not k:
        return np.zeros(len(column))
    cutoff = np.partition(column, k - 1)[k - 1]
    before, boundary = column < cutoff, column == cutoff
    return before + boundary * ((k - before.sum()) / boundary.sum())


def test_full_grid_against_direct_replay() -> None:
    rng = np.random.default_rng(20261220)
    n = 10000
    scores = rng.integers(0, 17, (n, 23)).astype(float)
    scores[:, 0] = rng.normal(size=n)
    scores[:, -1] = 1
    lf = rng.random(n) < 0.7
    hf = rng.random((n, 2)) < 0.76
    tables = f.development_tables(scores, lf, hf)
    assert {t: len(rows) for t, rows in tables.items()} == {
        "rate_exact": 460,
        "compute_exact": 276,
        "rate_ceiling": 460,
        "compute_ceiling": 276,
        "choices": 64,
    }
    for table, rows in tables.items():
        if table == "choices":
            continue
        for r in rows:
            h, s = f.HF.index(r["hf"]), f.CSFS.index(r["csf"])
            cap = (
                n * r["budget"] // 100
                if table.startswith("rate")
                else f.capacity(n, r["hf"], r["budget"])
            )
            k = r["calls"]
            assert cap == r["capacity"] and k <= cap
            if table.endswith("exact"):
                assert k == cap
            else:
                assert k == cap or k in [n * q // 100 for q in f.PLAN["rate_percent"]]
                assert r["accuracy"] >= lf.mean() - 1e-12
            p = _inclusion(scores[:, s], k)
            direct = np.mean((1 - p) * lf + p * hf[:, h])
            assert abs(r["accuracy"] - direct) < 1e-12
            assert abs(r["fixed"] - np.mean(p * (~lf & hf[:, h]))) < 1e-12
            assert abs(r["harmed"] - np.mean(p * (lf & ~hf[:, h]))) < 1e-12
            assert abs(r["fixed"] - r["harmed"] - (direct - lf.mean())) < 1e-12
            assert (
                abs(r["random_accuracy"] - np.mean((1 - k / n) * lf + k / n * hf[:, h]))
                < 1e-12
            )
            if s == len(f.CSFS) - 1:
                assert abs(r["gain_random_pp"]) < 1e-10
            if k == 0 or k == n:
                assert direct == (lf.mean() if not k else hf[:, h].mean())
            if table.startswith("compute"):
                assert r["cost_lf_units"] <= r["budget"] + 1e-12
                assert r["hf_alone_feasible"] == (r["budget"] >= 3)
            if table == "rate_exact" and k in (0, n):
                assert r["rank"] == 12


def test_identical_and_perfect_partners_and_boundary_ties() -> None:
    lf = np.array([False, True, False, True, False])
    scores = np.tile(np.array([1, 0, 0, 1, 0])[:, None], (1, 23))
    tables = f.development_tables(scores, lf, np.column_stack([lf, np.ones_like(lf)]))
    for r in tables["rate_exact"]:
        if r["hf"] == f.HF[0]:
            assert r["accuracy"] == lf.mean()
        else:
            p = _inclusion(scores[:, 0], r["calls"])
            assert 1 - r["accuracy"] == pytest.approx(np.mean((1 - p) * ~lf))
            if r["calls"] == 1:
                assert r["fixed"] == pytest.approx(2 / 15)
    for r in tables["rate_ceiling"]:
        if r["hf"] == f.HF[0]:
            assert r["calls"] == 0
    assert all(c["partner_csf"] == "MSR" for c in tables["choices"])


def test_partner_reversal_and_negative_gains() -> None:
    # Distinct correctable LF errors, then six cases where buying HF hurts.
    lf = np.arange(10) >= 4
    hf = np.column_stack([np.arange(10) < 2, np.arange(10) // 2 == 1])
    scores = np.tile(np.arange(10)[:, None], (1, 23))
    scores[:4, 1] = [2, 3, 0, 1]
    tables = f.development_tables(scores, lf, hf)
    primary = [
        c for c in tables["choices"] if c["table"] == "rate_exact" and c["budget"] == 20
    ]
    assert [c["partner_csf"] for c in primary] == ["MSR", "MLS"]
    assert all(c["shared_csf"] == "MSR" for c in primary)
    assert all(c["own_minus_other_pp"] == pytest.approx(20) for c in primary)
    assert all(
        r["oracle_accuracy"] == pytest.approx(0.2)
        for r in tables["rate_exact"]
        if r["budget"] == 100
    )
    best = next(
        r
        for r in tables["rate_ceiling"]
        if r["budget"] == 100 and r["hf"] == f.HF[0] and r["csf"] == "MSR"
    )
    assert best["calls"] == 2 and best["accuracy"] == pytest.approx(0.8)
    scores = scores.astype(float)
    scores[0, 0] = np.nan
    with pytest.raises(ValueError, match="scores"):
        f.development_tables(scores, lf, hf)


def test_export_and_replay_on_images(tiny_data, tmp_path: Path, monkeypatch) -> None:
    """Exercise the ordered A16 loader, head capture and real CSFs on tiny inputs."""
    root = tiny_data.imagenette
    entries = pilot.roster()
    monkeypatch.setattr(pilot, "CLASSES", 10)
    labels = np.repeat(np.arange(10), 12)
    dev_idx = zoo.standin_indices(labels)
    test_idx = np.setdiff1d(np.arange(120), dev_idx)

    def image_hash(split: str) -> str:
        return list_hash(
            [
                p.relative_to(root / split).as_posix()
                for p in zoo.id_files(root, split)[0]
            ]
        )

    monkeypatch.setattr(
        pilot,
        "IMAGES",
        {
            "training_reference": 240,
            "validation": 120,
            "a16_sorted_path_sha256": {
                "training": image_hash("train"),
                "validation": image_hash("val"),
            },
            "development": {"n": 100, "per_class": 10},
            "test": {"n": 20, "per_class": 2},
            "development_positions_sha256": list_hash(list(map(str, dev_idx))),
            "test_positions_sha256": list_hash(list(map(str, test_idx))),
        },
    )
    train, dev = pilot.image_sets(root)
    val_paths, _ = zoo.id_files(root, "val")
    assert dev.ids == [
        val_paths[i].relative_to(root / "val").as_posix() for i in dev_idx
    ]

    def fake(entry: dict) -> tuple:
        torch.manual_seed(pilot.MODELS.index(entry["id"]))
        return models.resnet18(num_classes=10), transforms.Compose(
            [transforms.Resize((32, 32)), transforms.ToTensor()]
        )

    monkeypatch.setattr(zoo, "load_model", fake)
    monkeypatch.setattr(pilot, "_weight_hash", lambda entry: "offline")
    monkeypatch.setattr(pilot, "roster", lambda: entries)
    monkeypatch.setattr(sys, "argv", ["pilot", "--check", "--imagenet-dir", str(root)])
    pilot.main()
    out = tmp_path / pilot.FOLDER
    out.mkdir()
    for entry in entries:
        path = out / f"{entry['id']}.npz"
        pilot.export_model(entry, train, dev, path, torch.device("cpu"), 64, 0)
        with np.load(path, allow_pickle=False) as saved:
            assert np.array_equal(saved["ids"], dev.ids)
            assert ("scores" in saved) == (entry["id"] == f.LF)
            if entry["id"] == f.LF:
                assert saved["scores"].shape == (100, 23)
                assert np.isfinite(saved["scores"]).all()
                assert tuple(saved["csfs"]) == ALL_CSFS
    pilot.replay(out, dev)
    first = (out / "rate_exact.csv").read_bytes()
    monkeypatch.setattr(sys, "argv", ["pilot", "--replay", "--out-root", str(tmp_path)])
    pilot.main()
    assert first == (out / "rate_exact.csv").read_bytes()
    with (out / "rate_exact.csv").open() as file:
        assert len(list(csv.DictReader(file))) == 460
    assert (
        json.loads((out / "manifest.json").read_text())["rows"]["compute_exact"] == 276
    )
    assert "at 20%" in (out / "summary.md").read_text()
    with np.load(path, allow_pickle=False) as saved:
        arrays = dict(saved)
    arrays["ids"][[0, 1]] = arrays["ids"][[1, 0]]
    np.savez(path, **arrays)
    with pytest.raises(ValueError, match="misaligned"):
        pilot.replay(out)
    with pytest.raises(ValueError, match="A16"):
        monkeypatch.setitem(pilot.IMAGES, "training_reference", 241)
        pilot.image_sets(root)
