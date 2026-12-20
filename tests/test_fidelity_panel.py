"""Offline regression tests for the 30-HF panel and separation of the two splits."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import torch
import torchvision

from dynamics import analyze_fidelity_panel as analysis
from dynamics import fidelity as f
from dynamics import fidelity_panel as runner
from dynamics import fidelity_pilot as pilot
from dynamics import fidelity_study as st
from dynamics.build_class_sets import list_hash


def test_frozen_panel_and_forward_capacities() -> None:
    assert pilot.PLAN_HASH == st.PANEL["pilot_plan_sha256"]
    assert tuple(e["id"] for e in pilot.roster(st.PANEL["hf"])) == st.MODELS
    assert len(set(st.MODELS)) == 31 and st.MODELS[0] == "resnet18-v1"
    assert Counter(st.LINEAGE.values()) == {
        "regnet": 8,
        "resnet_kind": 8,
        "vit": 3,
        "densenet": 4,
        "vgg_kind": 7,
    }
    for group in set(st.LINEAGE.values()):
        mass = sum(st.WEIGHTS[i] for i, h in enumerate(st.HF) if st.LINEAGE[h] == group)
        assert mass == pytest.approx(0.2)
    assert st.PAIRS == [list(f.HF), ["densenet161-v1", "resnet101-v1"]]
    for h in st.HF:
        for m in f.PLAN["compute_multiples_of_lf"]:
            k = f.capacity(40000, h, m, costs=st.COST)
            allowance = 40000 * st.COST[f.LF] * (m - 1)
            assert k * st.COST[h] <= allowance + 1e-9
            assert k == 40000 or (k + 1) * st.COST[h] > allowance


def test_bootstrap_recomputes_cutoffs_and_boundary_ties() -> None:
    rng = np.random.default_rng(20)
    n, draws = 60, 80
    labels = np.arange(n) % 6
    scores = rng.integers(0, 8, (n, 3))
    scores[:, 2] = 1
    terms = {
        (0, 20): {0: rng.normal(size=n), 1: rng.normal(size=n)},
        (0, 75): {2: rng.normal(size=n)},
        (1, 20): {0: rng.normal(size=n)},
        (2, 10): {1: rng.normal(size=n)},
    }
    actual = analysis.bootstrap(scores, labels, terms, 4, draws, 913)
    expected = np.zeros_like(actual)
    rng = np.random.default_rng(913)
    for b in range(draws):
        idx = np.vstack(
            [np.flatnonzero(labels == j)[rng.integers(10, size=10)] for j in range(6)]
        ).ravel()
        for (s, q), signals in terms.items():
            p = analysis._inclusion(scores[idx, s], n * q // 100)
            for target, values in signals.items():
                expected[b, target] += 100 * (p * values[idx]).mean()
    np.testing.assert_allclose(actual, expected, atol=1e-12)


def _sample(n: int, reverse: bool) -> st.Sample:
    scores = np.tile(np.arange(n)[:, None], (1, len(f.CSFS)))
    scores[:, 1] = scores[::-1, 0]
    first, last = np.arange(n) < n // 5, np.arange(n) >= n - n // 5
    lf = ~(first | last)
    hf = np.broadcast_to(last[:, None], (n, len(st.HF))).copy()
    hf[:, 0] = last if reverse else first
    if reverse:
        hf[:, 1:] = True
    return st.Sample(scores, np.arange(n) % 10, np.column_stack([lf, hf]))


def test_ceiling_uses_frozen_rates_and_test_capacities() -> None:
    training = _sample(100, False)
    held = _sample(400, True)
    development = st.evaluate(training)
    frozen = json.loads(json.dumps(development.policies))
    result = st.evaluate(held, frozen)
    assert result.policies == development.policies
    assert len(result.policies) == 960
    assert {k: len(t) for k, t in result.tables.items()} == {
        "rate_exact": 6900,
        "rate_ceiling": 6900,
        "compute_exact": 4140,
        "compute_ceiling": 4140,
    }

    def calls(key: str, h: int, q: int) -> int:
        return next(
            r["calls"]
            for r in result.tables[key]
            if r["budget"] == q and r["hf"] == st.HF[h] and r["csf"] == "MSR"
        )

    assert (
        calls("rate_ceiling", 0, 100) == 80
    )  # dev chose 20% test would no longer benefit
    assert calls("rate_ceiling", 1, 100) == 0  # test would prefer positive spending
    assert calls("compute_ceiling", 0, 4) == 80
    assert calls("compute_exact", 0, 2) == f.capacity(400, st.HF[0], 2, costs=st.COST)
    # Test outcomes cannot change the frozen CSFs, even in the opposite direction.
    a = next(
        r for r in result.pooled if r["budget"] == 20 and r["table"] == "rate_exact"
    )
    assert a["partner_minus_shared_pp"] < 0
    with pytest.raises(ValueError, match="missing"):
        st.evaluate(held, frozen[1:])
    with pytest.raises(ValueError, match="duplicate"):
        st.evaluate(held, frozen + frozen[:1])


def test_panel_matches_pilot_metrics() -> None:
    rng = np.random.default_rng(91)
    scores = rng.integers(6, size=(100, len(f.CSFS))).astype(float)
    correct = rng.random((100, 31)) < 0.7
    single = f.development_tables(
        scores, correct[:, 0], correct[:, [st.MODELS.index(h) for h in f.HF]]
    )
    panel = st.evaluate(st.Sample(scores, np.arange(100) % 10, correct))
    for name, rows in panel.tables.items():
        index = {(r["hf"], r["budget"], r["csf"]): r for r in rows}
        for row in single[name]:
            found = index[row["hf"], row["budget"], row["csf"]]
            assert all(found[k] == v for k, v in row.items())


def test_hf_test_head_disagreement(tmp_path: Path, monkeypatch) -> None:
    """A single near tie survives replay, with the original float32 prediction."""
    entries = pilot.roster(st.PANEL["hf"])
    hf = next(e for e in entries if e["id"] == "wide_resnet101_2-v1")
    cases = pilot.Cases(tmp_path, ["close", "clear"], [1, 0])
    path = tmp_path / "hf.npz"
    head = torch.nn.Linear(2, 3, bias=False)
    with torch.no_grad():
        head.weight.copy_(torch.tensor([[1.0, 50.0], [1.0 - 2e-6, 0.0], [0.0, 0.0]]))
    native = head(torch.eye(2)).detach()
    native[0, 1] = 1.0 + 2e-6

    def digest(entry: dict) -> str:
        return Path(entry["url"]).stem.rsplit("-", 1)[-1].ljust(64, "0")

    monkeypatch.setattr(pilot, "CLASSES", 3)
    monkeypatch.setattr(pilot, "weight_hash", digest)
    monkeypatch.setattr(pilot.zoo, "load_model", lambda entry: (head, None))
    monkeypatch.setattr(
        pilot.zoo,
        "extract",
        lambda *args, **kwargs: {
            "feature": torch.eye(2),
            "output": native,
            "labels": torch.tensor(cases.labels),
        },
    )

    def export(entry: dict, split: str) -> None:
        pilot.export_model(
            entry,
            cases,
            cases,
            path,
            torch.device("cpu"),
            2,
            0,
            split=split,
            plan_hash=st.PANEL_HASH,
            freeze_hash="locked" if split == "test" else None,
        )

    def read() -> runner.Export:
        return runner._read(path, hf, cases, "test", "locked", digest(hf))

    for entry, split in [(hf, "development"), (entries[0], "test")]:
        with pytest.raises(ValueError, match="head discrepancy"):
            export(entry, split)
        assert not path.exists()

    export(hf, "test")
    result = read()
    assert result.correct.tolist() == [False, True]
    checks = result.record["test_checks"]
    assert checks["top1_mismatches"] == 1
    (tie,) = checks["near_ties"]
    assert tie["id"] == "close"
    assert (tie["native_top1"], tie["head_top1"], tie["fp64_top1"]) == (1, 0, 0)
    assert 0 < tie["max_abs_gap"] < tie["tolerance"]
    with np.load(path, allow_pickle=False) as saved:
        arrays = dict(saved)
    assert arrays["tie_rows"].tolist() == [0]
    assert arrays["tie_logits"].shape == (1, 3, 3)
    checks["top1_mismatches"] = 2
    np.savez(path, **{**arrays, "metadata": json.dumps(result.record)})
    with pytest.raises(ValueError, match="inconsistent HF near-tie audit"):
        read()
    np.savez(path, **{k: v for k, v in arrays.items() if k != "tie_logits"})
    with pytest.raises(ValueError, match="undocumented"):
        read()
    arrays["tie_logits"][0, 2, 0] += 1.0
    np.savez(path, **arrays)
    with pytest.raises(ValueError, match="unresolved"):
        read()
    # The other row has a large logit, so a global check alone misses this.
    native[0, 1] = 1.0 + 1e-4
    with pytest.raises(ValueError, match="unresolved head discrepancy for close"):
        export(hf, "test")
    native[0, 1] = 2.0
    with pytest.raises(ValueError, match="head discrepancy \\(relative"):
        export(hf, "test")


def test_resume_reuse_freeze_and_replay(tmp_path: Path, monkeypatch) -> None:
    """Mock only the image forward passes and storage roots for a two-stage run."""
    entries = pilot.roster(st.PANEL["hf"])
    monkeypatch.setattr(pilot, "roster", lambda partners: entries)
    monkeypatch.setattr(pilot, "CLASSES", 10)
    monkeypatch.setattr(runner.torch.cuda, "is_available", lambda: True)
    monkeypatch.setitem(st.PANEL["bootstrap"], "draws", 5)
    labels = np.repeat(np.arange(10), 50)
    ids = [f"n{i // 50:04d}/{i:06d}.jpg" for i in range(len(labels))]
    idx = pilot.zoo.standin_indices(labels)
    rest = np.setdiff1d(np.arange(len(labels)), idx)

    def subset(index: np.ndarray) -> pilot.Cases:
        return pilot.Cases(tmp_path, [ids[i] for i in index], labels[index].tolist())

    dev, test = subset(idx), subset(rest)
    monkeypatch.setattr(
        pilot,
        "IMAGES",
        {
            "validation": len(ids),
            "development": {"per_class": 10, "n": 100},
            "test": {"per_class": 40, "n": 400},
            "a16_sorted_path_sha256": {"validation": list_hash(ids)},
            "development_positions_sha256": list_hash(list(map(str, idx))),
            "test_positions_sha256": list_hash(list(map(str, rest))),
        },
    )
    monkeypatch.setattr(pilot, "panel_sets", lambda root: (dev, dev, test))

    def digest(e: dict) -> str:
        return Path(e["url"]).stem.rsplit("-", 1)[-1].ljust(64, "0")

    monkeypatch.setattr(pilot, "weight_hash", digest)
    source = tmp_path / "fidelity_pilot"
    root = tmp_path / st.FOLDER
    source.mkdir()
    calls = []
    interrupt = True

    def export(
        e, train, cases, path, device, batch, workers, *, split, plan_hash, freeze_hash
    ):
        h = e["id"]
        if split == "test":
            assert freeze_hash == pilot.zoo_list.file_hash(root / "choices.json")
            if interrupt and h == "wide_resnet101_2-v1":
                raise ValueError("head discrepancy")
        calls.append((split, h))
        rng = np.random.default_rng(st.MODELS.index(h))
        labs = np.array(cases.labels)
        pred = (labs + (rng.random(len(labs)) < 0.25)) % 10
        info = {
            "model": h,
            "split": split,
            "weights": e["weights"],
            "weights_sha256": digest(e),
            "torchvision": torchvision.__version__,
            "forward": "float32",
            "amp": False,
            "tf32_matmul": False,
            "tf32_convolution": False,
            "plan_sha256": plan_hash,
            f"{split}_accuracy": float((pred == labs).mean()),
            f"{split}_checks": {"top1_mismatches": 0, "relative_head_gap": 0.0},
        }
        if freeze_hash:
            info["freeze_sha256"] = freeze_hash
        arrays = {"ids": np.array(cases.ids), "labels": labs, "prediction": pred}
        if split == "test" and h == "wide_resnet101_2-v1":
            head = np.zeros(10)
            head[pred[0]] = 1.0
            head[(pred[0] + 1) % 10] = 1.0 - 1e-6
            native = head.copy()
            native[(pred[0] + 1) % 10] = 1.0 + 1e-6
            rows = np.array([0])
            logits = np.array([[native, head, head]])
            arrays.update(tie_rows=rows, tie_logits=logits)
            info["test_checks"].update(
                relative_head_gap=2e-6,
                top1_mismatches=1,
                near_ties=pilot.check_near_ties(cases.ids, pred, rows, logits),
            )
        if h == f.LF:
            arrays.update(
                scores=rng.normal(size=(len(labs), 23)), csfs=np.array(f.CSFS)
            )
            info.update(
                score_precision="float64", reference_checks={"relative_head_gap": 0.0}
            )
        np.savez(path, metadata=json.dumps(info), **arrays)
        return {**info, "file_sha256": pilot.zoo_list.file_hash(path)}

    monkeypatch.setattr(pilot, "export_model", export)
    manifest = {"plan": f.PLAN, "plan_sha256": pilot.PLAN_HASH, "models": {}}
    for e in entries:
        if e["id"] in pilot.MODELS:
            path = source / (e["id"] + ".npz")
            manifest["models"][e["id"]] = export(
                e,
                dev,
                dev,
                path,
                None,
                0,
                0,
                split="development",
                plan_hash=pilot.PLAN_HASH,
                freeze_hash=None,
            )
    manifest_path = source / "manifest.json"
    manifest_path.write_text(json.dumps(manifest))
    calls.clear()

    def run(stage: str, check: bool = False) -> None:
        runner.run(
            root, None if stage == "replay" else tmp_path, source, stage, 128, 0, check
        )

    run("all", True)
    assert not calls and not root.exists()
    with pytest.raises(ValueError, match="development first"):
        run("test")
    bad = json.loads(manifest_path.read_text())
    bad["models"][f.LF]["file_sha256"] = "bad"
    manifest_path.write_text(json.dumps(bad))
    with pytest.raises(ValueError, match="pilot manifest mismatch"):
        run("all", True)
    manifest_path.write_text(json.dumps(manifest))
    run("development")
    assert calls == [("development", h) for h in st.HF if h not in f.HF]
    assert not (root / "test").exists()
    for h in pilot.MODELS:
        npz = f"{h}.npz"
        assert (root / "development" / npz).read_bytes() == (source / npz).read_bytes()
    choices = root / "choices.json"
    lock = choices.read_bytes()
    calls.clear()
    changed = json.loads(lock)
    changed["policies"][0]["partner_csf"] = "changed"
    choices.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="frozen choices"):
        run("test")
    assert not calls
    choices.write_bytes(lock)
    with pytest.raises(ValueError, match="head discrepancy"):
        run("test")
    assert calls == [("test", h) for h in st.MODELS[:29]]
    assert lock == choices.read_bytes()
    interrupt = False
    calls.clear()
    run("test")
    assert calls == [("test", h) for h in st.MODELS[29:]]
    assert (root / "primary.json").is_file() and (root / "panel.pdf").is_file()
    prior = (root / "primary.json").read_bytes()
    assert json.loads(prior)["test_head_near_ties"] == {"wide_resnet101_2-v1": 1}
    assert "wide_resnet101_2-v1 (1)" in (root / "summary.md").read_text()
    calls.clear()
    run("replay")
    assert not calls and prior == (root / "primary.json").read_bytes()
    assert lock == choices.read_bytes()
    assert manifest_path.read_text() == json.dumps(manifest)
