"""Checks of the LF → MF → HF protocol, quotas, prices and oracle."""

import csv
from pathlib import Path

import numpy as np
import pytest
import torch

from dynamics import fidelity_student as student
from dynamics import fidelity_study as st
from dynamics import fidelity_three_stage as run
from dynamics import fidelity_three_stage_model as model
from dynamics import fidelity_three_stage_policy as policy
from dynamics import fidelity_three_stage_report as report
from dynamics import fidelity_time_budget as b


def test_membership_and_column_alignment() -> None:
    assert model.MF == "resnet34-v1"
    assert model.H == 29
    assert set(st.MODELS) - set(model.HF) == {"resnet18-v1", model.MF}
    rng = np.random.default_rng(12)
    y = rng.random((100, 31)) < 0.5
    a = rng.normal(size=(100, 30))
    q = policy.sample(
        y, {"lite": a, "rescue": -a}, {"aware": a[:, 1:], "blind": a[:, 1:]}
    )
    assert np.array_equal(q.first, a[:, model.M])
    assert np.array_equal(q.correct[:, 1], y[:, st.MODELS.index(model.MF)])
    for j, h in enumerate(model.HF):
        assert np.array_equal(q.correct[:, 2 + j], y[:, st.MODELS.index(h)])
        assert np.array_equal(q.lite[:, j], a[:, st.HF.index(h)])
    for line in {st.LINEAGE[h] for h in model.HF}:
        mask = [st.LINEAGE[h] == line for h in model.HF]
        assert model.WEIGHTS[mask].sum() == pytest.approx(0.2)


def test_second_gate_excludes_fold_and_blind_ignores_middle() -> None:
    rng = np.random.default_rng(52)
    n = 100
    z = rng.normal(size=(n, 1000)).astype(np.float32)
    x = rng.normal(size=(n, 512)).astype(np.float32)
    packed = student.inputs(torch.tensor(z), torch.tensor(x)).numpy()
    mid = z.argmax(1)
    y = rng.random((n, 31)) < 0.6
    fold = np.arange(n) % 5
    p = model.train(packed, z, mid, y, fold)
    y[fold == 0] ^= True
    q = model.train(packed, z, mid, y, fold)
    for t in ["aware_oof", "blind_oof"]:
        assert np.array_equal(p[t][fold == 0], q[t][fold == 0])
        assert not np.array_equal(p[t][fold != 0], q[t][fold != 0])

    def pred(k: np.ndarray) -> dict:
        return model.predict(p, torch.tensor(z), torch.tensor(x), torch.tensor(k))

    assert np.array_equal(pred(mid)["blind"], pred(z.argmin(1))["blind"])
    assert not np.allclose(pred(mid)["aware"], pred(z.argmin(1))["aware"])
    with pytest.raises(ValueError, match="development"):
        model.train(packed, z, mid, y, fold * 0)


def _params() -> dict:
    knots = np.zeros((13, 13), np.float32)
    first = np.zeros(student.WIDTH, np.float32)
    first[0] = 1
    second = np.zeros((model.WIDTH, model.H), np.float32)
    second[student.WIDTH + 2] = 1
    return {
        "first_knots": knots,
        "first_coef": first,
        "first_bias": np.float32(0),
        "knots": knots,
        "aware_coef": second,
        "aware_bias": np.zeros(model.H, np.float32),
    }


def test_only_paid_callbacks_and_stable_ties() -> None:
    z = torch.zeros((100, 1000))
    x = torch.zeros((100, 512))
    z[:, 0] = 1
    x[:, 0] = torch.arange(100)
    calls = []

    def mid(ids: torch.Tensor) -> torch.Tensor:
        calls.append(ids.tolist())
        return torch.tensor([0, 1, 2, 3])

    def high(ids: torch.Tensor) -> torch.Tensor:
        calls.append(ids.tolist())
        return torch.full_like(ids, 7)

    g = model.Cascade(_params(), model.HF[0], z.device)
    assert not g((z, x), model.Quota(0, 0), mid, high).any()
    assert calls == []
    out = g((z, x), model.Quota(4, 2), mid, high)
    assert calls == [[99, 98, 97, 96], [98, 97]]
    assert out.tolist() == [0] * 96 + [3, 7, 7, 0]
    assert g((z, x), model.Quota(4, 0), mid, high).tolist()[-4:] == [3, 2, 1, 0]
    assert len(calls) == 3
    with pytest.raises(ValueError, match="invalid MF"):
        g((z, x), model.Quota(3, 1), mid, high)
    with pytest.raises(ValueError):
        model.Quota(1, 2)
    with pytest.raises(ValueError):
        model.Cascade(_params(), model.MF, z.device)


def test_serial_price_counts_lf_once() -> None:
    mid = 10 + np.arange(101, dtype=float)
    high = 10 + np.arange(101) * 2.0
    high[3] = 11
    p = policy.costs(mid, high, "base")
    assert np.isfinite(p).sum() == 5151
    assert np.array_equal(p[:, 0], mid)
    assert p[7, 3] == pytest.approx(18.25)
    assert p[7, 2] > p[7, 3]
    assert policy.costs(mid, high, "higher_hf")[7, 3] == pytest.approx(18.35)
    assert np.isinf(p[1, 2])
    high[2] = np.inf
    with pytest.raises(ValueError, match="curve"):
        policy.costs(mid, high, "base")


def test_all_gains_against_explicit_predictions() -> None:
    rng = np.random.default_rng(21)
    y = rng.random((200, 3)) < 0.6
    idx = b.order(len(y)).reshape(-1, 100)
    first = policy.rank(rng.normal(size=200), idx)
    second = rng.integers(4, size=len(y))
    gains = policy.gains(first, second, y)
    for m in range(101):
        top = first[:, :m]
        reranked = np.asarray(
            [sorted(row, key=lambda i: -second[i]) for row in top], int
        )
        for h in range(m + 1):
            final = y[:, 0].copy()
            final[top] = y[top, 1]
            chosen = reranked[:, :h]
            final[chosen] = y[chosen, 2]
            assert gains[m, h] == final.sum() - y[:, 0].sum()
    mask = np.zeros_like(gains, bool)
    mask[4, 3] = mask[5, 2] = mask[6, 3] = True
    assert policy.choose(gains * 0, mask) == (5, 2)


def test_budgeted_oracle_nonmonotone_brute_force() -> None:
    rng = np.random.default_rng(99)
    y = rng.random((20, 100, 3)) < 0.55
    y[0] = False
    y[1] = True
    y[2, :, 0] = False
    y[2, :, 1:] = True
    feasible = np.tril(rng.random((101, 101)) < 0.065)
    feasible[0, 0] = True
    direct = np.arange(101) % 4 == 0
    actual = report.oracles(y, feasible, direct)
    pairs = list(zip(*np.where(feasible), strict=True))
    for i, rows in enumerate(y):
        low, mid, high = rows.T
        a = int((~low & mid).sum())
        d = int((~low & ~mid & high).sum())
        best = max((m, -h) for m, h in pairs if m - h <= a and h <= d)
        assert actual["oracle_m"][i] == best[0]
        assert actual["oracle_h"][i] == -best[1]
        assert actual["oracle_accuracy_pct"][i] == low.sum() + best[0]
        relaxed = max(min(m, a + min(h, d)) for m, h in pairs)
        assert actual["slot_accuracy_pct"][i] == low.sum() + relaxed
        assert best[0] <= relaxed <= a + d
        assert actual["union_accuracy_pct"][i] == rows.any(1).sum()
        assert actual["direct_oracle_h"][i] == 4 * ((~low & high).sum() // 4)
    feasible[0, 1] = True
    with pytest.raises(ValueError, match="ordered"):
        report.oracles(y, feasible, direct)


def test_freeze_then_score(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(policy, "SCENARIOS", {"base": [1, 0.25]})
    monkeypatch.setattr(b, "BUDGETS", (1.0, 2.0))
    monkeypatch.setitem(b.PLAN, "bootstrap_draws", 10)
    rng = np.random.default_rng(7)
    n = 200

    def sample() -> policy.Sample:
        y = rng.random((n, 31)) < 0.7
        f = y[:, 1].astype(float) - y[:, 0]
        a = y[:, 2:].astype(float) - y[:, 1:2]
        return policy.Sample(y, f, a, -a, a, -a)

    dev, test = sample(), sample()
    prices = {h: 10 + np.arange(101) * 0.1 for h in st.HF}
    rows = policy.freeze(dev, prices)
    assert len(rows) == 58
    with pytest.raises(ValueError, match="incomplete"):
        policy.grid(rows[:-1] + [rows[0]])
    paid = run._mask(test.first, rows)
    assert paid.sum() == 2 * max(r[t + "_m"] for r in rows for t in policy.NESTED)
    detail, pooled = report.compare(test, rows, prices)
    assert len([r for r in pooled if r["subset"] == "all"]) == 2
    for r in detail:
        assert r["cascade_m"] == r["blind_m"]
        assert r["cascade_h"] == r["blind_h"]
        assert r["cascade_accuracy_pct"] <= r["slot_accuracy_pct"]
        assert r["cascade_vs_blind_pp"] >= 0
        if r["budget_lf"] == 1:
            assert r["lf_pct"] == r["cascade_accuracy_pct"] == r["lite_accuracy_pct"]
            assert not r["both_possible"]
        else:
            assert 0 < r["both_h"] < r["both_m"]
    rows[-1]["cascade_price_ms"] += 1
    with pytest.raises(ValueError, match="mispriced"):
        report.compare(test, rows, prices)


def test_artifact_and_fit_checks(tmp_path: Path) -> None:
    out = tmp_path / "fit"
    run._save(out, {}, _params(), {})
    assert "aware_coef" in run._read(out, {})
    with pytest.raises(ValueError, match="changed"):
        run._read(out, {"change": True})
    b.lock(
        tmp_path / "policy_lock.json",
        {"plan": model.PLAN, "fit": run.file_hash(out / "manifest.json")},
    )
    g = model.load_model(tmp_path, model.HF[0], torch.device("cpu"))
    assert g.coef.numel() == model.WIDTH
    (out / "data.npz").write_bytes(b"bad")
    with pytest.raises(ValueError, match="inconsistent"):
        model.load_model(tmp_path, model.HF[0], torch.device("cpu"))


@pytest.mark.skipif(
    not Path("runs/fidelity_three_stage/by_partner.csv").exists(),
    reason="requires the local three-stage replay",
)
@torch.inference_mode()
def test_archived_class_predictions() -> None:
    """Rebuild 174 accuracies from class IDs, then check five batches per policy."""
    root = Path("runs")
    out = root / run.FOLDER
    panel = root / st.FOLDER / "test"
    with (out / "by_partner.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["scenario"] == "base"]
    assert len(rows) == 174
    with np.load(root / model.PLAN["source"] / "test/data.npz") as data:
        x, z = data["features"], data["logits"]
        priority = data["lite"][:, model.M]
    with np.load(out / "test/data.npz") as data:
        aware = data["aware"]
    with np.load(panel / (model.MF + ".npz")) as data:
        mid = data["prediction"]
    with np.load(panel / (model.PLAN["lf"] + ".npz")) as data:
        lf, labels = data["prediction"], data["labels"]
    assert np.array_equal(z.argmax(1), lf)
    batches = b.order(len(lf)).reshape(-1, b.BATCH)
    first = np.take_along_axis(
        batches, np.argsort(-priority[batches], kind="stable"), axis=1
    )
    with run.heads.exact():
        for j, partner in enumerate(model.HF):
            gate = model.load_model(out, partner, torch.device("cpu"))
            with np.load(panel / (partner + ".npz")) as data:
                high = data["prediction"]
            for row in (r for r in rows if r["hf"] == partner):
                m, h = int(row["cascade_m"]), int(row["cascade_h"])
                a = first[:, :m]
                order = np.argsort(-aware[a, j], kind="stable")
                c = np.take_along_axis(a, order[:, :h], axis=1)
                final = lf.copy()
                final[a] = mid[a]
                final[c] = high[c]
                assert 100 * (final == labels).mean() == pytest.approx(
                    float(row["cascade_accuracy_pct"])
                )
                for batch in batches[:5]:
                    got = gate(
                        (torch.from_numpy(z[batch]), torch.from_numpy(x[batch])),
                        model.Quota(m, h),
                        lambda ids, y=mid[batch]: torch.tensor(y[ids.numpy()]),
                        lambda ids, y=high[batch]: torch.tensor(y[ids.numpy()]),
                    )
                    assert np.array_equal(got.numpy(), final[batch])
