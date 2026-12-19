"""Matching test: the families, the statistics of part B, and the readings."""
import itertools
import json

import numpy as np
import pandas as pd
import pytest
import torch
from scipy.stats import spearmanr

from dynamics import analyze_matching as am
from dynamics import assumption_descriptors as ad
from dynamics import descriptors
from dynamics.scores import ALL_CSFS


def test_the_families_hold_each_score_once():
    listed = [csf for names in am.FAMILIES.values() for csf in names]
    assert sorted(listed) == sorted(ALL_CSFS) and len(listed) == 23
    assert set(am.MATCHED) == set(am.SIGNS) == set(am.TITLES) == set(am.FAMILIES)


def test_the_relative_performance_and_the_family_of_the_best_score():
    rng = np.random.default_rng(0)
    scores = pd.DataFrame(rng.uniform(50, 99, (6, 23)), columns=list(ALL_CSFS))
    found = am.relative(scores)
    assert found.sum(axis=1).to_numpy() == pytest.approx(0, abs=1e-9)
    means = {k: scores[list(v)].mean(axis=1) for k, v in am.FAMILIES.items()}
    assert found["H"].to_numpy() == pytest.approx(
        (scores["fDBD"] - pd.DataFrame(means).mean(axis=1)).to_numpy())
    # The stand-in quantity is the same rule on the mean of the three tasks.
    inputs = pd.DataFrame({f"score/{task}/{csf}": scores[csf] + shift
                           for shift, task in enumerate(am.TASKS) for csf in ALL_CSFS})
    assert am.standin_of(inputs).to_numpy() == pytest.approx(found.to_numpy())
    scores.loc[0, "ViM"], scores.loc[1, "fDBD"] = 100.0, 100.0
    assert list(am.holder(scores)[:2]) == ["E", "H"]


def test_the_descriptors_of_the_pairs():
    stats = pd.DataFrame({
        "max_softmax": [0.9], "max_logit": [12.0], "logit_norm": [48.0],
        "margin": [6.0], "norm_cv": [0.2], "radial_tail": [1.4],
        "effective_rank": [128.0], "neighbor_agreement": [0.7],
        "class_cosine": [0.5]}, index=["m"])
    found = am.descriptors_of(stats, pd.Series({"m": 512.0})).loc["m"]
    assert dict(found) == pytest.approx({"A": 0.9, "B": 0.25, "C": 0.2, "D": 1.4,
                                         "E": 0.25, "F": 0.7, "G": 0.5, "H": 0.125})


def test_the_rank_correlation_and_the_test_of_the_pairing():
    rng = np.random.default_rng(1)
    x, t = rng.normal(size=(60, 4)), rng.normal(size=(60, 5))
    x[:7, 0] = 1.0  # ties
    found = am.spearman(x, t)
    for i, j in itertools.product(range(4), range(5)):
        assert found[i, j] == pytest.approx(spearmanr(x[:, i], t[:, j])[0], abs=1e-12)
    # A strong diagonal is the best of all pairings, and a flat matrix is not.
    strong = np.full((5, 5), 0.1) + 0.5 * np.eye(5)
    assert am.pairing(strong) == pytest.approx((3.0, 1 / 120))
    assert am.pairing(np.full((5, 5), 0.3))[1] == 1.0
    matrix = np.abs(rng.normal(size=(4, 4)))
    sums = [sum(matrix[i, order[i]] for i in range(4))
            for order in itertools.permutations(range(4))]
    assert am.pairing(matrix)[1] == pytest.approx(
        np.mean(np.array(sums) >= np.trace(matrix) - 1e-12))
    assert am.first_share(np.outer(rng.normal(size=50), np.ones(3))
                          + 1e-6 * rng.normal(size=(50, 3))) == pytest.approx(1, abs=1e-6)


def model(rng: np.random.Generator, classes: int = 12, per_class: int = 60,
          width: int = 16) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    labels = torch.arange(classes).repeat_interleave(per_class)
    centres = torch.as_tensor(rng.normal(size=(classes, width))) * 3
    features = centres[labels] + torch.as_tensor(rng.normal(size=(len(labels), width)))
    return features, labels, centres.clone(), torch.as_tensor(rng.normal(size=classes))


def test_the_statistics_of_part_b_follow_the_definitions_of_november():
    rng = np.random.default_rng(2)
    features, labels, weight, bias = model(rng)
    found = ad.statistics(features.numpy(), labels.numpy(), weight.numpy(),
                          bias.numpy())
    assert set(found) == set(ad.STATISTICS)
    logits = features @ weight.T + bias
    val = {"labels": labels, "logits": logits,
           **{layer: features for layer in descriptors.LAYERS}}
    rows = descriptors.validation_statistics(val, weight, 12)
    old = {row["name"]: row["value"] for row in rows
           if row["layer"] in (descriptors.LAYERS[-1], "logits")}
    # The statistics with no class mean are the same numbers.
    for name in ("accuracy", "max_softmax", "max_logit", "logit_norm", "margin",
                 "norm_cv", "effective_rank", "neighbor_agreement"):
        assert found[name] == pytest.approx(old[name], rel=1e-9), name
    # With 60 images for each class, a mean with one image left out is near.
    for name in ("radial_tail", "class_cosine"):
        assert found[name] == pytest.approx(old[name], rel=0.03), name
    # The mean of a row leaves the row out.
    means = ad.left_out_means(features, labels, 12)
    assert means[5] == pytest.approx(
        torch.cat([features[:5], features[6:60]]).mean(dim=0))
    with pytest.raises(ValueError, match="one image"):
        ad.left_out_means(features[:61], labels[:61], 12)


def test_the_job_of_part_b_writes_one_row_for_each_model(tmp_path):
    rng = np.random.default_rng(3)
    for name, protocol in (("first", True), ("second", True)):
        features, labels, weight, bias = model(rng, per_class=10)
        folder = tmp_path / "a16"
        folder.mkdir(exist_ok=True)
        np.savez(folder / f"{name}.npz", features=features.numpy().astype(np.float16),
                 labels=labels.numpy(), head_weight=weight.numpy(),
                 head_bias=bias.numpy(), meta=np.array(json.dumps({"protocol": protocol})))
    arrays = ad.table(ad.sm.files_of(tmp_path))
    assert list(arrays["names"]) == ["first", "second"]
    assert arrays["values"].shape == (2, len(ad.STATISTICS))
    assert np.isfinite(arrays["values"]).all() and list(arrays["feature_dim"]) == [16, 16]
    np.savez(tmp_path / "a16" / "third.npz", meta=np.array(json.dumps({"protocol": False})))
    with pytest.raises(ValueError, match="smoke"):
        ad.table(ad.sm.files_of(tmp_path))


def part(rng: np.random.Generator, matched: bool) -> am.Part:
    """300 rows in 30 units. With `matched`, descriptor k drives target k."""
    keys = list(am.KEYS)
    x = pd.DataFrame(rng.normal(size=(300, 8)), columns=keys)
    drive = x.to_numpy() * np.array([am.SIGNS[k] for k in keys]) if matched else (
        rng.normal(size=(300, 8)))
    scores = pd.DataFrame(rng.normal(size=(300, 23)), columns=list(ALL_CSFS))
    for i, key in enumerate(keys):
        scores[list(am.FAMILIES[key])] += 3 * drive[:, [i]]
    target = am.relative(scores)
    noisy = target + rng.normal(size=target.shape)
    return am.Part("test", "unit", x, target, noisy, np.repeat(np.arange(30), 10),
                   pd.DataFrame({"accuracy": rng.normal(size=300)}), x,
                   am.holder(scores))


def test_the_readings_find_a_matching_that_exists_and_none_in_noise(monkeypatch):
    monkeypatch.setattr(am, "RESAMPLES", 200)
    rng = np.random.default_rng(4)
    text, found = am.read(part(rng, True))
    assert found["holds"] and found["p"] == pytest.approx(1 / 40320)
    assert found["pairs"] == 8 and found["signs"] == 8
    assert np.diag(found["matrix"]).min() > found["matrix"][~np.eye(8, dtype=bool)].max()
    assert "\"The matching holds\": yes" in text
    # The stand-in quantity here is the target with noise, so it explains more.
    assert found["more"] and found["gap"][1] > 0
    _, noise = am.read(part(rng, False))
    assert not noise["holds"] and noise["pairs"] <= 1


def test_the_mean_of_a_group_is_removed():
    frame = pd.DataFrame({"v": [1.0, 3.0, 10.0, 20.0]}, index=list("abcd"))
    groups = pd.Series([0, 0, 1, 1], index=list("abcd"))
    assert list(am.centred(frame, groups)["v"]) == [-1.0, 1.0, -5.0, 5.0]
