"""Side study: the pass, the measures between models, and the readings."""
import json

import numpy as np
import pytest
import torch
from PIL import Image

from dynamics import similarity_measures as sm
from dynamics import similarity_pass as sp
from dynamics import zoo
from dynamics import zoo_pool3 as zp


def spd(rng: np.random.Generator, *shape: int) -> np.ndarray:
    rows = rng.normal(size=(*shape, 2, 3))
    return rows @ np.swapaxes(rows, -1, -2)


def test_the_spectral_ratio_is_the_ratio_of_generalized_eigenvalues():
    rng = np.random.default_rng(0)
    first, second = spd(rng, 50), spd(rng, 50)
    found = sm.spectral_ratio(first, second)
    for g, h, value in zip(first, second, found):
        eigen = np.linalg.eigvals(np.linalg.solve(h, g)).real
        assert value == pytest.approx(1 - eigen.min() / eigen.max(), abs=1e-9)
    assert ((found >= 0) & (found <= 1)).all()
    # Separation, symmetry, and no change with a scale of one metric.
    assert sm.spectral_ratio(first, first) == pytest.approx(0, abs=1e-6)
    assert sm.spectral_ratio(second, first) == pytest.approx(found, abs=1e-9)
    assert sm.spectral_ratio(7.5 * first, second) == pytest.approx(found, abs=1e-9)
    # A change of the coordinates of the slice changes no distance.
    change = np.array([[1.0, 0.4], [-0.3, 2.0]])
    moved = sm.spectral_ratio(change.T @ first @ change, change.T @ second @ change)
    assert moved == pytest.approx(found, abs=1e-8)
    # A metric with one direction only has no distance.
    flat = np.array([[1.0, 2.0], [2.0, 4.0]])
    assert np.isnan(sm.spectral_ratio(flat, second[0]))


class Smooth(torch.nn.Module):
    """A small smooth network with one linear head."""

    def __init__(self) -> None:
        super().__init__()
        self.body = torch.nn.Sequential(
            torch.nn.Flatten(), torch.nn.Linear(3 * 8 * 8, 24), torch.nn.Tanh(),
            torch.nn.Linear(24, 12), torch.nn.Tanh())
        self.head = torch.nn.Linear(12, 5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.body(x))


def test_central_differences_give_the_pullback_metric_of_the_jacobian():
    torch.manual_seed(0)
    model = Smooth().eval()
    anchor, first, second = 0.3 * torch.randn(3, 3, 8, 8)
    features = sp.features_of(model, model.head, sp.slice_inputs(anchor, first, second),
                              torch.device("cpu"), 5)
    found = sp.metric_of(features)
    assert found.shape == (len(sp.POINTS), 2, 2)
    for number, (a1, a2) in enumerate(sp.POINTS):
        point = anchor + a1 * (first - anchor) + a2 * (second - anchor)
        changes = [torch.autograd.functional.jvp(
            model.body, point[None], direction[None])[1].double().flatten()
            for direction in (first - anchor, second - anchor)]
        exact = torch.stack([torch.stack([a @ b for b in changes]) for a in changes])
        assert found[number] == pytest.approx(exact.numpy(), rel=0.02)
    # A rotation of the feature space changes no metric.
    rotation = torch.linalg.qr(torch.randn(12, 12))[0]
    assert sp.metric_of(features @ rotation) == pytest.approx(found, rel=1e-4)
    # The metric of the input space is the matrix of the two image differences.
    inside = sp.gram(first - anchor, second - anchor)
    assert inside[0, 1] == pytest.approx(float(((first - anchor) * (second - anchor)).sum()),
                                         rel=1e-5)
    assert sm.usable(inside) and sm.usable(found).all()


def test_the_triples_have_three_classes_and_do_not_depend_on_the_model():
    labels = np.repeat(np.arange(12), 4)
    found = sp.triples_of(labels, 40)
    assert found.shape == (40, 3)
    classes = labels[found]
    assert all(len(set(row)) == 3 for row in classes)
    assert (sp.triples_of(labels, 40) == found).all()
    assert (sp.triples_of(labels, 40, seed=1) != found).any()


def test_linear_cka():
    generator = torch.Generator().manual_seed(0)
    first = torch.randn(300, 20, generator=generator)
    rotation = torch.linalg.qr(torch.randn(20, 20, generator=generator))[0]
    assert sm.linear_cka(first, first) == pytest.approx(1.0, abs=1e-5)
    assert sm.linear_cka(first, 3.0 * first @ rotation + 2.0) == pytest.approx(1.0, abs=1e-4)
    other = torch.randn(300, 30, generator=generator)
    assert sm.linear_cka(first, other) < 0.2
    # The feature form is the form with the two Gram matrices.
    a, b = first - first.mean(dim=0), other - other.mean(dim=0)
    k, m = a @ a.T, b @ b.T
    assert sm.linear_cka(first, other) == pytest.approx(
        float((k * m).sum() / (k.norm() * m.norm())), rel=1e-4)
    found = sm.cka_matrix([first, first @ rotation, other], torch.device("cpu"))
    assert found[0, 1] == pytest.approx(0, abs=1e-4)
    assert found[0, 2] == pytest.approx(1 - sm.linear_cka(first, other), abs=1e-5)
    assert (found == found.T).all() and (np.diag(found) == 0).all()


def test_the_msa_matrix_and_the_distortion():
    rng = np.random.default_rng(1)
    metrics = spd(rng, 4, 30)
    metrics[1] = 2.5 * metrics[0]                    # the same geometry, another scale
    metrics[2, :10] = np.array([[1.0, 1.0], [1.0, 1.0]])      # ten points with one direction
    distance, share = sm.msa_matrix(metrics)
    assert distance[0, 1] == pytest.approx(0, abs=1e-6)
    assert distance == pytest.approx(distance.T) and (np.diag(distance) < 1e-6).all()
    assert distance[0, 3] > 0.1
    assert share[2, 0] == pytest.approx(20 / 30) and share[0, 1] == 1
    # The distortion: no distortion if the pullback metric is the input metric.
    inside = spd(rng, 6)
    same = np.repeat(inside[:, None], len(sp.POINTS), axis=1)
    assert sm.distortion(3.0 * same, inside) == pytest.approx([0, 0, 0], abs=1e-6)
    warped = same.copy()
    warped[:, sm.CENTRE] = spd(rng, 6)
    found = sm.distortion(warped, inside)
    assert found[0] == pytest.approx(0, abs=1e-6) and found[1] > 0.1
    assert found[2] == pytest.approx(found[1] - found[0])


def clusters(spread: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    labels = np.repeat(np.arange(8), 10)
    centres = 5 * rng.normal(size=(8, 16))
    return centres[labels] + spread * rng.normal(size=(80, 16)), labels


def test_the_collapse_descriptors():
    rng = np.random.default_rng(2)
    tight, labels = clusters(0.05, rng)
    loose, _ = clusters(3.0, rng)
    centres = np.stack([tight[labels == c].mean(axis=0) for c in range(8)])
    aligned = centres - centres.mean(axis=0)
    first = sm.collapse(tight, labels, aligned)
    second = sm.collapse(loose, labels, rng.normal(size=(8, 16)))
    assert first[0] < 0.01 < second[0]          # within over between
    assert first[3] == pytest.approx(1.0, abs=1e-3)   # the head rows are the class means
    assert abs(second[3]) < 0.6
    assert np.isfinite(first).all() and np.isfinite(second).all()
    assert len(first) == len(sm.COLLAPSE)


ENTRY = {"id": "small.x_in1k", "library": "timm", "model": "small.x_in1k", "acc1": 70.0,
         "crop_size": [16], "mean": [0.5, 0.5, 0.5], "std": [0.25, 0.25, 0.25],
         "preprocessing": {"kind": "steps", "steps": [["resize", [16, 16], "bilinear"]]},
         "head": {"layers": ["head"], "combine": "one"}}


class Small(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.body = torch.nn.Sequential(
            torch.nn.Conv2d(3, 6, 3, 2), torch.nn.Tanh(),
            torch.nn.AdaptiveAvgPool2d(2), torch.nn.Flatten())
        self.head = torch.nn.Linear(24, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.body(x))


def image_folder(root, classes: int = 4, each: int = 5) -> None:
    rng = np.random.default_rng(0)
    for number in range(classes):
        folder = root / "val" / f"n{number:03d}"
        folder.mkdir(parents=True)
        for item in range(each):
            pixels = rng.integers(0, 255, (20, 20, 3), dtype=np.uint8)
            Image.fromarray(pixels).save(folder / f"{item}.png")


def test_the_pass_writes_one_file_for_a_model(tmp_path, monkeypatch):
    image_folder(tmp_path)

    def fake_load(entry):
        torch.manual_seed(0)
        return Small().eval(), zp.transform(entry)

    monkeypatch.setattr(zoo, "load_model", fake_load)
    target = tmp_path / "out" / sp.FOLDER / "a19" / "small.x_in1k.npz"
    sp.run_model(ENTRY, tmp_path, target, torch.device("cpu"), workers=0,
                 per_class=3, count=6)
    saved = np.load(target, allow_pickle=False)
    meta = json.loads(str(saved["meta"]))
    assert saved["features"].shape == (12, 24) and saved["features"].dtype == np.float16
    assert saved["metric"].shape == (6, len(sp.POINTS), 2, 2)
    assert saved["metric_input"].shape == (6, 2, 2)
    assert saved["head_weight"].shape == (4, 24)
    assert sorted(set(saved["labels"].tolist())) == [0, 1, 2, 3]
    assert sm.usable(saved["metric"]).all() and sm.usable(saved["metric_input"]).all()
    assert meta["protocol"] is False and meta["step"] == sp.STEP
    assert meta["arithmetic"]["tf32_convolution"] is False
    # The triples are positions in the probe set, with three classes.
    assert (saved["triples"] == sp.triples_of(saved["labels"], 6)).all()
    # A second call does nothing, and a file of a smoke run is not a protocol file.
    before = target.stat().st_mtime_ns
    sp.run_model(ENTRY, tmp_path, target, torch.device("cpu"), workers=0,
                 per_class=3, count=6)
    assert target.stat().st_mtime_ns == before
    with pytest.raises(ValueError, match="smoke run"):
        sm.measures(sm.files_of(target.parent.parent), torch.device("cpu"))


def write_model(path, rng, features, labels, scale: float = 1.0) -> None:
    metric = spd(rng, 6, len(sp.POINTS))
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, features=(scale * features).astype(np.float16),
             labels=labels.astype(np.int16), triples=np.zeros((6, 3), dtype=np.int32),
             metric=scale ** 2 * metric, metric_input=spd(rng, 6),
             head_weight=rng.normal(size=(8, features.shape[1])).astype(np.float16),
             head_bias=np.zeros(8, dtype=np.float32),
             meta=np.array(json.dumps({"protocol": True})))


def test_the_measures_of_a_folder_of_models(tmp_path):
    rng = np.random.default_rng(3)
    features, labels = clusters(1.0, rng)
    write_model(tmp_path / "a16" / "m1.npz", np.random.default_rng(5), features, labels)
    write_model(tmp_path / "a17" / "m2.npz", np.random.default_rng(5), features, labels, 4.0)
    write_model(tmp_path / "a17" / "m3.npz", np.random.default_rng(6),
                rng.normal(size=(80, 10)), labels)
    found = sm.measures(sm.files_of(tmp_path), torch.device("cpu"))
    assert list(found["names"]) == ["m1", "m2", "m3"]
    # The same model at another scale: no distance in both measures.
    assert found["cka"][0, 1] == pytest.approx(0, abs=1e-3)
    assert found["msa"][0, 1] == pytest.approx(0, abs=1e-6)
    assert found["cka"][0, 2] > 0.3 and found["msa"][0, 2] > 0.05
    assert found["descriptors"].shape == (3, len(sm.DISTORTION) + len(sm.COLLAPSE))
    assert list(found["feature_dim"]) == [16, 16, 10]
    write_model(tmp_path / "a19" / "m1.npz", rng, features, labels)
    with pytest.raises(ValueError, match="two files"):
        sm.files_of(tmp_path)


def test_distances_between_lineages_and_the_partial_mantel_correlation():
    from dynamics import analyze_similarity as asim

    codes = np.array([0, 0, 1, 2, 2, 2])
    distance = asim.euclidean(np.arange(6.0)[:, None])
    found = asim.lineage_means(distance, codes)
    assert found[0, 1] == pytest.approx(np.mean([2, 1]))         # models 0, 1 against 2
    assert found[1, 2] == pytest.approx(np.mean([1, 2, 3]))
    assert found == pytest.approx(found.T)
    rng = np.random.default_rng(0)
    places = rng.normal(size=(40, 3))
    first = asim.euclidean(places)
    tags = asim.euclidean(rng.normal(size=(40, 2)))
    linked = first + 0.3 * rng.normal(size=first.shape)
    linked = (linked + linked.T) / 2
    reading = asim.mantel(first, linked, tags, permutations=200)
    assert reading["partial"] > 0.8 and reading["p"] == pytest.approx(1 / 201)
    assert reading["lineages"] == 40
    alone = asim.mantel(asim.euclidean(rng.normal(size=(40, 3))), linked, tags,
                        permutations=200)
    assert abs(alone["partial"]) < 0.15 and alone["p"] > 0.05
    # An association that the fixed distance explains has no partial correlation.
    x = asim.upper(tags) + 0.2 * rng.normal(size=780)
    y = asim.upper(tags) + 0.2 * rng.normal(size=780)
    assert np.corrcoef(x, y)[0, 1] > 0.8
    assert abs(asim.partial_correlation(x, y, asim.upper(tags))) < 0.1
    # A resample of the lineages has no pair of a lineage with itself.
    order = np.array([0, 0, 1, 2])
    (values,) = asim.resampled([first], order)
    assert len(values) == 5 and (values > 0).all()
    other = asim.euclidean(rng.normal(size=(40, 3)))
    gap, low, high = asim.difference_interval(first, other, linked, tags)
    assert low < gap < high and low > 0


def test_the_neighbour_selector_and_the_separation_of_a_descriptor():
    import pandas as pd

    from dynamics import analyze_similarity as asim

    fit = pd.DataFrame({"s1": [90.0, 88.0, 60.0, 61.0], "s2": [70.0, 71.0, 95.0, 93.0]},
                       index=list("abcd"))
    distance = np.array([[0.1, 0.2, 0.9, 0.8], [0.9, 0.7, 0.1, 0.2],
                         [0.1, 0.9, 0.2, 0.8]])
    assert asim.neighbour_picks(distance, fit, 2) == ["s1", "s2", "s2"]
    assert asim.neighbour_picks(distance, fit, 1) == ["s1", "s2", "s1"]
    assert asim.neighbour_picks(distance, fit, 4) == ["s2", "s2", "s2"]
    positive = np.array([True] * 6 + [False] * 6)
    values = np.array([5.0, 6, 7, 8, 9, 10, 0, 1, 2, 3, 4, 4.5])
    assert asim.auroc(values, positive) == 1.0
    assert asim.auroc(-values, positive) == 0.0
    assert asim.auroc(np.ones(12), positive) == 0.5
    codes = np.repeat(np.arange(6), 2)
    found = asim.separation(-values, positive, codes)
    assert found["auroc"] == 1.0 and not found["higher_for_the_group"]
    assert found["low"] == 1.0
    rng = np.random.default_rng(0)
    noise = asim.separation(rng.normal(size=200), rng.random(200) < 0.5,
                            np.repeat(np.arange(50), 4))
    assert noise["auroc"] < 0.62 and noise["low"] < 0.5
