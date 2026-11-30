import json

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image
from test_stage_i import Noise, fabricate
from test_stage_j import Tokens

from dynamics import analyze_j as aj
from dynamics import analyze_l as al
from dynamics import analyze_tabrule as tr
from dynamics import heads, rules, zoo, zoo_list
from dynamics import zoo_pool3 as zp
from dynamics import zoo_pool3_list as pl
from dynamics import zoo_pool3_tags as tags
from dynamics import zoo_timm_list as zt
from dynamics.scores import ALL_CSFS

N = pl.N_CLASSES

# ---- a head that is equal to one linear layer ----


class Pooled(torch.nn.Module):
    """The classifier is a 1 by 1 convolution on a pooled feature map."""

    def __init__(self, kernel: int = 1) -> None:
        super().__init__()
        self.body = torch.nn.Conv2d(3, 6, 3)
        self.pool = torch.nn.AdaptiveAvgPool2d(kernel)
        self.fc = torch.nn.Conv2d(6, N, kernel)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.pool(self.body(x))).flatten(1)


class Several(torch.nn.Module):
    """Three linear heads, each on its own feature, combined in one of three ways."""

    def __init__(self, how: str) -> None:
        super().__init__()
        self.heads = torch.nn.ModuleList(
            [torch.nn.Linear(width, N) for width in (4, 6, 8)])
        self.weights = torch.nn.Parameter(torch.tensor([0.3, -1.0, 2.0]))
        self.how = how

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        flat = x.flatten(1)
        parts = (flat[:, :4], flat[:, 4:10], flat[:, 10:18])
        outs = torch.stack([head(part) for head, part in zip(self.heads, parts)])
        if self.how == "mean":
            return outs.mean(dim=0)
        if self.how == "sum":
            return outs.sum(dim=0)
        return (self.weights.softmax(-1)[:, None, None] * outs).sum(dim=0)


class Query(torch.nn.Module):
    """A linear layer on the one query of a decoder: (batch, 1, width)."""

    def __init__(self) -> None:
        super().__init__()
        self.final = torch.nn.Linear(5, N)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.final(x.flatten(1)[:, None, :5])[:, 0]


THREE = ["heads.0", "heads.1", "heads.2"]


def spec_of(how: str) -> dict:
    return {"layers": THREE, "combine": how,
            **({"parameter": "weights"} if how == "softmax" else {})}


def test_a_convolution_on_a_pooled_feature_is_one_linear_layer():
    torch.manual_seed(0)
    model, spec = Pooled(), {"layers": ["fc"], "combine": "one"}
    assert heads.problem(model, spec, 8) == ""
    head = heads.from_spec(model, spec)
    weight, bias = head.parameters()
    assert (head.in_features, head.out_features) == (6, N)
    assert weight.shape == (N, 6) and bias.shape == (N,)
    # A convolution with a larger kernel is not a linear layer on one vector.
    assert "does not fit the network" in heads.problem(Pooled(2), spec, 8)
    assert "does not fit the network" in heads.problem(
        model, {"layers": ["body"], "combine": "one"}, 8)
    assert "does not fit the network" in heads.problem(
        model, {"layers": ["missing"], "combine": "one"}, 8)
    assert "does not fit the network" in heads.problem(
        model, {"layers": ["fc"], "combine": "product"}, 8)
    assert "does not fit the network" in heads.problem(
        model, {"layers": ["fc", "fc"], "combine": "one"}, 8)
    assert "one row of 7 values" in heads.problem(model, spec, 8, n_classes=7)
    assert "the pass at 2 px fails" in heads.problem(model, spec, 2)


@pytest.mark.parametrize("how", ["mean", "sum", "softmax"])
def test_several_linear_heads_are_one_linear_layer_on_the_joined_feature(how):
    torch.manual_seed(0)
    model = Several(how)
    heads.randomize(model, spec_of(how))
    assert heads.problem(model, spec_of(how), 4) == ""
    head = heads.from_spec(model, spec_of(how))
    assert head.in_features == 18 and len(head.coefficients) == 3
    if how != "sum":
        assert sum(head.coefficients) == pytest.approx(1.0)
    other = "sum" if how == "mean" else "mean"
    assert "differs from the output" in heads.problem(model, spec_of(other), 4)
    # The extraction gives the joined feature, and the head on it gives the output.
    out = zoo.extract(model, head, Noise(5, 4), torch.device("cpu"), batch_size=2,
                      workers=0)
    weight, bias = zoo.head_parameters(head)
    assert out["feature"].shape == (5, 18)
    assert torch.allclose(out["feature"] @ weight.T + bias, out["output"], atol=1e-5)
    assert not any(layer._forward_pre_hooks for layer in head.layers)


def test_other_forms_of_a_head():
    torch.manual_seed(0)
    one = {"layers": ["final"], "combine": "one"}
    assert heads.problem(Query(), one, 4) == ""
    assert "one vector" in heads.problem(Tokens(), {"layers": ["head"],
                                                     "combine": "one"}, 8)
    with pytest.raises(ValueError, match="one value for each layer"):
        heads.from_spec(Several("softmax"), {"layers": THREE[:2], "combine": "softmax",
                                             "parameter": "weights"})
    with pytest.raises(ValueError, match="one coefficient"):
        heads.Head([torch.nn.Linear(2, 3)], [1.0, 2.0])
    with pytest.raises(ValueError, match="different outputs"):
        heads.Head([torch.nn.Linear(2, 3), torch.nn.Linear(2, 4)], [1.0, 1.0])
    # One layer as a head has the parameters of the layer. No bias gives zeros.
    linear = torch.nn.Linear(4, 3, bias=False)
    weight, bias = zoo.head_parameters(linear)
    assert torch.equal(weight, linear.weight.detach()) and not bias.any()
    # The random values of a check depend on the seed only.
    first, second = Several("softmax"), Several("softmax")
    heads.randomize(first, spec_of("softmax"), seed=3)
    heads.randomize(second, spec_of("softmax"), seed=3)
    assert torch.equal(first.weights, second.weights)
    assert torch.equal(first.heads[1].weight, second.heads[1].weight)
    assert first.weights.std() > 0
    # The check runs with exact float32 arithmetic, and the settings come back.
    before = (torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32)
    with heads.exact():
        assert not torch.backends.cudnn.allow_tf32
        assert not torch.backends.cuda.matmul.allow_tf32
    assert (torch.backends.cudnn.allow_tf32,
            torch.backends.cuda.matmul.allow_tf32) == before
    torch.backends.cudnn.allow_tf32 = True
    try:
        with pytest.raises(RuntimeError), heads.exact():
            raise RuntimeError("stop")
        assert torch.backends.cudnn.allow_tf32
    finally:
        torch.backends.cudnn.allow_tf32 = before[0]
    assert heads.arithmetic(torch.device("cpu")) == {
        "gpu": "cpu", "tf32_convolution": before[0], "tf32_matmul": before[1]}
    # A second read of one pass is refused, and the hooks leave with the block.
    with heads.Capture(linear) as capture:
        linear(torch.zeros(2, 4))
        assert capture.take().shape == (2, 4)
        with pytest.raises(ValueError, match="once for each batch"):
            capture.take()
    assert not linear._forward_pre_hooks


# ---- the loaders ----


def test_preprocessing_from_the_steps_of_an_entry():
    image = Image.fromarray(np.full((375, 500, 3), 128, dtype=np.uint8))
    mean, std = [0.5, 0.4, 0.3], [0.2, 0.25, 0.5]
    out = zp.steps_transform([["resize_short", 256, "bicubic"], ["center_crop", 224]],
                             mean, std)(image)
    assert out.shape == (3, 224, 224)
    assert torch.allclose(out[:, 0, 0], (torch.tensor(128 / 255) - torch.tensor(mean))
                          / torch.tensor(std), atol=1e-5)
    assert zp.steps_transform([["resize", [384, 384], "bicubic"]], mean, std)(
        image).shape == (3, 384, 384)
    assert zp.steps_transform([["resize", [256, 256], "bilinear"],
                               ["center_crop", 224]], mean, std)(image).shape == (
        3, 224, 224)
    assert zp.steps_transform([["crop_share", 0.875], ["resize", [224, 224], "bicubic"]],
                              mean, std)(image).shape == (3, 224, 224)
    with pytest.raises(ValueError, match="unknown preprocessing step"):
        zp.steps_transform([["flip"]], mean, std)
    # The central square has the floor of the share of the short side.
    columns = np.tile(np.arange(500, dtype=np.uint8)[None, :, None], (375, 1, 3))
    crop = np.asarray(zp.CropShare(0.875)(Image.fromarray(columns)))
    assert crop.shape == (328, 328, 3) and crop[0, 0, 0] == 86 and crop[0, -1, 0] == 157
    rows = np.tile(np.arange(375, dtype=np.int64)[:, None, None] % 256, (1, 500, 3))
    crop = np.asarray(zp.CropShare(0.875)(Image.fromarray(rows.astype(np.uint8))))
    assert crop[0, 0, 0] == 23
    assert zp.transform({"preprocessing": {"kind": "steps", "steps": [
        ["center_crop", 64]]}, "mean": mean, "std": std})(image).shape == (3, 64, 64)


class Other(torch.nn.Module):
    """A network of another library: a keyword for the images, and an output
    object or the logits of two heads."""

    def __init__(self, two: bool) -> None:
        super().__init__()
        self.first, self.second = torch.nn.Linear(12, 5), torch.nn.Linear(12, 5)
        self.two = two

    def forward(self, pixel_values: torch.Tensor):
        flat = pixel_values.flatten(1)[:, :12]
        if self.two:
            return [self.first(flat), self.second(flat)]
        return type("Output", (), {"logits": self.first(flat)})()


def test_a_network_of_another_library_gives_one_tensor(monkeypatch):
    torch.manual_seed(0)
    images = torch.rand(3, 3, 2, 2)
    net = Other(two=False)
    wrapped = zp.Logits(net, "pixel_values")
    assert torch.equal(wrapped(images), net.first(images.flatten(1)))
    both = Other(two=True)
    out = zp.Logits(both)(images)
    assert torch.allclose(out, both.first(images.flatten(1))
                          + both.second(images.flatten(1)))
    # The head of the entry is inside the wrapped network.
    spec = {"layers": ["net.first", "net.second"], "combine": "sum"}
    head = heads.from_spec(zp.Logits(both), spec)
    assert head.in_features == 24
    with pytest.raises(ValueError, match="not a file of"):
        zp.mm_state("https://example.org/weights-12345678.pth")
    monkeypatch.setitem(zp.NEEDS, "x", ("torch",))
    monkeypatch.setitem(zp.VERSIONS, "torch", "0.0")
    with pytest.raises(RuntimeError, match="needs torch 0.0"):
        zp.require("x")
    assert set(zp.NEEDS) >= {"timm", "transformers", "mmpretrain"}
    assert all(name in zp.VERSIONS for names in zp.NEEDS.values() for name in names
               if name != "torch")


# ---- the list of the third pool ----


def test_preprocessing_rules_of_the_two_other_libraries():
    convnext = {"feature_extractor_type": "ConvNextFeatureExtractor", "crop_pct": 0.875,
                "resample": 3, "size": 224}
    assert pl.hub_steps("cvt", convnext) == (
        [["resize_short", 256, "bicubic"], ["center_crop", 224]], 224)
    assert pl.hub_steps("cvt", {**convnext, "size": 384}) == (
        [["resize", [384, 384], "bicubic"]], 384)
    perceiver = {"feature_extractor_type": "PerceiverFeatureExtractor",
                 "crop_size": 256, "size": 224, "resample": 3}
    assert pl.hub_steps("perceiver", perceiver) == (
        [["crop_share", 0.875], ["resize", [224, 224], "bicubic"]], 224)
    with pytest.raises(ValueError, match="no preprocessing rule"):
        pl.hub_steps("mit", {"feature_extractor_type": "SegformerFeatureExtractor",
                             "size": 512, "resample": 2})
    load, pack = {"type": "LoadImageFromFile"}, {"type": "PackInputs"}
    edge = {"type": "ResizeEdge", "scale": 248, "edge": "short", "backend": "pillow",
            "interpolation": "bicubic"}
    crop = {"type": "CenterCrop", "crop_size": 224}
    assert pl.mm_steps([load, edge, crop, pack]) == (
        [["resize_short", 248, "bicubic"], ["center_crop", 224]], 224)
    assert pl.mm_steps([load, {"type": "Resize", "scale": 384, "backend": "pillow",
                               "interpolation": "bicubic"}, pack]) == (
        [["resize", [384, 384], "bicubic"]], 384)
    assert pl.mm_steps([load, {"type": "Resize", "scale": (256, 256),
                               "backend": "pillow"}, crop, pack]) == (
        [["resize", [256, 256], "bilinear"], ["center_crop", 224]], 224)
    assert pl.mm_steps([load, {"type": "ResizeEdge", "scale": 292, "edge": "short",
                               "backend": "pillow"},
                        {"type": "CenterCrop", "crop_size": 256}, pack])[0][0] == [
        "resize_short", 292, "bilinear"]
    with pytest.raises(ValueError, match="pillow backend"):
        pl.mm_steps([load, {**edge, "backend": "cv2"}, crop])
    with pytest.raises(ValueError, match="no preprocessing rule"):
        pl.mm_steps([load, {"type": "RandomFlip"}])


def test_the_head_of_a_network_is_every_layer_with_one_output_for_each_class(
        monkeypatch):
    assert pl.head_spec(Pooled(), "dla") == {"layers": ["fc"], "combine": "one"}
    assert pl.head_spec(Query(), "perceiver") == {"layers": ["final"],
                                                  "combine": "one"}
    with pytest.raises(ValueError, match="no rule to combine"):
        pl.head_spec(Several("mean"), "unknown")
    monkeypatch.setitem(tags.COMBINE, "family", {"combine": "softmax",
                                                 "parameter": "weights"})
    assert pl.head_spec(Several("softmax"), "family") == spec_of("softmax")
    with pytest.raises(ValueError, match="no layer"):
        pl.head_spec(torch.nn.Linear(3, 7), "dla")
    assert tags.COMBINE["crossvit"] == {"combine": "mean"}
    assert tags.COMBINE["conformer"] == {"combine": "sum"}
    assert tags.COMBINE["efficientvim"]["parameter"] == "weights"


def rows_of(spec: dict[str, list[str]]) -> list[dict]:
    """Candidate weights: `source:lineage` -> names."""
    rows = []
    for key, names in spec.items():
        source, lineage = key.split(":")
        rows += [{"id": name, "architecture": name.split(".")[0], "source": source,
                  "lineage": lineage, "family": lineage} for name in names]
    return rows


def test_the_draw_takes_two_architectures_of_each_lineage():
    spec = {"X2:van": ["van-a", "van-b", "van-c"],
            "T:dla": [f"dla{i}.in1k" for i in range(5)] + ["dla0.other_in1k"],
            "X1:perceiver": ["p-learned"], "T:crossvit": ["c1.in1k", "c2.in1k"]}
    rows = rows_of(spec)

    def accept(row):
        return "", {"head": {"layers": ["fc"], "combine": "one"},
                    "head_layers": ["Linear"]}

    chosen, removed = pl.draw(rows, accept)
    assert removed == [] and chosen == pl.draw(rows, accept)[0]
    assert [e["lineage"] for e in chosen] == ["crossvit", "crossvit", "dla", "dla",
                                              "perceiver", "van", "van"]
    dla = [e for e in chosen if e["lineage"] == "dla"]
    assert len({e["architecture"] for e in dla}) == 2
    assert [e["id"] for e in dla] == [
        name for name in zt.walk_order(spec["T:dla"], "dla", pl.SEED)
        if name in {e["id"] for e in dla}]
    assert all("batch_size" not in e for e in chosen if e["lineage"] != "perceiver")
    assert chosen[4]["batch_size"] == tags.BATCH["perceiver"]
    # A weight that a check removes gives its place to the next one of the walk.
    first = dla[0]["id"]

    def refuse(row):
        return ("no", {}) if row["id"] == first else accept(row)

    again, removed = pl.draw(rows, refuse)
    assert removed == [{"id": first, "source": "T", "lineage": "dla", "reason": "no"}]
    assert first not in {e["id"] for e in again}
    assert len([e for e in again if e["lineage"] == "dla"]) == 2
    assert [e for e in again if e["lineage"] != "dla"] == [
        e for e in chosen if e["lineage"] != "dla"]
    # The pilot: a plain head and another head of source T, and each library.
    models = [{"id": "a", "source": "T", "head_layers": ["Linear"]},
              {"id": "b", "source": "T", "head_layers": ["Conv2d"]},
              {"id": "c", "source": "T", "head_layers": ["Linear", "Linear"]},
              {"id": "d", "source": "X1", "head_layers": ["Linear"]},
              {"id": "e", "source": "X2", "head_layers": ["Linear"]},
              {"id": "f", "source": "X2", "head_layers": ["Linear"]}]
    assert pl.pilot_of(models) == ["a", "b", "d", "e"]
    assert pl.pilot_of(models[:1] + models[5:]) == ["a", "f"]


def test_the_facts_of_the_documentation():
    facts = tags.load_facts()
    values = {"yes", "no", "unknown"}
    for name, row in facts["weights"].items():
        for field in ("label_smoothing", "mixup", "cutmix", "distillation",
                      "extra_data"):
            assert row[field] in values, (name, field)
        assert row["source"].startswith("https://") and row["evidence"]
        assert row["evidence"].startswith(("Weight-specific.", "Family-level."))
    assert set(facts["hub"]) == set(tags.HUB)
    for hub in facts["hub"].values():
        assert len(hub["revision"]) == 40 and int(hub["revision"], 16) >= 0
        assert hub["weight_format"] in ("safetensors", "bin")
        assert hub["config"]["num_labels"] == pl.N_CLASSES
        assert "id2label" not in hub["config"] and hub["preprocessor"]["do_normalize"]
    # Weights with other training data leave, with the source of the fact.
    for name in ("dpn107.mx_in1k", "dpn92.mx_in1k", "dpn68b.mx_in1k"):
        assert "extra data" in tags.not_eligible(name)
    assert tags.not_eligible("dpn68.mx_in1k") == ""
    assert "was not read" in tags.not_eligible("no_such_weight.in1k")
    assert tags.recipe("dla60.in1k")[0] == "no"
    assert tags.recipe("cpubone_b1_dwnorm.timm_r256_in1k")[0] == "unknown"
    assert tags.recipe("cvt-13")[0] == "yes"
    assert set(tags.NOT_TAKEN) == {"mit"}
    assert set(tags.TYPE_FIXES) == {"iformer", "van", "vig"}
    assert not set(tags.TIMM_LINEAGES) & {m["module"] for m in zt.load()}


def frozen_list() -> dict:
    return json.loads(pl.PATH.read_text())


def test_frozen_list_of_the_third_pool():
    stored = frozen_list()
    models = stored["models"]
    assert pl.file_hash(pl.PATH) == al.MODELS_SHA256
    assert stored["versions"] == zp.VERSIONS and stored["seed"] == pl.SEED
    ids = [m["id"] for m in models]
    assert len(set(ids)) == len(ids) and set(stored["pilot"]) <= set(ids)
    frame = pd.DataFrame(models)
    assert frame.groupby("lineage").size().max() <= pl.PER_LINEAGE
    assert not frame.duplicated(["lineage", "architecture"]).any()
    assert frame["lineage"].nunique() >= al.MIN_LINEAGES
    # No lineage of the pool is a lineage of the fit.
    fit = {entry["lineage"] for entry in zoo_list.load()} | {
        entry["lineage"] for entry in zt.load()}
    assert not set(frame["lineage"]) & fit
    assert not set(frame["lineage"]) & set(tags.NOT_TAKEN)
    by_source = frame.groupby("source")["library"].unique().map(list).to_dict()
    assert by_source == {"T": ["timm"], "X1": ["transformers"], "X2": ["mmpretrain"]}
    for m in models:
        assert m["arch_type"] in ("convolutional", "transformer", "other")
        assert m["recipe_tag"] in ("yes", "no", "unknown") and m["recipe_source"]
        assert m["crop_size"][0] <= pl.MAX_SIZE and 50 < m["acc1"] < 90
        assert m["acc1_source"] and tags.not_eligible(m["id"]) == ""
        assert m["head"]["combine"] in heads.COMBINE and m["feature_dim"] > 0
        assert len(m["mean"]) == len(m["std"]) == 3
        assert "/" not in m["id"]                      # the id is a file name
        if m["library"] == "transformers":
            assert len(m["revision"]) == 40 and m["model"] in tags.HUB
        if m["library"] == "mmpretrain":
            assert m["weights"].startswith(zp.MM_HOST)
    kinds = [next(m for m in models if m["id"] == name) for name in stored["pilot"]]
    assert [m["source"] for m in kinds] == ["T", "T", "X1", "X2"]
    assert kinds[0]["head_layers"] == ["Linear"] != kinds[1]["head_layers"]
    assert zoo.LISTS["a18"][0]() == models and zoo.LISTS["a18"][1]() == stored["pilot"]


def libraries() -> None:
    """Skips a test if the three libraries of the list are not installed."""
    for name in zp.VERSIONS:
        module = pytest.importorskip(name)
        if module.__version__ != zp.VERSIONS[name]:
            pytest.skip(f"another {name}")


def test_the_metadata_of_the_libraries_give_the_frozen_list():
    stored = frozen_list()
    libraries()
    results = pl.HERE.parent / "dyn_results" / "timm_meta" / (
        "results-imagenet-v1.0.31.csv")
    if not results.exists():
        pytest.skip("needs the results file of timm 1.0.31")
    assert pl.table(results) == stored


def test_every_model_of_the_list_passes_the_head_check_with_random_weights():
    stored = frozen_list()
    libraries()
    image = Image.new("RGB", (500, 375))
    for entry in stored["models"]:
        assert zp.check(entry, False, torch.device("cpu")) == "", entry["id"]
        size = entry["crop_size"][0]
        assert zp.transform(entry)(image).shape == (3, size, size), entry["id"]


# ---- the evaluation of a model of the third pool ----


class Small(torch.nn.Module):
    """A small network with the mean of two linear heads."""

    def __init__(self) -> None:
        super().__init__()
        self.body = torch.nn.Sequential(
            torch.nn.Conv2d(3, 8, 3, 2), torch.nn.ReLU(),
            torch.nn.AdaptiveAvgPool2d(2), torch.nn.Flatten())
        self.a, self.b = torch.nn.Linear(32, 10), torch.nn.Linear(16, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feature = self.body(x)
        return (self.a(feature) + self.b(feature[:, :16])) / 2


ENTRY = {"id": "small.in1k", "library": "timm", "model": "small.in1k", "acc1": 70.0,
         "crop_size": [32], "mean": [0.5, 0.5, 0.5], "std": [0.25, 0.25, 0.25],
         "preprocessing": {"kind": "steps", "steps": [["resize", [32, 32], "bilinear"]]},
         "head": {"layers": ["a", "b"], "combine": "mean"}}


def fake_load(entry, full_pickle=False):
    torch.manual_seed(0)
    return Small().eval(), zp.transform(entry)


def test_evaluation_of_a_third_pool_model_on_tiny_images(tiny_data, tmp_path,
                                                         monkeypatch):
    monkeypatch.setattr(zp, "load", fake_load)
    monkeypatch.setitem(zp.NEEDS, "timm", ("torch",))
    extra = [("places", tiny_data.imagenette.parent / "openood" / "places")]
    device = torch.device("cpu")
    zoo.evaluate_model(ENTRY, tiny_data.imagenette, tiny_data.textures, extra,
                       tmp_path, device, workers=0, amp=False, results=al.FULL)
    out = json.loads((tmp_path / al.FULL / "small.in1k.json").read_text())
    assert out["feature_dim"] == 48 and out["head_coefficients"] == [0.5, 0.5]
    assert out["counts"] == {"val": 120, "blend": 100, "shuffle": 100, "shuffle16": 50,
                             "ampswap": 50, "textures": 40, "places": 30, "train": 240}
    assert {row["set"] for row in out["metrics"]} == {
        "blend", "shuffle", "shuffle16", "ampswap", "textures", "places", "id_errors"}
    assert out["tasks"] == list(al.ACCEPTED_TASKS) == list(zoo.ACCEPTED_TASKS)
    assert out["library"] == "timm" and out["head"] == ENTRY["head"]
    assert out["arithmetic"]["gpu"] == "cpu" and "tf32_convolution" in out["arithmetic"]
    assert out["checks"]["head_gap"] < 1e-4 and out["amp"] is False
    assert out["checks"]["argmax_agreement"] == 1.0
    assert out["errors"] == {} and not any(out["nonfinite"].values())
    # The two accepted tasks are the sets of the pilot of part 1.
    from dynamics import zoo_pilot

    mean, std = (torch.tensor(ENTRY[name]).view(3, 1, 1) for name in ("mean", "std"))
    transform = zp.transform(ENTRY)
    sets = zoo.datasets(transform, tiny_data.imagenette, None, [],
                        tasks=zoo.ACCEPTED_TASKS, normalization=(mean, std))
    old, _, _ = zoo_pilot.task_sets(transform, tiny_data.imagenette, mean, std)
    for task in zoo.ACCEPTED_TASKS:
        assert len(sets[task]) == 50
        assert torch.equal(sets[task][7][0], old[task][7][0])
    assert list(sets)[:4] == ["train", "val", "blend", "shuffle"]


def test_the_command_runs_a_third_pool_model_in_two_precisions(tiny_data, tmp_path,
                                                               monkeypatch):
    monkeypatch.setattr(zp, "load", fake_load)
    monkeypatch.setitem(zp.NEEDS, "timm", ("torch",))
    monkeypatch.setitem(zoo.LISTS, "a18", (lambda: [ENTRY], lambda: [ENTRY["id"]],
                                           "zoo_pool3"))

    def run(root, *extra: str) -> None:
        monkeypatch.setattr("sys.argv", [
            "zoo", "--models", "pilot", "--list", "a18", "--imagenet-dir",
            str(tiny_data.imagenette), "--out-root", str(root), "--limit", "200",
            "--device", "cpu", "--workers", "0", *extra])
        zoo.main()

    run(tmp_path)
    full = json.loads((tmp_path / al.FULL / "small.in1k.json").read_text())
    mixed = json.loads((tmp_path / al.MIXED / "small.in1k.json").read_text())
    assert full["amp"] is False and mixed["amp"] is True and full["limit"] == 200
    run(tmp_path / "one", "--precisions", "full")
    assert (tmp_path / "one" / al.FULL / "small.in1k.json").exists()
    assert not (tmp_path / "one" / al.MIXED).exists()
    run(tmp_path / "two", "--precisions", "mixed")
    assert not (tmp_path / "two" / al.FULL).exists()
    with pytest.raises(SystemExit):
        run(tmp_path / "three", "--no-amp")
    assert (al.FULL, al.MIXED) == tuple("zoo_pool3" + zoo.FOLDER_SUFFIX[amp]
                                        for amp in (False, True))


# ---- the frozen choices ----


def frame_of(values: dict[str, list[float]]) -> pd.DataFrame:
    return pd.DataFrame(values, index=["m1", "m2"]).T.rename_axis("csf").T.reindex(
        columns=list(values))


def test_direct_choices_with_no_fit():
    csfs = ["A", "B", "C"]
    values = {
        "t1": pd.DataFrame([[0.9, 0.8, 0.1], [0.5, 0.6, 0.7]], columns=csfs),
        "t2": pd.DataFrame([[0.2, 0.7, 0.6], [0.9, 0.6, 0.5]], columns=csfs),
        "t3": pd.DataFrame([[0.3, 0.6, 0.9], [0.1, 0.6, 0.2]], columns=csfs)}
    tasks = ("t1", "t2", "t3")
    # Model 0: B has the best mean (0.70) and the best worst rank (2).
    # Model 1: A has the best mean rank over t1 and t2 only.
    assert list(al.direct_pick(values, tasks, "mean_auroc")) == ["B", "B"]
    assert list(al.direct_pick(values, tasks, "maximin")) == ["B", "B"]
    assert list(al.direct_pick(values, tasks, "mean_rank")) == ["B", "B"]
    assert list(al.direct_pick(values, ("t2",), "mean_auroc")) == ["B", "A"]
    assert list(al.direct_pick(values, ("t1", "t2"), "mean_auroc")) == ["B", "A"]
    values["t3"].iloc[1, 0] = np.nan
    assert list(al.direct_pick(values, tasks, "mean_rank")) == ["B", None]
    assert set(al.DIRECT) == {"mean_auroc_3", "maximin_3", "mean_rank_5", "maximin_5"}
    assert al.DIRECT["mean_rank_5"][0] == ("id_errors", "blend", "shuffle",
                                          "shuffle16", "ampswap")
    assert al.DIRECT["mean_auroc_3"] == (("id_errors", "blend", "shuffle"),
                                         "mean_auroc")


def test_labels_and_fixed_sentences():
    rng = np.random.default_rng(0)
    base = pd.DataFrame({al.RULE: rng.uniform(0.2, 0.6, 16)})
    units = base.assign(**{al.ONE: base[al.RULE] + 1.0, al.OLD: base[al.RULE] + 0.5,
                           **{name: base[al.RULE] + 0.4 for name in al.DIRECT}})
    assert al.letter(units) == "A" and al.label_d(units).startswith("D+")
    assert al.label_l(units).startswith("L+")
    assert "includes the limit" not in al.hold_sentence(units)
    even = np.tile([0.3, -0.3], 8)                  # no difference on the mean
    one = units.assign(maximin_5=base[al.RULE] + even)
    assert al.label_d(one).startswith("D0")
    assert al.label_d(units.assign(mean_rank_5=base[al.RULE] - 0.2)).startswith("D-")
    assert al.label_l(units.assign(**{al.OLD: base[al.RULE] - 0.2})).startswith("L-")
    assert al.label_l(units.assign(**{al.OLD: base[al.RULE] + even})).startswith("L0")
    assert al.letter(units + 2.0) == "F"
    tab = al.TAB_LEARNER
    assert al.label_p(units.assign(**{tab: base[al.RULE] - 0.2})).startswith("P+")
    assert al.label_p(units.assign(**{tab: base[al.RULE] + 0.2})).startswith("P-")
    assert al.label_p(units.assign(**{tab: base[al.RULE] + even})).startswith("P0")
    assert (al.TAB_LEARNER, al.TAB_SECOND, al.TAB_CHECK) == (
        "tabpfn_v3.5", "tabpfn_v2.5", "ridge")
    # The rule holds, and the interval of its mean includes the limit.
    wide = units.assign(**{al.RULE: [0.1] * 12 + [3.5] * 4})
    assert aj.an.holds(wide, al.RULE) and "includes the limit" in al.hold_sentence(wide)
    assert al.covers(pd.Series([0.1] * 9 + [1.5]))
    assert not al.covers(pd.Series([0.1] * 6 + [1.5] * 2))      # a quarter above
    assert not al.covers(pd.Series([0.7] * 8))                  # the mean
    mean, low, high = al.two_groups(np.full(6, 3.0) + rng.normal(0, 0.1, 6),
                                    rng.normal(1.0, 0.1, 20))
    assert 1.8 < low < mean < high < 2.2
    assert np.isnan(al.two_groups(np.array([1.0]), np.arange(5.0))[0])
    drawn = al.curve_draws([f"l{i:02d}" for i in range(54)])
    assert set(drawn) == set(al.CURVE_SIZES) and drawn == al.curve_draws(
        [f"l{i:02d}" for i in reversed(range(54))])
    for size, sets in drawn.items():
        assert len(sets) == al.CURVE_DRAWS and all(
            len(set(names)) == size for names in sets)
        assert len({tuple(names) for names in sets}) > 1


def pool_list(lineages: int = 14) -> list[dict]:
    """A small third pool: two models for each lineage."""
    return [{"id": f"p{number:02d}_{copy}", "source": ("T", "X1", "X2")[number % 3],
             "library": ("timm", "transformers", "mmpretrain")[number % 3],
             "lineage": f"pool{number:02d}",
             "arch_type": ("transformer", "convolutional", "other")[number % 3],
             "recipe_tag": ("yes", "no", "unknown")[(number + copy) % 3]}
            for number in range(lineages) for copy in range(2)]


def with_tasks(tmp_path, listed, folder, **keys) -> None:
    """Fabricated result files with the two accepted tasks."""
    fabricate(tmp_path, listed, folder=folder, **keys)
    for path in (tmp_path / folder).glob("*.json"):
        out = json.loads(path.read_text())
        out["metrics"] += [dict(row, set=task) for row in out["metrics"]
                           if row["set"] == "shuffle" for task in al.ACCEPTED_TASKS]
        out["counts"].update(dict.fromkeys(al.ACCEPTED_TASKS, 100))
        path.write_text(json.dumps(out))


def test_the_test_of_the_frozen_choices_on_fabricated_models(tmp_path, monkeypatch):
    fabricate(tmp_path, zoo_list.load())                       # 100 models of A16
    fabricate(tmp_path, zt.load(), wrong_accuracy=al.LEFT_A17, folder=aj.RESULTS)
    path, models, report = (tmp_path / "rules.json", tmp_path / "models.json",
                            tmp_path / "l.md")
    tab_path, tables = tmp_path / "tabrule.json", tmp_path / "tables.npz"
    listed = pool_list()
    models.write_text(json.dumps({"models": listed, "pilot": []}))

    def run(*extra: str) -> str:
        monkeypatch.setattr("sys.argv", [
            "analyze_l", "--results-root", str(tmp_path), "--rules", str(path),
            "--tab-rules", str(tab_path), "--tables", str(tables),
            "--models-file", str(models), "--out", str(report), *extra])
        al.main()
        return report.read_text()

    def test(*extra: str) -> str:
        """The test with other files, and with no predictions of the second
        learner."""
        return run("test", "--allow-other-files", "--without-tab", *extra)

    text = run("freeze")
    assert "## The second learner" in text and "Learner: tabpfn_v3.5, seed 0" in text
    spec = json.loads(tab_path.read_text())
    assert (spec["fit_rows"], spec["inputs"], spec["targets"]) == (215, 69, 23)
    assert spec["learner"] == al.TAB_LEARNER and len(spec["fit_sha256"]) == 64
    assert "Models of the fit: 215, in 54 lineages (100 of amendment A16, 115 of" in text
    assert "20 of 5 lineages, 20 of 11 lineages, 20 of 20 lineages, 20 of 30" in text
    assert "Rule without KPCA_RecError: 66 inputs, 22 scores" in text
    with pytest.raises(SystemExit, match="frozen once"):
        run("freeze")
    stored = json.loads(path.read_text())
    assert len(stored["fit_models"]) == 215 and stored["left_a17"] == list(al.LEFT_A17)
    assert not set(stored["fit_models"]) & set(al.LEFT_A17)
    assert stored["far"]["timm_lineages"] == 43 and stored["outside_limit"] == 5
    assert set(stored["far"]["set_left_out"]) == set(al.ai.GROUPS["far"])
    frozen = al.load(path)
    assert frozen["far"][al.OLD].columns == aj.load()["groups"]["far"]["rule"].columns
    assert len(frozen["far"][al.WITHOUT]["rule"].csfs) == len(ALL_CSFS) - 1
    assert al.REMOVED_SCORE not in frozen["far"][al.WITHOUT]["rule"].csfs
    for drawn in frozen["far"]["curve"].values():
        assert all(isinstance(item["rule"], rules.RidgeRule) for item in drawn)
    with pytest.raises(SystemExit, match="does not have the frozen hash"):
        run("test")
    with pytest.raises(SystemExit, match="needs the predictions of the second"):
        run("test", "--allow-other-files")
    with pytest.raises(SystemExit, match="no result files"):
        test()
    with_tasks(tmp_path, listed[:-1], al.FULL)
    with pytest.raises(SystemExit, match="not complete.*p13_1"):
        test()
    with_tasks(tmp_path, listed, al.FULL)
    text = test()
    assert "## Planned comparison P: the rule with a second learner" in text
    assert "ran without the predictions of the second learner" in text
    assert "There are five planned comparisons" in text
    assert "No model leaves." in text and "**Gate M passes:**" in text
    assert "**Count gate:** 14 lineages stay" in text
    assert "**Full precision** is float32 with no mixed precision" in text
    assert "settings of the passes: null." in text
    assert "## The outcome on the far sets, with full precision" in text
    for label in ("**Outcome: ", "**Planned comparison T: T", "**Planned comparison D: D",
                  "**Planned comparison L: L", "no correction for that",
                  "Mean regret of the rule"):
        assert label in text
    for title in ("## 1. The curve over lineages", "## 2. The fixed set of three",
                  "## 3. The range check", "## 4. OOD sets that the fit did not see",
                  "## 5. By source and by type", "## 6. The normalized Mahalanobis",
                  "## 7. Negative controls", "## 8. Other targets, and AUGRC",
                  "## 9. A fit that saw the third pool",
                  "## 10. The same analysis with mixed precision",
                  "## 11. The rule without KPCA_RecError",
                  "## 12. The direct choices on textures and on ImageNet-O",
                  "## Models"):
        assert title in text
    order = [text.index(f"## {number}. ") for number in range(1, 13)]
    assert order == sorted(order)
    assert "**The curve falls from 11 to 54 lineages: " in text
    assert "**The set covers the new lineages: " in text
    assert "**The check separates: " in text and "500 draws" in text
    assert "there are no result files with mixed precision" in text
    assert "amendment A17 (torchvision)" in text and "random lineages of the 54" in text
    # Each choice comes from the frozen file, with no fit on the new models.
    frame = pd.DataFrame(listed).set_index("id")
    pool = al.Pool(frozen, frame, tmp_path, al.FULL, strict=False)
    picks = pool.picks(frozen)
    assert set(picks[al.ONE]) == {frozen["groups"]["far"][al.ONE]}
    assert list(picks[al.RULE]) == frozen["groups"]["far"]["rule"].choose(pool.metrics)
    assert list(picks[al.OLD]) == frozen["far"][al.OLD].choose(pool.metrics)
    assert al.REMOVED_SCORE not in set(picks[al.WITHOUT])
    assert list(picks["mean_rank_5"]) == list(al.direct_pick(
        pool.values, al.FIVE, "mean_rank"))
    assert set(picks.columns) >= {*al.CHOICES, al.OLD, al.TIMM, al.WITHOUT,
                                  al.ACCURACY}
    assert "source" in pool.left.columns and pool.stop == ""
    # Mixed precision: its own gates, and the fixed sentence of the precision.
    with_tasks(tmp_path, listed, al.MIXED, wrong_accuracy=("p03_0",))
    text = test()
    assert "Models that leave with mixed precision (1)" in text
    assert "Outcome with mixed precision: " in text
    assert "**The outcome does not depend on the precision: " in text
    assert "Models with another choice of the rule in the two precisions: 0 of 27" in text
    # The gates alone, for the pilot: no choice and no regret.
    text = run("gates", "--allow-other-files")
    assert "# Amendment A18, part 2: gates and times" in text
    assert f"## Folder `{al.FULL}`" in text and f"## Folder `{al.MIXED}`" in text
    assert "Every model passes gates W and S" in text and "gate W" in text
    assert "## The two precisions" in text and "28 models have both files" in text
    assert "GPU and TF32 settings of the passes: null." in text
    assert "Outcome" not in text and "regret" not in text.replace("no regret", "")
    # The second learner: the tables, the path gate, and the planned comparison.
    text = run("export-tab", "--allow-other-files")
    assert "Test rows: the 28 models" in text and "28 of 28 models" in text
    saved = np.load(tables, allow_pickle=False)
    content = str(saved["content_sha256"])
    assert saved["L.000.x_fit"].shape == (215, 69)
    assert saved["L.000.y_fit"].shape == (215, 23)
    assert saved["L.000.x_test"].shape == (28, 69)
    assert al.fit_hash(tr.Fold("frozen", saved["L.000.x_fit"], saved["L.000.y_fit"],
                               saved["L.000.weights"], saved["L.000.x_test"], [])
                       ) == spec["fit_sha256"]
    fold = tr.Fold("frozen", *(saved[f"L.000.{part}"] for part in (
        "x_fit", "y_fit", "weights", "x_test")), [])
    same = tr.ridge_predictions(fold)
    first = np.zeros_like(same)
    first[:, 0] = 1.0                                   # always the first score
    learners = {al.TAB_CHECK: same, al.TAB_SECOND: first,
                **{tr.seed_name(al.TAB_LEARNER, seed): same for seed in al.TAB_SEEDS}}
    file = tmp_path / "predictions.npz"

    def save(found: dict, digest: str = content) -> None:
        np.savez_compressed(file, content_sha256=np.array(digest),
                            learners=np.array(list(found)),
                            **{f"{name}.L.000": table for name, table in found.items()})

    save(learners)
    text = run("test", "--allow-other-files", "--tab-predictions", str(file))
    assert "**Planned comparison P: P0, the two rules are not shown different.**" in text
    assert "The learner is tabpfn_v3.5 with seed 0" in text
    assert "Seeds 0 to 4 (reported)" in text and "mean of the seeds" in text
    assert "By the rules of the outcome (no outcome letter here): " in text
    assert "Do not read this comparison" not in text
    assert text.index("## Planned comparison P") < text.index("## 1. The curve")
    assert tr.picks_of(first, list(ALL_CSFS)) == [ALL_CSFS[0]] * 28
    # A ridge check that differs from the frozen rule is flagged.
    save({**learners, al.TAB_CHECK: first})
    assert "Do not read this comparison" in run(
        "test", "--allow-other-files", "--tab-predictions", str(file))
    # No primary learner, predictions of other tables, and other fit rows.
    save({al.TAB_SECOND: first})
    assert "**No reading:** the predictions of tabpfn_v3.5 are missing" in run(
        "test", "--allow-other-files", "--tab-predictions", str(file))
    save(learners, digest="0" * 64)
    with pytest.raises(SystemExit, match="comes from other tables"):
        run("test", "--allow-other-files", "--tab-predictions", str(file))
    tab_path.write_text(json.dumps({**spec, "fit_sha256": "0" * 64}))
    with pytest.raises(SystemExit, match="fit rows of the second learner"):
        run("export-tab", "--allow-other-files")
    tab_path.write_text(json.dumps(spec))
    # Gate W and gate S remove a model with full precision.
    with_tasks(tmp_path, listed, al.FULL, wrong_accuracy=("p03_0",),
               failing=("p05_1", "pNML"))
    text = test()
    assert "Models that leave (2)" in text and "gate W" in text
    assert "gate S: pNML" in text and "**Outcome: " in text
    # A model with no result file counts as a model that leaves.
    (tmp_path / al.FULL / "p13_1.json").unlink()
    assert "no result file" in test("--allow-missing")
    # A missing value of an accepted task removes the model.
    with_tasks(tmp_path, listed, al.FULL)
    file = tmp_path / al.FULL / "p02_0.json"
    out = json.loads(file.read_text())
    out["metrics"] = [row for row in out["metrics"]
                      if (row["set"], row["csf"]) != ("ampswap", "MSR")]
    file.write_text(json.dumps(out))
    assert "a task value is not finite" in test()
    # Fewer than 10 lineages: no outcome letter.
    for folder in (al.FULL, al.MIXED):
        for file in (tmp_path / folder).glob("*.json"):
            file.unlink()
    few = pool_list(8)
    models.write_text(json.dumps({"models": few, "pilot": []}))
    with_tasks(tmp_path, few, al.FULL)
    with pytest.raises(SystemExit, match="no outcome letter"):
        test()
    text = report.read_text()
    assert "**No outcome letter:** fewer than 10 lineages stay (8)" in text
    assert "**Outcome: " not in text
    with pytest.raises(SystemExit, match="no tables: fewer than 10 lineages"):
        run("export-tab", "--allow-other-files")
    (tmp_path / al.FULL / "other.json").write_text(
        (tmp_path / al.FULL / "p00_0.json").read_text().replace('"p00_0"', '"other"'))
    with pytest.raises(SystemExit, match="not in the list"):
        test()


def test_the_image_counts_of_a_protocol_file():
    frozen = {"images": {"val": 50_000, "train": 100_000, "blend": 10_000}}
    good = {**frozen["images"], "shuffle16": 5000, "ampswap": 5000}
    assert al.counts_problem(good, frozen) == ""
    assert al.counts_problem(frozen["images"], frozen)
    assert al.counts_problem({**good, "ampswap": 100}, frozen)


def frozen_rules() -> dict:
    return al.load()


def test_frozen_choices_of_amendment_a18():
    frozen = frozen_rules()
    assert rules.file_hash(al.RULES_PATH) == al.RULES_SHA256
    assert len(frozen["fit_models"]) == al.FIT_MODELS
    assert frozen["fit_lineages"] == al.FIT_LINEAGES
    assert frozen["fit_pool"].count("a16") == 100
    assert frozen["fit_lists"] == {"a17_models.json": aj.MODELS_SHA256,
                                   "a16_models.json": aj.ai.MODELS_SHA256}
    assert set(frozen["groups"]) == set(aj.ai.GROUPS) and len(frozen["input_range"]) == 69
    for name, group in frozen["groups"].items():
        assert tuple(group["sets"]) == aj.ai.GROUPS[name]
        assert len(group["rule"].columns) == 69 and group["rule"].csfs == list(ALL_CSFS)
        assert group[al.ONE] in ALL_CSFS and len(group["shortlist"]) == 3
    far = frozen["far"]
    assert {size: len(drawn) for size, drawn in far["curve"].items()} == {
        str(size): al.CURVE_DRAWS for size in al.CURVE_SIZES}
    assert far["timm_lineages"] == 43 and len(far[al.WITHOUT]["rule"].columns) == 66
    old = aj.load()["groups"]["far"]["rule"]
    assert far[al.OLD].beta == old.beta and far[al.OLD].columns == old.columns
    assert frozen["direct"] == {name: {"tasks": list(tasks), "merit": merit}
                                for name, (tasks, merit) in al.DIRECT.items()}
    # The second learner: the frozen file names the learner and its fit rows.
    assert rules.file_hash(al.TAB_PATH) == al.TAB_SHA256
    spec = json.loads(al.TAB_PATH.read_text())
    assert (spec["learner"], spec["seed"], spec["bed"]) == (al.TAB_LEARNER, 0, "L")
    assert (spec["fit_rows"], spec["inputs"], spec["targets"]) == (215, 69, 23)
    assert spec["reported"] == {"second_learner": al.TAB_SECOND,
                                "seeds": list(al.TAB_SEEDS),
                                "controls": ["forest", al.TAB_CHECK]}


def test_the_results_of_the_two_amendments_give_the_frozen_choices():
    root = al.HERE.parent / "dyn_results"
    if (len(list((root / "zoo").glob("*.json"))) != 100
            or len(list((root / aj.RESULTS).glob("*.json"))) != 120):
        pytest.skip("needs the result files of amendments A16 and A17")
    frozen_rules()
    built, stored = al.build(root), json.loads(al.RULES_PATH.read_text())
    assert built.keys() == stored.keys()
    assert al.build_tab(root, al.load()) == json.loads(al.TAB_PATH.read_text())
    for key in ("fit_models", "fit_pool", "fit_tables_sha256", "images",
                "input_range", "direct", "left_a17"):
        assert built[key] == stored[key]
    for name, group in stored["groups"].items():
        for key in (al.ONE, al.TAG, al.TAG_MODELS, "shortlist", "sets"):
            assert built["groups"][name][key] == group[key]
        assert np.allclose(built["groups"][name]["rule"]["beta"],
                           group["rule"]["beta"], rtol=1e-9, atol=1e-12)
    for size, drawn in stored["far"]["curve"].items():
        for mine, theirs in zip(built["far"]["curve"][size], drawn):
            assert mine["lineages"] == theirs["lineages"]
            assert np.allclose(mine["rule"]["beta"], theirs["rule"]["beta"],
                               rtol=1e-9, atol=1e-12)
