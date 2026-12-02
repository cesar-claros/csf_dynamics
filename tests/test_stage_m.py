"""Amendment A19: the list of the new population and the outcome letter."""
import json

import numpy as np
import pandas as pd
import pytest
import torch

from dynamics import analyze_j as aj
from dynamics import analyze_l as al
from dynamics import analyze_m as am
from dynamics import analyze_tabrule as tr
from dynamics import heads, rules, zoo, zoo_pool3
from dynamics import zoo_pool4_list as pl
from dynamics import zoo_pool4_tags as tags


@pytest.mark.parametrize(("architecture", "tag", "kind"), [
    ("cait_m36_384", "fb_dist_in1k", "distillation"),
    ("deit_small_distilled_patch16_224", "fb_in1k", "distillation"),
    ("hrnet_w18_ssld", "paddle_in1k", "distillation"),
    ("tiny_vit_5m_224", "dist_in22k_ft_in1k", "distillation"),
    ("vit_large_patch14_clip_224", "laion2b_ft_in1k", "image_text"),
    ("vit_base_patch32_clip_384", "openai_ft_in12k_in1k", "image_text"),
    ("tf_efficientnet_b4", "ns_jft_in1k", "weak"),
    ("resnext101_32x8d", "fb_swsl_ig1b_ft_in1k", "weak"),
    ("regnety_640", "seer_ft_in1k", "weak"),
    ("convnextv2_tiny", "fcmae_ft_in22k_in1k", "more_classes"),
    ("swin_small_patch4_window7_224", "ms_in22k_ft_in1k", "more_classes"),
    ("convnextv2_base", "fcmae_ft_in1k", "self_supervised"),
    ("hiera_base_224", "mae_in1k_ft_in1k", "self_supervised"),
])
def test_the_kind_of_a_weight_from_its_name(architecture, tag, kind):
    assert tags.kind_of(architecture, tag) == kind
    assert tags.tag_eligible(architecture, tag)


@pytest.mark.parametrize(("architecture", "tag"), [
    ("resnet50", "a1_in1k"),                    # ImageNet-1k only
    ("vit_base_patch16_224", "augreg_in21k"),   # no ImageNet-1k head by the tag
    ("tf_efficientnet_b0", "ap_in1k"),          # AdvProp
    ("test_vit", "r160_in1k"),                  # a test network of timm
    ("resnet50", "tv2_in1k"),
])
def test_weights_that_are_not_in_the_new_population(architecture, tag):
    assert not tags.tag_eligible(architecture, tag)


def rows_of(cells: dict[tuple[str, str], list[str]]) -> list[dict]:
    return [{"id": f"{architecture}.w{number}", "architecture": architecture,
             "lineage": lineage, "kind": kind}
            for (lineage, kind), names in cells.items()
            for number, architecture in enumerate(names)]


def test_the_draw_takes_two_architectures_of_each_cell():
    rows = rows_of({("vit", "more_classes"): ["a", "a", "b", "c"],
                    ("vit", "distillation"): ["d"],
                    ("swin", "more_classes"): ["e", "f"]})
    seen = []

    def check(row):
        seen.append(row["id"])
        return ("the head check fails", {}) if row["architecture"] == "e" else (
            "", {"params_m": 1.0})

    chosen, removed = pl.draw(rows, check)
    by_cell = pd.DataFrame(chosen).groupby(["lineage", "kind"])["architecture"]
    assert by_cell.nunique().to_dict() == {
        ("swin", "more_classes"): 1, ("vit", "distillation"): 1,
        ("vit", "more_classes"): 2}
    assert by_cell.count().max() == 2
    assert [row["id"] for row in removed] == ["e.w0"]
    assert removed[0]["reason"] == "the head check fails"
    # The same seed gives the same list, and another seed can give another order.
    again, _ = pl.draw(rows, check)
    assert [row["id"] for row in again] == [row["id"] for row in chosen]
    # Kinds come in the order of the table of kinds inside a lineage.
    vit = [row["kind"] for row in chosen if row["lineage"] == "vit"]
    assert vit == sorted(vit, key=tags.KINDS.index)


class TwoHeads(torch.nn.Module):
    """A network with a second head for distillation: the mean of two heads."""

    def __init__(self) -> None:
        super().__init__()
        self.body = torch.nn.Conv2d(3, 6, 3)
        self.head = torch.nn.Linear(6, pl.N_CLASSES)
        self.head_dist = torch.nn.Linear(6, pl.N_CLASSES)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        feature = self.body(images).mean(dim=(2, 3))
        return (self.head(feature) + self.head_dist(feature + 1.0)) / 2


def test_a_second_head_for_distillation_is_one_linear_layer():
    model = TwoHeads()
    spec = pl.head_spec(model, "deit")
    assert spec == {"layers": ["head", "head_dist"], "combine": "mean"}
    assert heads.problem(model, spec, 16, pl.N_CLASSES) == ""
    assert heads.from_spec(model, spec).in_features == 12
    with pytest.raises(ValueError, match="no rule to combine"):
        pl.head_spec(model, "a_family_with_no_rule")


def test_the_pilot_has_the_first_and_the_largest_model_of_each_type():
    models = [{"id": "t1", "arch_type": "transformer", "params_m": 5.0},
              {"id": "c1", "arch_type": "convolutional", "params_m": 9.0},
              {"id": "t2", "arch_type": "transformer", "params_m": 50.0},
              {"id": "c2", "arch_type": "convolutional", "params_m": 3.0}]
    assert pl.pilot_of(models) == ["t1", "t2", "c1"]


def units_of(rule: list[float], shift: float) -> pd.DataFrame:
    """Units where every simple choice is `shift` above the rule."""
    base = np.array(rule)
    noise = np.linspace(-0.05, 0.05, len(base))
    frame = pd.DataFrame({am.LEARNER: base, al.ONE: base + 3.0})
    for number, name in enumerate(am.SIMPLE):
        frame[name] = base + shift + noise * (number + 1)
    return frame


def test_the_outcome_letter():
    good = [0.1, 0.2, 0.0, 0.4, 0.3, 0.2, 0.1, 0.5, 0.0, 0.3, 0.2, 0.1]
    assert am.letter(units_of(good, 1.0)).startswith("B+")
    assert am.letter(units_of(good, 0.0)).startswith("B0")
    # One simple choice that is not shown worse is enough for B0.
    units = units_of(good, 1.0)
    units[am.MAHA] = units[am.LEARNER]
    assert am.letter(units) == "B0, the rule holds and is below 7 of 8 simple choices"
    # The rule must hold: a mean above 1 point, or a half of the units above it.
    assert am.letter(units_of([value + 1.5 for value in good], 1.0)).startswith("BF")
    half = [0.0] * 6 + [1.2] * 6
    assert am.letter(units_of(half, 1.0)).startswith("BF")
    table = am.against_simple(units_of(good, 1.0), am.LEARNER)
    assert list(table["simple_choice"]) == list(am.SIMPLE)
    assert table["below"].all() and (table["high"] < 0).all()
    assert len(am.SIMPLE) == 8


def test_the_choices_of_a_learner_need_every_table():
    fold_a = tr.Fold("a", np.zeros((3, 2)), np.zeros((3, 2)), np.ones(3),
                     np.zeros((2, 2)), ["m1", "m2"])
    fold_b = tr.Fold("b", np.zeros((3, 2)), np.zeros((3, 2)), np.ones(3),
                     np.zeros((1, 2)), ["m3"])
    empty = pd.DataFrame()
    bed = tr.Bed("X", "", "lineage", ["s1", "s2"], empty, pd.Series(dtype=object),
                 empty, [fold_a, fold_b])
    tables = {"tabpfn_v3.5.X.000": np.array([[0.1, 0.9], [0.8, 0.2]]),
              "tabpfn_v3.5.X.001": np.array([[0.3, 0.7]])}
    picks = am.learner_picks(tables, bed, "tabpfn_v3.5")
    assert picks.to_dict() == {"m1": "s2", "m2": "s1", "m3": "s2"}
    assert am.learner_picks({"tabpfn_v3.5.X.000": tables["tabpfn_v3.5.X.000"]},
                            bed, "tabpfn_v3.5") is None
    tables["tabpfn_v3.5.X.001"] = np.array([[np.nan, 0.7]])
    assert am.learner_picks(tables, bed, "tabpfn_v3.5") is None


def test_the_recipe_rows_have_the_three_values_and_a_source():
    assert len(tags.ROWS) >= 74
    for name, row in tags.ROWS.items():
        assert {row[field] for field in tags.RECIPE_FIELDS} <= {
            "yes", "no", "unknown"}, name
        assert row["source"].startswith("https://"), name
        assert row["evidence"], name
        architecture, tag = name.split(".", 1)
        assert row["kind_documented"] == tags.kind_of(architecture, tag), name
    assert tags.recipe_tag({"label_smoothing": "yes", "mixup": "no",
                            "cutmix": "unknown"}) == "yes"
    assert tags.recipe_tag(dict.fromkeys(tags.RECIPE_FIELDS, "no")) == "no"
    assert tags.recipe_tag({"label_smoothing": "no", "mixup": "unknown",
                            "cutmix": "no"}) == "unknown"


def frozen_list() -> dict:
    return json.loads(pl.PATH.read_text())


def test_frozen_list_of_the_new_population():
    assert rules.file_hash(pl.PATH) == am.MODELS_SHA256
    content = frozen_list()
    models = content["models"]
    listed = pd.DataFrame(models).set_index("id")
    assert content["amendment"] == "A19" and content["seed"] == pl.SEED
    assert content["versions"] == zoo_pool3.VERSIONS
    assert (len(listed), listed["lineage"].nunique()) == (74, 29)
    assert listed["kind"].value_counts().to_dict() == {
        "distillation": 31, "more_classes": 29, "weak": 6, "image_text": 4,
        "self_supervised": 4}
    assert int((~listed["lineage_in_fit"]).groupby(listed["lineage"]).any().sum()) == 7
    assert content["removed"] == []
    # At most two weights for each cell, with different architecture names.
    cells = listed.groupby(["lineage", "kind"])["architecture"]
    assert cells.count().max() == pl.PER_CELL
    assert (cells.count() == cells.nunique()).all()
    # No weight of an earlier list, and the limits of the plan.
    earlier = {str(entry.get("model", entry["id"])) for entry in pl.earlier()}
    assert not earlier & set(listed.index)
    assert listed["params_m"].max() <= tags.MAX_PARAMS_M
    assert listed["crop_size"].map(lambda size: size[0]).max() <= pl.MAX_SIZE
    assert (listed["library"] == "timm").all() and (listed["source"] == pl.SOURCE).all()
    for name, entry in listed.iterrows():
        architecture, tag = name.split(".", 1)
        assert entry["kind"] == tags.kind_of(architecture, tag), name
        assert entry["recipe_tag"] == tags.recipe_tag(tags.ROWS[name]), name
        assert entry["preprocessing"]["kind"] == "timm", name
        assert entry["head"]["combine"] in ("one", "mean"), name
    assert set(listed["arch_type"]) == {"transformer", "convolutional", "other"}
    assert listed["recipe_tag"].value_counts().to_dict() == {"yes": 49, "unknown": 25}
    # The pilot: for each type, the first model and the largest one.
    assert content["pilot"] == pl.pilot_of(models) and len(content["pilot"]) == 4
    # The cells of the tables by tag exist for every model.
    assert aj.cells_of(listed).notna().all()


def test_the_evaluation_command_knows_the_list():
    load, pilot, folder = zoo.LISTS["a19"]
    assert folder == "zoo_pool4" and "a19" in zoo.TWO_PRECISIONS
    assert (am.FULL, am.MIXED) == ("zoo_pool4_full", "zoo_pool4_mixed")
    entries = load()
    assert [entry["id"] for entry in zoo.chosen(["pilot"], entries, pilot())] == pilot()
    assert all("preprocessing" in entry for entry in entries)
