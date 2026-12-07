"""Amendment A20: the analysis with two outcome letters (`dynamics.analyze_f`).

The data are fabricated, except in the last test: it is a dry run on the runs of
amendment A15, and it is skipped if they are not on the machine.
"""
import copy
import functools
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import test_stage_z
from test_stage_f import CLASS_SETS_SHA256, RECIPES_SHA256
from test_stage_p import meta_of
from test_tabrule import CSFS, made

from dynamics import analyze_e, analyze_s, analyze_z, rules
from dynamics import analyze_f as af
from dynamics import analyze_l as al
from dynamics import analyze_tabrule as tr
from dynamics import draw_class_sets as dc
from dynamics.analyze_selection import FAMILY
from dynamics.config import (
    A20_MEDICAL_FAR,
    A20_MEDICAL_NEAR,
    EXTRA_LIMIT,
    RECIPES,
    STAGES,
    RunSpec,
    results_folder,
)
from dynamics.scores import ALL_CSFS

RESULTS = Path(__file__).resolve().parents[1] / "dyn_results"
#: Image counts of a fabricated class set: 10 classes with these images each.
TRAIN, VAL = 30, 10
GOOD = [0.2, 0.4, 0.1, 0.5, 0.3, 0.2, 0.6, 0.1, 0.3, 0.2]


# ---- the frozen files ----

def test_the_frozen_file_of_rule_2_and_the_hashes_of_the_analysis():
    assert rules.file_hash(af.TAB_PATH) == af.TAB_SHA256 != ""
    spec = json.loads(af.TAB_PATH.read_text())
    assert (spec["fit_rows"], spec["inputs"], spec["targets"]) == (186, 69, 23)
    assert (spec["learner"], spec["seed"]) == (al.TAB_LEARNER, 0) == (
        "tabpfn_v3.5", 0)
    assert (spec["package"], spec["fit_script"]) == (al.TAB_PACKAGE, al.TAB_SCRIPT)
    assert "no row weights" in spec["settings"] and len(spec["fit_sha256"]) == 64
    assert spec["rules_sha256"] == analyze_s.RULES_S_SHA256
    assert spec["target"] == list(analyze_z.GROUPS[analyze_z.PRIMARY])
    assert spec["beds"] == {"food": "F", "medmnist": "G"}
    assert spec["reported"] == {"second_learner": "tabpfn_v2.5",
                                "seeds": [0, 1, 2, 3, 4],
                                "controls": ["forest", "ridge"]}
    # The frozen recipes and class sets: the hashes of the build of the stages.
    assert (af.RECIPES_SHA256, af.CLASS_SETS_SHA256) == (RECIPES_SHA256,
                                                         CLASS_SETS_SHA256)
    assert af.frozen_inputs() == []
    assert af.TARGETS[af.PHOTO][1] == ("inaturalist", "places", "sun", "openimage_o")
    assert af.TARGETS[af.MEDICAL][1] == A20_MEDICAL_FAR
    assert list(af.DIRECT) == ["mean_auroc_3", "maximin_3"]


def test_the_hash_of_the_fit_rows_is_stable(monkeypatch):
    metrics, scores = made()
    new, _ = made(seed=1, rows=5)
    rule = rules.fit_ridge_rule(metrics, scores, list(metrics.columns))
    first = af.fold_of("frozen", rule, (metrics, scores), new)
    again = af.fold_of("frozen", rule, (metrics.copy(), scores.copy()), new.iloc[:2])
    # The test rows do not enter the hash, and the fit has no row weights.
    assert al.fit_hash(first) == al.fit_hash(again)
    assert (first.weights == 1).all() and first.test_ids == list(new.index)
    changed = scores.copy()
    changed.iloc[0, 0] += 1e-6
    other = af.fold_of("frozen", rule, (metrics, changed), new)
    assert al.fit_hash(other) != al.fit_hash(first)
    with pytest.raises(SystemExit, match="not finite"):
        af.fold_of("frozen", rule, (metrics, scores), new.assign(shift=np.nan))
    # The frozen file takes the fit named `frozen` of the bed of amendment A15.
    bed = tr.Bed("S3", "", "class set", CSFS, pd.DataFrame(),
                 pd.Series(dtype=object), pd.DataFrame(), [first])
    monkeypatch.setattr(tr, "bed_a15", lambda root: bed)
    monkeypatch.setattr(analyze_s, "load", lambda path: {"groups": {"far": {
        "final_rows": 40, "sets": ["inaturalist"]}}})
    spec = af.build_tab(Path("unused"))
    assert spec == af.build_tab(Path("unused"))
    assert spec["fit_sha256"] == al.fit_hash(first) and spec["amendment"] == "A20"
    assert (spec["fit_rows"], spec["inputs"], spec["targets"]) == (40, 3, 3)
    first.weights[0] = 2.0
    with pytest.raises(SystemExit, match="no row weights"):
        af.build_tab(Path("unused"))


# ---- the letters ----

def units(ridge: list[float], tab: list[float], cell: list[float]) -> pd.DataFrame:
    return pd.DataFrame({af.RIDGE: ridge, af.TAB: tab, analyze_s.BY_CELL: cell,
                         analyze_s.ONE: [2.0] * len(ridge)},
                        index=pd.Index(range(1, len(ridge) + 1), name="set"))


def test_each_rule_has_its_own_letter():
    worse = [value + 0.8 for value in GOOD]
    half = [1.5] * 5 + [0.0] * 5
    table = units(GOOD, half, worse)
    # Rule 1 adds and holds. Rule 2 is above 1 point in half of the units.
    assert af.letter(table, af.RIDGE).startswith("A,")
    assert af.letter(table, af.TAB) == "F, the rule is not within 1 point"
    # The letter of rule 1 is the outcome of amendment A15.
    assert af.letter(table, af.RIDGE) == analyze_s.outcome(table)
    assert af.letter(units(GOOD, GOOD, GOOD), af.TAB).startswith("H,")
    # A mean above 1 point does not hold, with the gain stated if there is one.
    high = [value + 1.0 for value in GOOD]
    assert af.letter(units(GOOD, high, [value + 2 for value in high]), af.TAB) == (
        "F, the rule is not within 1 point, and it is below the choice by cell")
    # One unit above 1 point of 10, with a mean of 1.0 at most: the rule holds.
    edge = [0.9] * 9 + [1.9]
    assert af.letter(units(GOOD, edge, edge), af.TAB).startswith("H,")
    missing = units(GOOD, GOOD, worse)
    missing.loc[1, af.TAB] = np.nan
    assert af.letter(missing, af.TAB).startswith("not decided")
    assert af.letter(missing, af.RIDGE).startswith("A,")
    line = af.rule_line(table, af.RIDGE, af.RULES[af.RIDGE])
    assert "It holds: yes (mean 0.29, above 1 point in 0 of 10 units)" in line
    assert "0.29 against 1.09, difference -0.80" in line and "**Letter: A," in line
    assert "a description" in af.rule_line(table, af.TAB, "x", description=True)
    assert af.held(table, af.TAB) == "no (mean 0.75, above 1 point in 5 of 10 units)"


def test_the_section_states_both_letters_and_no_correction():
    table = units(GOOD, [1.5] * 5 + [0.0] * 5, [value + 0.8 for value in GOOD])
    single = pd.DataFrame(index=[f"F{n:03d}_seed0" for n in range(1, 81)])
    target = af.Target(af.PHOTO, *af.TARGETS[af.PHOTO], pd.DataFrame(), single, table)
    read = af.Read(af.Job(Path("."), af.PARTS["food"], "f"), None, None, None, [], [],
                   "")
    text = af.letters_section(target, read, {analyze_s.BY_CELL: {}, analyze_s.ONE:
                                             "kNN"})
    assert "Unit: the class set (the mean of its runs), 10 units from 80 runs" in text
    assert ("**Outcome letters on the target `photo`. Rule 1 (ridge): A, the "
            "statistics add to the recipe and the rule holds. Rule 2 (TabPFN-3.5): "
            "F, the rule is not within 1 point.**") in text
    assert "two letters for a target" in text and "no correction" in text
    assert "inaturalist, places, sun, openimage_o" in text and "Dry run" not in text
    assert "Dry run" in af.letters_section(target, read, {
        analyze_s.BY_CELL: {}, analyze_s.ONE: "kNN"}, ridge_stands_in=True)


# ---- the room rule of the pilot ----

def test_a_target_has_no_room_if_the_fixed_score_is_within_half_a_point(monkeypatch):
    assert not af.has_room(pd.Series([0.0, 0.2, 0.5, 0.49]))
    assert af.has_room(pd.Series([0.0, 0.0, 0.0, 0.51]))
    assert af.ROOM == 0.5 and len(STAGES[af.PILOT_STAGE]) == 4
    runs = [spec.name for spec in STAGES[af.PILOT_STAGE]]
    photo = pd.DataFrame({"kNN": [99.9, 99.8, 99.9, 99.7], "Maha": [99.7] * 4,
                          "MSR": [99.95, 99.0, 99.0, 100.0]}, index=runs)
    medical = pd.DataFrame({"kNN": [90.0, 95.0, 80.0, 85.0], "Maha": [91.0] * 4,
                            "MSR": [70.0] * 4}, index=runs)
    table = af.room_table(medical, "kNN")
    assert list(table["best_score"]) == ["Maha", "kNN", "Maha", "Maha"]
    assert list(table["regret_fixed"]) == [1.0, 0.0, 11.0, 6.0]
    assert list(table["best_auroc"]) == [91.0, 95.0, 91.0, 91.0]
    monkeypatch.setattr(af, "target_scores", lambda new, sets: (
        medical if sets == A20_MEDICAL_FAR else photo))
    sections, rooms = af.room_sections(None, "kNN")
    assert rooms == {af.PHOTO: False, af.MEDICAL: True}
    assert "**Target `photo`: no room. The target gets no test.**" in sections[0][1]
    assert "Largest regret of the fixed score: 0.30 (limit 0.5)" in sections[0][1]
    assert "Lowest AUROC of the best score: 99.80" in sections[0][1]
    assert "there is room to select" in sections[1][1]


# ---- runs, class sets, and units ----

def test_runs_map_to_class_sets_and_units():
    assert [af.set_of(name) for name in ("F001", "F008", "F009", "F080", "G001",
                                         "G032", "M02", "M04")] == [
        1, 1, 2, 10, 1, 4, 2, 1]
    # A recipe of an earlier amendment has the number of amendment A15 (dry runs).
    assert [af.set_of(name) for name in ("S001", "S128", "Q13", "Z1")] == [
        101, 132, 2, 0]
    names = [spec.recipe for spec in STAGES["f"]]
    single = pd.DataFrame({"recipe": names, "set": [af.set_of(n) for n in names],
                           af.RIDGE: np.arange(80) % 8 / 10.0},
                          index=[f"{name}_seed0" for name in names])
    by_set = af.units_of(single, af.SET)
    assert len(by_set) == 10 and by_set[af.RIDGE].tolist() == pytest.approx([0.35] * 10)
    by_recipe = af.units_of(single, af.RECIPE)
    assert list(by_recipe.index) == names and list(by_recipe.columns) == [af.RIDGE]
    # Gate T of amendment A15, with the class sets of Food-101: a class set needs
    # 3 recipes, and the test is not decided if more than a quarter of them leave.
    accuracy = pd.Series(0.8, index=single.index)
    accuracy.iloc[:6] = 0.5
    kept, failed, small, decided = analyze_s.gate_t(single, accuracy, 10)
    assert failed == names[:6] and small == [1] and len(kept) == 72 and decided
    accuracy.iloc[8:14] = accuracy.iloc[16:22] = 0.5
    assert analyze_s.gate_t(single, accuracy, 10)[2:] == ([1, 2, 3], False)
    assert (af.PARTS["food"].unit, af.PARTS["medmnist"].unit) == (af.SET, af.RECIPE)
    assert (af.PARTS["food"].stage, af.PARTS["medmnist"].stage) == ("f", "g")
    assert af.PARTS["food"].cross and not af.PARTS["medmnist"].cross


def test_the_direct_choices_read_the_stand_in_tasks_of_the_final_checkpoint():
    rows = []
    for run, lift in (("F001_seed0", 0.0), ("F002_seed0", 0.3)):
        for epoch in (100, 200):
            for task, base in (("id_errors", 0.5), ("blend", 0.5), ("shuffle", 0.6)):
                for csf in ALL_CSFS:
                    value = base
                    if csf == "kNN":      # the best mean, and the worst on one task
                        value = (0.5 if task == "shuffle" else 0.99) if (
                            epoch == 200) else 0.0
                    if csf == "Maha":     # never the worst
                        value = 0.8 + (lift if task == "shuffle" else 0.0)
                    rows.append({"run": run, "epoch": epoch, "set": task,
                                 "csf": csf, "auroc": value})
    new = analyze_e.Tables(metrics=pd.DataFrame(rows), descriptors=pd.DataFrame(),
                           placement=pd.DataFrame(), checks=pd.DataFrame())
    picks = af.direct_picks(new, pd.Index(["F001_seed0", "F002_seed0", "F003_seed0"]))
    assert list(picks.columns) == ["mean_auroc_3", "maximin_3"]
    # Run 1: kNN has the best mean AUROC (0.83 against 0.80), and Maha has the best
    # worst rank. Run 2: Maha has both. A run with no values has no choice.
    assert picks.loc["F001_seed0"].tolist() == ["kNN", "Maha"]
    assert picks.loc["F002_seed0"].tolist() == ["Maha", "Maha"]
    assert picks.loc["F003_seed0"].isna().all()


def test_inputs_outside_the_range_of_the_fit_rows():
    fold = tr.Fold("frozen", np.array([[0.0, 1.0], [2.0, 3.0]]), np.zeros((2, 1)),
                   np.ones(2), np.array([[1.0, 2.0], [-0.1, 3.5], [2.0, 0.9]]),
                   ["a", "b", "c"])
    assert af.outside(fold).to_dict() == {"a": 0, "b": 2, "c": 1}


# ---- gate D on a fabricated manifest of the builder ----

def builder_manifest(source: str, train: int, val: int, images: int = 100) -> dict:
    """A manifest in the format of the two builders, for the frozen class sets."""
    frozen = dc.load(source)
    organs = source == "organamnist"
    ood = {"images": images, "used": min(images, EXTRA_LIMIT), "list_sha256": "x"}
    sets = {}
    for number, classes in frozen["sets"].items():
        counts = {"train": dict.fromkeys(classes, train),
                  "val": dict.fromkeys(classes, val)}
        sets[number] = {"set": int(number), "classes": list(classes),
                        "counts": counts, "split_sha256": "x"}
        if organs:
            sets[number] |= {"left_out": frozen["left_out"][number],
                             "available": copy.deepcopy(counts),
                             "ood": {name: dict(ood) for name in A20_MEDICAL_NEAR}}
    return {"amendment": "A20", "source": source, "gate_d": True, "size": 160,
            "class_sets_sha256": af.CLASS_SETS_SHA256,
            "class_list_sha256": frozen["class_list_sha256"], "sets": sets,
            **({"seed": 20, "ood_limit": EXTRA_LIMIT,
                "ood": {name: dict(ood) for name in A20_MEDICAL_FAR}}
               if organs else {})}


def test_gate_d_compares_the_manifest_with_the_frozen_class_sets():
    food, organ = af.PARTS["food"], af.PARTS["medmnist"]
    good = builder_manifest("food101", 750, 250)
    assert af.manifest_problems(good, food) == []
    assert af.manifest_problems(builder_manifest("food101", 750, 249), food) == [
        f"set {number}: the image counts are not the planned ones"
        for number in range(1, 11)]
    for key, value in (("class_sets_sha256", "other"), ("gate_d", False),
                       ("source", "organamnist"), ("size", 224)):
        assert af.manifest_problems({**good, key: value}, food)[0].startswith(
            f"`{key}` is ")
    other = copy.deepcopy(good)
    other["sets"]["3"]["classes"][0] = "gyoza"      # the class that no set has
    assert af.manifest_problems(other, food) == [
        "set 3: the classes are not the frozen ones"]
    del other["sets"]["10"]
    assert af.manifest_problems(other, food) == [
        "the class sets are not those of the frozen file"]
    # An organ has at most 947 training and 392 validation images, and all of its
    # images if it has fewer.
    good = builder_manifest("organamnist", 947, 300, images=7000)
    assert af.manifest_problems(good, organ) == []
    more = copy.deepcopy(good)
    more["sets"]["2"]["available"]["train"]["heart"] = 2000
    more["sets"]["2"]["counts"]["train"]["heart"] = 2000
    more["sets"]["4"]["left_out"] = "heart"
    more["sets"]["1"]["ood"]["organcmnist"]["used"] = 7000
    del more["ood"]["chestmnist"]
    assert af.manifest_problems(more, organ) == [
        "set 1: the OOD set organcmnist does not have the images of the plan",
        "set 2: the image counts are not the planned ones",
        "set 4: the left-out organ is not the frozen one",
        "the OOD set chestmnist does not have the images of the plan"]
    assert af.manifest_problems({**good, "ood_limit": None}, organ) == [
        "`ood_limit` is None, not 5000"]


# ---- every step on fabricated runs ----

def predictions_file(tables: Path, out: Path, wrong: tuple[str, ...] = (),
                     without: tuple[str, ...] = ()) -> list[str]:
    """A file in the format of the fit step. Every learner has the ridge
    regression from the tables, and a learner of `wrong` takes the score MSR."""
    saved = np.load(tables, allow_pickle=False)
    manifest = json.loads(str(saved["manifest"]))
    learners = [name for name in (
        *(tr.seed_name(af.TAB, seed) for seed in af.SEEDS), af.SECOND, "forest",
        af.CHECK) if name not in without]
    found = {}
    for bed, content in manifest.items():
        for number in range(len(content["folds"])):
            key = f"{bed}.{number:03d}"
            ridge = tr.ridge_predictions(tr.Fold("", *(saved[f"{key}.{part}"] for part
                                                    in ("x_fit", "y_fit", "weights",
                                                        "x_test")), []))
            bad = np.zeros_like(ridge)
            bad[:, content["csfs"].index("MSR")] = 1.0
            found |= {f"{learner}.{key}": bad if learner in wrong else ridge
                      for learner in learners}
    np.savez_compressed(out, content_sha256=saved["content_sha256"],
                        learners=np.array(learners), **found)
    return learners


def lift(out: dict, sets: tuple[str, ...], csf: str, only: float) -> None:
    """Give one score another AUROC on some sets of a fabricated evaluation, with
    the stored values that gate M compares (as in `test_stage_z.evaluation`)."""
    n_id, unseen = test_stage_z.N_ID, test_stage_z.N_UNSEEN
    correct, wrong, errors = 80, n_id - 80, 0.7
    failures, n = wrong + unseen, n_id + unseen
    failure = (wrong * errors + unseen * only) / failures
    augrc = ((1 - failure) * correct * failures + failures * (failures + 1) / 2) / (
        n * n)
    for row in out["metrics"]:
        if row["set"] in sets and row["csf"] == csf:
            row |= {"auroc": only, "auroc_correct": only, "augrc": augrc,
                    "augrc_correct": (1 - only) * 0.25 + 0.2}


def test_every_step_on_fabricated_runs(tmp_path, monkeypatch):
    write, _, columns, _ = test_stage_z.part_1_world(tmp_path, monkeypatch)
    stages = {"z": [RunSpec("Z1", 0), RunSpec("Z2", 0)],
              "p": [RunSpec(f"P{n:02d}", 0) for n in range(1, 5)],
              "q": [RunSpec(f"Q{n:02d}", 0) for n in (1, 2, 13, 14)],
              "s": [RunSpec(f"S{n:03d}", 0) for n in range(1, 9)],
              "f": [RunSpec(f"F{n:03d}", 0) for n in range(1, 17)],
              "g": [RunSpec(f"G{n:03d}", 0) for n in range(1, 17)]}
    for stage, specs in stages.items():
        monkeypatch.setitem(STAGES, stage, specs)
    pilot = STAGES[af.PILOT_STAGE]
    for spec in (*stages["f"], *stages["g"], *pilot):
        monkeypatch.setitem(FAMILY, spec.recipe, "augmented" if RECIPES[
            spec.recipe].augment else "plain")
    monkeypatch.setattr(dc, "FOOD101_TRAIN", TRAIN)
    monkeypatch.setattr(dc, "FOOD101_VAL", VAL)
    tag = results_folder(suite="step0")

    def add(spec: RunSpec, manifest: dict | None = None,
            best: tuple[str, float] | None = None, **changes) -> None:
        """One run. A run of amendment A20 has the files that gate D reads. With
        `best`, one score has another AUROC on the medical far sets."""
        write(spec, tag, columns, True, kept=True)
        folder = tmp_path / "runs" / spec.name
        if manifest is not None:
            counts = manifest["sets"][str(af.set_of(spec.recipe))]["counts"]
            changes = {"train_images": 10 * TRAIN, **changes}
            (folder / "manifest.json").write_text(json.dumps({"imagenette": counts}))
            (folder / "train_log.csv").write_text("epoch,seconds\n1,60\n2,120\n")
            for path in (folder / tag).glob("epoch_*.json"):
                out = json.loads(path.read_text())
                out["counts"]["train"], out["seconds"] = 10 * TRAIN, 30.0
                if best is not None:
                    lift(out, A20_MEDICAL_FAR, *best)
                path.write_text(json.dumps(out))
        (folder / "meta.json").write_text(json.dumps(meta_of(spec.name, **changes)))

    for stage in ("z", "p", "q", "s"):
        for spec in stages[stage]:
            add(spec)
    # The frozen file of amendment A15, from the fabricated runs of its fit.
    a15, tab, report = (tmp_path / name for name in ("s.json", "tab.json", "f.md"))
    monkeypatch.setattr("sys.argv", ["analyze_s", "freeze", "--results-root",
                                     str(tmp_path), "--rules", str(a15), "--out",
                                     str(tmp_path / "s.md")])
    analyze_s.main()
    monkeypatch.setattr(analyze_s, "RULES_S_PATH", a15)

    def run(step: str, *extra: str) -> str:
        monkeypatch.setattr("sys.argv", [
            "analyze_f", step, "--results-root", str(tmp_path), "--tab-rules",
            str(tab), "--out", str(report), *extra])
        af.main()
        return report.read_text()

    def fails(match: str, step: str, *extra: str) -> str:
        with pytest.raises(SystemExit, match=match):
            run(step, "--allow-other-files", *extra)
        return report.read_text()

    # ---- freeze: once, with the fit rows of the bed of amendment A15 ----
    with pytest.raises(SystemExit, match="s.json does not have the frozen hash"):
        run("gates", "--part", "food")
    text = run("freeze", "--allow-other-files")
    spec = json.loads(tab.read_text())
    assert rules.file_hash(tab) in text and spec["fit_sha256"] in text
    fit = af.fit_tables(tmp_path)
    final = len(analyze_s.load(a15)["training_runs"])
    assert spec["fit_rows"] == len(fit[0]) == len(fit[1]) == final
    assert spec["fit_sha256"] == al.fit_hash(tr.bed_a15(tmp_path).folds[0])
    fails("frozen once", "freeze")

    # ---- part 1, Food-101 ----
    food = builder_manifest("food101", TRAIN, VAL)
    fails("no results of stage f", "gates", "--part", "food")
    add(stages["f"][0], food)
    assert "`a20_food101_manifest.json` is not under the results root" in fails(
        "gate D fails", "gates", "--part", "food")
    (tmp_path / af.PARTS["food"].manifest).write_text(json.dumps(food))
    text = run("gates", "--part", "food", "--allow-other-files")
    assert "1 of 16 runs of stage `f` have results, in 1 class sets" in text
    assert "**Gate D passes.**" in text and "**Gate S passes.**" in text
    assert "The rule for class sets is not read" in text
    assert "**Gate M passes**" in text and "No choice is made" in text
    assert "Training: 3.0 minutes for a run on average" in text
    assert "30 seconds on average" in text
    assert all("regret" not in section for section in text.split("## ")[1:])
    fails("stage f is not complete.*F002_seed0", "export-tab", "--part", "food")
    for spec in stages["f"][1:]:
        add(spec, food)
    text = run("gates", "--part", "food", "--allow-other-files")
    assert "2 of 2 class sets stay, with 16 runs" in text
    # A run with other classes, another count, or another setting fails gate D.
    add(stages["f"][0], food, classes=["a"] * 10)
    add(stages["f"][1], food, train_images=9469)
    add(stages["f"][2], food, lr=0.5)
    add(stages["f"][3], food, lr_floor=0.01)
    text = fails("gate D fails", "gates", "--part", "food")
    assert [line.split() for line in text.splitlines() if "_seed0 " in line][:4] == [
        ["F001_seed0", "classes"], ["F002_seed0", "train_images"],
        ["F003_seed0", "lr"], ["F004_seed0", "lr_floor"]]
    assert "Gate M is not read" in text
    for spec in stages["f"][:4]:
        add(spec, food)
    path = tmp_path / "runs" / "F004_seed0" / "manifest.json"
    path.write_text(json.dumps({"imagenette": {}}))
    assert "F004_seed0 the ID images of manifest.json" in fails(
        "gate D fails", "test", "--part", "food", "--tab-predictions", "x.npz")
    add(stages["f"][3], food)
    (tmp_path / af.PARTS["food"].manifest).write_text(json.dumps(
        {**food, "class_sets_sha256": "other"}))
    assert "`class_sets_sha256` is 'other'" in fails("gate D fails", "gates",
                                                     "--part", "food")
    (tmp_path / af.PARTS["food"].manifest).write_text(json.dumps(food))
    # The tables: the frozen fit, and one fit for each class set left out.
    tables, good, bad = (tmp_path / name for name in ("t.npz", "p.npz", "b.npz"))
    text = run("export-tab", "--part", "food", "--tables", str(tables),
               "--allow-other-files")
    saved = np.load(tables, allow_pickle=False)
    manifest = json.loads(str(saved["manifest"]))
    assert list(manifest) == ["F", "FX"] and len(manifest["FX"]["folds"]) == 2
    assert manifest["F"]["folds"][0]["test_ids"] == [s.name for s in stages["f"]]
    assert saved["F.000.x_fit"].shape[0] == final and (saved["F.000.weights"] == 1).all()
    assert saved["FX.000.x_fit"].shape[0] == final + 8
    assert manifest["FX"]["folds"][1]["test_ids"] == [s.name for s in stages["f"][8:]]
    assert str(saved["content_sha256"]) in text and "Bed `FX`: 2 fits" in text
    assert "Path gate" in text and text.count("regret") == 1
    # The test stops with no predictions, and with predictions for other tables.
    fails("needs the predictions", "test", "--part", "food")
    learners = predictions_file(tables, bad, wrong=(af.TAB,))
    predictions_file(tables, good)
    with monkeypatch.context() as patch:
        patch.setattr(analyze_z, "MIN_ACCURACY", 0.99)
        text = fails("gate T", "test", "--part", "food", "--tab-predictions",
                     str(good))
    assert "**The test is not decided.**" in text and "**No outcome letter:**" in text
    other = tmp_path / "o.npz"
    np.savez_compressed(other, content_sha256=np.array("x"), learners=np.array([]))
    fails("other tables", "test", "--part", "food", "--tab-predictions", str(other))
    # Rule 1 chooses the best score. Rule 2 takes MSR here, 10 points below it.
    text = run("test", "--part", "food", "--tab-predictions", str(bad),
               "--allow-other-files")
    assert "## The two outcome letters: target `photo`" in text
    assert "Unit: the class set (the mean of its runs), 2 units from 16 runs" in text
    assert ("**Outcome letters on the target `photo`. Rule 1 (ridge): H, the rule "
            "holds with no shown gain over the recipe. Rule 2 (TabPFN-3.5): F, the "
            "rule is not within 1 point.**") in text
    assert "no correction for the two chances" in text and "Dry run" not in text
    assert "**Planned comparison P: P-, the ridge rule is below" in text
    assert "The two rules have the same choice in 0 of 16 runs" in text
    for title in ("## Frozen files and gates", "## The difference of the two rules",
                  "## Every learner of the predictions file",
                  "## The simple choices alone", "## By cell of kind",
                  "## Inputs outside the range", "## AUGRC", "## The recipe as the",
                  "## The far target with no `openimage_o`",
                  "## Near sets and textures", "## A fit that covers the new source",
                  "## Runs"):
        assert title in text, title
    assert "medical" not in text and "The pilot" not in text
    table = text.split("## Every learner")[1].split("## ")[0]
    assert all(name in table for name in learners) and "Seeds 0 to 4" in table
    assert "Do not read the learners" not in table
    assert "mean_auroc_3" in text and "maximin_3" in text
    assert "The ridge rule with each class set left out" in text
    assert "inaturalist, places, sun. The choices" in text
    assert "- **near** (sets: ssb_hard, ninco, imagewoof" in text
    assert "- **textures** (sets: textures" in text
    # The same predictions for both rules: the same letter, and the label P0.
    text = run("test", "--part", "food", "--tab-predictions", str(good),
               "--allow-other-files")
    assert "Rule 2 (TabPFN-3.5): H, the rule holds" in text and "P0, the two" in text
    assert "The two rules have the same choice in 16 of 16 runs" in text
    # A file with no predictions of rule 2 gives no letter.
    predictions_file(tables, bad, without=(af.TAB,))
    text = fails("no outcome letter", "test", "--part", "food", "--tab-predictions",
                 str(bad))
    assert "the predictions of tabpfn_v3.5 are missing or not finite" in text
    assert "Rule 1 (ridge)" not in text

    # A run with no results stops the tables, or it counts as a failure of gate T.
    lost = tmp_path / "runs" / "F016_seed0" / tag
    lost.rename(tmp_path / "lost")
    fails("stage f is not complete.*F016_seed0", "export-tab", "--part", "food")
    text = run("export-tab", "--part", "food", "--tables", str(tmp_path / "few.npz"),
               "--count-missing-as-failed", "--allow-other-files")
    assert "15 of 16 runs of stage `f`" in text and "2 class sets stay, with 15" in text
    assert "Runs with no results: F016_seed0" in text
    (tmp_path / "lost").rename(lost)

    # ---- part 2, OrganAMNIST: the pilot, and a pair of letters for each target ----
    medical = (*A20_MEDICAL_FAR, *A20_MEDICAL_NEAR)
    monkeypatch.setattr(test_stage_z, "SETS", (*test_stage_z.SETS, *medical))
    organ = builder_manifest("organamnist", TRAIN, VAL)
    (tmp_path / af.PARTS["medmnist"].manifest).write_text(json.dumps(organ))
    fixed = analyze_s.load(a15)["groups"]["far"][analyze_s.ONE]
    # In the pilot the fixed score is the best one on the medical far sets. On the
    # photograph far sets it is 10 points below the best score in two runs.
    for spec in pilot[:3]:
        add(spec, organ, best=(fixed, 0.95))
    fails("stage g_pilot is not complete", "room")
    text = run("gates", "--pilot", "--allow-other-files")
    assert "3 of 4 runs of stage `g_pilot`" in text and "**Gate M passes**" in text
    add(pilot[3], organ, best=(fixed, 0.95))
    text = run("room", "--allow-other-files")
    assert "## Target `photo`" in text and "## Target `medical`" in text
    assert "pathmnist, bloodmnist, chestmnist" in text
    assert "Largest regret of the fixed score: 10.00 (limit 0.5)" in text
    assert "**Target `photo`: there is room to select. The target gets a test.**" in (
        text)
    assert "Largest regret of the fixed score: 0.00 (limit 0.5)" in text
    assert "**Target `medical`: no room. The target gets no test.**" in text
    assert "Targets with room: photo. Stage `g` runs" in text
    assert "`--targets photo`" in text
    # The test runs: the score kNN is the best one on the medical far sets.
    for spec in stages["g"]:
        add(spec, organ, best=("kNN", 0.95))
    tables = tmp_path / "g.npz"
    text = run("export-tab", "--part", "medmnist", "--tables", str(tables),
               "--allow-other-files")
    assert list(json.loads(str(np.load(tables)["manifest"]))) == ["G"]
    predictions_file(tables, good)
    with pytest.raises(SystemExit):                      # the parser asks for targets
        run("test", "--part", "medmnist", "--tab-predictions", str(good),
            "--allow-other-files")
    # The targets of the command must be those that the pilot leaves.
    text = fails("not the targets that the pilot leaves", "test", "--part",
                 "medmnist", "--tab-predictions", str(good), "--targets", "photo",
                 "medical")
    assert ("the targets with room are: photo. The targets of the command are: "
            "photo, medical") in text
    assert "**No outcome letter:**" in text
    text = run("test", "--part", "medmnist", "--tab-predictions", str(good),
               "--targets", "photo", "--allow-other-files")
    assert "Unit: the recipe, 16 units from 16 runs" in text
    assert text.count("**Outcome letters on the target") == 1
    assert "target `medical`" not in text and "## The medical near sets" not in text
    assert "## The recipe as the unit" not in text and "left out (secondary)" not in text
    for title in ("## The pilot and the targets", "## Near sets and textures",
                  "## The difference of the two rules on the target `photo`"):
        assert title in text, title
    # Another pilot, with room on both targets: a pair of letters for each one.
    for spec in pilot:
        add(spec, organ)
    fails("not the targets that the pilot leaves", "test", "--part", "medmnist",
          "--tab-predictions", str(good), "--targets", "photo")
    text = run("test", "--part", "medmnist", "--tab-predictions", str(good),
               "--targets", "medical", "photo", "--allow-other-files")
    assert text.index("letters: target `photo`") < text.index(
        "letters: target `medical`")
    assert "Target: the three medical far sets (pathmnist, bloodmnist, chestmnist)" in (
        text)
    # The choices are the same on both targets. They are 5 points below kNN on
    # the medical far sets, so the letters of the two targets differ.
    assert ("**Outcome letters on the target `photo`. Rule 1 (ridge): H, the rule "
            "holds with no shown gain over the recipe. Rule 2 (TabPFN-3.5): H,") in (
        text)
    assert ("**Outcome letters on the target `medical`. Rule 1 (ridge): F, the rule "
            "is not within 1 point. Rule 2 (TabPFN-3.5): F, the rule is not within "
            "1 point.**") in text
    assert "It holds: no (mean 5.00, above 1 point in 16 of 16 units)" in text
    for title in ("## The difference of the two rules on the target `medical`",
                  "## Every learner of the predictions file on the target `medical`",
                  "## The medical near sets", "## Runs"):
        assert title in text, title
    assert "organ_left_out, organcmnist, organsmnist" in text
    assert "medical/statistics" in text and "photo/tabpfn_v3.5" in text
    # A run with another count of a medical set fails gate D.
    path = tmp_path / "runs" / "G001_seed0" / tag / "epoch_200.json"
    out = json.loads(path.read_text())
    out["counts"]["bloodmnist"] = 7
    path.write_text(json.dumps(out))
    assert "G001_seed0 image count of bloodmnist" in fails(
        "gate D fails", "gates", "--part", "medmnist")


# ---- the dry run on the runs of amendment A15 ----

@pytest.mark.skipif(
    not all((RESULTS / "runs" / spec.name / "results_f64_step0").is_dir()
            for stage in ("s", *analyze_s.TRAIN_STAGES) for spec in STAGES[stage]),
    reason="the runs of amendment A15 are not on this machine")
def test_the_dry_run_on_stage_s_gives_the_numbers_of_amendment_a15(tmp_path,
                                                                    monkeypatch):
    # Both paths to the fit rows read the training runs: read them once.
    monkeypatch.setattr(analyze_s, "training", functools.cache(analyze_s.training))
    report = tmp_path / "report.md"
    monkeypatch.setattr("sys.argv", [
        "analyze_f", "test", "--results-root", str(RESULTS), "--part", "food",
        "--stage", "s", "--ridge-stand-in", "--out", str(report)])
    af.main()
    text = report.read_text()
    assert "(dry run on stage s)" in text and "**Gate M passes**" in text
    assert "Unit: the class set (the mean of its runs), 32 units from 128 runs" in text
    # The known numbers of amendment A15, for the rule and for the choice by cell.
    assert text.count("It holds: yes (mean 0.91, above 1 point in 12 of 32 units). "
                      "It adds to the choice by cell: 0.91 against 1.60, difference "
                      "-0.69 (-1.00 to -0.37)") == 2
    assert ("The choice by cell holds: no (mean 1.60, above 1 point in 21 of 32 "
            "units)") in text
    assert ("Rule 1 (ridge): A, the statistics add to the recipe and the rule "
            "holds. Rule 2 (TabPFN-3.5): A,") in text
    assert "Dry run: the ridge regression from the tables" in text
    assert "The two rules have the same choice in 128 of 128 runs" in text
    # The fit rows of the frozen file are those of the bed of amendment A15.
    spec = json.loads(af.TAB_PATH.read_text())
    fold = tr.bed_a15(RESULTS).folds[0]
    assert fold.name == "frozen" and al.fit_hash(fold) == spec["fit_sha256"]
    assert fold.x_fit.shape == (spec["fit_rows"], spec["inputs"])
