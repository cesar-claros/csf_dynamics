"""Amendment A20: the frozen choices of amendment A15 on other image sources.

    python -m dynamics.analyze_f freeze --results-root dyn_results
    python -m dynamics.analyze_f gates --results-root dyn_results --part food
    python -m dynamics.analyze_f room --results-root dyn_results
    python -m dynamics.analyze_f export-tab --results-root dyn_results --part food
    python -m dynamics.analyze_f test --results-root dyn_results --part food \
        --tab-predictions dynamics/outputs/rule_predictions_a20_food.npz

Nothing is fitted for an outcome letter. Two rules are under test, and each has
its own letter. Rule 1 is the frozen ridge rule of amendment A15
(`frozen/stage_s_rules.json`). Rule 2 is TabPFN-3.5 with seed 0 on the 186 fit
rows of that rule, with the same inputs and target. The simple choices are the
choice by cell and the fixed score of amendment A15, and two direct choices with
no fit.

`freeze` writes `frozen/stage_s_tabrule.json` once, with the learner of rule 2 and
the hash of its fit rows. `gates` reads gates D, S, T, and M and the times of the
runs that are present, and no regret. `room` reads the pilot of OrganAMNIST
(stage `g_pilot`): a target has no room, and gets no test, if the fixed score is
within 0.5 point of the best score in all four runs. `export-tab` writes the
tables for the fit of rule 2 on the HPC, in the format of
`dynamics.analyze_tabrule`. `test` reads the predictions of that fit. It stops
with no predictions, so that the choices of rule 2 exist before a target is read.

Part `food` is stage `f` (Food-101), with the class set as the unit. Part
`medmnist` is stage `g` (OrganAMNIST), with the recipe as the unit and one pair
of letters for each target that the pilot leaves (`--targets`).

Letters, as in amendment A15: a rule holds if its mean regret is at most 1.0
point and it is above 1.0 point in fewer than half of the units. It adds if the
95% interval of its difference to the choice by cell is below 0. A (adds and
holds), H (holds), F (does not hold). The plan has two letters for a target and
no correction for the two chances.

Protocol: ../documentation/other_image_sources_amendment_2026-12-02.md
"""
from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from dynamics import analyze_c, analyze_e, analyze_h, rules
from dynamics import analyze_i as ai
from dynamics import analyze_l as al
from dynamics import analyze_m as am
from dynamics import analyze_p as ap
from dynamics import analyze_r as ar
from dynamics import analyze_s as an
from dynamics import analyze_t as at
from dynamics import analyze_tabrule as tr
from dynamics import analyze_z as az
from dynamics import draw_class_sets as dc
from dynamics.analyze_e import block
from dynamics.config import (
    A20_CLASS_SETS_PATH,
    A20_MEDICAL_FAR,
    A20_MEDICAL_NEAR,
    A20_RECIPES_PATH,
    DEFAULT_PRECISION,
    EXTRA_LIMIT,
    IMAGE_SIZE,
    RECIPES,
    STAGES,
    a20_set_of,
    parse_run,
    required_sets,
    results_folder,
)

HERE = Path(__file__).resolve().parent
#: The frozen file of rule 2. Its SHA-256 was set after `freeze`, before any run.
TAB_PATH = HERE / "frozen" / "stage_s_tabrule.json"
TAB_SHA256 = "9f7071a71dff2988d170132ba1ab42bd5fe2390b4180a932232fde5376b64c13"
#: SHA-256 of the frozen recipes and class sets of this amendment.
RECIPES_SHA256 = "99a0cab4fc32c05fe37510f5b725422b94de2da647c7c21d55df47829b0800b3"
CLASS_SETS_SHA256 = "ba577fbc0908e08e27bf78722181425b2b56779daa8f7cc656d1a02ee757444b"
#: The two rules under test, by the name of their choice.
RIDGE, TAB = an.RULE, al.TAB_LEARNER
RULES = {RIDGE: "Rule 1, the frozen ridge rule of amendment A15",
         TAB: "Rule 2, TabPFN-3.5 with seed 0 on the fit rows of amendment A15"}
#: Reported with no letter: another learner, the seeds, and the ridge path check.
SECOND, CHECK, SEEDS = al.TAB_SECOND, al.TAB_CHECK, al.TAB_SEEDS
#: The two direct choices with no fit, from the three stand-in tasks of a run.
DIRECT = {name: al.DIRECT[name] for name in ("mean_auroc_3", "maximin_3")}
SHOWN = (RIDGE, TAB, an.BY_CELL, an.ONE, *DIRECT)
#: The choices of the fit with each class set left out.
CROSS_RIDGE, CROSS_TAB = "ridge_set_left_out", "tabpfn_set_left_out"
#: The units of the letters.
SET, RECIPE = "class set", "recipe"
#: The targets with letters: the far sets of amendment A15, and the medical ones.
PHOTO, MEDICAL = "photo", "medical"
TARGETS = {PHOTO: ("the four photograph far sets of amendment A15",
                   az.GROUPS[az.PRIMARY]),
           MEDICAL: ("the three medical far sets", A20_MEDICAL_FAR)}
#: The far target with no OpenImage-O, which can contain food images.
LEFT_SET = "openimage_o"
#: The pilot: its stage, and the largest regret of the fixed score with no room.
PILOT_STAGE = "g_pilot"
ROOM = 0.5
#: The stages of this amendment. A dry run reads a stage of an earlier amendment.
OWN_STAGES = ("f", "f_first", "g", PILOT_STAGE)


@dataclasses.dataclass(frozen=True)
class Part:
    """One part of the amendment: an image source, its stage, and its unit."""

    name: str
    title: str
    source: str
    stage: str
    #: The unit of the letters: the class set (the mean of its runs) or the recipe.
    unit: str
    #: The manifest of the data builder, under the results root.
    manifest: str
    #: The bed of the frozen fit in the tables for the second learner.
    bed: str
    #: The bed with each class set left out of a fit. Empty if the part has none.
    cross: str = ""


PARTS = {
    "food": Part("food", "part 1, Food-101", "food101", "f", SET,
                 "a20_food101_manifest.json", "F", "FX"),
    "medmnist": Part("medmnist", "part 2, OrganAMNIST", "organamnist", "g", RECIPE,
                     "a20_organamnist_manifest.json", "G")}


@dataclasses.dataclass(frozen=True)
class Job:
    """What one call of the command reads."""

    root: Path
    part: Part
    stage: str
    #: A dry run reads a stage of an earlier amendment in the place of the stage
    #: of the part. It does not check the frozen files or the builder manifest.
    dry: bool = False
    #: The stage may lack runs (a first run, or a part of the stage).
    partial: bool = False
    #: A run with no results counts as a failure of gate T.
    count_missing: bool = False

    @property
    def label(self) -> str:
        """The name of the stage in the file names of the reports."""
        return f"{self.part.stage}_dry_{self.stage}" if self.dry else self.stage


@dataclasses.dataclass
class Read:
    """The runs of one stage after the gates."""

    job: Job
    new: analyze_e.Tables
    #: One row for each run with results: recipe, class set, cell, validation
    #: accuracy, the image counts of its final evaluation, and its times.
    facts: pd.DataFrame
    #: The inputs of each run at its final checkpoint.
    last: pd.DataFrame
    #: The runs that pass gate T, in the order of `last`.
    kept: list[str]
    sections: list[tuple[str, str]]
    #: Why the stage gives no reading. Empty if every gate passes.
    stop: str


@dataclasses.dataclass
class Target:
    """One target of a part, for the runs that pass gate T."""

    name: str
    title: str
    sets: tuple[str, ...]
    #: Mean correct-only AUROC of each score over the sets, in points, per run.
    scores: pd.DataFrame
    #: The regret of each choice per run, with its recipe and its class set.
    single: pd.DataFrame
    #: The regret of each choice per unit of the part.
    units: pd.DataFrame


def set_of(recipe: str) -> int:
    """Number of the class set of a recipe.

    A recipe of amendment A20 has the number inside its image source. A recipe of
    an earlier amendment has the number of `analyze_s.set_of` (dry runs).
    """
    found = a20_set_of(recipe)
    return an.set_of(recipe) if found is None else found[1]


# ---- gate D: the frozen files, the manifest of the builder, and each run ----


def frozen_inputs() -> list[str]:
    """Problems with the frozen recipes and class sets. Empty if there are none."""
    return [f"`{path.name}` does not have the recorded hash"
            for path, wanted in ((A20_RECIPES_PATH, RECIPES_SHA256),
                                 (A20_CLASS_SETS_PATH, CLASS_SETS_SHA256))
            if not path.exists() or rules.file_hash(path) != wanted]


def wanted_counts(part: Part, frozen: dict, entry: dict) -> dict[str, dict[str, int]]:
    """The images of each class that a class set must have, by the frozen file.

    Food-101 takes the official split. An organ takes at most the frozen number of
    images, and all of its images if it has fewer.
    """
    if part.source == "food101":
        return {split: dict.fromkeys(entry["classes"], count) for split, count in (
            ("train", dc.FOOD101_TRAIN), ("val", dc.FOOD101_VAL))}
    caps = {"train": frozen["train_images_per_class"],
            "val": frozen["val_images_per_class"]}
    return {split: {name: min(cap, entry["available"][split][name])
                    for name in entry["classes"]} for split, cap in caps.items()}


def ood_problems(entries: dict, names: tuple[str, ...]) -> list[str]:
    """The medical OOD sets of a manifest that do not have the planned images."""
    return [f"the OOD set {name} does not have the images of the plan"
            for name in names
            if name not in entries or not 0 < entries[name]["used"] == min(
                entries[name]["images"], EXTRA_LIMIT)]


def manifest_problems(manifest: dict, part: Part) -> list[str]:
    """Where the manifest of the builder differs from the frozen class sets: the
    hash of the file, the classes, and the image counts. Empty if nowhere."""
    frozen = dc.load(part.source)
    organs = part.source == "organamnist"
    wanted = {"amendment": "A20", "source": part.source, "gate_d": True,
              "class_sets_sha256": CLASS_SETS_SHA256,
              "class_list_sha256": frozen["class_list_sha256"], "size": IMAGE_SIZE,
              **({"seed": dc.SEED, "ood_limit": EXTRA_LIMIT} if organs else {})}
    problems = [f"`{key}` is {manifest.get(key)!r}, not {value!r}"
                for key, value in wanted.items() if manifest.get(key) != value]
    sets = manifest.get("sets", {})
    if sorted(sets) != sorted(frozen["sets"]):
        return [*problems, "the class sets are not those of the frozen file"]
    for number, classes in frozen["sets"].items():
        entry = sets[number]
        if entry["classes"] != classes:
            problems.append(f"set {number}: the classes are not the frozen ones")
        elif entry["counts"] != wanted_counts(part, frozen, entry):
            problems.append(f"set {number}: the image counts are not the planned ones")
        if organs:
            if entry["left_out"] != frozen["left_out"][number]:
                problems.append(f"set {number}: the left-out organ is not the "
                                "frozen one")
            problems += [f"set {number}: {text}"
                         for text in ood_problems(entry["ood"], A20_MEDICAL_NEAR)]
    if organs:
        problems += ood_problems(manifest["ood"], A20_MEDICAL_FAR)
    return problems


def run_problems(job: Job, facts: pd.DataFrame, manifest: dict,
                 images: dict[str, int]) -> pd.DataFrame:
    """The runs whose settings, classes, or image counts are not those of their
    recipe and class set.

    `analyze_p.gate_d` checks the settings and the classes. It compares the number
    of training images with the one of amendment A14, so it runs here with the
    number of the class set of the run, from the manifest of the builder. Every
    other field of the recipe that `meta.json` records is compared too.
    """
    found: dict[str, list[str]] = {}
    for number, group in facts.groupby("set"):
        entry = manifest["sets"][str(number)]
        train, val = (sum(entry["counts"][split].values())
                      for split in ("train", "val"))
        with mock.patch.object(ap, "A14_TRAIN_IMAGES", train):
            wrong = ap.gate_d(job.root, list(group.index))
        for run, problem in zip(wrong["run"], wrong["problem"]):
            found.setdefault(run, []).append(problem)
        medical = required_sets(group["recipe"].iloc[0])
        used = {**manifest.get("ood", {}), **entry.get("ood", {})}
        wanted = {"train": train, "val": val,
                  **{name: images[name] for name in az.every_set()},
                  **{name: used[name]["used"] for name in medical}}
        for run, recipe, counts in zip(group.index, group["recipe"], group["counts"]):
            folder = Path(job.root) / "runs" / run
            # A run that records no flip is of the earlier code, which had the flip.
            meta = {"flip": True, **json.loads((folder / "meta.json").read_text())}
            other = [field.name for field in dataclasses.fields(RECIPES[recipe])
                     if field.name not in ap.SETTINGS and field.name in meta
                     and meta[field.name] != getattr(RECIPES[recipe], field.name)]
            other += [f"image count of {name}" for name, count in wanted.items()
                      if counts.get(name) != count]
            path = folder / "manifest.json"
            if not path.exists() or json.loads(path.read_text()).get(
                    "imagenette") != entry["counts"]:
                other.append("the ID images of manifest.json")
            if other:
                found.setdefault(run, []).append(", ".join(other))
    return pd.DataFrame([{"run": run, "problem": ", ".join(problems)}
                         for run, problems in sorted(found.items())],
                        columns=["run", "problem"])


def gate_d(job: Job, facts: pd.DataFrame, images: dict[str, int]
           ) -> tuple[list[str], pd.DataFrame]:
    """Gate D of a part.

    Args:
        facts: One row for each run, from `run_facts`.
        images: The image counts of the frozen file of amendment A15. A run must
            have its OOD sets with these counts.

    Returns:
        The problems of the frozen files and of the manifest of the builder, and
        one row for each run with a problem. The runs are checked only if the
        files have no problem.
    """
    none = pd.DataFrame(columns=["run", "problem"])
    problems = frozen_inputs()
    path = Path(job.root) / job.part.manifest
    if not path.exists():
        return [*problems, f"`{path.name}` is not under the results root"], none
    manifest = json.loads(path.read_text())
    try:
        problems += [f"`{path.name}`: {text}"
                     for text in manifest_problems(manifest, job.part)]
    except (KeyError, TypeError):
        problems.append(f"`{path.name}` does not have the fields of the builder")
    if problems:
        return problems, none
    return problems, run_problems(job, facts, manifest, images)


# ---- the runs of a stage and their gates ----


def run_facts(root: Path, runs: list[str]) -> pd.DataFrame:
    """One row for each run: its recipe, class set, and cell, the image counts of
    its final evaluation, and its times."""
    tag = results_folder(DEFAULT_PRECISION, suite=analyze_c.SUITE)
    rows = []
    for run in runs:
        folder = Path(root) / "runs" / run
        out = json.loads(max((folder / tag).glob("epoch_*.json")).read_text())
        log = folder / "train_log.csv"
        recipe = parse_run(run).recipe
        rows.append({
            "run": run, "recipe": recipe, "set": set_of(recipe),
            "cell": an.cell_of(recipe), "counts": out["counts"],
            "eval_seconds": out.get("seconds", np.nan),
            "train_minutes": (pd.read_csv(log)["seconds"].sum() / 60
                              if log.exists() else np.nan)})
    return pd.DataFrame(rows).set_index("run")


def equal_counts(facts: pd.DataFrame, names: tuple[str, ...]) -> dict[str, int]:
    """The image counts of some sets in the given runs.

    Raises:
        SystemExit: If the runs do not have equal counts.
    """
    found = {name: {int(counts[name]) for counts in facts["counts"]}
             for name in names}
    if any(len(values) != 1 for values in found.values()):
        raise SystemExit("the runs of one class set do not have equal image "
                         f"counts: {found}")
    return {name: values.pop() for name, values in found.items()}


def gate_m(new: analyze_e.Tables, facts: pd.DataFrame) -> tuple[float, int]:
    """Gate M: the stored target against the derived one.

    The image counts enter the derived target, and a class set has its own
    counts, so each class set is compared alone. An OrganAMNIST run also has its
    medical sets compared.

    Returns:
        The largest difference, and the rows that could not be compared.
    """
    gap, skipped = 0.0, 0
    for _, group in facts.groupby("set"):
        medical = required_sets(group["recipe"].iloc[0])
        counts = equal_counts(group, ("val", *az.every_set(), *medical))
        tables = ai.keep(new, list(group.index))
        found = [az.metric_gap(tables, counts)]
        if medical:
            found.append(ai.metric_gap(tables, counts, medical))
        gap = max(gap, *(value for value, _ in found))
        skipped += sum(lost for _, lost in found)
    return gap, skipped


def read_stage(job: Job, images: dict[str, int]) -> Read:
    """The runs of a stage with gates D, S, T, and M. No regret is read.

    Args:
        images: The image counts of the frozen file of amendment A15.

    Raises:
        SystemExit: If no run has results, or if the stage must be complete and a
            run has no results.
    """
    new = analyze_h.read_stage(job.root, (job.stage,))
    if new.metrics.empty:
        raise SystemExit(f"no results of stage {job.stage} under {job.root}/runs")
    meta, _, metrics = at.cells(new)
    last = metrics[analyze_c.final_mask(meta)].droplevel("epoch")
    planned = [spec.name for spec in STAGES[job.stage]]
    missing = sorted(set(planned) - set(last.index))
    if missing and not (job.partial or job.count_missing):
        raise SystemExit(f"stage {job.stage} is not complete; runs with no "
                         f"results: {', '.join(missing)}")
    facts = run_facts(job.root, list(last.index)).assign(
        val_accuracy=last["clock/val_accuracy"])
    accuracy = facts["val_accuracy"]
    paragraphs = [
        f"{len(facts)} of {len(planned)} runs of stage `{job.stage}` have results, "
        f"in {facts['set'].nunique()} class sets."
        + (f" Runs with no results: {', '.join(missing)}." if missing else "")]
    problems: list[str] = []
    if job.dry:
        wrong = ap.gate_d(job.root, list(facts.index))
    else:
        problems, wrong = gate_d(job, facts, images)
    passes = not problems and wrong.empty
    paragraphs.append("**Gate D passes.** " + (
        "Dry run: the frozen files of amendment A20 and the manifest of the "
        "builder are not checked. Every run has the settings of its recipe and "
        "the classes of its ID set." if job.dry else
        f"`{A20_RECIPES_PATH.name}` and `{A20_CLASS_SETS_PATH.name}` have the "
        f"recorded hashes. The manifest of the builder (`{job.part.manifest}`) has "
        "the hash, the classes, and the image counts of the frozen class sets. "
        "Every run has the settings of its recipe, the classes and the image "
        "counts of its class set, and the OOD sets of amendment A15 with their "
        "image counts.") if passes else
        "**Gate D fails.**" + "".join(f"\n- {item}" for item in problems)
        + ("" if wrong.empty else "\n\n" + block(wrong)))
    failures = ar.score_failures(new)
    paragraphs.append(
        "**Gate S passes.** Every score has a finite value at the final checkpoint "
        "of every run." if failures.empty else
        "**Gate S fails.** Final checkpoints with a score that has an error or a "
        "non-finite value:\n\n" + block(failures))
    # The rule for class sets needs every run. A pilot has two runs for a class set.
    if job.stage == PILOT_STAGE or (missing and job.partial):
        failed = sorted(facts.loc[accuracy < az.MIN_ACCURACY, "recipe"])
        kept, decided = facts[~facts["recipe"].isin(failed)], True
        by_sets = ("The rule for class sets is not read: the stage is a pilot or "
                   "is not complete.")
    else:
        sets = len({set_of(parse_run(name).recipe) for name in planned})
        kept, failed, small, decided = an.gate_t(facts[["recipe", "set"]], accuracy,
                                                 sets)
        by_sets = (
            f"Class sets that leave, with fewer than {an.MIN_RECIPES} recipes: "
            f"{', '.join(str(number) for number in small) or 'none'}. "
            f"{kept['set'].nunique()} of {sets} class sets stay, with {len(kept)} "
            "runs." + ("" if decided else " More than a quarter of the class sets "
                       "leave. **The test is not decided.**"))
    paragraphs.append(
        f"**Gate T.** A run passes with a validation accuracy of at least "
        f"{az.MIN_ACCURACY:.0%} (lowest: {accuracy.min():.3f}, mean: "
        f"{accuracy.mean():.3f}). Recipes that leave: {', '.join(failed) or 'none'}. "
        + by_sets + "\n\n" + block(facts.groupby("set")["val_accuracy"].agg(
            ["size", "mean", "min"]).reset_index(), 3))
    gap, skipped = gate_m(new, facts) if passes and failures.empty else (np.nan, 0)
    paragraphs.append(
        "**Gate M is not read,** because gate D or gate S fails." if np.isnan(gap)
        else f"**Gate M {'passes' if gap <= az.METRIC_LIMIT else 'fails'}** on the "
        "sets of every target. Largest difference between the stored and the "
        f"derived target: {gap:.2e} (limit {az.METRIC_LIMIT:.0e}). Rows that could "
        f"not be compared: {skipped}.")
    paragraphs.append(
        f"**Times.** Training: {facts['train_minutes'].mean():.1f} minutes for a "
        f"run on average, {facts['train_minutes'].sum() / 60:.1f} hours in total. "
        "Evaluation of the final checkpoint: "
        f"{facts['eval_seconds'].mean():.0f} seconds on average.")
    stop = ("" if passes else "gate D fails") or (
        "" if failures.empty else "gate S fails") or (
        "" if gap <= az.METRIC_LIMIT else "gate M fails") or (
        "" if decided else "gate T: too many class sets leave")
    return Read(job, new, facts, last, list(kept.index),
                [("Frozen files and gates", "\n\n".join(paragraphs))], stop)


# ---- the pilot of OrganAMNIST: the room to select ----


def target_scores(new: analyze_e.Tables, sets: tuple[str, ...]) -> pd.DataFrame:
    """Mean stored correct-only AUROC of each score over `sets`, in points, for
    each run at its final checkpoint."""
    meta = at.cells(new)[0]
    scores = az.group_scores(az.stored(new, sets), sets, meta.index)
    return scores[analyze_c.final_mask(meta)].droplevel("epoch")


def room_table(scores: pd.DataFrame, fixed: str) -> pd.DataFrame:
    """For each run: the best score, its AUROC, and the regret of the fixed score."""
    best = scores.max(axis=1)
    return pd.DataFrame({"best_score": scores.idxmax(axis=1), "best_auroc": best,
                         "fixed_auroc": scores[fixed],
                         "regret_fixed": best - scores[fixed]})


def has_room(regret: pd.Series) -> bool:
    """The rule of the pilot: a target has no room if the regret of the fixed
    score is at most 0.5 point in every run."""
    return not bool((regret <= ROOM).all())


def room_sections(new: analyze_e.Tables, fixed: str
                  ) -> tuple[list[tuple[str, str]], dict[str, bool]]:
    """One section for each target, and if the target has room."""
    sections, rooms = [], {}
    for name, (title, sets) in TARGETS.items():
        table = room_table(target_scores(new, sets), fixed)
        rooms[name] = has_room(table["regret_fixed"])
        sections.append((f"Target `{name}`: {title}", (
            f"Sets: {', '.join(sets)}. Mean correct-only AUROC over the sets at "
            "the final checkpoint, in points. `regret_fixed` is the best score "
            f"minus the frozen fixed score {fixed}:\n\n"
            + block(table.reset_index(), 2)
            + f"\n\nLargest regret of the fixed score: "
            f"{table['regret_fixed'].max():.2f} (limit {ROOM:g}). Lowest AUROC of "
            f"the best score: {table['best_auroc'].min():.2f}.\n\n**Target "
            f"`{name}`: " + ("there is room to select. The target gets a test.**"
                             if rooms[name] else
                             "no room. The target gets no test.**"))))
    return sections, rooms


def room_report(job: Job, a15: dict) -> tuple[str, str]:
    """The report of the pilot, and why it has no reading (empty if it has one)."""
    read = read_stage(job, a15["images"])
    sections = list(read.sections)
    if not read.stop:
        low = sorted(set(read.facts.index) - set(read.kept))
        found, rooms = room_sections(read.new,
                                     a15["groups"][az.PRIMARY][an.ONE])
        left = [name for name, room in rooms.items() if room]
        sections += found
        sections.append(("The targets of the test", (
            ("No target has room: by the plan, stage `g` does not run."
             if not left else
             f"Targets with room: {', '.join(left)}. Stage `g` runs, and its test "
             f"takes `--targets {' '.join(left)}`.")
            + (f" Runs below the accuracy of gate T: {', '.join(low)}. The rule "
               "of the pilot has no condition on the accuracy, so they count."
               if low else ""))))
    lead = ("The four runs of the pilot are not test runs. The rule was fixed in "
            f"the plan: a target has no room, and gets no test, if the regret of "
            f"the fixed score is at most {ROOM:g} point in all four runs.")
    return report_text(job, "the room to select in the pilot", lead,
                       sections), read.stop


# ---- rule 2: the frozen file and the tables for its fit ----


def build_tab(root: Path) -> dict:
    """The content of the frozen file of rule 2.

    The fit rows are those of the fit named `frozen` of
    `analyze_tabrule.bed_a15`. The texts of the learner are those of the frozen
    file of amendment A18.

    Raises:
        SystemExit: If the fit rows have weights, or if their number is not the
            one of the frozen file of amendment A15.
    """
    fold = next(fold for fold in tr.bed_a15(root).folds if fold.name == "frozen")
    group = an.load(an.RULES_S_PATH)["groups"][az.PRIMARY]
    if not (fold.weights == 1).all() or len(fold.weights) != group["final_rows"]:
        raise SystemExit("the fit rows are not the final checkpoints of the "
                         f"{group['final_rows']} runs of amendment A15, with no "
                         "row weights")
    learner = json.loads(al.TAB_PATH.read_text())
    return {"amendment": "A20",
            "beds": {name: part.bed for name, part in PARTS.items()},
            "learner": TAB, "seed": 0, "package": al.TAB_PACKAGE,
            "fit_script": al.TAB_SCRIPT, "settings": learner["settings"],
            "choice": learner["choice"],
            "reported": {"second_learner": SECOND, "seeds": list(SEEDS),
                         "controls": ["forest", CHECK]},
            "rules_file": an.RULES_S_PATH.name,
            "rules_sha256": rules.file_hash(an.RULES_S_PATH),
            "transform": f"the transform of the rule `{RIDGE}` of the far sets",
            "target": group["sets"], "fit_rows": int(fold.x_fit.shape[0]),
            "inputs": int(fold.x_fit.shape[1]), "targets": int(fold.y_fit.shape[1]),
            "fit_sha256": al.fit_hash(fold)}


def freeze_report(spec: dict, path: Path) -> str:
    """The text that records the frozen file of rule 2."""
    return (
        f"# Amendment A20: the frozen file of rule 2\n\nFile `{path.name}`, SHA-256 "
        f"`{rules.file_hash(path)}`.\n\n- Learner: {spec['learner']}, seed "
        f"{spec['seed']} ({spec['package']}; {spec['settings']}).\n- Fit rows: "
        f"{spec['fit_rows']}, with {spec['inputs']} inputs and {spec['targets']} "
        f"targets. SHA-256 of the fit rows: `{spec['fit_sha256']}`.\n- The fit "
        f"rows have {spec['transform']} in `{spec['rules_file']}` (SHA-256 "
        f"`{spec['rules_sha256']}`), and no row weights.\n- Fit script: "
        f"{spec['fit_script']}.\n- Choice: {spec['choice']}.\n- Reported with no "
        f"letter: {spec['reported']['second_learner']}, the seeds "
        f"{spec['reported']['seeds']}, and the controls "
        f"{spec['reported']['controls']}.\n")


def fit_tables(root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The raw inputs and the far targets of the fit rows of amendment A15: the
    final checkpoint of each training run with the usual number of epochs.

    `tab_bed` checks the hash of these rows against the frozen file, which holds
    the hash of the rows of `analyze_tabrule.bed_a15`.
    """
    sets = az.GROUPS[az.PRIMARY]
    tables, counts = an.training(root)
    meta, _, metrics = at.cells(tables)
    final = an.usual_final(meta)
    scores = az.group_scores(az.aimed(tables, counts, sets), sets, meta.index)
    return metrics[final].droplevel("epoch"), scores[final].droplevel("epoch")


def fold_of(name: str, rule: rules.RidgeRule,
            fit: tuple[pd.DataFrame, pd.DataFrame], inputs: pd.DataFrame) -> tr.Fold:
    """The tables of one fit with no row weights, and the inputs of its test rows.

    Raises:
        SystemExit: If a table has a value that is not finite.
    """
    try:
        return tr.fold_of(name, rule, fit[0], fit[1], np.ones(len(fit[0])), inputs)
    except ValueError as error:
        raise SystemExit(str(error)) from error


def unit_of(read: Read) -> pd.Series:
    """The unit of each run that passes gate T."""
    facts = read.facts.loc[read.kept]
    return (facts["set"].astype(str) if read.job.part.unit == SET
            else facts["recipe"])


def tab_bed(read: Read, rule: rules.RidgeRule, spec: dict,
            fit: tuple[pd.DataFrame, pd.DataFrame]) -> tr.Bed:
    """The bed of the frozen fit: the fit rows of amendment A15, with the runs
    that pass the gates as the test rows. It holds no target of a new run.

    Raises:
        SystemExit: If the fit rows are not the frozen ones, or if the ridge
            regression from the tables does not give the choices of the frozen
            rule (the path gate).
    """
    inputs = read.last.loc[read.kept]
    fold = fold_of("frozen", rule, fit, inputs)
    if al.fit_hash(fold) != spec["fit_sha256"]:
        raise SystemExit("the fit rows of the second learner are not those of "
                         f"{TAB_PATH.name}")
    if tr.picks_of(tr.ridge_predictions(fold), rule.csfs) != rule.choose(inputs):
        raise SystemExit("the path gate fails: the ridge regression from the "
                         "tables does not give the choices of the frozen rule")
    empty = pd.DataFrame(index=inputs.index)
    return tr.Bed(read.job.part.bed, f"A20, {read.job.part.title}: the fit rows of "
                  "amendment A15, on the new runs", read.job.part.unit,
                  list(rule.csfs), empty, unit_of(read), empty, [fold])


def cross_bed(read: Read, csfs: list[str], fit: tuple[pd.DataFrame, pd.DataFrame]
              ) -> tr.Bed:
    """The bed with one fit for each class set left out: on the fit rows of
    amendment A15 and the runs of the other class sets, with the runs of the class
    set as the test rows. These fits have the far target of new runs in their fit
    rows. Each fit has its own ridge rule, and so its own transform of the inputs.

    Raises:
        SystemExit: If the ridge regression from the tables of a fit does not give
            the choices of its rule.
    """
    inputs, sets = read.last.loc[read.kept], read.facts.loc[read.kept, "set"]
    scores = target_scores(read.new, az.GROUPS[az.PRIMARY]).loc[read.kept, csfs]
    folds = []
    for number in sorted(sets.unique()):
        test = (sets == number).to_numpy()
        both = (pd.concat([inputs[~test], fit[0]]),
                pd.concat([scores[~test], fit[1][csfs]]))
        rule = rules.fit_ridge_rule(both[0], both[1], an.statistics_columns(both[0]))
        fold = fold_of(str(number), rule, both, inputs[test])
        if tr.picks_of(tr.ridge_predictions(fold), csfs) != rule.choose(inputs[test]):
            raise SystemExit(f"the path gate fails in the fit without class set "
                             f"{number}")
        folds.append(fold)
    empty = pd.DataFrame(index=inputs.index)
    return tr.Bed(read.job.part.cross, f"A20, {read.job.part.title}: a fit with "
                  "each class set left out", read.job.part.unit, csfs, empty,
                  unit_of(read), empty, folds)


def beds_of(read: Read, a15: dict, spec: dict,
            fit: tuple[pd.DataFrame, pd.DataFrame]) -> list[tr.Bed]:
    """The beds of the tables file of a part: the frozen fit, and for Food-101
    the fits with each class set left out."""
    rule = a15["groups"][az.PRIMARY]["rules"][RIDGE]
    beds = [tab_bed(read, rule, spec, fit)]
    if read.job.part.cross:
        beds.append(cross_bed(read, list(rule.csfs), fit))
    return beds


def export_tab(read: Read, beds: list[tr.Bed], out: Path) -> str:
    """Write the tables for the fit of the second learner. No regret is computed."""
    arrays = tr.arrays_of(beds)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **arrays)  # type: ignore[arg-type]
    fold = beds[0].folds[0]
    lines = [(
        f"- Bed `{beds[0].name}`: one fit with {fold.x_fit.shape[0]} rows, "
        f"{fold.x_fit.shape[1]} inputs, and {fold.y_fit.shape[1]} targets. The fit "
        f"rows have the hash of `{TAB_PATH.name}`. Test rows: the "
        f"{len(fold.test_ids)} runs that pass the gates, in "
        f"{read.facts.loc[read.kept, 'set'].nunique()} class sets. Only their "
        "inputs are in the file."), (
        "- Path gate: the ridge regression from the tables gives the choice of the "
        f"frozen rule for {len(fold.test_ids)} of {len(fold.test_ids)} runs.")]
    if len(beds) > 1:
        rows = [len(item.x_fit) for item in beds[1].folds]
        lines.append(
            f"- Bed `{beds[1].name}`: {len(rows)} fits, each with one class set "
            f"left out, with {min(rows)} to {max(rows)} rows. These fits have "
            "targets of the new runs as fit rows (a planned secondary reading). No "
            "regret was computed in this step.")
    return report_text(read.job, "the tables for the second learner", "",
                       [*read.sections, ("Tables", "\n".join(lines) + (
                           f"\n- Content hash of the tables: "
                           f"`{arrays['content_sha256']}`.\n- File: `{out}`."))])


def stand_in(beds: list[tr.Bed]) -> tuple[dict[str, np.ndarray], list[str]]:
    """Dry runs only: the ridge regression from the tables in the place of the
    predictions of the second learner, for every fit."""
    learners = [TAB, CHECK]
    return {f"{learner}.{bed.name}.{number:03d}": tr.ridge_predictions(fold)
            for learner in learners for bed in beds
            for number, fold in enumerate(bed.folds)}, learners


# ---- the choices and their regret ----


def direct_picks(new: analyze_e.Tables, index: pd.Index) -> pd.DataFrame:
    """The two direct choices of each run, from the AUROC of each score on its
    stand-in tasks at the final checkpoint (`analyze_l.direct_pick`)."""
    metrics = new.metrics
    final = metrics["epoch"] == metrics.groupby("run")["epoch"].transform("max")
    tables = analyze_e.Tables(**{**vars(new), "metrics": metrics[final]})
    tasks = tuple(dict.fromkeys(task for chosen, _ in DIRECT.values()
                                for task in chosen))
    values = al.task_tables(tables, tasks)
    return pd.DataFrame({name: al.direct_pick(values, chosen, merit).reindex(index)
                         for name, (chosen, merit) in DIRECT.items()}, index=index)


def units_of(single: pd.DataFrame, unit: str) -> pd.DataFrame:
    """The regret of each choice with the class set or the recipe as the unit."""
    if unit == SET:
        return an.by_set(single)
    return single.set_index("recipe").drop(columns="set")


def target_of(read: Read, picks: pd.DataFrame, name: str, title: str,
              sets: tuple[str, ...]) -> Target:
    """The regret of every choice of `picks` on one target."""
    scores = target_scores(read.new, sets).loc[read.kept]
    single = an.regret_table(picks.loc[read.kept], scores)
    single["set"] = [set_of(recipe) for recipe in single["recipe"]]
    return Target(name, title, tuple(sets), scores, single,
                  units_of(single, read.job.part.unit))


def letter(units: pd.DataFrame, name: str) -> str:
    """A, H, or F for one rule against the choice by cell, by the decision rule
    of amendment A15 (`analyze_s.outcome`)."""
    return an.outcome(units[[name, an.BY_CELL]].rename(columns={name: an.RULE}))


def held(units: pd.DataFrame, name: str) -> str:
    """The sentence of `holds` for one choice."""
    return (f"{'yes' if an.holds(units, name) else 'no'} (mean "
            f"{units[name].mean():.2f}, above {az.HOLD:g} point in "
            f"{int((units[name] > az.HOLD).sum())} of {len(units)} units)")


def rule_line(units: pd.DataFrame, name: str, label: str,
              description: bool = False) -> str:
    """One rule on one table of units: holds, adds, and the letter."""
    found = an.adds(units, name, an.BY_CELL)
    text = (f"- **{label}.** It holds: {held(units, name)}. It adds to the choice "
            f"by cell: {an.sentence(found)}.")
    if found["supported"] and not found["p"] < ap.MARGIN:
        text += (f" The interval lies below 0 and the sign-flip p is not below "
                 f"{ap.MARGIN:g}: the gain is at the margin.")
    if description:
        return (text + " By the rules of the letter (a description): "
                f"{letter(units, name)}.")
    return text + f" **Letter: {letter(units, name)}.**"


def letters_section(target: Target, read: Read, group: dict,
                    ridge_stands_in: bool = False) -> str:
    """The two outcome letters of one target.

    Args:
        group: The far target of the frozen file of amendment A15.
        ridge_stands_in: A dry run with the ridge regression from the tables in
            the place of the predictions of the second learner.
    """
    units, unit = target.units, read.job.part.unit
    shown = [name for name in SHOWN if name in units]
    return (
        f"Target: {target.title} ({', '.join(target.sets)}), with the correct-only "
        f"AUROC at the final checkpoint. Regret in points. Unit: the {unit}"
        + (" (the mean of its runs)" if unit == SET else "")
        + f", {len(units)} units from {len(target.single)} runs. Choice by cell: "
        f"{group[an.BY_CELL]}. Fixed score: {group[an.ONE]}. `{RIDGE}` is rule 1 "
        f"and `{TAB}` is rule 2:\n\n" + block(units[shown].reset_index(), 2)
        + "\n\nMeans: " + ", ".join(f"{name} {units[name].mean():.2f}"
                                    for name in shown)
        + "\n\n" + "\n".join(rule_line(units, name, label)
                             for name, label in RULES.items())
        + f"\n- The choice by cell holds: {held(units, an.BY_CELL)}."
        + (("\n- Dry run: the ridge regression from the tables is in the place of "
            "the predictions of TabPFN, so rule 2 repeats rule 1.")
           if ridge_stands_in else "")
        + f"\n\n**Outcome letters on the target `{target.name}`. Rule 1 (ridge): "
        f"{letter(units, RIDGE)}. Rule 2 (TabPFN-3.5): {letter(units, TAB)}.**\n\n"
        "The plan has two letters for a target, one for each rule, and no "
        "correction for the two chances. A claim names its rule.")


def difference_section(target: Target, picks: pd.DataFrame) -> str:
    """The difference of the two rules, with the label of amendment A18."""
    runs = target.single.index
    same = int((picks.loc[runs, TAB] == picks.loc[runs, RIDGE]).sum())
    label = al.label_p(target.units.rename(columns={RIDGE: al.RULE}), TAB)
    return (f"Rule 2 against rule 1: "
            f"{an.sentence(an.adds(target.units, TAB, RIDGE))}. The two rules have "
            f"the same choice in {same} of {len(runs)} runs.\n\n**Planned "
            f"comparison P: {label}.**")


def learners_section(target: Target, picks: pd.DataFrame, learners: list[str]
                     ) -> str:
    """Every learner of the predictions file on the frozen fit."""
    units, runs = target.units, target.single.index
    done = [name for name in learners if name in units]
    rows = []
    for name in done:
        ridge, cell = an.adds(units, name, RIDGE), an.adds(units, name, an.BY_CELL)
        rows.append({
            "learner": name, "regret": units[name].mean(),
            "above_1": int((units[name] > az.HOLD).sum()),
            "holds": an.holds(units, name), "minus_ridge": ridge["difference"],
            "low": ridge["low"], "high": ridge["high"],
            "minus_by_cell": (f"{cell['difference']:.2f} ({cell['low']:.2f} to "
                              f"{cell['high']:.2f})"),
            "letter": letter(units, name).split(",")[0],
            "same_choice": float((picks.loc[runs, name]
                                  == picks.loc[runs, RIDGE]).mean())})
    text = ("Each learner has the inputs, the target, and the fit rows of the "
            "frozen ridge rule. `minus_ridge` is the paired difference to rule 1, "
            "with its 95% interval. `same_choice` is the share of runs with the "
            "choice of rule 1. The letter of a learner other than rule 2 is a "
            "description:\n\n" + block(pd.DataFrame(rows), 2))
    if CHECK in done and (units[CHECK] - units[RIDGE]).abs().max() > 1e-9:
        text += ("\n\n**The ridge regression of the fit step differs from the "
                 "frozen rule. Do not read the learners.**")
    seeds = [tr.seed_name(TAB, seed) for seed in SEEDS]
    if all(name in done for name in seeds):
        means = units[seeds].mean()
        text += (f"\n\nSeeds {SEEDS[0]} to {SEEDS[-1]} of {TAB}: mean regret "
                 f"{means.min():.2f} to {means.max():.2f}. The rule holds for "
                 f"{int(sum(an.holds(units, name) for name in seeds))} of "
                 f"{len(seeds)} seeds.")
    missing = [name for name in learners if name not in done]
    if missing:
        text += ("\n\nLearners with predictions that are missing or not finite: "
                 + ", ".join(missing) + ".")
    return text


def simple_section(target: Target, group: dict) -> str:
    """The fixed score and the choice by cell alone, and the direct choices."""
    units = target.units
    lines = [
        f"- The fixed score ({group[an.ONE]}) holds: {held(units, an.ONE)}.",
        f"- The choice by cell holds: {held(units, an.BY_CELL)}.",
        ("- The choice by cell against the fixed score: "
         f"{an.sentence(an.adds(units, an.BY_CELL, an.ONE))}.")]
    lines += [f"- Rule {number} against the fixed score: "
              f"{an.sentence(an.adds(units, name, an.ONE))}."
              for number, name in enumerate(RULES, 1)]
    for choice in DIRECT:
        lines.append(f"- The direct choice `{choice}` holds: {held(units, choice)}.")
        lines += [f"- Rule {number} against `{choice}`: "
                  f"{an.sentence(an.adds(units, name, choice))}."
                  for number, name in enumerate(RULES, 1)]
    return ("`mean_auroc_3` takes the score with the best mean AUROC on the three "
            "stand-in tasks of the run (ID errors, class blends, shuffled patches). "
            "`maximin_3` takes the score with the best worst rank on them. Neither "
            "has a fit.\n\n" + "\n".join(lines))


def cells_section(target: Target, read: Read) -> str:
    """The mean regret of each choice by cell of kind and label smoothing."""
    single = target.single
    cells = read.facts.loc[single.index, "cell"]
    shown = [name for name in SHOWN if name in single]
    table = single.groupby(cells)[shown].mean().assign(runs=cells.value_counts())
    return ("Means over the runs of each cell:\n\n"
            + block(table.rename_axis("cell").reset_index(), 2))


def augrc_section(target: Target, read: Read, picks: pd.DataFrame) -> str:
    """The regret in AUGRC points of the two rules and of the simple choices."""
    if "augrc_correct" not in read.new.metrics:
        return "**No reading:** the runs do not store the correct-only AUGRC."
    runs = target.single.index
    found: dict[str, float] = {}
    for first, second in ((RIDGE, an.BY_CELL), (TAB, an.ONE)):
        table = az.augrc_regret(read.new, target.sets, picks.loc[
            runs, [first, second]].rename(columns={first: az.RULE, second: az.ONE}),
            target.scores)
        found |= {first: table[az.RULE].mean(), second: table[az.ONE].mean()}
    return ("Regret in AUGRC points, means over the runs: "
            + ", ".join(f"{name} {value:.3f}" for name, value in found.items())
            + f". Runs where the best score by AUGRC is not the best by AUROC: "
            f"{int(table['other_order'].sum())} of {len(table)}.")


def outside(fold: tr.Fold) -> pd.Series:
    """For each test row of a fit, the number of inputs outside the range of the
    fit rows."""
    low, high = fold.x_fit.min(axis=0), fold.x_fit.max(axis=0)
    return pd.Series(((fold.x_test < low) | (fold.x_test > high)).sum(axis=1),
                     index=fold.test_ids)


def range_section(target: Target, count: pd.Series, inputs: int) -> str:
    """The count of inputs outside the range of the fit rows, and the regret of
    the two rules by that count."""
    count = count.loc[target.single.index]
    limit = al.OUTSIDE_LIMIT
    band = pd.cut(count, [-1, 0, limit, max(inputs, limit + 1)], labels=[
        "none", f"1 to {limit}", f"more than {limit}"])
    table = target.single.groupby(band, observed=True)[
        [RIDGE, TAB, an.BY_CELL]].mean().assign(runs=band.value_counts())
    return (f"A run has {inputs} inputs. Inputs outside the range of the fit "
            f"rows: median {count.median():.0f} for a run, largest "
            f"{count.max()}. Runs with no input outside: {int((count == 0).sum())} "
            f"of {len(count)}. Mean regret on the target `{target.name}` by the "
            "number of inputs outside:\n\n"
            + block(table.reset_index(names="inputs_outside"), 2))


def cross_section(target: Target) -> str:
    """The fit that covers the new source: each class set left out of a fit on
    the fit rows of amendment A15 and the other class sets."""
    units = target.units
    names = {CROSS_RIDGE: ("The ridge rule with each class set left out", RIDGE),
             CROSS_TAB: (f"{TAB} with each class set left out", TAB)}
    lines = []
    for name, (label, frozen) in names.items():
        if name not in units or units[name].isna().any():
            lines.append(f"- **{label}.** No reading: the predictions of the fits "
                         "are missing.")
            continue
        lines.append(rule_line(units, name, label, description=True)
                     + " Against the frozen rule: "
                     f"{an.sentence(an.adds(units, name, frozen))}.")
    return ("Each class set is left out of a fit on the fit rows of amendment A15 "
            "and the runs of the other class sets. This is an estimate inside the "
            "new source, and not a test of a frozen rule. It gives no outcome "
            "letter:\n\n" + "\n".join(lines))


def other_sections(read: Read, picks: pd.DataFrame, a15: dict, old: dict,
                   photo: Target) -> list[tuple[str, str]]:
    """The planned secondary readings of the photograph target on other sets:
    the far target with no OpenImage-O, and the near sets and textures."""
    kept = tuple(name for name in photo.sets if name != LEFT_SET)
    fewer = target_of(read, picks, "far_3", "", kept)
    sections = [(f"The far target with no `{LEFT_SET}` (secondary)", (
        f"Sets: {', '.join(kept)}. The choices are those of the outcome. "
        f"`{LEFT_SET}` can contain food images:\n\n"
        + "\n".join(rule_line(fewer.units, name, label, description=True)
                    for name, label in RULES.items())
        + f"\n- The choice by cell holds: {held(fewer.units, an.BY_CELL)}."))]
    lines = []
    for name, group in a15["groups"].items():
        if name == az.PRIMARY:
            continue
        found = target_of(read, an.target_tables(a15, old, read.new, name)[0],
                          name, "", tuple(group["sets"]))
        lines.append(
            f"- **{name}** (sets: {', '.join(group['sets'])}; choice by cell "
            f"{group[an.BY_CELL]}; fixed score {group[an.ONE]}). The ridge rule of "
            f"this target holds: {held(found.units, RIDGE)}. Against the choice by "
            f"cell: {an.sentence(an.adds(found.units, RIDGE, an.BY_CELL))}. "
            f"Against the fixed score: "
            f"{an.sentence(an.adds(found.units, RIDGE, an.ONE))}. The choice by "
            f"cell holds: {held(found.units, an.BY_CELL)}.")
    if lines:
        sections.append(("Near sets and textures (secondary, no outcome letter)", (
            "Each target has its own frozen ridge rule, choice by cell, and fixed "
            "score in the file of amendment A15. Rule 2 has no fit for these "
            "targets.\n\n" + "\n".join(lines))))
    return sections


def runs_section(read: Read, picks: pd.DataFrame, targets: list[Target],
                 count: pd.Series) -> str:
    """One row for each run that passes gate T."""
    first = targets[0]
    runs = first.single.index
    table = read.facts.loc[runs, ["recipe", "set", "cell"]].assign(
        accuracy=read.facts.loc[runs, "val_accuracy"], outside=count.loc[runs],
        best=first.scores.idxmax(axis=1), ridge=picks.loc[runs, RIDGE],
        tabpfn=picks.loc[runs, TAB], by_cell=picks.loc[runs, an.BY_CELL])
    for target in targets:
        for name in (RIDGE, TAB, an.BY_CELL, an.ONE):
            table[f"{target.name}/{name}"] = target.single[name]
    return ("`outside` is the number of inputs outside the range of the fit rows. "
            "`best` is the best score on the first target. The last columns are "
            "the regret on each target:\n\n" + block(table.reset_index(), 3))


def pilot_check(root: Path, fixed: str, targets: list[str]) -> tuple[str, str]:
    """The targets of the command against the rule of the pilot.

    Returns:
        The sentence for the report, and why the test stops (empty if it goes on).
    """
    pilot = analyze_h.read_stage(root, (PILOT_STAGE,))
    present = set() if pilot.metrics.empty else set(pilot.metrics["run"])
    if present != {spec.name for spec in STAGES[PILOT_STAGE]}:
        return ("The four runs of the pilot are not under the results root, so "
                "the rule of the pilot is not checked here. The targets are those "
                f"of the command: {', '.join(targets)}."), ""
    rooms = room_sections(pilot, fixed)[1]
    left = [name for name, room in rooms.items() if room]
    text = (f"By the rule of the pilot, the targets with room are: "
            f"{', '.join(left) or 'none'}. The targets of the command are: "
            f"{', '.join(targets)}.")
    if sorted(left) != sorted(targets):
        return text, ("the targets of the command are not the targets that the "
                      "pilot leaves")
    return text, ""


def report_text(job: Job, what: str, lead: str, sections: list[tuple[str, str]]
                ) -> str:
    """A report of one part, with its title."""
    return (f"# Amendment A20, {job.part.title}"
            + (f" (dry run on stage {job.stage})" if job.dry else "") + f": {what}\n"
            + (f"\n{lead}\n" if lead else "")
            + "".join(f"\n## {title}\n\n{body}\n" for title, body in sections))


def test_report(job: Job, a15: dict, old: dict, spec: dict, names: list[str],
                paths: list[Path] | None) -> tuple[str, str]:
    """The report of the test of one part, and why it gives no outcome letter
    (an empty text if it gives the letters).

    Args:
        a15: The frozen file of amendment A15.
        old: The frozen file of amendment A12 part 1, for one secondary choice.
        spec: The frozen file of rule 2.
        names: The targets with letters.
        paths: The files with the predictions of the second learner. None in a
            dry run, where the ridge regression from the tables takes their place.

    Raises:
        SystemExit: If the result files or the predictions are not those of the
            protocol.
    """
    read = read_stage(job, a15["images"])
    group = a15["groups"][az.PRIMARY]
    sections = list(read.sections)
    stop = read.stop
    if not stop and job.part.name == "medmnist" and not job.dry:
        note, stop = pilot_check(job.root, group[an.ONE], names)
        sections.append(("The pilot and the targets", note))
    lead = ("Nothing is fitted for an outcome letter. Rule 1 and the simple "
            f"choices come from `{an.RULES_S_PATH.name}`. Rule 2 is "
            f"{spec['learner']} with seed {spec['seed']} ({spec['package']}) on "
            f"the {spec['fit_rows']} fit rows of `{TAB_PATH.name}`. Its choices "
            "were made from the inputs of the runs only.")
    if not stop:
        fit = fit_tables(job.root)
        beds = beds_of(read, a15, spec, fit)
        predictions, learners = stand_in(beds) if paths is None else (
            tr.read_predictions(paths, str(tr.arrays_of(beds)["content_sha256"])))
        chosen = {name: found for name in learners if (found := am.learner_picks(
            predictions, beds[0], name)) is not None}
        if TAB not in chosen:
            stop = f"the predictions of {TAB} are missing or not finite"
    if stop:
        sections.append(("The outcome letters", f"**No outcome letter:** {stop}."))
        return report_text(job, "the two rules on another image source", lead,
                           sections), stop
    picks = an.target_tables(a15, old, read.new, az.PRIMARY)[0]
    picks = picks.assign(**{name: found.reindex(picks.index)
                            for name, found in chosen.items()})
    picks = pd.concat([picks, direct_picks(read.new, picks.index)], axis=1)
    if len(beds) > 1:
        cross = beds[1]
        picks[CROSS_RIDGE] = pd.concat([
            pd.Series(tr.picks_of(tr.ridge_predictions(fold), cross.csfs),
                      index=fold.test_ids) for fold in cross.folds]
        ).reindex(picks.index)
        found = am.learner_picks(predictions, cross, TAB)
        if found is not None:
            picks[CROSS_TAB] = found.reindex(picks.index)
    targets = [target_of(read, picks, name, *TARGETS[name]) for name in names]
    count = outside(beds[0].folds[0])
    inputs = beds[0].folds[0].x_fit.shape[1]
    for target in targets:
        sections.append((f"The two outcome letters: target `{target.name}`",
                         letters_section(target, read, group, paths is None)))
    for target in targets:
        tag = f" on the target `{target.name}`" if job.part.unit == RECIPE else ""
        sections += [
            (f"The difference of the two rules{tag} (secondary)",
             difference_section(target, picks)),
            (f"Every learner of the predictions file{tag} (secondary)",
             learners_section(target, picks, learners)),
            (f"The simple choices alone{tag} (secondary)",
             simple_section(target, group)),
            (f"By cell of kind and label smoothing{tag} (secondary)",
             cells_section(target, read)),
            (f"Inputs outside the range of the fit rows{tag} (secondary)",
             range_section(target, count, inputs)),
            (f"AUGRC{tag} (secondary)", augrc_section(target, read, picks))]
        if job.part.unit == SET:
            recipes = units_of(target.single, RECIPE)
            sections.append((f"The recipe as the unit{tag} (secondary)", (
                f"{len(recipes)} recipes, each with one run:\n\n" + "\n".join(
                    rule_line(recipes, name, label, description=True)
                    for name, label in RULES.items())
                + f"\n- The choice by cell holds: {held(recipes, an.BY_CELL)}.")))
        if target.name == PHOTO:
            sections += other_sections(read, picks, a15, old, target)
            if len(beds) > 1:
                sections.append((("A fit that covers the new source, with each "
                                  "class set left out (secondary)"),
                                 cross_section(target)))
        else:
            near = target_of(read, picks, "medical_near", "", A20_MEDICAL_NEAR)
            sections.append(("The medical near sets (secondary, the same choices)", (
                f"Sets: {', '.join(near.sets)}. The choices are those of the "
                "outcome:\n\n" + "\n".join(
                    rule_line(near.units, name, label, description=True)
                    for name, label in RULES.items())
                + f"\n- The choice by cell holds: {held(near.units, an.BY_CELL)}.")))
    sections.append(("Runs", runs_section(read, picks, targets, count)))
    return report_text(job, "the two rules on another image source", lead,
                       sections), ""


def gates_report(job: Job, a15: dict) -> tuple[str, str]:
    """The gates and the times of the runs that are present, and the gate that
    fails (empty if none). No regret is read."""
    read = read_stage(job, a15["images"])
    table = read.facts[["recipe", "set", "cell", "val_accuracy", "train_minutes",
                        "eval_seconds"]].assign(
        gate_t=["passes" if run in set(read.kept) else "leaves"
                for run in read.facts.index])
    return report_text(job, "gates and times", (
        "Only the gates and the times of the runs that are present. No choice is "
        "made and no regret is read."), [
            *read.sections, ("Runs", block(table.reset_index(), 3))]), read.stop


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("step", choices=("freeze", "gates", "room", "export-tab",
                                         "test"))
    parser.add_argument("--results-root", required=True)
    parser.add_argument("--part", choices=sorted(PARTS),
                        help="gates, export-tab, and test: the part")
    parser.add_argument("--pilot", action="store_true",
                        help=f"gates: read the pilot (stage {PILOT_STAGE})")
    parser.add_argument("--targets", nargs="+", choices=sorted(TARGETS),
                        help="test of part medmnist: the targets that the pilot "
                             "leaves")
    parser.add_argument("--tab-rules", default=str(TAB_PATH),
                        help="the frozen file of rule 2")
    parser.add_argument("--tables", help="export-tab: the file of the tables")
    parser.add_argument("--tab-predictions", nargs="+", metavar="FILE",
                        help="test: the predictions of the second learner")
    parser.add_argument("--count-missing-as-failed", action="store_true",
                        help="a run with no results (its training failed) counts "
                             "as a failure of gate T")
    parser.add_argument("--stage", help="read a stage of an earlier amendment in "
                                        "the place of the stage of the part, for "
                                        "example `s` (tests and dry runs only)")
    parser.add_argument("--ridge-stand-in", action="store_true",
                        help="test with --stage: the ridge regression from the "
                             "tables takes the place of the predictions (dry runs "
                             "only)")
    parser.add_argument("--allow-other-files", action="store_true",
                        help="accept frozen files with other hashes (tests only)")
    parser.add_argument("--out")
    args = parser.parse_args()
    root, tab_path = Path(args.results_root), Path(args.tab_rules)
    frozen_files: list[tuple[Path, str]] = [
        (an.RULES_S_PATH, an.RULES_S_SHA256), (az.PARTS[1].path, az.PARTS[1].sha256),
        (al.TAB_PATH, al.TAB_SHA256)]
    if args.step != "freeze":
        frozen_files.append((tab_path, TAB_SHA256))
    if not args.allow_other_files:
        for file, wanted in frozen_files:
            if not wanted or not file.exists() or rules.file_hash(file) != wanted:
                raise SystemExit(f"{file.name} does not have the frozen hash")
    stop = ""
    if args.step == "freeze":
        if tab_path.exists():
            raise SystemExit(f"{tab_path.name} exists: rule 2 is frozen once")
        spec = build_tab(root)
        tab_path.parent.mkdir(parents=True, exist_ok=True)
        tab_path.write_text(json.dumps(spec, indent=1) + "\n")
        text, name = freeze_report(spec, tab_path), "stage_f_freeze.md"
    else:
        pilot = args.step == "room" or args.pilot
        if pilot and args.step not in ("room", "gates"):
            parser.error("--pilot is for the step gates")
        if pilot and args.part not in (None, "medmnist"):
            parser.error("the pilot is of part medmnist")
        if not pilot and not args.part:
            parser.error(f"{args.step} needs --part")
        part = PARTS["medmnist"] if pilot else PARTS[args.part]
        if args.stage in OWN_STAGES:
            parser.error("--stage is for a dry run on a stage of an earlier "
                         "amendment")
        if args.ridge_stand_in and not (args.stage and args.step == "test"):
            parser.error("--ridge-stand-in is for a dry run of the test, with "
                         "--stage")
        job = Job(root, part, args.stage or (PILOT_STAGE if pilot else part.stage),
                  dry=bool(args.stage), partial=args.step == "gates",
                  count_missing=args.count_missing_as_failed)
        a15, old = an.load(an.RULES_S_PATH), az.load(az.PARTS[1].path)
        if args.step == "gates":
            text, stop = gates_report(job, a15)
            name = f"stage_{job.label}_gates.md"
        elif args.step == "room":
            text, stop = room_report(job, a15)
            name = f"stage_{job.label}_room.md"
        elif args.step == "export-tab":
            read = read_stage(job, a15["images"])
            if read.stop:
                raise SystemExit(f"no tables: {read.stop}")
            beds = beds_of(read, a15, json.loads(tab_path.read_text()),
                           fit_tables(root))
            tables = Path(args.tables) if args.tables else (
                HERE / "outputs" / f"rule_tables_a20_{part.name}"
                f"{'_dry_' + job.stage if job.dry else ''}.npz")
            text, name = export_tab(read, beds, tables), (
                f"stage_{job.label}_tables.md")
        else:
            if args.tab_predictions and args.ridge_stand_in:
                parser.error("give --tab-predictions or --ridge-stand-in, not both")
            if not (args.tab_predictions or args.ridge_stand_in):
                raise SystemExit(
                    "the test needs the predictions of the second learner "
                    "(--tab-predictions), so that its choices exist before a "
                    "target is read. Run `export-tab` and the fit first.")
            if part.name == "medmnist" and not args.targets:
                parser.error("the test of part medmnist needs --targets: the "
                             "targets that the pilot leaves")
            if (part.name != "medmnist" or job.dry) and args.targets not in (
                    None, [PHOTO]):
                parser.error(f"part {part.name} and a dry run have the target "
                             f"{PHOTO} only")
            paths = None if args.ridge_stand_in else [
                Path(file) for file in args.tab_predictions]
            text, stop = test_report(
                job, a15, old, json.loads(tab_path.read_text()),
                [name for name in TARGETS if name in (args.targets or [PHOTO])],
                paths)
            name = f"stage_{job.label}_report.md"
    out = Path(args.out) if args.out else HERE / "outputs" / name
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    print(text)
    if stop:
        raise SystemExit(f"{stop}: " + ("no outcome letter" if args.step == "test"
                                         else "the gates do not pass"))


if __name__ == "__main__":
    main()
