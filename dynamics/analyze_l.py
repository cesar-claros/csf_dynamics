"""Amendment A18, part 2: a rule from a broad fit, frozen, on a third pool.

    python -m dynamics.analyze_l freeze --results-root dyn_results
    python -m dynamics.analyze_l gates --results-root dyn_results
    python -m dynamics.analyze_l export-tab --results-root dyn_results
    python -m dynamics.analyze_l test --results-root dyn_results \
        --tab-predictions rule_predictions_pool3.npz

`freeze` fits every choice on the 215 models that stayed in amendments A16 and
A17 (100 torchvision weights and 115 timm weights, in 54 lineages, with the same
total weight for each lineage) and writes `dynamics/frozen/stage_l_rules.json`
once: for each target a ridge rule from the 69 statistics of the scores, one
fixed score, two tables from the tag of a model to a score, a rule from the
validation accuracy alone, and a set of three scores. For the far sets it also
writes the rules of the curve over lineages (the rule of amendment A17, a rule
from the 43 new lineages of timm, and rules from random draws of lineages), four
rules with one far set left out, and a rule without the score KPCA_RecError. The
four direct choices have no parameter: the file records their definitions.

`test` reads the result files of the third pool of the frozen list
`dynamics/frozen/a18_models.json` and applies the frozen choices with no new
fit. The files with full precision (<results-root>/zoo_pool3_full) give the
outcome letter on the far sets, with the lineage as the unit. The files with
mixed precision (<results-root>/zoo_pool3_mixed) give a planned secondary
reading.

Gates: W (the measured accuracy of a model is within 0.3 points of the published
one), S (a score or an input of a model has an error or a non-finite value), and
the head check (the head on the feature agrees with the network on the class).
A model that fails one of them leaves. Gate M compares the stored target with the
derived one. With fewer than 10 lineages the test gives no outcome letter.
`gates` reports the gates and the times of the result files that are present,
and nothing on the questions of the plan (the pilot).

A fifth planned comparison has a second learner: a TabPFN-3.5 regressor in the
place of the ridge regression, with the same inputs, target, and fit rows.
`freeze` also writes `dynamics/frozen/stage_l_tabrule.json`, with the learner and
the hash of its fit rows. After the evaluation, `export-tab` writes the tables of
that fit with the inputs of the models of the pool, in the format of
`dynamics.analyze_tabrule`. It reads no target. The fit runs in the repository
`csf_dynamics_tabpfn`, and `test` reads its predictions. `test` stops with no
predictions, so that the choices of the second learner exist before a target is
read.

Protocol: ../documentation/third_pool_frozen_rule_amendment_2026-11-27.md
"""
from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from dynamics import (
    analyze_c,
    analyze_e,
    analyze_h,
    rules,
    zoo_pool3_list,
    zoo_timm_list,
)
from dynamics import analyze_i as ai
from dynamics import analyze_j as aj
from dynamics import analyze_s as an
from dynamics import analyze_shortlist as sl
from dynamics import analyze_tabrule as tr
from dynamics import analyze_z as az
from dynamics.analyze_e import block
from dynamics.analyze_t import SCORE_SETS
from dynamics.scores import ALL_CSFS

HERE = Path(__file__).resolve().parent
RULES_PATH = HERE / "frozen" / "stage_l_rules.json"
#: SHA-256 of the frozen choices and of the frozen list of the third pool.
RULES_SHA256 = "1da63459c2652a3b4b7f35475b1301d5591a3a8cae52cbd10655f0813fa3ed80"
MODELS_SHA256 = "4c1adc5d19029de0cb409fe21225d6ceefd54176122cd001baf5c713b9e16b1b"
#: The second learner: its frozen file with the hash, and the tables for its fit.
TAB_PATH = HERE / "frozen" / "stage_l_tabrule.json"
TAB_SHA256 = "8e062bb0a5023879aa3756e44fef4c95d0edb53b0ab5d8d9d165824487b83f25"
TAB_TABLES = HERE / "outputs" / "rule_tables_pool3.npz"
TAB_BED = "L"
TAB_LEARNER, TAB_SECOND, TAB_CHECK = tr.PRIMARY_LEARNER, tr.SECOND_LEARNER, tr.CHECK_LEARNER
TAB_SEEDS = tr.SEEDS
#: The package and the fit script of the second learner, as they ran on the HPC
#: for the learner swap of 2026-11-29.
TAB_PACKAGE = "tabpfn 10.2.0"
TAB_SCRIPT = "csf_dynamics_tabpfn, dynamics/fit_tables.py, commit 4283470"
#: Folders of the result files: full precision (the outcome), mixed precision.
FULL, MIXED = "zoo_pool3_full", "zoo_pool3_mixed"
PRIMARY = ai.PRIMARY
RULE, ONE, TAG, TAG_MODELS, ACCURACY = aj.RULE, aj.ONE, aj.TAG, aj.TAG_MODELS, aj.ACCURACY
#: The four direct choices with no fit: the tasks and the merit of a score.
ACCEPTED_TASKS = ("shuffle16", "ampswap")
FIVE = (*SCORE_SETS, *ACCEPTED_TASKS)
DIRECT = {"mean_auroc_3": (SCORE_SETS, "mean_auroc"),
          "maximin_3": (SCORE_SETS, "maximin"),
          "mean_rank_5": (FIVE, "mean_rank"),
          "maximin_5": (FIVE, "maximin")}
#: Frozen rules of the curve and of the variants, as columns of the choices.
OLD, TIMM, WITHOUT = "rule_11_lineages", "rule_43_lineages", "rule_without"
REMOVED_SCORE = "KPCA_RecError"
CHOICES = (RULE, ONE, TAG, TAG_MODELS, *DIRECT)
#: The models of amendment A17 that left its analysis. They are not in the fit.
LEFT_A17 = ("convmixer_768_32.in1k", "resmlp_big_24_224.fb_in1k",
            "sequencer2d_l.in1k", "sequencer2d_s.in1k", "starnet_s2.in1k")
FIT_MODELS, FIT_LINEAGES = 215, 54
#: The curve over lineages: sizes, draws for each size, and the seed.
CURVE_SIZES = (5, 11, 20, 30)
CURVE_DRAWS = 20
SEED = 18
#: The range check marks a model with more inputs outside the range of the fit.
OUTSIDE_LIMIT = 5
#: Count gate: fewest lineages for an outcome letter.
MIN_LINEAGES = 10
AGREEMENT = aj.AGREEMENT
#: Images of each accepted task in a protocol evaluation.
TASK_IMAGES = 5000
#: "The set covers the new lineages": largest mean, and largest share of
#: lineages above 1 point.
COVER_MEAN, COVER_SHARE = 0.6, 0.25
#: "The outcome does not depend on the precision": largest difference of the
#: mean regret of the rule.
PRECISION_LIMIT = 0.2
DRAWS = aj.DRAWS
RESAMPLES = 2000


# ---- the fit on the 215 models ----


def fit_frames(root: Path) -> tuple[analyze_e.Tables, pd.DataFrame, dict, pd.Series]:
    """The results of the 215 models of the fit, after the checks of their
    amendments.

    Returns:
        The tables, the two lists as one (with `pool`), the image counts, and
        the measured accuracy.

    Raises:
        SystemExit: If a list or the results are not those of the amendments.
    """
    first, listed_a16, counts, accuracy_a16 = aj.fit_tables(root)
    if zoo_timm_list.file_hash(zoo_timm_list.PATH) != aj.MODELS_SHA256:
        raise SystemExit(f"{zoo_timm_list.PATH.name} does not have its frozen hash")
    listed_a17 = pd.DataFrame(zoo_timm_list.load()).set_index("id")
    second, facts = ai.read(Path(root), aj.RESULTS)
    if facts.empty or sorted(facts["model"]) != sorted(listed_a17.index):
        raise SystemExit("the result files are not those of the 120 models of "
                         "amendment A17")
    facts = facts.set_index("model")
    every = ai.inputs_of(second, list(ALL_CSFS)).reindex(listed_a17.index)
    usable = pd.Series(np.isfinite(every.to_numpy()).all(axis=1),
                       index=listed_a17.index)
    left = aj.gates(listed_a17, facts, usable)
    if sorted(left["model"]) != sorted(LEFT_A17):
        raise SystemExit("the models that leave amendment A17 are not the five "
                         f"recorded ones: {sorted(left['model'])}")
    kept = [name for name in listed_a17.index if name not in set(left["model"])]
    if (facts.loc[kept, "limit"].notna().any()
            or set(facts.loc[kept, "counts"]) != {json.dumps(counts, sort_keys=True)}):
        raise SystemExit("a result file of amendment A17 is not a protocol file")
    second = ai.keep(second, kept)
    columns = ["lineage", "arch_type", "recipe_tag"]
    listed = pd.concat([listed_a16[columns].assign(pool="a16", group="tv"),
                        listed_a17.loc[kept, [*columns, "group"]].assign(pool="a17")])
    tables = analyze_e.Tables(
        metrics=pd.concat([first.metrics, second.metrics], ignore_index=True),
        descriptors=pd.concat([first.descriptors, second.descriptors],
                              ignore_index=True),
        placement=pd.DataFrame(), checks=pd.DataFrame())
    accuracy = pd.concat([accuracy_a16, facts.loc[kept, "val_accuracy"]])
    if len(listed) != FIT_MODELS or listed["lineage"].nunique() != FIT_LINEAGES:
        raise SystemExit(f"the fit has {len(listed)} models in "
                         f"{listed['lineage'].nunique()} lineages, not "
                         f"{FIT_MODELS} in {FIT_LINEAGES}")
    return tables, listed, counts, accuracy.loc[listed.index]


def fit_rule(metrics: pd.DataFrame, scores: pd.DataFrame, lineage: pd.Series,
             rows: np.ndarray | None = None) -> rules.RidgeRule:
    """The ridge rule on the rows, with the same total weight for each lineage."""
    if rows is not None:
        metrics, scores, lineage = metrics[rows], scores[rows], lineage[rows]
    return ai.fit_weighted(metrics, scores, ai.usable(metrics), ai.balanced(lineage))


def curve_draws(lineages: list[str], sizes: tuple[int, ...] = CURVE_SIZES,
                draws: int = CURVE_DRAWS, seed: int = SEED) -> dict[int, list[list[str]]]:
    """For each size, random sets of lineages, each drawn without replacement."""
    names = np.array(sorted(lineages))
    out = {}
    for size in sizes:
        rng = np.random.default_rng([seed, size])
        out[size] = [sorted(rng.choice(names, size=size, replace=False).tolist())
                     for _ in range(draws)]
    return out


def table_hash(*frames: pd.DataFrame) -> str:
    """SHA-256 of the values of the tables of a fit, as text with 17 digits."""
    digest = hashlib.sha256()
    for frame in frames:
        digest.update(frame.to_csv(float_format="%.17g").encode())
    return digest.hexdigest()


def build(root: Path, old_rule: dict | None = None,
          sizes: tuple[int, ...] = CURVE_SIZES, draws: int = CURVE_DRAWS) -> dict:
    """The content of the frozen file, from the 215 models of the fit.

    Args:
        old_rule: The far-set rule of amendment A17 (the default reads its frozen
            file and checks the hash).
    """
    tables, listed, counts, accuracy = fit_frames(root)
    if old_rule is None:
        if rules.file_hash(aj.RULES_PATH) != aj.RULES_SHA256:
            raise SystemExit(f"{aj.RULES_PATH.name} does not have its frozen hash")
        old_rule = json.loads(aj.RULES_PATH.read_text())["groups"][PRIMARY]["rule"]
    csfs = list(ALL_CSFS)
    metrics = ai.inputs_of(tables, csfs).loc[listed.index]
    lineage = listed["lineage"]
    weights = ai.balanced(lineage)
    cell = aj.cells_of(listed)
    cells = {name: (cell == name).to_numpy() for name in sorted(cell.unique())}
    groups = {}
    for name, sets in ai.GROUPS.items():
        scores = ai.targets_of(tables, sets, csfs).loc[listed.index]
        if not np.isfinite(scores.to_numpy()).all():
            raise SystemExit(f"a score has no value on the {name} sets")
        groups[name] = {
            "sets": list(sets),
            "rule": asdict(fit_rule(metrics, scores, lineage)),
            "accuracy_rule": asdict(ai.fit_weighted(
                aj.accuracy_frame(accuracy), scores, [aj.ACCURACY_INPUT], weights)),
            ONE: ai.weighted_best(scores, weights),
            TAG: {key: ai.weighted_best(scores[kept], weights[kept])
                  for key, kept in cells.items()},
            TAG_MODELS: {key: str(scores[kept].mean().idxmax())
                         for key, kept in cells.items()},
            "shortlist": sl.greedy(scores, ai.SHORT)}
    far_sets = ai.GROUPS[PRIMARY]
    far = ai.targets_of(tables, far_sets, csfs).loc[listed.index]
    new = ((listed["pool"] == "a17") & (listed["group"] == "N")).to_numpy()
    curve = {str(size): [
        {"lineages": names,
         "rule": asdict(fit_rule(metrics, far, lineage, lineage.isin(names).to_numpy()))}
        for names in chosen]
        for size, chosen in curve_draws(list(lineage.unique()), sizes, draws).items()}
    left_out = {name: asdict(fit_rule(metrics, ai.targets_of(
        tables, tuple(other for other in far_sets if other != name), csfs
    ).loc[listed.index], lineage)) for name in far_sets}
    kept_scores = [csf for csf in csfs if csf != REMOVED_SCORE]
    fewer = ai.inputs_of(tables, kept_scores).loc[listed.index]
    return {
        "amendment": "A18", "target": "correct_only", "penalty": ai.mm.PENALTY,
        "fit_lists": {zoo_timm_list.PATH.name: aj.MODELS_SHA256,
                      "a16_models.json": ai.MODELS_SHA256},
        "fit_models": list(listed.index), "fit_pool": list(listed["pool"]),
        "fit_lineages": int(lineage.nunique()), "left_a17": list(LEFT_A17),
        "fit_tables_sha256": table_hash(metrics, far), "images": counts,
        "input_range": {column: [float(metrics[column].min()),
                                 float(metrics[column].max())]
                        for column in metrics.columns},
        "outside_limit": OUTSIDE_LIMIT,
        "direct": {name: {"tasks": list(tasks), "merit": merit}
                   for name, (tasks, merit) in DIRECT.items()},
        "groups": groups,
        "far": {
            OLD: old_rule,
            TIMM: asdict(fit_rule(metrics, far, lineage, new)),
            "timm_lineages": int(lineage[new].nunique()),
            "curve": curve,
            "set_left_out": left_out,
            WITHOUT: {"removed": REMOVED_SCORE,
                      "rule": asdict(fit_rule(fewer, far[kept_scores], lineage))}}}


def load(path: Path = RULES_PATH) -> dict:
    """The frozen file, with every rule as a `RidgeRule`."""
    frozen = json.loads(Path(path).read_text())
    for group in frozen["groups"].values():
        for name in ("rule", "accuracy_rule"):
            group[name] = rules.RidgeRule(**group[name])
    far = frozen["far"]
    for name in (OLD, TIMM):
        far[name] = rules.RidgeRule(**far[name])
    far[WITHOUT]["rule"] = rules.RidgeRule(**far[WITHOUT]["rule"])
    far["set_left_out"] = {name: rules.RidgeRule(**rule)
                           for name, rule in far["set_left_out"].items()}
    for drawn in far["curve"].values():
        for item in drawn:
            item["rule"] = rules.RidgeRule(**item["rule"])
    return frozen


# ---- the choices for the models of the third pool ----


def task_tables(tables: analyze_e.Tables, tasks: tuple[str, ...]
                ) -> dict[str, pd.DataFrame]:
    """Per task, the AUROC of each score for each model."""
    part = tables.metrics[tables.metrics["set"].isin(tasks)]
    wide = part.pivot_table(index="run", columns=["set", "csf"], values="auroc")
    wide = wide.reindex(columns=pd.MultiIndex.from_product([tasks, list(ALL_CSFS)]))
    return {task: wide[task] for task in tasks}


def direct_pick(values: dict[str, pd.DataFrame], tasks: tuple[str, ...],
                merit: str) -> pd.Series:
    """Per model, the score that a direct choice takes: the best mean AUROC over
    the tasks (`mean_auroc`), the best mean rank (`mean_rank`), or the best worst
    rank (`maximin`). A model with a missing value has no choice."""
    index, csfs = values[tasks[0]].index, list(values[tasks[0]].columns)
    stack = np.stack([values[task].loc[index].to_numpy(dtype=np.float64)
                      for task in tasks])
    ranks = np.stack([values[task].loc[index].rank(axis=1).to_numpy()
                      for task in tasks])
    score = {"mean_auroc": stack.mean(axis=0), "mean_rank": ranks.mean(axis=0),
             "maximin": ranks.min(axis=0)}[merit]
    finite = np.isfinite(stack).all(axis=(0, 2))
    return pd.Series([csfs[int(row.argmax())] if ok else None
                      for row, ok in zip(score, finite)], index=index, dtype=object)


def choose(frozen: dict, name: str, metrics: pd.DataFrame, accuracy: pd.Series,
           cells: pd.Series, values: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """The frozen choices of one target for each model."""
    group = frozen["groups"][name]
    picks = aj.choose(group, metrics, accuracy, cells)
    for column, (tasks, merit) in DIRECT.items():
        picks[column] = direct_pick(values, tasks, merit).reindex(metrics.index)
    if name == PRIMARY:
        far = frozen["far"]
        picks[OLD] = far[OLD].choose(metrics)
        picks[TIMM] = far[TIMM].choose(metrics)
        picks[WITHOUT] = far[WITHOUT]["rule"].choose(metrics)
    return picks


def gates(listed: pd.DataFrame, facts: pd.DataFrame, usable: pd.Series
          ) -> pd.DataFrame:
    """One row for each model that leaves, with the reason."""
    rows = []
    for name in listed.index:
        if name not in facts.index:
            reason = "no result file"
        elif abs(facts.at[name, "val_accuracy"]
                 - facts.at[name, "published"]) > ai.ACCURACY_LIMIT:
            reason = (f"gate W: accuracy {100 * facts.at[name, 'val_accuracy']:.2f}, "
                      f"published {100 * facts.at[name, 'published']:.2f}")
        elif facts.at[name, "failed"]:
            reason = f"gate S: {facts.at[name, 'failed']}"
        elif not usable.get(name, False):
            reason = "gate S: an input or a task value is not finite"
        elif facts.at[name, "agreement"] < AGREEMENT:
            reason = (f"head check: the same class for "
                      f"{100 * facts.at[name, 'agreement']:.2f}% of the images")
        else:
            continue
        rows.append({"model": name, "source": listed.at[name, "source"],
                     "lineage": listed.at[name, "lineage"], "reason": reason})
    return pd.DataFrame(rows, columns=["model", "source", "lineage", "reason"])


def counts_problem(found: dict, frozen: dict) -> str:
    """Why the image counts of a result file are not those of the protocol."""
    wanted = {**frozen["images"], **dict.fromkeys(ACCEPTED_TASKS, TASK_IMAGES)}
    return "" if found == wanted else (
        "the image counts are not those of the frozen file and of the two tasks")


class Pool:
    """The result files of one precision, after the gates."""

    def __init__(self, frozen: dict, listed: pd.DataFrame, root: Path, folder: str,
                 allow_missing: bool = False, strict: bool = True) -> None:
        tables, facts = ai.read(Path(root), folder)
        if facts.empty:
            raise SystemExit(f"no result files under {root}/{folder}")
        facts = facts.set_index("model")
        unknown = sorted(set(facts.index) - set(listed.index))
        if unknown:
            raise SystemExit(f"results of models that are not in the list: {unknown}")
        missing = sorted(set(listed.index) - set(facts.index))
        if missing and not allow_missing:
            raise SystemExit(f"the evaluation in {folder} is not complete; models "
                             f"with no result file: {', '.join(missing)}")
        if strict and facts["limit"].notna().any():
            raise SystemExit("a result file comes from a smoke run")
        counts = [json.loads(text) for text in facts["counts"].unique()]
        if len(counts) != 1 or (strict and counts_problem(counts[0], frozen)):
            raise SystemExit(counts_problem({}, frozen))
        csfs = list(ALL_CSFS)
        present = [name for name in listed.index if name in facts.index]
        every = ai.inputs_of(tables, csfs).reindex(present)
        tasks = task_tables(tables, FIVE)
        extra = pd.concat([tasks[task].reindex(present) for task in ACCEPTED_TASKS],
                          axis=1)
        usable = pd.Series(np.isfinite(every.to_numpy()).all(axis=1)
                           & np.isfinite(extra.to_numpy(dtype=np.float64)).all(axis=1),
                           index=present)
        self.folder, self.facts, self.planned = folder, facts, listed
        self.left = gates(listed, facts, usable)
        self.kept = [name for name in present if name not in set(self.left["model"])]
        self.tables = ai.keep(tables, self.kept)
        sets = tuple(name for group in frozen["groups"].values()
                     for name in group["sets"])
        self.gap, self.skipped = (ai.metric_gap(self.tables, counts[0], sets)
                                  if self.kept else (0.0, 0))
        if self.gap > az.METRIC_LIMIT:
            raise SystemExit(f"gate M fails in {folder}: the stored and the derived "
                             f"target differ by {self.gap:.2e}")
        self.listed = listed.loc[self.kept]
        self.metrics = every.loc[self.kept]
        self.accuracy = facts.loc[self.kept, "val_accuracy"]
        self.values = {task: table.reindex(self.kept) for task, table in tasks.items()}
        self.lineage = self.listed["lineage"]
        self.cells = aj.cells_of(self.listed)
        self.stop = "" if self.lineage.nunique() >= MIN_LINEAGES else (
            f"fewer than {MIN_LINEAGES} lineages stay ({self.lineage.nunique()})")

    def scores(self, sets: tuple[str, ...]) -> pd.DataFrame:
        return ai.targets_of(self.tables, sets, list(ALL_CSFS)).loc[self.kept]

    def picks(self, frozen: dict, name: str = PRIMARY) -> pd.DataFrame:
        return choose(frozen, name, self.metrics, self.accuracy, self.cells,
                      self.values)

    def units(self, single: pd.DataFrame) -> pd.DataFrame:
        """The mean of the models of each lineage."""
        return single.groupby(self.lineage).mean()


# ---- the second learner ----


def fit_of(root: Path) -> tuple[analyze_e.Tables, pd.DataFrame, pd.DataFrame]:
    """The tables, the list, and the inputs of the 215 models of the fit."""
    tables, listed, _, _ = fit_frames(root)
    return tables, listed, ai.inputs_of(tables, list(ALL_CSFS)).loc[listed.index]


def tab_fold(frozen: dict, fit: tuple, test_metrics: pd.DataFrame) -> tr.Fold:
    """The tables of the one fit of the second learner: the 215 models with the
    transform of the frozen rule of the far sets, and the inputs of the test rows."""
    tables, listed, metrics = fit
    group = frozen["groups"][PRIMARY]
    scores = ai.targets_of(tables, tuple(group["sets"]),
                           list(ALL_CSFS)).loc[listed.index]
    return tr.fold_of("frozen", group["rule"], metrics, scores,
                      ai.balanced(listed["lineage"]), test_metrics)


def fit_hash(fold: tr.Fold) -> str:
    """SHA-256 of the fit rows of a fold: inputs, targets, and weights."""
    digest = hashlib.sha256()
    for table in (fold.x_fit, fold.y_fit, fold.weights):
        digest.update(str(table.shape).encode())
        digest.update(np.ascontiguousarray(table, dtype=np.float64).tobytes())
    return digest.hexdigest()


def build_tab(root: Path, frozen: dict) -> dict:
    """The content of the frozen file of the second learner."""
    fit = fit_of(root)
    fold = tab_fold(frozen, fit, fit[2].iloc[:0])
    return {"amendment": "A18", "bed": TAB_BED, "learner": TAB_LEARNER, "seed": 0,
            "package": TAB_PACKAGE, "fit_script": TAB_SCRIPT,
            "settings": "the default regressor of the version, one regressor for "
                        "each score, no row weights",
            "choice": "the score with the largest prediction",
            "reported": {"second_learner": TAB_SECOND, "seeds": list(TAB_SEEDS),
                         "controls": ["forest", TAB_CHECK]},
            "target": frozen["groups"][PRIMARY]["sets"],
            "fit_rows": int(fold.x_fit.shape[0]), "inputs": int(fold.x_fit.shape[1]),
            "targets": int(fold.y_fit.shape[1]), "fit_sha256": fit_hash(fold)}


def tab_bed(frozen: dict, spec: dict, pool: Pool, fit: tuple) -> tr.Bed:
    """The bed of the second learner in the format of `dynamics.analyze_tabrule`:
    one fit, with the models of the pool that stay as the test rows.

    Raises:
        SystemExit: If the fit rows are not the frozen ones, or if the ridge
            regression from the tables does not give the choices of the frozen
            rule (the path gate).
    """
    fold = tab_fold(frozen, fit, pool.metrics)
    if fit_hash(fold) != spec["fit_sha256"]:
        raise SystemExit("the fit rows of the second learner are not those of "
                         f"{TAB_PATH.name}")
    rule = frozen["groups"][PRIMARY]["rule"]
    if tr.picks_of(tr.ridge_predictions(fold), rule.csfs) != rule.choose(pool.metrics):
        raise SystemExit("the path gate fails: the ridge regression from the tables "
                         "does not give the choices of the frozen rule")
    empty = pd.DataFrame(index=pool.metrics.index)
    return tr.Bed(TAB_BED, "A18: the rule frozen on 215 models, on the third pool",
                  "lineage", list(rule.csfs), empty, pool.lineage, empty, [fold])


def export_tab(frozen: dict, spec: dict, pool: Pool, fit: tuple, out: Path) -> str:
    """Write the tables for the fit of the second learner. No target of a model
    of the pool is read here."""
    if pool.stop:
        raise SystemExit(f"no tables: {pool.stop}")
    bed = tab_bed(frozen, spec, pool, fit)
    arrays = tr.arrays_of([bed])
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **arrays)  # type: ignore[arg-type]
    fold = bed.folds[0]
    return (
        "# Amendment A18, part 2: the tables for the second learner\n\n"
        f"- One fit: {fold.x_fit.shape[0]} rows, {fold.x_fit.shape[1]} inputs, "
        f"{fold.y_fit.shape[1]} targets. The fit rows have the frozen hash.\n"
        f"- Test rows: the {len(fold.test_ids)} models of the pool that pass the "
        f"gates with full precision, in {pool.lineage.nunique()} lineages. Only "
        "their inputs are in the file.\n- Path gate: the ridge regression from the "
        f"tables gives the choice of the frozen rule for {len(fold.test_ids)} of "
        f"{len(fold.test_ids)} models.\n- Content hash of the tables: "
        f"`{arrays['content_sha256']}`.\n- File: `{out}`.\n")


def label_p(units: pd.DataFrame, learner: str = TAB_LEARNER) -> str:
    """P+, P0, or P- for the rule with the second learner against the ridge rule."""
    found = an.adds(units, learner, RULE)
    if found["supported"]:
        return "P+, the rule with the second learner is below the ridge rule"
    if found["low"] > 0:
        return "P-, the ridge rule is below the rule with the second learner"
    return "P0, the two rules are not shown different"


def tab_section(frozen: dict, spec: dict, pool: Pool, fit: tuple, found: dict,
                paths: list[Path]) -> tuple[str, str]:
    """The fifth planned comparison: the rule with the second learner."""
    title = "Planned comparison P: the rule with a second learner"
    bed = tab_bed(frozen, spec, pool, fit)
    predictions, learners = tr.read_predictions(
        paths, str(tr.arrays_of([bed])["content_sha256"]))
    scores, units = found["scores"], found["units"]
    shape = (len(pool.kept), len(bed.csfs))
    tables = {}
    for learner in learners:
        table = predictions.get(f"{learner}.{TAB_BED}.000")
        if table is not None and table.shape == shape and np.isfinite(table).all():
            tables[learner] = table
    if TAB_LEARNER not in tables:
        return title, (f"**No reading:** the predictions of {TAB_LEARNER} are "
                       "missing or not finite.")
    seeds = [tr.seed_name(TAB_LEARNER, seed) for seed in TAB_SEEDS]
    if all(name in tables for name in seeds):
        tables["mean of the seeds"] = np.mean([tables[name] for name in seeds], axis=0)
    picks = pd.DataFrame({learner: tr.picks_of(table, bed.csfs)
                          for learner, table in tables.items()},
                         index=bed.folds[0].test_ids).loc[scores.index]
    both = pd.concat([units, pool.units(aj.regrets(picks, scores))], axis=1)
    rows = []
    for name in (RULE, ONE, *picks.columns):
        row = {"choice": name, "regret": both[name].mean(),
               "above_1": int((both[name] > az.HOLD).sum()),
               "holds": an.holds(both, name)}
        if name in picks.columns:
            reading = an.adds(both, name, RULE)
            row |= {"minus_ridge": reading["difference"], "low": reading["low"],
                    "high": reading["high"], "same_choice": float(
                        (picks[name] == found["picks"][RULE]).mean())}
        rows.append(row)
    gain = an.adds(both, TAB_LEARNER, ONE)
    held = an.holds(both, TAB_LEARNER)
    text = (
        f"The learner is {spec['learner']} with seed {spec['seed']} "
        f"({spec['package']}; {spec['settings']}). It has the inputs, the target, "
        f"and the {spec['fit_rows']} fit rows of the ridge rule, and its choices "
        "were made from the inputs of the models only. Regret in points, with the "
        "lineage as the unit. `minus_ridge` is the paired difference with the "
        "frozen ridge rule, with its 95% interval:\n\n" + block(pd.DataFrame(rows), 2)
        + f"\n\n- **The rule with the second learner holds:** "
        f"{'yes' if held else 'no'} (mean {both[TAB_LEARNER].mean():.2f}, above "
        f"{az.HOLD:g} point in {int((both[TAB_LEARNER] > az.HOLD).sum())} of "
        f"{len(both)} lineages).\n- Against the frozen ridge rule: "
        f"{an.sentence(an.adds(both, TAB_LEARNER, RULE))}.\n- Against the frozen "
        f"fixed score: {an.sentence(gain)}.\n- By the rules of the outcome (no "
        "outcome letter here): "
        + ("F, it is not within 1 point" if not held else
           "A, it adds to the fixed score and holds" if gain["supported"] else
           "H, it holds with no shown gain") + ".")
    if TAB_CHECK in tables and (both[TAB_CHECK] - both[RULE]).abs().max() > 1e-9:
        text += ("\n\n**The ridge regression of the fit step differs from the "
                 "frozen rule. Do not read this comparison.**")
    if all(name in tables for name in seeds):
        means = both[seeds].mean()
        text += (f"\n- Seeds {TAB_SEEDS[0]} to {TAB_SEEDS[-1]} (reported): mean "
                 f"regret {means.min():.2f} to {means.max():.2f}, and the rule "
                 f"holds for {int(sum(an.holds(both, name) for name in seeds))} of "
                 f"{len(seeds)} seeds.")
    missing = [name for name in learners if name not in tables]
    if missing:
        text += ("\n- Learners with predictions that are missing or not finite, "
                 "left out: " + ", ".join(missing) + ".")
    return title, text + f"\n\n**Planned comparison P: {label_p(both)}.**"


def passes_of(root: Path, folder: str, names: list[str]) -> str:
    """The GPU and the TF32 settings that the result files of a folder record."""
    return "; ".join(sorted({json.dumps(json.loads(
        (Path(root) / folder / f"{name}.json").read_text()).get("arithmetic"),
        sort_keys=True) for name in names}))


def gates_report(frozen: dict, listed: pd.DataFrame, root: Path) -> str:
    """The gates and the times of the result files that are present, for each
    precision. It reads nothing on the questions of the plan.

    Raises:
        SystemExit: If no result file is present.
    """
    csfs = list(ALL_CSFS)
    sets = tuple(name for group in frozen["groups"].values() for name in group["sets"])
    sections, accuracy = [], {}
    for folder in (FULL, MIXED):
        tables, facts = ai.read(Path(root), folder)
        if facts.empty:
            continue
        facts = facts.set_index("model")
        unknown = sorted(set(facts.index) - set(listed.index))
        if unknown:
            raise SystemExit(f"results of models that are not in the list: {unknown}")
        present = [name for name in listed.index if name in facts.index]
        every = ai.inputs_of(tables, csfs).reindex(present)
        tasks = task_tables(tables, FIVE)
        extra = pd.concat([tasks[task].reindex(present) for task in ACCEPTED_TASKS],
                          axis=1)
        usable = pd.Series(np.isfinite(every.to_numpy()).all(axis=1)
                           & np.isfinite(extra.to_numpy(dtype=np.float64)).all(axis=1),
                           index=present)
        left = gates(listed.loc[present], facts, usable)
        kept = [name for name in present if name not in set(left["model"])]
        counts = {name: json.loads(facts.at[name, "counts"]) for name in present}
        gap = ai.metric_gap(ai.keep(tables, kept), counts[kept[0]], sets)[0] \
            if kept else float("nan")
        accuracy[folder] = facts.loc[present, "val_accuracy"]
        table = pd.DataFrame({
            "accuracy": 100 * facts.loc[present, "val_accuracy"],
            "published": 100 * facts.loc[present, "published"],
            "difference": 100 * (facts.loc[present, "val_accuracy"]
                                 - facts.loc[present, "published"]),
            "same_class": 100 * facts.loc[present, "agreement"],
            "head_gap": facts.loc[present, "head_gap"],
            "feature": facts.loc[present, "feature_dim"],
            "failed": facts.loc[present, "failed"].replace("", "none"),
            "counts": ["ok" if not counts_problem(counts[name], frozen) else "other"
                       for name in present],
            "smoke": facts.loc[present, "limit"].notna(),
            "minutes": facts.loc[present, "seconds"] / 60})
        sections.append((f"Folder `{folder}`", (
            f"{len(present)} of {len(listed)} models have a result file.\n\n"
            + block(table.reset_index(names="model"), 2)
            + ("\n\nEvery model passes gates W and S and the head check."
               if left.empty else
               f"\n\nModels that fail a gate ({len(left)}):\n\n" + block(left))
            + "\n\nGPU and TF32 settings of the passes: "
            + passes_of(root, folder, present) + "."
            + f"\n\nGate M: {gap:.2e} (limit {az.METRIC_LIMIT:.0e}). Time: "
            f"{facts.loc[present, 'seconds'].mean() / 60:.1f} minutes for a model "
            f"on average, {facts.loc[present, 'seconds'].sum() / 3600:.2f} hours "
            "in total.")))
    if not sections:
        raise SystemExit(f"no result files under {root}/{FULL} or {root}/{MIXED}")
    if len(accuracy) == 2:
        both = pd.DataFrame(accuracy).dropna()
        change = 100 * (both[MIXED] - both[FULL]).abs()
        sections.append(("The two precisions", (
            f"{len(both)} models have both files. Largest difference of the "
            f"measured accuracy between the precisions: {change.max():.2f} points"
            + (f" ({change.idxmax()})." if len(both) else "."))))
    return ("# Amendment A18, part 2: gates and times\n\nOnly the gates and the "
            "times of the result files that are present. No choice is made and no "
            "regret is read.\n"
            + "".join(f"\n## {title}\n\n{body}\n" for title, body in sections))


# ---- the decision ----


def letter(units: pd.DataFrame) -> str:
    """The first character of the outcome: A, H, or F."""
    return aj.outcome(units)[0]


def hold_sentence(units: pd.DataFrame) -> str:
    """The interval of the mean regret of the rule, and what it says of `holds`."""
    mean, low, high = analyze_c.interval(units[RULE].to_numpy())
    text = (f"Mean regret of the rule {mean:.2f}, with a 95% interval over the "
            f"lineages of {low:.2f} to {high:.2f}.")
    if an.holds(units, RULE) and high > az.HOLD:
        text += " **The rule holds, with an interval that includes the limit.**"
    return text


def label_d(units: pd.DataFrame) -> str:
    """D+, D0, or D- for the frozen rule against the four direct choices."""
    found = [an.adds(units, RULE, name) for name in DIRECT]
    if all(reading["supported"] for reading in found):
        return "D+, the rule is below each direct choice"
    if any(reading["low"] > 0 for reading in found):
        return "D-, a direct choice is below the rule"
    return "D0, the rule is not shown different from the direct choices"


def label_l(units: pd.DataFrame) -> str:
    """L+ if the rule from 54 lineages is below the rule from 11 lineages."""
    found = an.adds(units, RULE, OLD)
    if found["supported"]:
        return "L+, the rule from 54 lineages is below the rule from 11 lineages"
    if found["low"] > 0:
        return "L-, the rule from 11 lineages is below the rule from 54 lineages"
    return "L0, the two rules are not shown different"


def covers(units: pd.Series) -> bool:
    """The fixed sentence of the set of three scores."""
    return bool(units.mean() <= COVER_MEAN
                and (units > az.HOLD).sum() < COVER_SHARE * len(units))


def two_groups(first: np.ndarray, second: np.ndarray, seed: int = 0
               ) -> tuple[float, float, float]:
    """The mean of `first` minus the mean of `second`, with a 95% bootstrap
    interval (each group is resampled)."""
    if len(first) < 2 or len(second) < 2:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    a = first[rng.integers(0, len(first), (RESAMPLES, len(first)))].mean(axis=1)
    b = second[rng.integers(0, len(second), (RESAMPLES, len(second)))].mean(axis=1)
    return (float(first.mean() - second.mean()), float(np.quantile(a - b, 0.025)),
            float(np.quantile(a - b, 0.975)))


def refit(pool: Pool, scores: pd.DataFrame, fit_metrics: pd.DataFrame,
          fit_scores: pd.DataFrame, fit_lineage: pd.Series) -> pd.Series:
    """Regret of a rule that saw the third pool: fitted on the 215 models and on
    the other lineages of the pool, with each lineage left out."""
    out = pd.Series(np.nan, index=scores.index)
    for name in sorted(pool.lineage.unique()):
        test = (pool.lineage == name).to_numpy()
        metrics = pd.concat([pool.metrics[~test], fit_metrics])
        both = pd.concat([scores[~test], fit_scores])
        lineage = pd.concat(["a18/" + pool.lineage[~test], fit_lineage])
        rule = ai.fit_weighted(metrics, both, ai.usable(metrics), ai.balanced(lineage))
        out[scores.index[test]] = analyze_h.regret_of(
            scores[test], rule.choose(pool.metrics[test])).to_numpy()
    return out


def outcome_section(frozen: dict, pool: Pool) -> tuple[list[tuple[str, str]], dict]:
    """The outcome on the far sets, and the tables that the readings use."""
    group = frozen["groups"][PRIMARY]
    sets = tuple(group["sets"])
    scores = pool.scores(sets)
    picks = pool.picks(frozen)
    single = aj.regrets(picks, scores)
    units = pool.units(single)
    sizes = pool.lineage.value_counts()
    shown = [RULE, ONE, TAG, TAG_MODELS, *DIRECT]
    body = (
        f"Sets: {', '.join(sets)}. Frozen fixed score: {group[ONE]}. Tables by tag: "
        f"{group[TAG]} (lineage weights), {group[TAG_MODELS]} (model weights). "
        "Regret in points of the correct-only AUROC, with the lineage as the unit "
        "(the mean of its models):\n\n"
        + block(units[shown].assign(models=sizes).reset_index(names="lineage"), 2)
        + "\n\nMeans over the lineages: " + ", ".join(
            f"{name} {units[name].mean():.2f}" for name in shown)
        + "\n\n" + aj.decision(units, "lineages") + "\n- " + hold_sentence(units)
        + "\n- The rule against each direct choice: " + "; ".join(
            f"{name}: {an.sentence(an.adds(units, RULE, name))}" for name in DIRECT)
        + f".\n- The rule from {frozen['fit_lineages']} lineages against the rule "
        f"from 11 lineages: {an.sentence(an.adds(units, RULE, OLD))}."
        + f"\n\n**Outcome: {aj.outcome(units)}.**\n\n**Planned comparison T: "
        f"{aj.label(units)}.**\n\n**Planned comparison D: {label_d(units)}.**\n\n"
        f"**Planned comparison L: {label_l(units)}.**\n\nThe outcome letter does "
        "not depend on the labels. There are five planned comparisons (the fifth, "
        "P, is in the next section) and no correction for that.")
    return [("The outcome on the far sets, with full precision", body)], {
        "scores": scores, "picks": picks, "single": single, "units": units}


def readings(frozen: dict, pool: Pool, found: dict, fit: tuple) -> list[tuple[str, str]]:
    """The planned secondary readings 1 to 9, 11, and 12."""
    group, far = frozen["groups"][PRIMARY], frozen["far"]
    scores, picks, single, units = (found[name] for name in (
        "scores", "picks", "single", "units"))
    lineage, metrics = pool.lineage, pool.metrics
    sections = []
    # 1. The curve over lineages.
    rows, by_size = [], {}
    for size, drawn in far["curve"].items():
        each = pd.DataFrame({number: analyze_h.regret_of(
            scores, item["rule"].choose(metrics)) for number, item in enumerate(drawn)})
        by_size[int(size)] = pool.units(each)
        means = by_size[int(size)].mean()
        rows.append({"lineages": int(size), "rules": len(drawn),
                     "mean": float(means.mean()), "lowest": float(means.min()),
                     "highest": float(means.max()), "fit": "random lineages of the 54"})
    rows += [{"lineages": 11, "rules": 1, "mean": float(units[OLD].mean()),
              "lowest": np.nan, "highest": np.nan, "fit": "amendment A17 (torchvision)"},
             {"lineages": far["timm_lineages"], "rules": 1,
              "mean": float(units[TIMM].mean()), "lowest": np.nan, "highest": np.nan,
              "fit": "the new lineages of timm"},
             {"lineages": frozen["fit_lineages"], "rules": 1,
              "mean": float(units[RULE].mean()), "lowest": np.nan, "highest": np.nan,
              "fit": "the rule under test"}]
    text = block(pd.DataFrame(rows), 2)
    if 11 in by_size:
        gap = (units[RULE] - by_size[11].mean(axis=1)).to_numpy()
        mean, low, high = analyze_c.interval(gap)
        text += (f"\n\nThe rule from {frozen['fit_lineages']} lineages minus the mean "
                 f"of the rules from 11 random lineages, over the lineages of the "
                 f"pool: {mean:.2f} ({low:.2f} to {high:.2f}). **The curve falls "
                 f"from 11 to {frozen['fit_lineages']} lineages: "
                 f"{'yes' if high < 0 else 'not shown'}.**")
    sections.append(("1. The curve over lineages (secondary)", text))
    # 2. The fixed set of three scores.
    short = pd.DataFrame({
        "fixed": sl.shortlist_regret(scores, group["shortlist"]),
        "rule": sl.shortlist_regret(scores, analyze_h.top(group["rule"], metrics,
                                                           ai.SHORT)),
        "random": sl.random_regret(scores, ai.SHORT)})
    short = pool.units(short)
    sections.append(("2. The fixed set of three scores (secondary)", (
        f"Shortlists of size {ai.SHORT}, with the lineage as the unit: the frozen "
        f"set ({', '.join(group['shortlist'])}) has {short['fixed'].mean():.2f}, "
        f"above {az.HOLD:g} point in {int((short['fixed'] > az.HOLD).sum())} of "
        f"{len(short)} lineages. The first three scores of the rule have "
        f"{short['rule'].mean():.2f}, and a random set {short['random'].mean():.2f}. "
        f"Fixed set against the rule's set: "
        f"{an.sentence(an.adds(short, 'fixed', 'rule'))}.\n\n**The set covers the "
        f"new lineages: {'yes' if covers(short['fixed']) else 'no'}** (mean at most "
        f"{COVER_MEAN:g}, and above {az.HOLD:g} point in fewer than a quarter of "
        "the lineages).")))
    # 3. The range check.
    count = aj.outside(frozen, metrics)
    marked = (count > frozen["outside_limit"]).to_numpy()
    mean, low, high = two_groups(single[RULE].to_numpy()[marked],
                                 single[RULE].to_numpy()[~marked])
    separates = "not decided (a group has fewer than 2 models)" if np.isnan(mean) \
        else ("yes" if low > 0 else "no")
    sections.append(("3. The range check (secondary)", (
        f"A model is marked if more than {frozen['outside_limit']} of its "
        f"{len(metrics.columns)} inputs are outside the range of the fit. Marked: "
        f"{int(marked.sum())} of {len(marked)} models (median number of inputs "
        f"outside {count.median():.0f}, largest {count.max()}). Regret of the rule: "
        f"marked {single[RULE][marked].mean():.2f}, others "
        f"{single[RULE][~marked].mean():.2f}; difference {mean:.2f} ({low:.2f} to "
        f"{high:.2f}, bootstrap over the models). **The check separates: "
        f"{separates}.**")))
    # 4. OOD sets that the fit did not see.
    rows = []
    for name, rule in far["set_left_out"].items():
        alone = pool.scores((name,))
        both = pool.units(pd.DataFrame({
            "without": analyze_h.regret_of(alone, rule.choose(metrics)),
            "with": analyze_h.regret_of(alone, list(picks[RULE]))}))
        reading = an.adds(both, "without", "with")
        rows.append({"set": name, "fit_without_the_set": reading["regret"],
                     "fit_with_the_set": reading["other_regret"],
                     "difference": reading["difference"], "low": reading["low"],
                     "high": reading["high"]})
    sections.append(("4. OOD sets that the fit did not see (secondary)", (
        "For each far set: the regret on that set of the rule fitted for the other "
        "three sets, against the rule under test (fitted for the four sets). The "
        "lineage is the unit.\n\n" + block(pd.DataFrame(rows), 2))))
    # 5. By source and by type.
    source = pool.listed["source"].replace({"X1": "X", "X2": "X"})
    kind = pool.listed["arch_type"]
    shown = [RULE, ONE, TAG, TAG_MODELS, *DIRECT]
    by_source = single[shown].groupby([source, lineage]).mean().groupby(level=0).mean()
    sections.append(("5. By source and by type (secondary)", (
        "By source, over the lineages:\n\n"
        + block(by_source.assign(lineages=lineage.groupby(source).nunique())
                .reset_index(names="source"), 2)
        + "\n\nBy library, over the models:\n\n"
        + block(single[shown].groupby(pool.listed["library"]).mean().assign(
            models=pool.listed["library"].value_counts())
            .reset_index(names="library"), 2)
        + "\n\nBy type, over the models:\n\n"
        + block(single[shown].groupby(kind).mean().assign(
            models=kind.value_counts()).reset_index(names="type"), 2))))
    # 6. The normalized Mahalanobis score as a fixed choice, by type.
    regret = scores.rsub(scores.max(axis=1), axis=0)
    table = pd.DataFrame({
        "MahaPP": regret["MahaPP"].groupby(kind).mean(),
        "above_1": (regret["MahaPP"] > az.HOLD).groupby(kind).sum(),
        "rule": single[RULE].groupby(kind).mean(), "models": kind.value_counts()})
    best = str(regret.mean().idxmin())
    sections.append(("6. The normalized Mahalanobis score, by type (secondary)", (
        block(table.reset_index(names="type"), 2)
        + f"\n\nOver all models MahaPP has {regret['MahaPP'].mean():.2f}. The best "
        f"fixed score in hindsight is {best}, with {regret[best].mean():.2f}; it "
        f"leaves {int((regret[best] > az.HOLD).sum())} of {len(regret)} models more "
        f"than {az.HOLD:g} point below their best score.")))
    # 7. Negative controls.
    both = units
    null = aj.random_order(group["rule"], metrics, scores, lineage)
    real = float(units[RULE].mean())
    sections.append(("7. Negative controls (secondary)", (
        f"- The frozen rule with the statistics of the models in a random order "
        f"({len(null)} draws): mean regret {null.mean():.2f}, 5% to 95% "
        f"{np.quantile(null, 0.05):.2f} to {np.quantile(null, 0.95):.2f}, lowest "
        f"{null.min():.2f}. Draws at or below the frozen rule ({real:.2f}): "
        f"{int((null <= real).sum())} of {len(null)}.\n- A frozen rule from the "
        f"validation accuracy alone against the fixed score: "
        f"{an.sentence(an.adds(both, ACCURACY, ONE))}.\n- The frozen rule against "
        f"it: {an.sentence(an.adds(both, RULE, ACCURACY))}.")))
    # 8. Other targets, and AUGRC.
    lines = []
    for name, other in frozen["groups"].items():
        if name == PRIMARY:
            continue
        target = pool.scores(tuple(other["sets"]))
        each = pool.units(aj.regrets(pool.picks(frozen, name), target))
        lines.append(
            f"- **{name}** (sets: {', '.join(other['sets'])}; fixed score "
            f"{other[ONE]}): rule against the fixed score: "
            f"{an.sentence(an.adds(each, RULE, ONE))}. The rule holds: "
            f"{'yes' if an.holds(each, RULE) else 'no'}. Table by tag with lineage "
            f"weights {each[TAG].mean():.2f}, with model weights "
            f"{each[TAG_MODELS].mean():.2f}.")
    lost = aj.augrc_lost(pool.tables, tuple(group["sets"]), picks,
                         (RULE, ONE, TAG, *DIRECT))
    sections.append(("8. Other targets, and AUGRC (secondary, no outcome letter)", (
        "\n".join(lines) + "\n- Regret in AUGRC points on the far sets, over the "
        "models: " + ", ".join(f"{name} {value:.3f}" for name, value in lost.items())
        + ".")))
    # 9. A fit that saw the third pool.
    fit_tables_, fit_listed, fit_metrics = fit
    fit_scores = ai.targets_of(fit_tables_, tuple(group["sets"]),
                               list(ALL_CSFS)).loc[fit_listed.index]
    again = pd.concat([units, pool.units(refit(
        pool, scores, fit_metrics, fit_scores, fit_listed["lineage"]).rename(
            "refit").to_frame())], axis=1)
    sections.append(("9. A fit that saw the third pool (secondary)", (
        "Each lineage of the pool is left out once. The rule is fitted on the "
        f"other lineages of the pool and on the {len(fit_listed)} models of the "
        f"frozen fit.\n\n- Against the frozen rule: "
        f"{an.sentence(an.adds(again, 'refit', RULE))}. It holds: "
        f"{'yes' if an.holds(again, 'refit') else 'no'}.")))
    # 11. The rule without KPCA_RecError.
    sections.append((f"11. The rule without {far[WITHOUT]['removed']} (secondary)", (
        f"The regret of each rule is against the best of the {len(ALL_CSFS)} scores."
        f"\n\n- The rule without the score against the rule: "
        f"{an.sentence(an.adds(units, WITHOUT, RULE))}. It holds: "
        f"{'yes' if an.holds(units, WITHOUT) else 'no'}. Models with another "
        f"choice: {int((picks[WITHOUT] != picks[RULE]).sum())} of {len(picks)}.")))
    # 12. The direct choices on textures and on ImageNet-O.
    lines = []
    for name in ("textures", "imagenet_o"):
        other = frozen["groups"][name]
        target = pool.scores(tuple(other["sets"]))
        chosen = pd.DataFrame({
            ONE: other[ONE],
            **{task: direct_pick(pool.values, (task,), "mean_auroc")
               for task in ACCEPTED_TASKS},
            **{column: direct_pick(pool.values, tasks, merit)
               for column, (tasks, merit) in DIRECT.items() if tasks == FIVE}},
            index=target.index)
        each = pool.units(aj.regrets(chosen, target))
        lines.append(f"- **{name}** (fixed score {other[ONE]}, "
                     f"{each[ONE].mean():.2f}): " + "; ".join(
                         f"{column}: {an.sentence(an.adds(each, column, ONE))}"
                         for column in each.columns if column != ONE) + ".")
    title = "12. The direct choices on textures and on ImageNet-O (secondary)"
    sections.append((title, (
        "Each direct choice against the frozen fixed score of the target. "
        "`shuffle16` and `ampswap` are the choices from one accepted task alone "
        "(the score with the best AUROC on the task).\n\n" + "\n".join(lines))))
    return sections


def precision_section(frozen: dict, full: Pool, units: pd.DataFrame,
                      mixed: Pool | None) -> tuple[str, str]:
    """Reading 10: the same decision with mixed precision."""
    title = "10. The same analysis with mixed precision (secondary)"
    if mixed is None:
        return title, "**No reading:** there are no result files with mixed precision."
    text = (f"Result files: {len(mixed.facts)}. Models that stay: {len(mixed.kept)} "
            f"in {mixed.lineage.nunique()} lineages (full precision: "
            f"{len(full.kept)} in {full.lineage.nunique()})."
            + ("" if mixed.left.empty else
               f"\n\nModels that leave with mixed precision ({len(mixed.left)}):\n\n"
               + block(mixed.left)))
    if mixed.stop:
        return title, text + f"\n\n**No reading:** {mixed.stop}."
    scores = mixed.scores(tuple(frozen["groups"][PRIMARY]["sets"]))
    picks = mixed.picks(frozen)
    other = mixed.units(aj.regrets(picks, scores))
    same = [name for name in full.kept if name in set(mixed.kept)]
    changed = int((full.picks(frozen).loc[same, RULE] != picks.loc[same, RULE]).sum())
    gap = abs(float(other[RULE].mean()) - float(units[RULE].mean()))
    stable = letter(other) == letter(units) and gap <= PRECISION_LIMIT
    return title, text + (
        "\n\n" + aj.decision(other, "lineages")
        + f"\n\nOutcome with mixed precision: {aj.outcome(other)}; {aj.label(other)}; "
        f"{label_d(other)}; {label_l(other)}.\n\n- Mean regret of the rule: "
        f"{other[RULE].mean():.2f} with mixed precision, {units[RULE].mean():.2f} "
        f"with full precision (difference {gap:.2f}).\n- Models with another choice "
        f"of the rule in the two precisions: {changed} of {len(same)}.\n\n**The "
        f"outcome does not depend on the precision: {'yes' if stable else 'no'}** "
        f"(the same outcome letter, and a difference of at most "
        f"{PRECISION_LIMIT:g} points).")


def test_report(frozen: dict, listed: pd.DataFrame, root: Path,
                allow_missing: bool = False, strict: bool = True,
                tab: tuple[dict, list[Path]] | None = None) -> tuple[str, str]:
    """The report of the test, and why it gives no outcome letter (an empty text
    if it gives one).

    Args:
        tab: The frozen file of the second learner and the files of its
            predictions. None if the analysis runs without them.

    Raises:
        SystemExit: If the result files are not those of a protocol run.
    """
    pool = Pool(frozen, listed, root, FULL, allow_missing, strict)
    mixed = (Pool(frozen, listed, root, MIXED, True, strict)
             if (Path(root) / MIXED).is_dir() and any((Path(root) / MIXED).glob("*.json"))
             else None)
    facts = pool.facts
    difference = (facts["val_accuracy"] - facts["published"]).abs()
    by_source = pd.DataFrame({
        "planned": listed["source"].value_counts(),
        "stay": pool.listed["source"].value_counts(),
        "lineages_planned": listed.groupby("source")["lineage"].nunique(),
        "lineages": pool.listed.groupby("source")["lineage"].nunique()}
    ).fillna(0).astype(int)
    sections = [("Frozen files and gates", (
        f"Rules: `{RULES_PATH.name}`, fitted on {len(frozen['fit_models'])} models "
        f"in {frozen['fit_lineages']} lineages. List: `{zoo_pool3_list.PATH.name}`, "
        f"{len(listed)} models in {listed['lineage'].nunique()} lineages. Result "
        f"files with full precision: {len(facts)}."
        + "\n\nBy source, the planned models and the models that stay:\n\n"
        + block(by_source.reset_index(names="source"))
        + f"\n\n**Gate W.** Largest difference between the measured and the "
        f"published accuracy: {100 * difference.max():.2f} points (limit "
        f"{100 * ai.ACCURACY_LIMIT:.1f}). **Gate M passes:** {pool.gap:.2e} (limit "
        f"{az.METRIC_LIMIT:.0e}), rows that could not be compared: {pool.skipped}. "
        + (f"**Head check:** the lowest agreement of a model that stays is "
           f"{100 * facts.loc[pool.kept, 'agreement'].min():.2f}%."
           if pool.kept else "")
        + ("\n\nNo model leaves." if pool.left.empty else
           f"\n\nModels that leave ({len(pool.left)}):\n\n" + block(pool.left))
        + f"\n\n**Count gate:** {pool.lineage.nunique()} lineages stay (at least "
        f"{MIN_LINEAGES} for an outcome letter)."
        + "\n\n**Full precision** is float32 with no mixed precision. The run keeps "
        "the default of torch for convolutions on the GPU, which is a mantissa of "
        "10 bits (TF32) on recent GPUs (decision of 2026-11-30). GPU and TF32 "
        f"settings of the passes: {passes_of(root, FULL, list(facts.index))}."
        + f"\n\nTime of an evaluation with full precision: "
        f"{facts['seconds'].mean() / 60:.1f} minutes on average, "
        f"{facts['seconds'].sum() / 3600:.1f} hours in total."))]
    if pool.stop:
        sections.append(("The outcome on the far sets",
                         f"**No outcome letter:** {pool.stop}."))
    else:
        outcome, found = outcome_section(frozen, pool)
        fit = fit_of(root)
        absent = ("**No reading:** the analysis ran without the predictions of the "
                  "second learner (`--without-tab`).")
        second = tab_section(frozen, tab[0], pool, fit, found, tab[1]) if tab else (
            "Planned comparison P: the rule with a second learner", absent)
        later = readings(frozen, pool, found, fit)
        sections += [*outcome, second, *later[:9],
                     precision_section(frozen, pool, found["units"], mixed),
                     *later[9:]]
        scores, picks, single = found["scores"], found["picks"], found["single"]
        models = pool.listed[["source", "lineage", "arch_type", "recipe_tag"]].assign(
            accuracy=pool.accuracy, choice=picks[RULE], best=scores.idxmax(axis=1),
            **{name: single[name] for name in (RULE, ONE, TAG, TAG_MODELS, *DIRECT)})
        sections.append(("Models", block(models.reset_index(names="model"), 2)))
    text = ("# Amendment A18, part 2: a rule from a broad fit, frozen, on a third "
            "pool\n\nNothing is trained and nothing is fitted for the outcome: "
            "every choice comes from the frozen file. The files with full precision "
            "give the outcome letter.\n"
            + "".join(f"\n## {title}\n\n{body}\n" for title, body in sections))
    return text, pool.stop


def freeze_report(content: dict, path: Path, spec: dict | None = None,
                  tab_path: Path | None = None) -> str:
    """The text that records the frozen choices."""
    second = "" if spec is None or tab_path is None else (
        f"\n## The second learner\n\nFile `{tab_path.name}`, SHA-256 "
        f"`{rules.file_hash(tab_path)}`.\n\n- Learner: {spec['learner']}, seed "
        f"{spec['seed']} ({spec['package']}; {spec['settings']}).\n- Fit rows: "
        f"{spec['fit_rows']}, with {spec['inputs']} inputs and {spec['targets']} "
        f"targets. SHA-256 of the fit rows: `{spec['fit_sha256']}`.\n- Fit script: "
        f"{spec['fit_script']}.\n- Reported with no label: "
        f"{spec['reported']['second_learner']}, the seeds "
        f"{spec['reported']['seeds']}, and the controls "
        f"{spec['reported']['controls']}.\n")
    lines = [f"- Target {name}: fixed score {group[ONE]}; by tag with lineage "
             f"weights {group[TAG]}; with model weights {group[TAG_MODELS]}; set of "
             f"three {group['shortlist']}."
             for name, group in content["groups"].items()]
    far = content["far"]
    return (
        f"# Amendment A18, part 2: the frozen choices\n\nFile `{path.name}`, "
        f"SHA-256 `{rules.file_hash(path)}`.\n\n- Models of the fit: "
        f"{len(content['fit_models'])}, in {content['fit_lineages']} lineages "
        f"({content['fit_pool'].count('a16')} of amendment A16, "
        f"{content['fit_pool'].count('a17')} of amendment A17). Inputs of the rule: "
        f"{len(content['groups'][PRIMARY]['rule']['columns'])}.\n"
        + "\n".join(lines)
        + "\n- Rules of the curve: " + ", ".join(
            f"{len(drawn)} of {size} lineages" for size, drawn in far["curve"].items())
        + f"; the rule of amendment A17 (11 lineages); a rule from the "
        f"{far['timm_lineages']} new lineages of timm.\n- Rules with one far set "
        f"left out: {', '.join(far['set_left_out'])}.\n- Rule without "
        f"{far[WITHOUT]['removed']}: {len(far[WITHOUT]['rule']['columns'])} inputs, "
        f"{len(far[WITHOUT]['rule']['csfs'])} scores.\n- Direct choices: "
        f"{content['direct']}.\n- Range check: more than {content['outside_limit']} "
        f"inputs outside the range of the fit.\n" + second)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("step", choices=("freeze", "gates", "export-tab", "test"))
    parser.add_argument("--results-root", required=True)
    parser.add_argument("--rules", default=str(RULES_PATH))
    parser.add_argument("--tab-rules", default=str(TAB_PATH),
                        help="the frozen file of the second learner")
    parser.add_argument("--models-file", default=str(zoo_pool3_list.PATH))
    parser.add_argument("--tables", default=str(TAB_TABLES),
                        help="export-tab: the file of the tables")
    parser.add_argument("--tab-predictions", nargs="+", metavar="FILE",
                        help="test: the predictions of the second learner")
    parser.add_argument("--without-tab", action="store_true",
                        help="test: run with no predictions of the second learner. "
                             "Its comparison then has no reading, and a later "
                             "reading is not a planned one")
    parser.add_argument("--allow-other-files", action="store_true",
                        help="accept files with other hashes and other image "
                             "counts (tests only)")
    parser.add_argument("--allow-missing", action="store_true",
                        help="a model with no result file (its evaluation failed) "
                             "is reported and counts as a model that leaves")
    parser.add_argument("--out")
    args = parser.parse_args()
    root, path, tab_path = Path(args.results_root), Path(args.rules), Path(
        args.tab_rules)
    strict = not args.allow_other_files
    stop = ""
    if args.step == "freeze":
        for file in (path, tab_path):
            if file.exists():
                raise SystemExit(f"{file.name} exists: the choices are frozen once")
        content = build(root)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(content) + "\n")
        spec = build_tab(root, load(path))
        tab_path.write_text(json.dumps(spec, indent=1) + "\n")
        text = freeze_report(content, path, spec, tab_path)
        name = "stage_l_freeze.md"
    else:
        models = Path(args.models_file)
        if strict:
            for file, wanted in ((path, RULES_SHA256), (models, MODELS_SHA256),
                                 (tab_path, TAB_SHA256)):
                if not wanted or rules.file_hash(file) != wanted:
                    raise SystemExit(f"{file.name} does not have the frozen hash")
        listed = pd.DataFrame(zoo_pool3_list.load(models)).set_index("id")
        frozen, spec = load(path), json.loads(tab_path.read_text())
        if args.step == "gates":
            text, name = gates_report(frozen, listed, root), "stage_l_gates.md"
        elif args.step == "export-tab":
            pool = Pool(frozen, listed, root, FULL, args.allow_missing, strict)
            text = export_tab(frozen, spec, pool, fit_of(root), Path(args.tables))
            name = "stage_l_tables.md"
        else:
            if not args.tab_predictions and not args.without_tab:
                raise SystemExit(
                    "the test needs the predictions of the second learner "
                    "(--tab-predictions), so that its choices exist before a "
                    "target is read. Run `export-tab` and the fit first.")
            tab = (spec, [Path(file) for file in args.tab_predictions]
                   ) if args.tab_predictions else None
            text, stop = test_report(frozen, listed, root, args.allow_missing,
                                     strict, tab)
            name = "stage_l_report.md"
    out = Path(args.out) if args.out else HERE / "outputs" / name
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    print(text)
    if stop:
        raise SystemExit(f"no outcome letter: {stop}")


if __name__ == "__main__":
    main()
