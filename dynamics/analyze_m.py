"""Amendment A19: the rule with TabPFN against the simple choices, on a new
population (public ImageNet-1k classifiers trained with more than the ImageNet-1k
labels from a random start).

    python -m dynamics.analyze_m gates --results-root /path/to/dyn_results
    python -m dynamics.analyze_m export-tab --results-root /path/to/dyn_results
    python -m dynamics.analyze_m test --results-root /path/to/dyn_results \
        --tab-predictions dynamics/outputs/rule_predictions_pool4.npz

Nothing is fitted for the outcome. The rule under test is the rule with
TabPFN-3.5 of amendment A18 (`frozen/stage_l_tabrule.json`, 215 fit models). The
simple choices are frozen too: the two tables by tag, the rule from the accuracy
alone (`frozen/stage_l_rules.json`), the four direct choices with no fit, and the
fixed score MahaPP.

Outcome letter (far sets, full precision, the lineage as the unit): B+ if the
rule holds and is below each simple choice, B0 if it holds only, BF if it does
not hold.

`export-tab` writes three sets of tables for the fit on the HPC: bed `L` (the
frozen fit, the models that pass the gates), bed `W` (the frozen fit, with the
models that gate W removes kept in), and bed `X` (a fit with each lineage left
out, on the 215 models and the other lineages of this pool). Bed `X` holds
targets of models of this pool as fit rows. No regret is computed or printed in
that step. `test` stops if the predictions of the second learner are missing, so
that its choices exist before a target is read.

Protocol: ../documentation/new_population_tabpfn_rule_amendment_2026-12-02.md
"""
from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from dynamics import analyze_c, rules, zoo_pool4_list
from dynamics import analyze_i as ai
from dynamics import analyze_j as aj
from dynamics import analyze_l as al
from dynamics import analyze_s as an
from dynamics import analyze_tabrule as tr
from dynamics import analyze_z as az
from dynamics.analyze_e import block
from dynamics.scores import ALL_CSFS

HERE = Path(__file__).resolve().parent
#: SHA-256 of `frozen/a19_models.json` (the list is frozen once).
MODELS_SHA256 = "70a4c4f60f14d339014f4efe082bc0fe8cdfb03e7903850d64ac2c032603bc7b"
FULL, MIXED = "zoo_pool4_full", "zoo_pool4_mixed"
TAB_TABLES = HERE / "outputs" / "rule_tables_pool4.npz"
LEARNER, SECOND = al.TAB_LEARNER, al.TAB_SECOND
BED, WIDE, CROSS = al.TAB_BED, "W", "X"
#: The fixed score that two published papers give as one default.
MAHA, MAHA_SCORE = "fixed_MahaPP", "MahaPP"
#: The simple choices of the outcome letter.
SIMPLE = (al.TAG, al.TAG_MODELS, *al.DIRECT, al.ACCURACY, MAHA)
#: The start of the reason of gate W in `analyze_l.gates`.
GATE_W = "gate W"
#: Columns of the list that give the groups of a secondary reading.
GROUPS = ("arch_type", "kind", "lineage_in_fit")


def make_pool(frozen: dict, listed: pd.DataFrame, root: Path, folder: str,
              allow_missing: bool = False, strict: bool = True,
              keep_gate_w: bool = False) -> al.Pool:
    """The result files of one precision after the gates. With `keep_gate_w` the
    models that fail gate W only stay (the sensitivity reading)."""
    if not keep_gate_w:
        return al.Pool(frozen, listed, root, folder, allow_missing, strict)
    usual = al.gates

    def wide(*args) -> pd.DataFrame:
        left = usual(*args)
        return left[~left["reason"].str.startswith(GATE_W)].reset_index(drop=True)

    with mock.patch.object(al, "gates", wide):
        return al.Pool(frozen, listed, root, folder, allow_missing, strict)


def cross_bed(frozen: dict, pool: al.Pool, fit: tuple) -> tr.Bed:
    """Bed `X`: one fit for each lineage of the pool, on the 215 models and the
    other lineages of the pool, with the lineage as the test rows."""
    tables, listed, metrics = fit
    group = frozen["groups"][al.PRIMARY]
    sets, csfs = tuple(group["sets"]), list(ALL_CSFS)
    fit_scores = ai.targets_of(tables, sets, csfs).loc[listed.index]
    scores = pool.scores(sets)
    folds = []
    for name in sorted(pool.lineage.unique()):
        test = (pool.lineage == name).to_numpy()
        both_metrics = pd.concat([pool.metrics[~test], metrics])
        both_scores = pd.concat([scores[~test], fit_scores])
        lineage = pd.concat(["a19/" + pool.lineage[~test], listed["lineage"]])
        weights = ai.balanced(lineage)
        rule = ai.fit_weighted(both_metrics, both_scores, ai.usable(both_metrics),
                               weights)
        folds.append(tr.fold_of(name, rule, both_metrics, both_scores, weights,
                                pool.metrics[test]))
    empty = pd.DataFrame(index=pool.metrics.index)
    return tr.Bed(CROSS, "A19: a fit with each lineage of the new population left "
                  "out", "lineage", list(group["rule"].csfs), empty, pool.lineage,
                  empty, folds)


def beds_of(frozen: dict, spec: dict, pool: al.Pool, wide: al.Pool, fit: tuple
            ) -> list[tr.Bed]:
    """The three beds of the tables file. The path gate of `analyze_l.tab_bed`
    runs for the two beds with the frozen fit."""
    return [al.tab_bed(frozen, spec, pool, fit),
            dataclasses.replace(al.tab_bed(frozen, spec, wide, fit), name=WIDE),
            cross_bed(frozen, pool, fit)]


def export_tab(frozen: dict, spec: dict, pool: al.Pool, wide: al.Pool, fit: tuple,
               out: Path) -> str:
    """Write the tables for the fit of the second learner."""
    if pool.stop:
        raise SystemExit(f"no tables: {pool.stop}")
    beds = beds_of(frozen, spec, pool, wide, fit)
    arrays = tr.arrays_of(beds)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **arrays)  # type: ignore[arg-type]
    return (
        "# Amendment A19: the tables for the second learner\n\n"
        f"- Bed `{BED}`: the frozen fit of {spec['fit_rows']} rows, and the "
        f"{len(pool.kept)} models in {pool.lineage.nunique()} lineages that pass "
        "the gates with full precision. Only their inputs are in the file.\n"
        f"- Bed `{WIDE}`: the same fit, and {len(wide.kept)} models (the models "
        "that fail gate W only are kept).\n"
        f"- Bed `{CROSS}`: {len(beds[2].folds)} fits, each with one lineage of the "
        "pool left out. These fits have targets of models of the pool as fit rows. "
        "No regret was computed in this step.\n"
        "- Path gate: the ridge regression from the tables gives the choice of the "
        f"frozen rule for every model of the beds `{BED}` and `{WIDE}`.\n"
        f"- Content hash of the tables: `{arrays['content_sha256']}`.\n"
        f"- File: `{out}`.\n")


def letter(units: pd.DataFrame, name: str = LEARNER) -> str:
    """B+, B0, or BF for one rule against the simple choices."""
    if not an.holds(units, name):
        return "BF, the rule is not within 1 point"
    below = [an.adds(units, name, other)["supported"] for other in SIMPLE]
    if all(below):
        return "B+, the rule holds and is below each simple choice"
    return (f"B0, the rule holds and is below {sum(below)} of {len(SIMPLE)} simple "
            "choices")


def against_simple(units: pd.DataFrame, name: str) -> pd.DataFrame:
    """One row for each simple choice: its regret, and the rule against it."""
    rows = []
    for other in SIMPLE:
        found = an.adds(units, name, other)
        rows.append({"simple_choice": other, "regret": units[other].mean(),
                     "above_1": int((units[other] > az.HOLD).sum()),
                     "rule_minus_choice": found["difference"], "low": found["low"],
                     "high": found["high"], "p": found["p"],
                     "lower": found["lower"], "higher": found["higher"],
                     "below": found["supported"]})
    return pd.DataFrame(rows)


def letter_text(units: pd.DataFrame, name: str, what: str) -> str:
    """The table and the sentences of one reading of the letter."""
    mean, low, high = analyze_c.interval(units[name].to_numpy())
    return (
        f"{what} Regret in points of the correct-only AUROC on the far sets, with "
        f"the lineage as the unit ({len(units)} lineages). `rule_minus_choice` is "
        "the paired difference, with its 95% interval and the sign-flip p:\n\n"
        + block(against_simple(units, name), 2)
        + f"\n\n- **The rule holds:** {'yes' if an.holds(units, name) else 'no'} "
        f"(mean {mean:.2f}, interval {low:.2f} to {high:.2f}, above {az.HOLD:g} "
        f"point in {int((units[name] > az.HOLD).sum())} of {len(units)} lineages)."
        f"\n- Against the frozen fixed score: "
        f"{an.sentence(an.adds(units, name, al.ONE))}."
        f"\n- The simple choice with the lowest mean here (in hindsight): "
        f"{units[list(SIMPLE)].mean().idxmin()} "
        f"({units[list(SIMPLE)].mean().min():.2f}).")


def learner_picks(predictions: dict, bed: tr.Bed, learner: str) -> pd.Series | None:
    """The choices of one learner for the test rows of every fit of a bed, or None
    if a table is missing or not finite."""
    parts = []
    for number, fold in enumerate(bed.folds):
        table = predictions.get(f"{learner}.{bed.name}.{number:03d}")
        if (table is None or table.shape != (len(fold.test_ids), len(bed.csfs))
                or not np.isfinite(table).all()):
            return None
        parts.append(pd.Series(tr.picks_of(table, bed.csfs), index=fold.test_ids))
    return pd.concat(parts)


def units_of(pool: al.Pool, frozen: dict, extra: dict[str, pd.Series]
             ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """The choices, the regret of each model, and the regret of each lineage, for
    the frozen choices, the fixed score MahaPP, and the given choices."""
    scores = pool.scores(tuple(frozen["groups"][al.PRIMARY]["sets"]))
    picks = pool.picks(frozen).assign(**{MAHA: MAHA_SCORE}, **{
        name: series.reindex(scores.index) for name, series in extra.items()})
    single = aj.regrets(picks, scores)
    return picks, single, pool.units(single)


def groups_section(pool: al.Pool, single: pd.DataFrame) -> str:
    """The mean regret by type, by kind of training, and by lineage in the fit."""
    shown = [LEARNER, al.RULE, al.ONE, *SIMPLE]
    parts = []
    for column in GROUPS:
        if column not in pool.listed:
            continue
        key = pool.listed[column].astype(str)
        table = single[shown].groupby([key, pool.lineage]).mean().groupby(
            level=0).mean()
        table = table.assign(lineages=pool.lineage.groupby(key).nunique(),
                             models=key.value_counts())
        parts.append(f"By `{column}`, over the lineages of each group:\n\n"
                     + block(table.reset_index(names=column), 2))
    return "\n\n".join(parts) + ("\n\nA lineage with models in two groups counts in "
                                 "both. These are descriptions with few units.")


def learners_section(pool: al.Pool, frozen: dict, predictions: dict,
                     learners: list[str], bed: tr.Bed) -> str:
    """Every learner of the predictions on the frozen fit: its regret, its letter,
    and its difference to the frozen ridge rule."""
    extra = {}
    for learner in learners:
        chosen = learner_picks(predictions, bed, learner)
        if chosen is not None:
            extra[learner] = chosen
    _, _, units = units_of(pool, frozen, extra)
    rows = []
    for name in extra:
        found = an.adds(units, name, al.RULE)
        rows.append({"learner": name, "regret": units[name].mean(),
                     "above_1": int((units[name] > az.HOLD).sum()),
                     "holds": an.holds(units, name),
                     "minus_ridge": found["difference"], "low": found["low"],
                     "high": found["high"], "p": found["p"],
                     "letter": letter(units, name).split(",")[0]})
    text = ("Each learner has the inputs, the target, and the fit rows of the "
            "frozen ridge rule. `minus_ridge` is the paired difference to the "
            "frozen ridge rule, with its 95% interval. The letter of a learner "
            "other than the rule under test is a description:\n\n"
            + block(pd.DataFrame(rows), 2)
            + f"\n\n**Comparison P of amendment A18, on this pool: "
            f"{al.label_p(units)}.**")
    if al.TAB_CHECK in extra and (units[al.TAB_CHECK] - units[al.RULE]
                                  ).abs().max() > 1e-9:
        text += ("\n\n**The ridge regression of the fit step differs from the "
                 "frozen rule. Do not read the learners.**")
    missing = [name for name in learners if name not in extra]
    if missing:
        text += ("\n\nLearners with predictions that are missing or not finite: "
                 + ", ".join(missing) + ".")
    return text


def unknown_section(frozen: dict, pool: al.Pool, picks: pd.DataFrame,
                    scores: pd.DataFrame) -> str:
    """The letter if the two tables by tag read an undocumented recipe as `yes`.

    A model with an undocumented recipe takes the cell `ported` by the frozen
    rule of amendment A17, and a transformer has no such cell, so it gets the
    fixed score. Most modern recipes have label smoothing or mixup, so `yes` is
    the probable true tag. This reading shows if the letter depends on that.
    """
    unknown = pool.listed["recipe_tag"] == "unknown"
    if not unknown.any():
        return "No model of the pool has an undocumented recipe."
    read = pool.listed.assign(
        recipe_tag=pool.listed["recipe_tag"].replace({"unknown": "yes"}))
    cells, group = aj.cells_of(read), frozen["groups"][al.PRIMARY]
    other = picks.assign(**{name: [group[name].get(cell, group[al.ONE])
                                   for cell in cells[picks.index]]
                            for name in (al.TAG, al.TAG_MODELS)})
    units = pool.units(aj.regrets(other, scores))
    by_type = pool.listed.loc[unknown, "arch_type"].value_counts().to_dict()
    return (f"{int(unknown.sum())} models have an undocumented recipe (by type: "
            f"{by_type}). With `yes` in the place of `unknown` for these models:"
            "\n\n" + block(against_simple(units, LEARNER).iloc[:2], 2)
            + f"\n\n**Letter with this reading of the tags: {letter(units)}.**")


def test_report(frozen: dict, spec: dict, listed: pd.DataFrame, root: Path,
                paths: list[Path], allow_missing: bool = False,
                strict: bool = True, full: str = FULL, mixed_folder: str = MIXED
                ) -> tuple[str, str]:
    """The report of the test, and why it gives no outcome letter (an empty text
    if it gives one).

    Raises:
        SystemExit: If the result files or the predictions are not those of the
            protocol.
    """
    pool = make_pool(frozen, listed, root, full, allow_missing, strict)
    wide = make_pool(frozen, listed, root, full, allow_missing, strict, True)
    has_mixed = (Path(root) / mixed_folder).is_dir() and any(
        (Path(root) / mixed_folder).glob("*.json"))
    mixed = al.Pool(frozen, listed, root, mixed_folder, True, strict
                    ) if has_mixed else None
    facts = pool.facts
    gap = (facts["val_accuracy"] - facts["published"]).abs()
    sections = [("Frozen files and gates", (
        f"Rules: `{al.RULES_PATH.name}` and `{al.TAB_PATH.name}`, fitted on "
        f"{len(frozen['fit_models'])} models in {frozen['fit_lineages']} lineages. "
        f"List: `{zoo_pool4_list.PATH.name}`, {len(listed)} models in "
        f"{listed['lineage'].nunique()} lineages. Result files with full "
        f"precision: {len(facts)}.\n\n**Gate W.** Largest difference between the "
        f"measured and the published accuracy: {100 * gap.max():.2f} points (limit "
        f"{100 * ai.ACCURACY_LIMIT:.1f}). **Gate M passes:** {pool.gap:.2e}."
        + ("\n\nNo model leaves." if pool.left.empty else
           f"\n\nModels that leave ({len(pool.left)}):\n\n" + block(pool.left))
        + f"\n\n**Count gate:** {pool.lineage.nunique()} lineages stay (at least "
        f"{al.MIN_LINEAGES} for an outcome letter). Time of an evaluation with "
        f"full precision: {facts['seconds'].mean() / 60:.1f} minutes on average, "
        f"{facts['seconds'].sum() / 3600:.1f} hours in total."))]
    if pool.stop:
        sections.append(("The outcome", f"**No outcome letter:** {pool.stop}."))
        return _text(sections), pool.stop
    fit = al.fit_of(root)
    beds = beds_of(frozen, spec, pool, wide, fit)
    predictions, learners = tr.read_predictions(paths, str(tr.arrays_of(beds)[
        "content_sha256"]))
    chosen = learner_picks(predictions, beds[0], LEARNER)
    if chosen is None:
        stop = f"the predictions of {LEARNER} are missing or not finite"
        sections.append(("The outcome", f"**No outcome letter:** {stop}."))
        return _text(sections), stop
    second = learner_picks(predictions, beds[0], SECOND)
    picks, single, units = units_of(pool, frozen, {LEARNER: chosen} | (
        {SECOND: second} if second is not None else {}))
    sections.append(("The outcome: the rule with TabPFN against the simple choices", (
        letter_text(units, LEARNER, "The rule under test is the frozen rule with "
                    f"{spec['learner']} (seed {spec['seed']}, {spec['package']}), "
                    f"with the {spec['fit_rows']} fit rows of amendment A18.")
        + f"\n\n**Outcome: {letter(units)}.**"
        + (f"\n\n{SECOND} (reported, no letter of the plan): "
           f"{letter(units, SECOND)}; mean {units[SECOND].mean():.2f}."
           if second is not None else ""))))
    # Secondary readings.
    outcome, found = al.outcome_section(frozen, pool)
    sections.append((("1. The frozen ridge rule (secondary, the letters of "
                     "amendment A18)"), outcome[0][1]))
    sections.append(("1b. The learners against the frozen ridge rule (secondary)",
                     learners_section(pool, frozen, predictions, learners,
                                      beds[0])))
    sections.append((("2. By type, by kind of training, and by lineage in the fit "
                     "(secondary)"), groups_section(pool, single)))
    sections.append((("2b. The tables by tag if an unknown recipe is read as `yes` "
                     "(secondary)"), unknown_section(frozen, pool, picks,
                                                    found["scores"])))
    kept = learner_picks(predictions, beds[1], LEARNER)
    if kept is None or wide.stop:
        text = "**No reading.**"
    else:
        _, _, wide_units = units_of(wide, frozen, {LEARNER: kept})
        text = (letter_text(wide_units, LEARNER, f"{len(wide.kept)} models in "
                            f"{wide.lineage.nunique()} lineages, with the models "
                            "that fail gate W only kept in.")
                + f"\n\n**Letter with these models: {letter(wide_units)}.**")
    sections.append(("3. Sensitivity to gate W (secondary)", text))
    crossed = learner_picks(predictions, beds[2], LEARNER)
    if crossed is None:
        text = "**No reading:** the predictions of the fits are missing."
    else:
        _, _, cross_units = units_of(pool, frozen, {LEARNER: crossed})
        text = (letter_text(cross_units, LEARNER, "Each lineage is left out of a "
                            "fit on the 215 models and the other lineages of this "
                            "pool. This is an estimate inside the pool, and not a "
                            "test of a frozen rule.")
                + f"\n\n**Letter of this reading: {letter(cross_units)}.**")
    sections.append((("4. A fit that covers the kinds of this population "
                     "(secondary)"), text))
    later = al.readings(frozen, pool, found, fit)
    sections += [(f"5.{number} Ridge rule: {title}", body)
                 for number, (title, body) in enumerate(later, 1)]
    sections.append(al.precision_section(frozen, pool, found["units"], mixed))
    shown = [name for name in ("lineage", "kind", "arch_type", "recipe_tag")
             if name in pool.listed]
    models = pool.listed[shown].assign(
        accuracy=pool.accuracy, tabpfn=picks[LEARNER], ridge=picks[al.RULE],
        best=found["scores"].idxmax(axis=1),
        **{name: single[name] for name in (LEARNER, al.RULE, al.ONE, *SIMPLE)})
    sections.append(("Models", block(models.reset_index(names="model"), 2)))
    return _text(sections), ""


def _text(sections: list[tuple[str, str]]) -> str:
    return ("# Amendment A19: the rule with TabPFN against the simple choices, on "
            "a new population\n\nNothing is fitted for the outcome: every choice "
            "comes from a frozen file or needs no fit. The files with full "
            "precision give the outcome letter.\n"
            + "".join(f"\n## {title}\n\n{body}\n" for title, body in sections))


def gates_report(frozen: dict, listed: pd.DataFrame, root: Path, full: str = FULL
                 ) -> str:
    """The gates of a pilot or of a part of the run. No target is read."""
    pool = make_pool(frozen, listed, root, full, True, True)
    facts = pool.facts
    gap = 100 * (facts["val_accuracy"] - facts["published"]).abs()
    return (
        "# Amendment A19: gates\n\nThis report reads no regret.\n\n"
        f"- Result files with full precision: {len(facts)} of {len(listed)}.\n"
        f"- Gate W: largest difference to the published accuracy {gap.max():.2f} "
        f"points (limit {100 * ai.ACCURACY_LIMIT:.1f}).\n"
        f"- Gate M: {pool.gap:.2e} (limit {az.METRIC_LIMIT:.0e}).\n"
        f"- Models that stay: {len(pool.kept)} in {pool.lineage.nunique()} "
        "lineages.\n- Time: "
        f"{facts['seconds'].mean() / 60:.1f} minutes for a model on average.\n\n"
        + ("No model leaves.\n" if pool.left.empty else
           "Models that leave:\n\n" + block(pool.left) + "\n")
        + "\nMeasured accuracy:\n\n" + block(pd.DataFrame({
            "published": 100 * facts["published"],
            "measured": 100 * facts["val_accuracy"], "difference": gap,
            "minutes": facts["seconds"] / 60}).reset_index(names="model"), 2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("step", choices=("gates", "export-tab", "test"))
    parser.add_argument("--results-root", required=True)
    parser.add_argument("--models-file", default=str(zoo_pool4_list.PATH))
    parser.add_argument("--tables", default=str(TAB_TABLES))
    parser.add_argument("--tab-predictions", nargs="+", metavar="FILE",
                        help="test: the predictions of the second learner")
    parser.add_argument("--full-folder", default=FULL, help="tests only")
    parser.add_argument("--mixed-folder", default=MIXED, help="tests only")
    parser.add_argument("--allow-other-files", action="store_true",
                        help="accept a list with another hash and other image "
                             "counts (tests only)")
    parser.add_argument("--allow-missing", action="store_true",
                        help="a model with no result file counts as a model that "
                             "leaves")
    parser.add_argument("--out")
    args = parser.parse_args()
    root, models = Path(args.results_root), Path(args.models_file)
    strict = not args.allow_other_files
    if strict:
        for file, wanted in ((al.RULES_PATH, al.RULES_SHA256),
                             (al.TAB_PATH, al.TAB_SHA256), (models, MODELS_SHA256)):
            if not wanted or rules.file_hash(file) != wanted:
                raise SystemExit(f"{file.name} does not have the frozen hash")
    listed = pd.DataFrame(json.loads(models.read_text())["models"]).set_index("id")
    frozen, spec = al.load(), json.loads(al.TAB_PATH.read_text())
    stop = ""
    if args.step == "gates":
        text, name = gates_report(frozen, listed, root, args.full_folder), (
            "stage_m_gates.md")
    elif args.step == "export-tab":
        pool = make_pool(frozen, listed, root, args.full_folder, args.allow_missing,
                         strict)
        wide = make_pool(frozen, listed, root, args.full_folder, args.allow_missing,
                         strict, True)
        text = export_tab(frozen, spec, pool, wide, al.fit_of(root),
                          Path(args.tables))
        name = "stage_m_tables.md"
    else:
        if not args.tab_predictions:
            raise SystemExit("the test needs the predictions of the second learner "
                             "(--tab-predictions): run `export-tab` and the fit "
                             "first")
        text, stop = test_report(
            frozen, spec, listed, root, [Path(file) for file in args.tab_predictions],
            args.allow_missing, strict, args.full_folder, args.mixed_folder)
        name = "stage_m_report.md"
    out = Path(args.out) if args.out else HERE / "outputs" / name
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    print(text)
    if stop:
        raise SystemExit(f"no outcome letter: {stop}")


if __name__ == "__main__":
    main()
