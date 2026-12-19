"""Side study, reading 7: the similarity of representations as extra inputs of the
selector. The tables for the fit of the learner, and the reading of its predictions.

    python -m dynamics.similarity_inputs export --results-root dyn_results
    python -m dynamics.similarity_inputs read --results-root dyn_results \
        --predictions dynamics/outputs/rule_predictions_similarity.npz

The 8 principal coordinates of the CKA distance are added to the 69 inputs of the
frozen rule, and the learner of the frozen rule is fitted again on the same 215
models. The fit runs in the repository of the learner (`csf_dynamics_tabpfn`,
`dynamics/fit_tables.py`), which reads only the tables.

Exploratory. The details were fixed before the tables existed.
Plan: ../documentation/representation_similarity_side_study_2026-12-16.md
"""
from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path

import numpy as np
import pandas as pd

from dynamics import analyze_j as aj
from dynamics import analyze_l as al
from dynamics import analyze_m as am
from dynamics import analyze_s as an
from dynamics import analyze_similarity as asim
from dynamics import analyze_tabrule as tr
from dynamics import analyze_z as az
from dynamics.analyze_e import block

HERE = Path(__file__).resolve().parent
TABLES = HERE / "outputs" / "rule_tables_similarity.npz"
PREDICTIONS = HERE / "outputs" / "rule_predictions_similarity.npz"
#: The measure, and the number of its principal coordinates.
MEASURE, COORDINATES = asim.CKA, 8
#: The seed of the random order of the control.
CONTROL_SEED = 7
#: The fits of each pool: with the coordinates, the frozen inputs again, and the
#: coordinates in a random order of the models.
WITH, AGAIN, SHUFFLED = "R", "B", "N"
#: The end of the bed names of each pool, and the stored predictions of its
#: frozen rule.
POOL_TAG = {"third pool (A18)": "3", "new population (A19)": "4"}
#: The learner and the seeds of the frozen rule, and the ridge regression.
LEARNER, SEEDS, RIDGE = al.TAB_LEARNER, al.TAB_SEEDS, al.TAB_CHECK
#: Gate: the smallest share of models where the fit of the frozen inputs gives the
#: stored choice of the frozen rule.
MIN_AGREEMENT = 0.95
#: The columns of the reading.
FROZEN, SIMILARITY, REFIT, CONTROL = ("frozen_rule", "with_similarity",
                                      "frozen_inputs_again", "random_order")
TITLES = {WITH: "the 69 inputs and the 8 coordinates",
          AGAIN: "the 69 inputs of the frozen rule",
          SHUFFLED: "the 69 inputs and the 8 coordinates in a random order"}


@dataclasses.dataclass
class Axes:
    """The principal axes of a set of reference models."""

    #: One column for each axis: an eigenvector of the centred squared distances.
    vectors: np.ndarray
    #: The eigenvalue of each axis.
    values: np.ndarray
    #: The mean squared distance of each reference model, and the mean of all.
    row_means: np.ndarray
    grand: float
    #: Every eigenvalue, from the largest one.
    spectrum: np.ndarray


def axes_of(distance: np.ndarray, k: int = COORDINATES) -> Axes:
    """The first `k` principal axes of a matrix of distances between reference
    models (classical scaling). The sign of an axis makes its largest entry
    positive.

    Raises:
        ValueError: If fewer than `k` eigenvalues are positive.
    """
    squared = np.asarray(distance, dtype=np.float64) ** 2
    row_means, grand = squared.mean(axis=1), float(squared.mean())
    gram = -0.5 * (squared - row_means[:, None] - row_means[None, :] + grand)
    values, vectors = np.linalg.eigh((gram + gram.T) / 2)
    order = np.argsort(values)[::-1]
    values, vectors = values[order], vectors[:, order]
    if values[k - 1] <= 1e-12 * values[0]:
        raise ValueError(f"fewer than {k} principal axes have a positive eigenvalue")
    kept = vectors[:, :k]
    largest = kept[np.abs(kept).argmax(axis=0), np.arange(k)]
    return Axes(kept * np.sign(largest), values[:k], row_means, grand, values)


def coordinates(axes: Axes, distance: np.ndarray) -> np.ndarray:
    """The principal coordinates of models from their distances to the reference
    models (the formula of Gower). A row of `distance` is one model, and a column
    is one reference model. A reference model gets its own coordinates."""
    squared = np.asarray(distance, dtype=np.float64) ** 2
    gram = -0.5 * (squared - squared.mean(axis=1, keepdims=True)
                   - axes.row_means[None, :] + axes.grand)
    return gram @ axes.vectors / np.sqrt(axes.values)


def extended(fold: tr.Fold, fit_extra: np.ndarray, test_extra: np.ndarray) -> tr.Fold:
    """A fit with more input columns. The rows, the targets, and the weights stay."""
    return dataclasses.replace(fold, x_fit=np.hstack([fold.x_fit, fit_extra]),
                               x_test=np.hstack([fold.x_test, test_extra]))


def orders(fit_rows: int, test_rows: list[int], seed: int = CONTROL_SEED
           ) -> tuple[np.ndarray, list[np.ndarray]]:
    """The random order of the fit rows, and one for the test rows of each pool."""
    rng = np.random.default_rng(seed)
    return rng.permutation(fit_rows), [rng.permutation(rows) for rows in test_rows]


def extra_inputs(study: asim.Study) -> tuple[Axes, np.ndarray, dict[str, np.ndarray]]:
    """The axes of the fit models, their coordinates, and the coordinates of the
    models of each pool. Each coordinate has the mean and the standard deviation
    of the fit rows removed. No target is read."""
    distance = study.distances[MEASURE]
    reference = [study.position[name] for name in study.fit_ids]
    axes = axes_of(distance[np.ix_(reference, reference)])
    fit = coordinates(axes, distance[np.ix_(reference, reference)])
    mean, std = fit.mean(axis=0), fit.std(axis=0)
    pools = {name: (coordinates(axes, distance[np.ix_(
        [study.position[m] for m in pool.kept], reference)]) - mean) / std
        for name, pool in study.pools.items()}
    return axes, (fit - mean) / std, pools


def beds_of(study: asim.Study) -> tuple[list[tr.Bed], Axes]:
    """The three fits of each pool. `analyze_l.tab_bed` checks that the fit rows
    are the frozen ones and that the ridge regression from the tables gives the
    choices of the frozen ridge rule."""
    spec = json.loads(al.TAB_PATH.read_text())
    axes, fit_extra, pool_extra = extra_inputs(study)
    fit_order, test_orders = orders(len(fit_extra),
                                    [len(pool.kept) for pool in study.pools.values()])
    beds = []
    for (name, pool), test_order in zip(study.pools.items(), test_orders, strict=True):
        base = al.tab_bed(study.frozen, spec, pool, study.fit)
        fold, extra = base.folds[0], pool_extra[name]
        if fold.test_ids != list(pool.kept):
            raise SystemExit(f"{name}: the test rows are not the models of the pool")
        folds = {WITH: extended(fold, fit_extra, extra), AGAIN: fold,
                 SHUFFLED: extended(fold, fit_extra[fit_order], extra[test_order])}
        beds += [dataclasses.replace(base, name=kind + POOL_TAG[name],
                                     title=f"{name}: {TITLES[kind]}", folds=[item])
                 for kind, item in folds.items()]
    return beds, axes


def export(study: asim.Study, out: Path) -> str:
    """Write the tables. No target of a model of a pool is read here."""
    beds, axes = beds_of(study)
    arrays = tr.arrays_of(beds)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **arrays)  # type: ignore[arg-type]
    positive = axes.spectrum[axes.spectrum > 0].sum()
    lines = [f"- Bed `{bed.name}` ({bed.title}): {bed.folds[0].x_fit.shape[0]} fit "
             f"rows, {bed.folds[0].x_fit.shape[1]} inputs, "
             f"{bed.folds[0].y_fit.shape[1]} targets, {len(bed.folds[0].test_ids)} "
             "test rows." for bed in beds]
    return (
        "# Side study, reading 7: the tables for the fit\n\n"
        + "\n".join(lines)
        + f"\n- The fit rows of every bed have the frozen hash of "
        f"`{al.TAB_PATH.name}`, and the ridge regression from the tables of the "
        f"beds `{AGAIN}` gives the choice of the frozen ridge rule for every model."
        f"\n- Principal coordinates of {MEASURE} between the {len(study.fit_ids)} "
        f"fit models: the first {COORDINATES} axes hold "
        f"{100 * axes.values.sum() / positive:.1f}% of the sum of the positive "
        "eigenvalues, and the negative eigenvalues have "
        f"{100 * -axes.spectrum[axes.spectrum < 0].sum() / positive:.1f}% of it. "
        "The coordinates of a test model come from its distances to the fit models."
        f"\n- Control: the coordinates in a random order of the models (seed "
        f"{CONTROL_SEED}).\n- Content hash of the tables: "
        f"`{arrays['content_sha256']}`.\n- File: `{out}`.\n")


def stored(study: asim.Study) -> dict[str, tuple[dict, tr.Bed]]:
    """The stored predictions of the frozen rule for each pool (amendments A18 and
    A19), and the bed of their test rows.

    Raises:
        SystemExit: If a file is missing or comes from other tables.
    """
    spec = json.loads(al.TAB_PATH.read_text())
    out = {}
    for name, pool in study.pools.items():
        path = HERE / "outputs" / f"rule_predictions_pool{POOL_TAG[name]}.npz"
        if not path.exists():
            raise SystemExit(f"the stored predictions are missing: {path.name}")
        if POOL_TAG[name] == "3":
            beds = [al.tab_bed(study.frozen, spec, pool, study.fit)]
        else:
            wide = am.make_pool(study.frozen, pool.planned, study.root, pool.folder,
                                False, True, True)
            beds = am.beds_of(study.frozen, spec, pool, wide, study.fit)
        predictions, _ = tr.read_predictions(
            [path], str(tr.arrays_of(beds)["content_sha256"]))
        out[name] = (predictions, beds[0])
    return out


def choices(study: asim.Study, name: str, new: dict, beds: dict[str, tr.Bed],
            old: tuple[dict, tr.Bed], seed: int) -> pd.DataFrame | None:
    """The choice of each model of a pool at one seed: the stored frozen rule and
    the three fits of this run. None if a table is missing."""
    learner, tag = tr.seed_name(LEARNER, seed), POOL_TAG[name]
    parts = {FROZEN: am.learner_picks(old[0], old[1], learner),
             SIMILARITY: am.learner_picks(new, beds[WITH + tag], learner),
             REFIT: am.learner_picks(new, beds[AGAIN + tag], learner),
             CONTROL: am.learner_picks(new, beds[SHUFFLED + tag], learner)}
    if any(part is None for part in parts.values()):
        return None
    return pd.DataFrame(parts).loc[list(study.pools[name].kept)]


def compared(units: pd.DataFrame) -> dict:
    """The fit with the coordinates and the control, each against the stored
    frozen rule and against the fit of the frozen inputs of the same run."""
    return {column: {other: an.adds(units, column, other)
                     for other in (FROZEN, REFIT)}
            for column in (SIMILARITY, CONTROL)}


def statement(readings: dict[str, dict]) -> dict:
    """The statement of reading 7 from the readings of the pools at seed 0.

    Args:
        readings: Per pool: `agreement`, the share of models where the fit of the
            frozen inputs gives the stored choice, and `compared`, the output of
            `compared`.
    """
    gate = all(item["agreement"] >= MIN_AGREEMENT for item in readings.values())
    other = FROZEN if gate else REFIT
    adds = all(item["compared"][SIMILARITY][other]["supported"]
               for item in readings.values())
    control = all(item["compared"][CONTROL][other]["supported"]
                  for item in readings.values())
    return {"gate": gate, "against": other, "adds": adds, "control": control,
            "statement": bool(adds and not control)}


def pool_section(study: asim.Study, name: str, new: dict, beds: dict[str, tr.Bed],
                 old: tuple[dict, tr.Bed]) -> tuple[str, dict]:
    """The reading of one pool: seed 0, the other seeds, and the ridge regression."""
    pool = study.pools[name]
    scores = study.scores.loc[list(pool.kept)]
    first = choices(study, name, new, beds, old, SEEDS[0])
    if first is None:
        raise SystemExit(f"{name}: the predictions of {LEARNER} at seed {SEEDS[0]} "
                         "are missing or not finite")
    units = pool.units(aj.regrets(first, scores))
    found = compared(units)
    agreement = float((first[REFIT] == first[FROZEN]).mean())
    rows = []
    for column in (FROZEN, REFIT, SIMILARITY, CONTROL):
        row = {"choice": column, "regret": units[column].mean(),
               "above_1": int((units[column] > az.HOLD).sum()),
               "holds": an.holds(units, column),
               "other_choice": int((first[column] != first[FROZEN]).sum())}
        if column in found:
            reading = found[column][FROZEN]
            row |= {"minus_frozen": reading["difference"], "low": reading["low"],
                    "high": reading["high"], "lower": reading["lower"],
                    "higher": reading["higher"]}
        rows.append(row)
    seeds = []
    for seed in SEEDS:
        table = choices(study, name, new, beds, old, seed)
        if table is None:
            seeds.append({"seed": seed, "note": "no predictions"})
            continue
        part = pool.units(aj.regrets(table, scores))
        line: dict = {"seed": seed, FROZEN: part[FROZEN].mean()}
        for column in (SIMILARITY, CONTROL):
            reading = an.adds(part, column, FROZEN)
            line |= {column: part[column].mean(),
                     f"{column}_minus": reading["difference"],
                     f"{column}_low": reading["low"],
                     f"{column}_high": reading["high"]}
        seeds.append(line)
    tag = POOL_TAG[name]
    ridge = {SIMILARITY: am.learner_picks(new, beds[WITH + tag], RIDGE),
             REFIT: am.learner_picks(new, beds[AGAIN + tag], RIDGE)}
    frozen_ridge = pool.picks(study.frozen)[al.RULE]
    text = (
        f"**{name}:** {len(pool.kept)} models in {pool.lineage.nunique()} lineages. "
        f"Regret in points, with the lineage as the unit, at seed {SEEDS[0]}. "
        "`minus_frozen` is the paired difference to the stored frozen rule, and "
        "`other_choice` is the number of models with another choice than that of "
        "the stored frozen rule:\n\n" + block(pd.DataFrame(rows), 2)
        + f"\n\nGate: the fit of the frozen inputs gives the stored choice for "
        f"{100 * agreement:.0f}% of the models. Against the fit of the frozen inputs "
        f"of this run: with the coordinates, "
        f"{an.sentence(found[SIMILARITY][REFIT])}. Control, "
        f"{an.sentence(found[CONTROL][REFIT])}.\n\nSeeds (reported), each against "
        "the stored frozen rule of the same seed:\n\n" + block(pd.DataFrame(seeds), 2))
    if all(part is not None for part in ridge.values()):
        table = pd.DataFrame({al.RULE: frozen_ridge, **ridge}).loc[list(pool.kept)]
        part = pool.units(aj.regrets(table, scores))
        same = int((table[REFIT] == table[al.RULE]).sum())
        text += (f"\n\nRidge regression (reported): with the 77 inputs, "
                 f"{an.sentence(an.adds(part, SIMILARITY, al.RULE))}. The ridge "
                 f"regression with the 69 inputs gives the choice of the frozen "
                 f"ridge rule for {same} of {len(table)} models.")
    return text, {"agreement": agreement, "compared": found}


def report(study: asim.Study, path: Path) -> str:
    """The reading of the predictions of the fit."""
    beds, _ = beds_of(study)
    new, learners = tr.read_predictions(
        [path], str(tr.arrays_of(beds)["content_sha256"]))
    by_name, old = {bed.name: bed for bed in beds}, stored(study)
    parts, readings = [], {}
    for name in study.pools:
        text, readings[name] = pool_section(study, name, new, by_name, old[name])
        parts.append(text)
    found = statement(readings)
    lines = [
        (f"- Gate: {'passes' if found['gate'] else 'FAILS'} (the fit of the frozen "
         f"inputs gives the stored choice for at least {100 * MIN_AGREEMENT:.0f}% of "
         f"the models of each pool). The comparison is against "
         + ("the stored frozen rule." if found["gate"] else
            "the fit of the frozen inputs of this run, because the gate fails.")),
        (f"- The fit with the coordinates is below it in both pools with intervals "
         f"below 0: {'yes' if found['adds'] else 'no'}."),
        (f"- The control is below it in both pools with intervals below 0: "
         f"{'yes' if found['control'] else 'no'}."),
        (f"- **Reading 7, \"the similarity adds to the selector\": "
         f"{'yes' if found['statement'] else 'no'}.**")]
    return (
        "# Side study (exploratory), reading 7: the similarity as extra inputs of "
        "the selector\n\nThe details were fixed before the tables existed. The "
        "targets of the two pools were read before, so no statement here is a "
        f"planned claim.\n\nPredictions: `{Path(path).name}`, learners "
        f"{', '.join(learners)}. Learner of the reading: {LEARNER}.\n\n"
        + "\n\n".join(parts) + "\n\n## The statement\n\n" + "\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("command", choices=("export", "read"))
    parser.add_argument("--results-root", required=True)
    parser.add_argument("--measures", default=str(asim.MEASURES))
    parser.add_argument("--tables", default=str(TABLES))
    parser.add_argument("--predictions", default=str(PREDICTIONS))
    parser.add_argument("--out")
    args = parser.parse_args()
    study = asim.Study(Path(args.results_root), Path(args.measures))
    if args.command == "export":
        text = export(study, Path(args.tables))
        out = Path(args.out) if args.out else HERE / "outputs" / (
            "similarity_inputs_tables.md")
    else:
        text = report(study, Path(args.predictions))
        out = Path(args.out) if args.out else HERE / "outputs" / (
            "similarity_inputs_report.md")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
