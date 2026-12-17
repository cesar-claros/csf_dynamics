"""Side study (exploratory): is the geometry of the representation associated
with the choice of a score?

    python -m dynamics.analyze_similarity --results-root dyn_results \
        --measures dynamics/outputs/similarity_measures.npz

The readings are fixed in the plan before any measurement existed. The targets
of the public models were read in amendments A16 to A19, so the study supports
no planned claim. Models: the 215 models of the fit, and the models of the third
pool and of the new population that pass their gates. The lineage is the unit.

Reading 1: the partial Mantel correlation between the distance of two lineages
and the distance of their score profiles, with the tag distance held fixed.
Reading 2: a neighbour selector (the best score of the nearest fit models)
against the frozen table by tag. Reading 3: the same selector with the fit
models in a random order. Reading 4: MSA against CKA. Reading 5: reading 1 for
the collapse descriptors. Reading 6: the distortion descriptors against "a
Mahalanobis score is the best score of the model".

Plan: ../documentation/representation_similarity_side_study_2026-12-16.md
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from dynamics import analyze_h, zoo_pool3_list, zoo_pool4_list
from dynamics import analyze_i as ai
from dynamics import analyze_j as aj
from dynamics import analyze_l as al
from dynamics import analyze_m as am
from dynamics import analyze_s as an
from dynamics import analyze_tabrule as tr
from dynamics import analyze_z as az
from dynamics import similarity_measures as sm
from dynamics.analyze_e import block
from dynamics.scores import ALL_CSFS

HERE = Path(__file__).resolve().parent
MEASURES = HERE / "outputs" / "similarity_measures.npz"
#: The measures of the readings, and the reference distances.
CKA, MSA, NC, STAT, TAG = "S-CKA", "S-MSA", "S-NC", "S-STAT", "S-TAG"
TESTED = (CKA, MSA)
#: Reading 1: smallest partial correlation, largest p, and permutations.
MIN_CORRELATION, MAX_P, PERMUTATIONS = 0.10, 0.05, 2000
#: Reading 2: neighbours of the selector, and the numbers that are reported.
NEIGHBOURS, REPORTED = 5, (1, 3, 5, 10)
#: Reading 3: draws of the control, and the point that the selector must be below.
CONTROL_DRAWS, CONTROL_POINT = 500, 0.05
#: Reading 6: the scores of the split, the smallest AUROC, and the interval level
#: (0.05 over three descriptors).
MAHALANOBIS = ("Maha", "MahaPP")
MIN_AUROC, LEVEL = 0.70, 1 - 0.05 / 3
RESAMPLES = 2000
POOLS = {"third pool (A18)": "zoo_pool3", "new population (A19)": "zoo_pool4"}
NEIGHBOUR = "neighbours"
TABPFN = "tabpfn_rule"


def lineage_means(distance: np.ndarray, codes: np.ndarray) -> np.ndarray:
    """The mean distance between the models of every two lineages. `codes` gives
    the lineage of each model as an integer from 0."""
    member = np.zeros((codes.max() + 1, len(codes)))
    member[codes, np.arange(len(codes))] = 1
    member /= member.sum(axis=1, keepdims=True)
    return member @ distance @ member.T


def upper(matrix: np.ndarray) -> np.ndarray:
    return matrix[np.triu_indices(len(matrix), 1)]


def partial_correlation(first: np.ndarray, second: np.ndarray, fixed: np.ndarray
                        ) -> float:
    """The correlation of two vectors with a third one held fixed."""
    r_xy, r_xz, r_yz = (np.corrcoef(a, b)[0, 1] for a, b in (
        (first, second), (first, fixed), (second, fixed)))
    return float((r_xy - r_xz * r_yz) / np.sqrt((1 - r_xz ** 2) * (1 - r_yz ** 2)))


def mantel(distance: np.ndarray, profile: np.ndarray, fixed: np.ndarray,
           permutations: int = PERMUTATIONS, seed: int = 0) -> dict:
    """The plain and the partial Mantel correlation of two lineage matrices, with
    the one-sided p of the partial one from permutations of the lineages."""
    y, z = upper(profile), upper(fixed)
    found = partial_correlation(upper(distance), y, z)
    rng = np.random.default_rng(seed)
    above = 0
    for _ in range(permutations):
        order = rng.permutation(len(distance))
        above += partial_correlation(upper(distance[np.ix_(order, order)]), y, z
                                     ) >= found
    return {"plain": float(np.corrcoef(upper(distance), y)[0, 1]), "partial": found,
            "p": (1 + above) / (1 + permutations), "lineages": len(distance)}


def resampled(matrices: list[np.ndarray], order: np.ndarray) -> list[np.ndarray]:
    """The entries of each lineage matrix for the pairs of a resample of the
    lineages. Pairs of one lineage with itself are left out."""
    rows, columns = np.triu_indices(len(order), 1)
    keep = order[rows] != order[columns]
    return [matrix[order[rows][keep], order[columns][keep]] for matrix in matrices]


def difference_interval(first: np.ndarray, second: np.ndarray, profile: np.ndarray,
                        fixed: np.ndarray, seed: int = 0) -> tuple[float, float, float]:
    """The partial correlation of the first distance minus that of the second,
    with a 95% interval from a bootstrap over the lineages."""
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(RESAMPLES):
        a, b, y, z = resampled([first, second, profile, fixed],
                               rng.integers(0, len(first), len(first)))
        values.append(partial_correlation(a, y, z) - partial_correlation(b, y, z))
    exact = (partial_correlation(upper(first), upper(profile), upper(fixed))
             - partial_correlation(upper(second), upper(profile), upper(fixed)))
    return float(exact), float(np.quantile(values, 0.025)), float(
        np.quantile(values, 0.975))


def neighbour_picks(distance: np.ndarray, fit_scores: pd.DataFrame, k: int
                    ) -> list[str]:
    """Per test model (a row of `distance`, with one column for each fit model):
    the score with the highest mean target over its `k` nearest fit models."""
    values = fit_scores.to_numpy()
    nearest = np.argsort(distance, axis=1, kind="stable")[:, :k]
    return [str(fit_scores.columns[values[rows].mean(axis=0).argmax()])
            for rows in nearest]


def auroc(values: np.ndarray, positive: np.ndarray) -> float:
    """The share of pairs (a positive model, another model) where the positive
    model has the higher value. Ties count as a half."""
    ranks = pd.Series(values).rank().to_numpy()
    n_pos, n_neg = int(positive.sum()), int((~positive).sum())
    return float((ranks[positive].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def separation(values: np.ndarray, positive: np.ndarray, codes: np.ndarray,
               seed: int = 0) -> dict:
    """The AUROC of one descriptor for a split of the models, in the direction
    that it has on all models, with an interval from a bootstrap over lineages."""
    found = auroc(values, positive)
    sign = 1.0 if found >= 0.5 else -1.0
    rng = np.random.default_rng(seed)
    members = [np.flatnonzero(codes == code) for code in np.unique(codes)]
    draws = []
    for _ in range(RESAMPLES):
        rows = np.concatenate([members[i] for i in rng.integers(
            0, len(members), len(members))])
        if positive[rows].all() or not positive[rows].any():
            continue
        draws.append(auroc(sign * values[rows], positive[rows]))
    return {"auroc": max(found, 1 - found), "higher_for_the_group": sign > 0,
            "low": float(np.quantile(draws, (1 - LEVEL) / 2)),
            "high": float(np.quantile(draws, 1 - (1 - LEVEL) / 2))}


class Study:
    """The models, their targets, and the distances between them."""

    def __init__(self, root: Path, measures: Path, strict: bool = True) -> None:
        self.frozen, self.root = al.load(), Path(root)
        group = self.frozen["groups"][al.PRIMARY]
        sets, csfs = tuple(group["sets"]), list(ALL_CSFS)
        self.fit = al.fit_of(root)
        tables, listed, metrics = self.fit
        lists = {"zoo_pool3": zoo_pool3_list.load(), "zoo_pool4": zoo_pool4_list.load()}
        self.pools = {
            name: am.make_pool(self.frozen, pd.DataFrame(lists[folder]).set_index("id"),
                               root, folder + "_full", False, strict)
            for name, folder in POOLS.items()}
        parts = [(listed, metrics, ai.targets_of(tables, sets, csfs).loc[listed.index])]
        parts += [(pool.listed, pool.metrics, pool.scores(sets))
                  for pool in self.pools.values()]
        self.listed = pd.concat([part[0][["lineage", "arch_type", "recipe_tag"]]
                                 for part in parts])
        self.scores = pd.concat([part[2] for part in parts])
        inputs = group["rule"].inputs(pd.concat([part[1] for part in parts]))
        self.fit_ids = list(listed.index)
        saved = np.load(measures, allow_pickle=False)
        names = [str(name) for name in saved["names"]]
        missing = sorted(set(self.listed.index) - set(names))
        if missing:
            raise SystemExit(f"the measures have no row for {len(missing)} models, "
                             f"first: {missing[:5]}")
        rows = [names.index(name) for name in self.listed.index]
        at = np.ix_(rows, rows)
        table = pd.DataFrame(saved["descriptors"][rows], index=self.listed.index,
                             columns=[str(n) for n in saved["descriptor_names"]])
        self.descriptors = table
        scaled = (table[list(sm.COLLAPSE)] - table[list(sm.COLLAPSE)].mean()
                  ) / table[list(sm.COLLAPSE)].std()
        cells = aj.cells_of(self.listed).to_numpy()
        self.distances = {
            CKA: saved["cka"][at], MSA: saved["msa"][at],
            NC: euclidean(scaled.to_numpy()), STAT: euclidean(inputs),
            TAG: (cells[:, None] != cells[None, :]).astype(float)}
        self.msa_share = float(saved["msa_share"][at].min())
        profile = self.scores.to_numpy() - self.scores.to_numpy().mean(axis=1,
                                                                      keepdims=True)
        self.profile = euclidean(profile)
        self.codes = pd.factorize(self.listed["lineage"])[0]
        self.position = {name: i for i, name in enumerate(self.listed.index)}

    def lineage(self, matrix: np.ndarray) -> np.ndarray:
        return lineage_means(matrix, self.codes)


def euclidean(rows: np.ndarray) -> np.ndarray:
    squares = (rows ** 2).sum(axis=1)
    return np.sqrt(np.clip(squares[:, None] + squares[None, :] - 2 * rows @ rows.T,
                           0, None))


def association(study: Study) -> tuple[str, dict]:
    """Readings 1, 4, and 5."""
    profile, fixed = study.lineage(study.profile), study.lineage(study.distances[TAG])
    found = {name: mantel(study.lineage(study.distances[name]), profile, fixed)
             for name in (CKA, MSA, NC, STAT)}
    holds = {name: bool(found[name]["partial"] >= MIN_CORRELATION
                        and found[name]["p"] < MAX_P) for name in found}
    rows = [{"measure": name, **found[name], "holds": holds[name]} for name in found]
    gap, low, high = difference_interval(
        study.lineage(study.distances[MSA]), study.lineage(study.distances[CKA]),
        profile, fixed)
    text = (
        f"Lineages: {found[CKA]['lineages']}. Distance between two lineages: the "
        "mean over the pairs of their models. Score profile of a model: its far "
        "AUROC for the 23 scores minus their mean. `partial` holds the tag distance "
        f"fixed, and `p` comes from {PERMUTATIONS} permutations of the lineages:\n\n"
        + block(pd.DataFrame(rows), 3)
        + f"\n\nA reading holds if the partial correlation is at least "
        f"{MIN_CORRELATION} and p is below {MAX_P}."
        + "".join(f"\n- **Reading 1, {name}: \"the similarity is associated with the "
                  f"choice beyond the tags\": {'yes' if holds[name] else 'no'}.**"
                  for name in TESTED)
        + f"\n- **Reading 5, the collapse descriptors ({NC}): "
        f"{'yes' if holds[NC] else 'no'}.**"
        + f"\n- {STAT} (the inputs of the selector) is a reference."
        + f"\n- Reading 4, first part: the partial correlation of {MSA} minus that "
        f"of {CKA} is {gap:+.3f} ({low:+.3f} to {high:+.3f}, bootstrap over "
        "lineages).")
    return text, {"holds": holds, "msa_minus_cka": (gap, low, high)}


def selector_table(study: Study, name: str, pool: al.Pool,
                   tab: pd.Series | None) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """The regret of each lineage for the neighbour selectors of the tested
    measures and for the frozen choices, the table of one pool, and the control."""
    rows = [study.position[m] for m in pool.kept]
    columns = [study.position[m] for m in study.fit_ids]
    fit_scores = study.scores.loc[study.fit_ids]
    scores = study.scores.loc[pool.kept]
    picks = pool.picks(study.frozen).assign(**{am.MAHA: am.MAHA_SCORE})
    if tab is not None:
        picks[TABPFN] = tab.reindex(picks.index)
    control = {}
    for measure in (CKA, MSA, NC, STAT):
        part = study.distances[measure][np.ix_(rows, columns)]
        for k in REPORTED:
            picks[f"{NEIGHBOUR} {measure} k={k}"] = neighbour_picks(part, fit_scores, k)
        if measure in TESTED:
            rng = np.random.default_rng(0)
            draws = []
            for _ in range(CONTROL_DRAWS):
                shuffled = neighbour_picks(part[:, rng.permutation(len(columns))],
                                           fit_scores, NEIGHBOURS)
                draws.append(pool.units(analyze_h.regret_of(scores, shuffled).to_frame(
                    "x"))["x"].mean())
            control[measure] = float(np.quantile(draws, CONTROL_POINT))
    units = pool.units(aj.regrets(picks, scores))
    shown = [al.ONE, al.TAG, al.TAG_MODELS, "maximin_3", "maximin_5", al.RULE,
             *([TABPFN] if tab is not None else []),
             *[c for c in units.columns if c.startswith(NEIGHBOUR)]]
    lines = []
    for column in shown:
        row = {"choice": column, "regret": units[column].mean(),
               "above_1": int((units[column] > az.HOLD).sum()),
               "holds": an.holds(units, column)}
        if column.startswith(NEIGHBOUR):
            reading = an.adds(units, column, al.TAG)
            row |= {"minus_table": reading["difference"], "low": reading["low"],
                    "high": reading["high"]}
        lines.append(row)
    return units, pd.DataFrame(lines), control


def tabpfn_picks(study: Study) -> dict[str, pd.Series | None]:
    """The choices of the frozen rule with TabPFN for each pool, if the stored
    predictions of amendments A18 and A19 are present."""
    spec = json.loads(al.TAB_PATH.read_text())
    out: dict[str, pd.Series | None] = dict.fromkeys(POOLS)
    files = {"third pool (A18)": HERE / "outputs" / "rule_predictions_pool3.npz",
             "new population (A19)": HERE / "outputs" / "rule_predictions_pool4.npz"}
    for name, pool in study.pools.items():
        if not files[name].exists():
            continue
        if name.startswith("third"):
            beds = [al.tab_bed(study.frozen, spec, pool, study.fit)]
        else:
            wide = am.make_pool(study.frozen, pool.planned, study.root,
                                pool.folder, False, True, True)
            beds = am.beds_of(study.frozen, spec, pool, wide, study.fit)
        predictions, _ = tr.read_predictions([files[name]], str(
            tr.arrays_of(beds)["content_sha256"]))
        out[name] = am.learner_picks(predictions, beds[0], am.LEARNER)
    return out


def selection(study: Study, tab: dict[str, pd.Series | None]) -> tuple[str, dict]:
    """Readings 2, 3, and the second part of reading 4."""
    parts, tag, better, read, below = [], {}, {}, {}, {}
    for name, pool in study.pools.items():
        units, table, control = selector_table(study, name, pool, tab[name])
        parts.append(f"**{name}:** {len(pool.kept)} models in "
                     f"{pool.lineage.nunique()} lineages. Regret in points, with the "
                     "lineage as the unit. `minus_table` is the paired difference to "
                     "the frozen table by tag with lineage weights:\n\n"
                     + block(table, 2))
        for measure in TESTED:
            column = f"{NEIGHBOUR} {measure} k={NEIGHBOURS}"
            reading = an.adds(units, column, al.TAG)
            read.setdefault(measure, []).append(
                units[column].mean() < control[measure])
            tag.setdefault(measure, []).append(
                not reading["low"] > 0 and units[column].mean() <= units[al.TAG].mean())
            better.setdefault(measure, []).append(reading["supported"])
        other = an.adds(units, f"{NEIGHBOUR} {MSA} k={NEIGHBOURS}",
                        f"{NEIGHBOUR} {CKA} k={NEIGHBOURS}")
        below.setdefault(MSA, []).append(other["supported"])
        parts.append(
            f"Control (reading 3), the {100 * CONTROL_POINT:.0f}% point of "
            f"{CONTROL_DRAWS} draws with the fit models in a random order: "
            + ", ".join(f"{m} {control[m]:.2f}" for m in TESTED)
            + f". {MSA} minus {CKA} at k={NEIGHBOURS}: {an.sentence(other)}.")
    lines = []
    for measure in TESTED:
        if not all(read[measure]):
            lines.append(f"- **Reading 2, {measure}: not read.** The selector is "
                         "not below the control in both pools (reading 3).")
            continue
        lines.append(f"- **Reading 2, {measure}: \"the similarity gives a measured "
                     f"tag\": {'yes' if all(tag[measure]) else 'no'}.** \"Better than "
                     f"the tags\": {'yes' if all(better[measure]) else 'no'}.")
    lines.append(f"- Reading 4, second part: the selector from {MSA} is below the "
                 f"one from {CKA} in both pools: {'yes' if all(below[MSA]) else 'no'}.")
    return "\n\n".join(parts) + "\n\n" + "\n".join(lines), {
        "tag": {m: all(tag[m]) and all(read[m]) for m in TESTED},
        "msa_below_cka": all(below[MSA])}


def axis(study: Study) -> tuple[str, bool]:
    """Reading 6."""
    positive = study.scores.idxmax(axis=1).isin(MAHALANOBIS).to_numpy()
    rows = [{"descriptor": name, **separation(
        study.descriptors[name].to_numpy(), positive, study.codes)}
            for name in sm.DISTORTION]
    table = pd.DataFrame(rows)
    holds = bool(((table["auroc"] >= MIN_AUROC) & (table["low"] > 0.5)).any())
    return (
        f"Split of the {len(positive)} models: {int(positive.sum())} models have "
        f"{' or '.join(MAHALANOBIS)} as their best score on the far sets. AUROC of "
        "each descriptor for the split, in the direction that it has on all models, "
        f"with an interval at the level {100 * LEVEL:.1f}% (bootstrap over "
        "lineages):\n\n" + block(table, 3)
        + f"\n\n**Reading 6, \"the distortion separates the two groups\": "
        f"{'yes' if holds else 'no'}** (an AUROC of at least {MIN_AUROC} with a "
        "lower limit above 0.5).", holds)


def report(root: Path, measures: Path, strict: bool = True) -> str:
    study = Study(root, measures, strict)
    first, found = association(study)
    second, chosen = selection(study, tabpfn_picks(study))
    third, separates = axis(study)
    more = (found["msa_minus_cka"][1] > 0) or chosen["msa_below_cka"]
    counts = study.listed.groupby(study.listed["lineage"]).size()
    sections = [
        ("Models and measures", (
            f"{len(study.listed)} models in {len(counts)} lineages: "
            f"{len(study.fit_ids)} models of the fit, and "
            + ", ".join(f"{len(pool.kept)} of the {name}"
                        for name, pool in study.pools.items())
            + f". Measures file: `{Path(measures).name}`. Smallest share of usable "
            f"slice points of a pair of models: {study.msa_share:.3f}.")),
        ("Readings 1, 4, and 5: the association", first),
        ("Readings 2, 3, and 4: the neighbour selector", second),
        ("Reading 6: one descriptor against the main axis of the choice", third),
        ("The statements", "\n".join([
            *[f"- Reading 1, {m}: {'holds' if found['holds'][m] else 'does not hold'}."
              for m in TESTED],
            *[f"- Reading 2, {m}: {'a measured tag' if chosen['tag'][m] else 'no'}."
              for m in TESTED],
            (f"- Reading 4, \"the intrinsic measure does more\": "
            f"{'yes' if more else 'no'}."),
            (f"- Reading 5, the collapse descriptors: "
            f"{'holds' if found['holds'][NC] else 'does not hold'}."),
            f"- Reading 6: {'yes' if separates else 'no'}.",
            "- Reading 7 (extra inputs for the selector) "
            + ("can run: reading 1 holds for a measure."
               if any(found["holds"][m] for m in TESTED) else
               "does not run: reading 1 holds for no measure.")]))]
    return ("# Side study (exploratory): the geometry of the representation and "
            "the choice of a score\n\nThe readings were fixed before the "
            "measurements. The targets were read before, so no statement here is a "
            "planned claim.\n"
            + "".join(f"\n## {title}\n\n{body}\n" for title, body in sections))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--results-root", required=True)
    parser.add_argument("--measures", default=str(MEASURES))
    parser.add_argument("--out")
    args = parser.parse_args()
    text = report(Path(args.results_root), Path(args.measures))
    out = Path(args.out) if args.out else HERE / "outputs" / "similarity_report.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
