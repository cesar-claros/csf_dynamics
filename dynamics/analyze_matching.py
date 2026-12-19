"""Matching test: do descriptors of the assumptions of the scores explain where
each family of scores works?

    python -m dynamics.analyze_matching own --results-root dyn_results
    python -m dynamics.analyze_matching public --results-root dyn_results \
        --descriptors dynamics/outputs/assumption_descriptors.npz

Part A (`own`) reads the 314 runs of amendment A15, whose validation statistics
are in the result files. Part B (`public`) reads the 315 public models and the
output of `dynamics.assumption_descriptors`. No selector is fitted.

Exploratory. The families, the pairs, and the readings were fixed before any
computation. Plan: ../documentation/assumption_matching_test_plan_2026-12-19.md
"""
from __future__ import annotations

import argparse
import itertools
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from dynamics import analyze_c, analyze_h
from dynamics import analyze_j as aj
from dynamics import analyze_s as an
from dynamics import analyze_similarity as asim
from dynamics import analyze_t as at
from dynamics import analyze_z as az
from dynamics.analyze_e import block
from dynamics.config import RECIPES
from dynamics.scores import ALL_CSFS

HERE = Path(__file__).resolve().parent
DESCRIPTORS = HERE / "outputs" / "assumption_descriptors.npz"
#: The families of scores, by the assumption of each score.
FAMILIES: dict[str, tuple[str, ...]] = {
    "A": ("MSR", "PE", "GE", "GEN", "REN", "PCE"),
    "B": ("MLS", "Energy"),
    "C": ("FeatureNorm", "GradNorm"),
    "D": ("Maha", "MahaPP"),
    "E": ("Residual", "ViM", "NeCo", "PCA_RecError", "KPCA_RecError", "pNML"),
    "F": ("kNN", "NNGuide"),
    "G": ("NCI", "CTM"),
    "H": ("fDBD",),
}
TITLES = {"A": "shape of the output", "B": "size of the logit", "C": "feature norm",
          "D": "Gaussian classes", "E": "principal subspace", "F": "neighbours",
          "G": "class directions", "H": "boundary"}
#: The matched descriptor of each family, and the sign that the assumption predicts.
MATCHED = {"A": "max_softmax", "B": "max_logit / logit_norm", "C": "norm_cv",
           "D": "radial_tail", "E": "effective_rank / feature size",
           "F": "neighbor_agreement", "G": "class_cosine",
           "H": "margin / logit_norm"}
SIGNS = {"A": 1, "B": 1, "C": -1, "D": -1, "E": -1, "F": 1, "G": 1, "H": 1}
KEYS = tuple(FAMILIES)
#: Reading 1: the largest p. Reading 2: the level of an interval (eight pairs).
MAX_P, PAIR_LEVEL = 0.05, 1 - 0.05 / len(FAMILIES)
RESAMPLES = 2000
TASKS = ("id_errors", "blend", "shuffle")
#: The feature size of the networks of the own runs.
WIDTH = {"resnet18": 512, "resnet50": 2048, "densenet121": 1024}
ACCURACY, SIZE, DISTORTION = "accuracy", "feature_size", "distortion_anchor"


def descriptors_of(stats: pd.DataFrame, size: pd.Series) -> pd.DataFrame:
    """The eight matched descriptors, from the validation statistics of each unit."""
    return pd.DataFrame({
        "A": stats["max_softmax"], "B": stats["max_logit"] / stats["logit_norm"],
        "C": stats["norm_cv"], "D": stats["radial_tail"],
        "E": stats["effective_rank"] / size.reindex(stats.index),
        "F": stats["neighbor_agreement"], "G": stats["class_cosine"],
        "H": stats["margin"] / stats["logit_norm"]}, index=stats.index)


def relative(values: pd.DataFrame) -> pd.DataFrame:
    """Per unit: the mean of each family over its scores, minus the mean of the
    eight family means. `values` has one column for each score."""
    family = pd.DataFrame({key: values[list(names)].mean(axis=1)
                           for key, names in FAMILIES.items()})
    return family.sub(family.mean(axis=1), axis=0)


def standin_of(inputs: pd.DataFrame) -> pd.DataFrame:
    """The relative performance of each family on the three stand-in tasks."""
    mean = pd.DataFrame({csf: inputs[[f"score/{task}/{csf}" for task in TASKS]]
                         .mean(axis=1) for csf in ALL_CSFS})
    return relative(mean)


def holder(scores: pd.DataFrame) -> pd.Series:
    """The family of the best score of each unit."""
    of = {csf: key for key, names in FAMILIES.items() for csf in names}
    return scores.idxmax(axis=1).map(of)


def spearman(x: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Signed rank correlation of each column of `x` with each column of `t`."""
    a = rankdata(x, axis=0)
    b = rankdata(t, axis=0)
    a = (a - a.mean(axis=0)) / a.std(axis=0)
    b = (b - b.mean(axis=0)) / b.std(axis=0)
    return a.T @ b / len(a)


def pairing(matrix: np.ndarray) -> tuple[float, float]:
    """The sum of the diagonal of a square matrix, and the share of all pairings
    of its rows with its columns that have a sum at least as large."""
    size = len(matrix)
    orders = np.array(list(itertools.permutations(range(size))))
    sums = matrix[np.arange(size), orders].sum(axis=1)
    found = float(np.trace(matrix))
    return found, float((sums >= found - 1e-12).mean())


def first_share(values: np.ndarray) -> float:
    """The share of the variance of the standardized columns on their first axis."""
    z = (values - values.mean(axis=0)) / values.std(axis=0)
    eigen = np.linalg.eigvalsh(np.cov(z.T))
    return float(eigen[-1] / eigen.sum())


@dataclass
class Part:
    """The units of one part, ready for the readings."""

    title: str
    unit: str
    #: Per row: the eight descriptors, the eight targets, the eight stand-in
    #: quantities, and the unit of the row for a resample.
    x: pd.DataFrame
    t: pd.DataFrame
    b: pd.DataFrame
    cluster: np.ndarray
    #: Per row: other quantities for the baseline of reading 7.
    extra: pd.DataFrame
    #: Per run or model, for reading 6: the descriptors and the family that holds
    #: the best score.
    single: pd.DataFrame
    best: pd.Series
    notes: list[str] = field(default_factory=list)


def resamples(part: Part, seed: int = 0) -> list[np.ndarray]:
    """Row positions of each resample of the units."""
    names = np.unique(part.cluster)
    members = {name: np.flatnonzero(part.cluster == name) for name in names}
    rng = np.random.default_rng(seed)
    return [np.concatenate([members[name] for name in rng.choice(names, len(names))])
            for _ in range(RESAMPLES)]


def read(part: Part) -> tuple[str, dict]:
    """The readings 1 to 7 of one part."""
    x, t, b = (frame.to_numpy(dtype=np.float64) for frame in (part.x, part.t, part.b))
    signed, behaviour = spearman(x, t), spearman(b, t)
    matrix = np.abs(signed)
    found, p = pairing(matrix)
    behaviour_found, behaviour_p = pairing(np.abs(behaviour))
    draws = resamples(part)
    diagonals = np.array([np.diag(spearman(x[rows], t[rows])) for rows in draws])
    gaps = np.array([np.abs(np.diag(spearman(b[rows], t[rows]))).mean()
                     - np.abs(np.diag(spearman(x[rows], t[rows]))).mean()
                     for rows in draws])
    low, high = (np.quantile(diagonals, q, axis=0)
                 for q in ((1 - PAIR_LEVEL) / 2, 1 - (1 - PAIR_LEVEL) / 2))
    pairs = []
    for i, key in enumerate(KEYS):
        thirds = part.single[key] * SIGNS[key]
        lowest = thirds <= thirds.quantile(1 / 3)
        highest = thirds >= thirds.quantile(2 / 3)
        pairs.append({
            "family": f"{key} {TITLES[key]}", "descriptor": MATCHED[key],
            "correlation": signed[i, i], "low": low[i], "high": high[i],
            "holds": bool(low[i] > 0 or high[i] < 0),
            "predicted_sign": bool(np.sign(signed[i, i]) == SIGNS[key]),
            "rank_in_column": int((matrix[:, i] > matrix[i, i]).sum()) + 1,
            "best_in_lowest_third": float((part.best[lowest] == key).mean()),
            "best_in_highest_third": float((part.best[highest] == key).mean())})
    pairs = pd.DataFrame(pairs)
    gap = float(np.abs(np.diag(behaviour)).mean() - np.diag(matrix).mean())
    gap_low, gap_high = (float(np.quantile(gaps, q)) for q in (0.025, 0.975))
    shown = pd.DataFrame(matrix, index=[f"{k} {MATCHED[k]}" for k in KEYS],
                         columns=list(KEYS)).reset_index(names="descriptor")
    off = matrix[~np.eye(len(KEYS), dtype=bool)].mean()
    baseline = {name: float(np.abs(spearman(
        part.extra[[name]].to_numpy(dtype=np.float64), t)).mean())
        for name in part.extra.columns}
    holds = bool(p < MAX_P)
    more = bool(gap_low > 0)
    text = (
        f"**{part.title}.** {len(part.x)} rows, {len(np.unique(part.cluster))} "
        f"units ({part.unit}). " + " ".join(part.notes)
        + "\n\nAbsolute rank correlation of each descriptor (rows) with the "
        "relative performance of each family (columns). The diagonal holds the "
        "pairs of the plan:\n\n" + block(shown, 2)
        + f"\n\n- **Reading 1, matching:** the sum of the diagonal is {found:.3f} "
        f"(mean {found / len(KEYS):.3f}; the mean of the other entries is "
        f"{off:.3f}). Share of the {len(list(itertools.permutations(KEYS)))} "
        f"pairings with a sum at least as large: p = {p:.4f}. **\"The matching "
        f"holds\": {'yes' if holds else 'no'}.**\n\nReadings 2, 3, and 6, the "
        f"pairs. The interval has the level {100 * PAIR_LEVEL:.1f}% (resample of "
        f"the units). `best_in_lowest_third` is the share of the runs or models "
        "where the family holds the best score, in the third with the weakest "
        "assumption:\n\n" + block(pairs, 3)
        + f"\n\n- **Reading 2:** {int(pairs['holds'].sum())} of {len(KEYS)} pairs "
        f"hold.\n- **Reading 3:** {int(pairs['predicted_sign'].sum())} of "
        f"{len(KEYS)} pairs have the predicted sign.\n- **Reading 4, against the "
        f"stand-in statistics:** the mean diagonal of the stand-in matrix is "
        f"{np.abs(np.diag(behaviour)).mean():.3f} (its matching: sum "
        f"{behaviour_found:.3f}, p = {behaviour_p:.4f}). Stand-in minus descriptors: "
        f"{gap:+.3f} ({gap_low:+.3f} to {gap_high:+.3f}). **\"The stand-in "
        f"statistics explain more than the matched descriptors\": "
        f"{'yes' if more else 'no'}.**\n- **Reading 5, one axis:** the first axis "
        f"holds {100 * first_share(x):.0f}% of the variance of the eight "
        f"descriptors and {100 * first_share(t):.0f}% of that of the eight "
        "targets.\n- **Reading 7, baseline:** mean absolute correlation with the "
        "eight targets: "
        + ", ".join(f"{name} {value:.3f}" for name, value in baseline.items())
        + f". For comparison, the matched descriptors have {found / len(KEYS):.3f} "
        f"on the diagonal and {matrix.mean():.3f} over all entries.")
    return text, {"p": p, "holds": holds, "pairs": int(pairs["holds"].sum()),
                  "signs": int(pairs["predicted_sign"].sum()), "more": more,
                  "gap": (gap, gap_low, gap_high), "matrix": matrix,
                  "signed": signed, "behaviour": behaviour}


def centred(frame: pd.DataFrame, groups: pd.Series) -> pd.DataFrame:
    """Each column minus its mean over the rows of the same group."""
    return frame - frame.groupby(groups.reindex(frame.index)).transform("mean")


def statistics_of(metrics: pd.DataFrame) -> pd.DataFrame:
    """The validation statistics of the last stage and of the logits, by name."""
    wanted = {"max_softmax": "logits", "max_logit": "logits", "logit_norm": "logits",
              "margin": "logits", "accuracy": "logits", "norm_cv": "stage4",
              "radial_tail": "stage4", "effective_rank": "stage4",
              "neighbor_agreement": "stage4", "class_cosine": "stage4"}
    return pd.DataFrame({name: metrics[f"valid/{name}@{layer}"]
                         for name, layer in wanted.items()})


def own_runs(root: Path) -> Part:
    """Part A: the fit runs and the test runs of amendment A15.

    Raises:
        SystemExit: If a run has a value that is not finite.
    """
    frozen, old = an.load(an.RULES_S_PATH), az.load(az.PARTS[1].path)
    sets = az.GROUPS[az.PRIMARY]
    tables, counts = an.training(root)
    meta, _, fit_metrics = at.cells(tables)
    final = an.usual_final(meta)
    fit_scores = az.group_scores(az.aimed(tables, counts, sets), sets, meta.index)
    new = analyze_h.read_stage(root, (an.TEST_STAGE,))
    _, _, scores, _ = an.target_tables(frozen, old, new, az.PRIMARY)
    cells, _, metrics = at.cells(new)
    last = metrics[analyze_c.final_mask(cells)].droplevel("epoch")
    metrics = pd.concat([fit_metrics[final].droplevel("epoch"), last])
    scores = pd.concat([fit_scores[final].droplevel("epoch"), scores])[list(ALL_CSFS)]
    if list(metrics.index) != list(scores.index) or metrics.index.has_duplicates:
        raise SystemExit("the runs of the metrics and of the scores differ")
    recipes = analyze_h.recipes_of(metrics.index)
    groups = recipes.map(an.set_of)
    size = recipes.map(lambda recipe: WIDTH[RECIPES[recipe].arch])
    stats = statistics_of(metrics)
    x = descriptors_of(stats, size)
    b = standin_of(metrics)
    for frame in (x, scores, b):
        if not np.isfinite(frame.to_numpy(dtype=np.float64)).all():
            raise SystemExit("a run has a value that is not finite")
    keep = groups.map(groups.value_counts()) > 1
    x, t, b, extra = (centred(frame[keep], groups) for frame in (
        x, relative(scores), b, stats[[ACCURACY]]))
    return Part("Part A: the own runs of amendment A15", "class set", x, t, b,
                groups[keep].to_numpy(), extra, x, holder(scores[keep]),
                [(f"{int(final.sum())} fit runs and {len(last)} test runs, final "
                  "checkpoint. Each quantity has the mean of its class set removed.")])


def public_models(root: Path, measures: Path, descriptors: Path) -> tuple[Part, Part]:
    """Part B: the public models, by lineage, and its stricter version with the
    mean of the tag cell removed.

    Raises:
        SystemExit: If the descriptors file has no row for a model.
    """
    study = asim.Study(root, measures)
    saved = np.load(descriptors, allow_pickle=False)
    names = [str(name) for name in saved["names"]]
    missing = sorted(set(study.listed.index) - set(names))
    if missing:
        raise SystemExit(f"the descriptors have no row for {len(missing)} models, "
                         f"first: {missing[:5]}")
    stats = pd.DataFrame(saved["values"], index=names,
                         columns=[str(c) for c in saved["columns"]]
                         ).loc[study.listed.index]
    size = pd.Series(saved["feature_dim"], index=names, dtype=float)
    inputs = pd.concat([study.fit[2], *[pool.metrics for pool in study.pools.values()]]
                       ).loc[study.listed.index]
    scores = study.scores[list(ALL_CSFS)]
    x, t, b = descriptors_of(stats, size), relative(scores), standin_of(inputs)
    extra = pd.DataFrame({ACCURACY: stats[ACCURACY], SIZE: size.loc[x.index],
                          DISTORTION: study.descriptors[DISTORTION]})
    for frame in (x, t, b, extra):
        if not np.isfinite(frame.to_numpy(dtype=np.float64)).all():
            raise SystemExit("a model has a value that is not finite")
    lineage, cell = study.listed["lineage"], aj.cells_of(study.listed)

    def part(title: str, note: str, frames: list[pd.DataFrame]) -> Part:
        means = [frame.groupby(lineage).mean() for frame in frames]
        return Part(title, "lineage", means[0], means[1], means[2],
                    means[0].index.to_numpy(), means[3], x, holder(scores),
                    [f"{len(x)} models. {note}"])

    plain = part("Part B: the public models", "Each quantity is the mean over the "
                 "models of a lineage.", [x, t, b, extra])
    strict = part("Part B, stricter: inside the tag cells", "Each quantity has the "
                  "mean of its tag cell removed, and is then the mean over the "
                  "models of a lineage.", [centred(f, cell) for f in (x, t, b, extra)])
    return plain, strict


def report(parts: list[Part]) -> str:
    sections = [read(part)[0] for part in parts]
    table = pd.DataFrame([{"family": f"{key} {TITLES[key]}",
                           "scores": ", ".join(FAMILIES[key]),
                           "descriptor": MATCHED[key],
                           "predicted_sign": "+" if SIGNS[key] > 0 else "-"}
                          for key in KEYS])
    return ("# Matching test (exploratory): descriptors of the assumptions of the "
            "scores\n\nThe families, the pairs, and the readings were fixed before "
            "any computation. The targets were read before, so no statement here "
            "is a planned claim.\n\n" + block(table, 2) + "\n\n"
            + "\n\n".join(sections) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("command", choices=("own", "public"))
    parser.add_argument("--results-root", required=True)
    parser.add_argument("--measures", default=str(asim.MEASURES))
    parser.add_argument("--descriptors", default=str(DESCRIPTORS))
    parser.add_argument("--out")
    args = parser.parse_args()
    root = Path(args.results_root)
    if args.command == "own":
        parts, name = [own_runs(root)], "matching_own_report.md"
    else:
        parts = list(public_models(root, Path(args.measures), Path(args.descriptors)))
        name = "matching_public_report.md"
    text = report(parts)
    out = Path(args.out) if args.out else HERE / "outputs" / name
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
