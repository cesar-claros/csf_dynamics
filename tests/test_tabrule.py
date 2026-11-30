import numpy as np
import pandas as pd
import pytest

from dynamics import analyze_i as ai
from dynamics import analyze_tabrule as tr
from dynamics import rules

CSFS = ["one", "two", "three"]


def made(seed: int = 0, rows: int = 40) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Inputs and scores in points, with a link between them."""
    rng = np.random.default_rng(seed)
    metrics = pd.DataFrame({
        "score/a": rng.uniform(0.2, 0.9, rows), "score/b": rng.uniform(0.2, 0.9, rows),
        "shift": rng.normal(0, 1, rows)},
        index=[f"m{seed}_{i}" for i in range(rows)])
    scores = pd.DataFrame({
        "one": 60 + 30 * metrics["score/a"], "two": 60 + 30 * metrics["score/b"],
        "three": 75 + 2 * metrics["shift"]}, index=metrics.index
    ) + rng.normal(0, 1, (rows, 3))
    return metrics, scores


def test_ridge_from_the_tables_is_the_rule():
    metrics, scores = made()
    new, _ = made(seed=1, rows=15)
    plain = rules.fit_ridge_rule(metrics, scores, list(metrics.columns))
    fold = tr.fold_of("plain", plain, metrics, scores, np.ones(len(metrics)), new)
    assert tr.ridge_predictions(fold) == pytest.approx(plain.predict(new))
    assert tr.picks_of(tr.ridge_predictions(fold), CSFS) == plain.choose(new)
    weights = np.random.default_rng(2).uniform(0.2, 3.0, len(metrics))
    weighted = ai.fit_weighted(metrics, scores, list(metrics.columns), weights)
    fold = tr.fold_of("weighted", weighted, metrics, scores, weights, new)
    assert tr.ridge_predictions(fold) == pytest.approx(weighted.predict(new))
    assert fold.test_ids == list(new.index) and fold.x_fit.shape == (40, 3)
    bad = new.copy()
    bad.iloc[0, 0] = np.nan
    with pytest.raises(ValueError, match="not finite"):
        tr.fold_of("bad", plain, metrics, scores, np.ones(len(metrics)), bad)


def bed(seed: int = 0, folds: int = 2, name: str = "P") -> tr.Bed:
    """A bed with four units, and scores where `one` is always best."""
    metrics, scores = made(seed, rows=24)
    scores["one"] = 90.0
    rule = rules.fit_ridge_rule(metrics, scores, list(metrics.columns))
    units = pd.Series([f"u{i % 4}" for i in range(24)], index=scores.index)
    stored = pd.DataFrame({tr.RIDGE: ["two"] * 24, tr.FIXED: ["three"] * 24},
                          index=scores.index)
    out = tr.Bed(name, "a made bed", "lineage", CSFS, scores, units, stored)
    size = 24 // folds
    for number in range(folds):
        out.folds.append(tr.fold_of(
            f"fit{number}", rule, metrics, scores, np.ones(24),
            metrics.iloc[number * size:(number + 1) * size]))
    return out


def test_the_tables_have_a_stable_content_hash():
    first, again = tr.arrays_of([bed()]), tr.arrays_of([bed()])
    assert str(first["content_sha256"]) == str(again["content_sha256"])
    assert set(first) == {"manifest", "content_sha256"} | {
        f"P.{n:03d}.{part}" for n in range(2)
        for part in ("x_fit", "y_fit", "weights", "x_test")}
    other = bed()
    other.folds[1].x_test[0, 0] += 1e-9
    assert str(tr.arrays_of([other])["content_sha256"]) != str(
        first["content_sha256"])


def always(column: int, rows: int = 12) -> np.ndarray:
    table = np.zeros((rows, 3))
    table[:, column] = 1.0
    return table


def test_a_bed_reads_each_learner_and_leaves_out_an_incomplete_one():
    made_bed = bed()
    predictions = {
        "tabpfn_v3.5.P.000": always(0), "tabpfn_v3.5.P.001": always(0),
        "forest.P.000": always(1), "forest.P.001": always(1),
        "tabpfn_v2.5.P.000": always(0)}
    table, units, done = tr.bed_section(made_bed, predictions,
                                        ["tabpfn_v3.5", "tabpfn_v2.5", "forest"])
    assert done == ["tabpfn_v3.5", "forest"]
    assert (units["tabpfn_v3.5"] == 0).all(), "it picks the best score in each unit"
    assert units["forest"].to_numpy() == pytest.approx(units[tr.RIDGE].to_numpy())
    assert tr.letter(units, "tabpfn_v3.5").startswith("R")
    assert tr.letter(units, "forest").startswith("S")
    assert "same_choice" in table and len(units) == 4
    predictions["tabpfn_v3.5.P.001"] = np.full((12, 3), np.nan)
    assert tr.bed_section(made_bed, predictions, ["tabpfn_v3.5"])[2] == []


def test_predictions_of_several_files_join_and_other_tables_are_refused(tmp_path):
    first, second, other = (tmp_path / name for name in ("a.npz", "b.npz", "c.npz"))
    np.savez_compressed(first, content_sha256=np.array("abc"), learners=np.array(
        ["tabpfn_v3.5", "tabpfn_v2.5", "forest"]), **{"tabpfn_v3.5.P.000": always(0),
                                                      "tabpfn_v2.5.P.000": always(1)})
    np.savez_compressed(second, content_sha256=np.array("abc"), learners=np.array(
        ["forest", "ridge"]), **{"forest.P.000": always(2), "ridge.P.000": always(0)})
    np.savez_compressed(other, content_sha256=np.array("xyz"),
                        learners=np.array(["ridge"]), **{"ridge.P.000": always(0)})
    predictions, learners = tr.read_predictions([first, second], "abc")
    assert learners == ["tabpfn_v3.5", "tabpfn_v2.5", "forest", "ridge"]
    assert sorted(predictions) == ["forest.P.000", "ridge.P.000",
                                   "tabpfn_v2.5.P.000", "tabpfn_v3.5.P.000"]
    with pytest.raises(SystemExit, match="other tables"):
        tr.read_predictions([first, other], "abc")


def test_seeds_are_stable_fragile_or_not_decided():
    made_bed = bed()
    def every(seed_columns: dict[int, int]) -> dict[str, np.ndarray]:
        return {f"{tr.seed_name(tr.PRIMARY_LEARNER, seed)}.P.{number:03d}":
                always(column) for seed, column in seed_columns.items()
                for number in range(2)}
    text, verdict = tr.seeds_section([made_bed], every(dict.fromkeys(tr.SEEDS, 0)))
    assert verdict.startswith("stable: the rule holds for 5 of 5 seeds")
    assert "same_choice" in text and "mean_prediction" in text
    # One seed picks a score that is far from the best: four seeds hold, but the
    # mean regret over the seeds is above 1 point.
    one_off = dict.fromkeys(tr.SEEDS, 0) | {3: 1}
    verdict = tr.seeds_section([made_bed], every(one_off))[1]
    assert verdict.startswith("fragile: the rule holds for 4 of 5 seeds")
    missing = {seed: 0 for seed in tr.SEEDS if seed != 4}
    assert tr.seeds_section([made_bed], every(missing))[1].startswith("not decided")
    assert tr.seed_name("tabpfn_v3.5", 0) == "tabpfn_v3.5"
    assert tr.seed_name("tabpfn_v3.5", 2) == "tabpfn_v3.5@2"


def test_the_random_order_control_passes_only_for_a_choice_that_reads_the_model():
    made_bed = bed(folds=1)
    odd = np.arange(24) % 2 == 1
    made_bed.scores.loc[made_bed.scores.index[odd], "two"] = 95.0
    reads = np.where(odd[:, None], always(1, 24), always(0, 24))
    null = tr.random_order(made_bed, reads, draws=50)
    assert null.min() > 0 and len(null) == 50
    text, verdict = tr.control_section(made_bed,
                                       {f"{tr.PRIMARY_LEARNER}.P.000": reads})
    assert verdict.startswith("passes: 0 of 500 draws") and "ridge_rule" in text
    fixed = {f"{tr.PRIMARY_LEARNER}.P.000": always(0, 24)}
    assert tr.control_section(made_bed, fixed)[1].startswith("FAILS: 500 of 500")
    assert tr.control_section(made_bed, {})[1].startswith("not decided")


def test_other_targets_are_against_the_lead_or_a_limit():
    made_bed = bed(folds=1, name="Pt")
    made_bed.scores["three"] = 89.5      # the fixed score is close to the best
    made_bed.scores["two"] = 80.0 + np.arange(24) * 0.01   # the ridge choice
    key = f"{tr.PRIMARY_LEARNER}.Pt.000"
    low = np.zeros((24, 3))
    low[:, 1] = 1.0                       # the same choice as the ridge rule
    text, against, limits = tr.targets_section([made_bed], {key: low})
    assert against == [] and limits == ["Pt"], "the fixed score is below it"
    text, against, limits = tr.targets_section([made_bed], {key: always(0, 24)})
    assert against == [] and limits == [] and "holds (0.00)" in text
    made_bed.scores["one"] = 70.0         # now the ridge choice is better than `one`
    made_bed.scores["three"] = 60.0
    text, against, limits = tr.targets_section([made_bed], {key: always(0, 24)})
    assert against == ["Pt"] and limits == []
    assert tr.targets_section([made_bed], {})[1:] == ([], [])


def test_the_four_letters():
    base = np.array([1.5, 2.5, 1.8, 2.2, 1.6, 2.4, 2.0, 1.9])
    units = pd.DataFrame({
        tr.RIDGE: base, "holds": base - 1.4, "better": base - 0.4 + 0.01 * np.arange(8),
        "worse": base + 0.6 + 0.01 * np.arange(8),
        "same": base + np.array([0.5, -0.5, 0.4, -0.4, 0.3, -0.3, 0.2, -0.2])})
    assert tr.letter(units, "holds").startswith("R")
    assert tr.letter(units, "better").startswith("B")
    assert tr.letter(units, "worse").startswith("W")
    assert tr.letter(units, "same").startswith("S")
    assert tr.against_ridge(units, "holds") == "it is below the ridge rule"
    assert tr.against_ridge(units, "worse") == "the ridge rule is below it"
    assert tr.against_ridge(units, "same").startswith("it is not shown different")
