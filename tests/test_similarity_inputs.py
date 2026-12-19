"""Side study, reading 7: the principal coordinates, the tables, and the statement."""
import numpy as np
import pytest
from scipy.spatial.distance import cdist

from dynamics import analyze_tabrule as tr
from dynamics import similarity_inputs as si


def test_principal_coordinates_give_the_distances_of_a_flat_configuration():
    rng = np.random.default_rng(0)
    points = rng.normal(size=(30, 5))
    distance = cdist(points, points)
    axes = si.axes_of(distance, 5)
    found = si.coordinates(axes, distance)
    assert cdist(found, found) == pytest.approx(distance, abs=1e-8)
    # A reference model gets the coordinates of the classical scaling.
    assert found == pytest.approx(axes.vectors * np.sqrt(axes.values), abs=1e-8)
    assert (found.mean(axis=0) == pytest.approx(0, abs=1e-9))
    # The largest entry of each axis is positive, and the eigenvalues go down.
    largest = axes.vectors[np.abs(axes.vectors).argmax(axis=0), np.arange(5)]
    assert (largest > 0).all()
    assert (np.diff(axes.values) <= 0).all()
    # Fewer axes are the first columns of more axes.
    assert si.coordinates(si.axes_of(distance, 2), distance) == pytest.approx(
        found[:, :2], abs=1e-8)


def test_a_new_model_is_placed_from_its_distances_to_the_reference_models():
    rng = np.random.default_rng(1)
    points, new = rng.normal(size=(40, 4)), rng.normal(size=(6, 4))
    distance = cdist(points, points)
    axes = si.axes_of(distance, 4)
    placed = si.coordinates(axes, cdist(new, points))
    reference = si.coordinates(axes, distance)
    # The new models keep their distances to the reference models and to each
    # other, and the reference models do not move.
    assert cdist(placed, reference) == pytest.approx(cdist(new, points), abs=1e-8)
    assert cdist(placed, placed) == pytest.approx(cdist(new, new), abs=1e-8)
    assert si.coordinates(axes, distance[:3]) == pytest.approx(reference[:3], abs=1e-9)
    # A model outside of the space of the axes is placed at its projection.
    high = np.hstack([points, np.zeros((40, 1))])
    off = np.hstack([new, np.full((6, 1), 2.0)])
    assert si.coordinates(axes, cdist(off, high)) == pytest.approx(placed, abs=1e-8)


def test_the_axes_need_positive_eigenvalues():
    rng = np.random.default_rng(2)
    points = rng.normal(size=(20, 2))
    with pytest.raises(ValueError, match="fewer than 5"):
        si.axes_of(cdist(points, points), 5)


def test_the_extended_fit_keeps_the_rows_and_the_control_is_a_random_order():
    rng = np.random.default_rng(3)
    fold = tr.Fold("frozen", rng.normal(size=(10, 3)), rng.normal(size=(10, 2)),
                   np.ones(10), rng.normal(size=(4, 3)), list("abcd"))
    fit_extra, test_extra = rng.normal(size=(10, 2)), rng.normal(size=(4, 2))
    new = si.extended(fold, fit_extra, test_extra)
    assert new.x_fit.shape == (10, 5) and new.x_test.shape == (4, 5)
    assert (new.x_fit[:, :3] == fold.x_fit).all() and (new.x_fit[:, 3:] == fit_extra).all()
    assert (new.x_test[:, :3] == fold.x_test).all()
    assert new.y_fit is fold.y_fit and new.weights is fold.weights
    assert new.test_ids == fold.test_ids and fold.x_fit.shape == (10, 3)
    fit_order, test_orders = si.orders(215, [27, 73])
    again, _ = si.orders(215, [27, 73])
    assert sorted(fit_order) == list(range(215)) and (fit_order == again).all()
    assert [sorted(order) for order in test_orders] == [list(range(27)), list(range(73))]
    assert (fit_order != np.arange(215)).mean() > 0.9
    # The control has the same values in each column, on other rows.
    control = si.extended(fold, fit_extra[::-1], test_extra[::-1])
    assert np.sort(control.x_fit[:, 3]) == pytest.approx(np.sort(new.x_fit[:, 3]))


def reading(agreement: float, similarity: tuple[bool, bool], control: tuple[bool, bool]
            ) -> dict:
    """One pool: `supported` against the stored rule and against the fit again."""
    return {"agreement": agreement, "compared": {
        si.SIMILARITY: {si.FROZEN: {"supported": similarity[0]},
                        si.REFIT: {"supported": similarity[1]}},
        si.CONTROL: {si.FROZEN: {"supported": control[0]},
                     si.REFIT: {"supported": control[1]}}}}


def test_the_statement_needs_both_pools_and_a_control_with_no_gain():
    yes, no = (True, True), (False, False)
    found = si.statement({"a": reading(1.0, yes, no), "b": reading(0.96, yes, no)})
    assert found == {"gate": True, "against": si.FROZEN, "adds": True,
                     "control": False, "statement": True}
    # One pool is not enough.
    assert not si.statement({"a": reading(1.0, yes, no),
                             "b": reading(1.0, no, no)})["statement"]
    # A control with the same gain in both pools removes the statement.
    found = si.statement({"a": reading(1.0, yes, yes), "b": reading(1.0, yes, yes)})
    assert found["adds"] and found["control"] and not found["statement"]
    # A control with a gain in one pool only does not.
    assert si.statement({"a": reading(1.0, yes, yes),
                         "b": reading(1.0, yes, no)})["statement"]


def test_a_failed_gate_moves_the_comparison_to_the_fit_of_the_same_run():
    # Supported against the stored rule only: with the gate, yes.
    stored_only, same_run_only = (True, False), (False, True)
    passed = si.statement({"a": reading(0.95, stored_only, (False, False)),
                           "b": reading(1.0, stored_only, (False, False))})
    assert passed["gate"] and passed["statement"]
    failed = si.statement({"a": reading(0.94, stored_only, (False, False)),
                           "b": reading(1.0, stored_only, (False, False))})
    assert not failed["gate"] and failed["against"] == si.REFIT
    assert not failed["statement"]
    other = si.statement({"a": reading(0.5, same_run_only, (False, False)),
                          "b": reading(1.0, same_run_only, (False, False))})
    assert other["statement"] and other["against"] == si.REFIT
