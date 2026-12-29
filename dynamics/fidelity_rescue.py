"""Fit a conditional switching model and compile its priority into one LF head.

Run python -m dynamics.fidelity_rescue --freeze-only, then --replay.
The default performs both phases. All original archives are read-only.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.linalg import cholesky, solve, solve_triangular
from scipy.optimize import minimize
from scipy.special import expit

from dynamics import fidelity_distillation as old
from dynamics import fidelity_estimation as fe
from dynamics import fidelity_oracle as oracle
from dynamics import fidelity_student as student
from dynamics import fidelity_study as st
from dynamics import fidelity_supervision as sup
from dynamics import fidelity_supervision_report as pair
from dynamics import fidelity_time_budget as b
from dynamics import fidelity_timing as timing
from dynamics.zoo_list import file_hash

DESIGN = b.DESIGN.with_name("fidelity_rescue.json")
PLAN = json.loads(DESIGN.read_text())
FOLDER = "fidelity_rescue"
NAME = "FE-Rescue"
FLAT = "Constant q"
TEACHER = "Teacher"
Affine = tuple[np.ndarray, np.ndarray]


def _logistic(x: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """Fit independent logits together. The last column of x is the intercept."""
    n, d = x.shape
    if not n or len(targets) != n or not np.isfinite(x).all():
        raise ValueError("empty or invalid conditional training data")
    if np.any(np.ptp(targets.astype(float), axis=0) == 0):
        raise ValueError("need both outcomes for each conditional probability")
    y = targets.astype(float)
    penalty = PLAN["logistic_penalty"]
    # Whiten by the logistic Hessian bound to handle correlated hinge features.
    reg = penalty * np.eye(d)
    reg[-1, -1] = 0
    upper = cholesky(x.T @ x / (4 * n) + reg)
    transform = solve_triangular(upper, np.eye(d))
    z = x @ transform
    regularizer = transform.T @ reg @ transform

    def loss(flat: np.ndarray) -> tuple[float, np.ndarray]:
        w = flat.reshape(d, -1)
        logits = z @ w
        dw = regularizer @ w
        value = np.sum(np.logaddexp(0, logits) - y * logits) / n + 0.5 * np.sum(w * dw)
        gradient = z.T @ (expit(logits) - y) / n + dw
        return float(value), gradient.ravel()

    result = minimize(
        loss,
        np.zeros(d * y.shape[1]),
        jac=True,
        method="L-BFGS-B",
        options={"ftol": 1e-12, "gtol": 1e-7, "maxiter": 400},
    )
    if not result.success:
        raise RuntimeError(f"conditional fit failed: {result.message}")
    return transform @ result.x.reshape(d, -1)


def _fit_teacher(x: np.ndarray, correct: np.ndarray) -> dict:
    """Fit LF error, conditional correctability and conditional harm models."""
    if correct.dtype != np.bool_ or len(correct) != len(x) or not np.isfinite(x).all():
        raise ValueError("misaligned or invalid development cases")
    raw = fe.pilot._basis(x, np.ones(len(x), bool))
    center, scale = raw.mean(0), raw.std(0)
    scale[np.ptp(raw, axis=0) == 0] = 1
    z = np.column_stack(((raw - center) / scale, np.ones(len(raw))))
    wrong = ~correct[:, 0]
    high = correct[:, 1:]
    if not wrong.any() or wrong.all():
        raise ValueError("need LF successes and LF errors")
    return {
        "reference": np.sort(x, axis=0),
        "center": center,
        "scale": scale,
        "error": _logistic(z, wrong[:, None]),
        "rescue": _logistic(z[wrong], high[wrong]),
        "harm": _logistic(z[~wrong], ~high[~wrong]),
        "prevalence": high[wrong].mean(0),
    }


def _predict_teacher(model: dict, x: np.ndarray) -> dict:
    """Map LF scores to expected gain without using LF or HF correctness."""
    ref = model["reference"]
    if x.ndim != 2 or x.shape[1] != ref.shape[1] or not np.isfinite(x).all():
        raise ValueError("invalid LF scores")
    u = np.empty_like(x, dtype=float)
    for j, col in enumerate(ref.T):
        u[:, j] = (
            col.searchsorted(x[:, j]) + col.searchsorted(x[:, j], side="right")
        ) / (2 * len(ref))
    raw = np.maximum(u[:, :, None] - np.r_[0.0, fe.pilot.PLAN["knots"]], 0).reshape(
        len(x), -1
    )
    z = np.column_stack(((raw - model["center"]) / model["scale"], np.ones(len(x))))
    e = expit(z @ model["error"])
    logit = z @ model["rescue"]
    q = expit(logit)
    r = expit(z @ model["harm"])
    return {
        "error_probability": e,
        "q_logit": logit,
        "q": q,
        "harm_given_correct": r,
        "gain": e * q - (1 - e) * r,
        "flat": e * model["prevalence"] - (1 - e) * r,
    }


def _project(scores: np.ndarray, target: np.ndarray) -> Affine:
    """Return the raw-score slopes and bias of a standardized ridge regression."""
    center, scale = scores.mean(0), scores.std(0)
    scale[scale == 0] = 1
    z = (scores - center) / scale
    mean = target.mean(0)
    gram = z.T @ z / len(z) + np.eye(z.shape[1]) * PLAN["projection_penalty"]
    coef = solve(gram, z.T @ (target - mean) / len(z), assume_a="pos") / scale[:, None]
    return coef, mean - center @ coef


def _stack(lite: np.ndarray, direct: np.ndarray) -> np.ndarray:
    if lite.shape != direct.shape or lite.shape[1] != len(st.HF):
        raise ValueError("mismatched student scores")
    return np.column_stack((lite, direct)).astype(float)


def _apply(z: np.ndarray, mapping: Affine) -> np.ndarray:
    coef, bias = mapping
    return (z @ coef + bias).astype(np.float32)


def _fuse(
    models: tuple[student.Student, student.Student], mapping: Affine
) -> student.Student:
    """Collapse the affine combination into a standard FP32 student.Gate."""
    lite, direct = models
    if not np.array_equal(lite.knots, direct.knots):
        raise ValueError("student bases must be identical")
    weight, bias = mapping
    theta = np.column_stack((lite.coef, direct.coef)) @ weight
    offset = np.r_[lite.bias, direct.bias] @ weight + bias
    return student.Student(
        lite.knots, theta.astype(np.float32), offset.astype(np.float32)
    )


def _crossfit(
    scores: np.ndarray,
    correct: np.ndarray,
    fold: np.ndarray,
    inputs: np.ndarray | None = None,
) -> dict:
    """Produce teacher targets, optionally rebuilding both base gates within a split."""
    n, h = len(scores), correct.shape[1] - 1
    out = {key: np.empty((n, h)) for key in ("gain", "flat", "q_logit")}
    if inputs is not None:
        out["scores"] = np.empty((n, 2 * h))
    for split in np.unique(fold):
        valid = fold == split
        fit = ~valid
        predicted = _predict_teacher(
            _fit_teacher(scores[fit], correct[fit]), scores[valid]
        )
        for key in ("gain", "flat", "q_logit"):
            out[key][valid] = predicted[key]
        if inputs is not None:
            # The held outer fold has already been removed. Lite's own teacher
            # must exclude the inner validation rows as well.
            gain = correct[fit, 1:].astype(float) - correct[fit, :1]
            soft = student.teacher_oof(scores[fit], gain, fold[fit])
            models = [student.fit(inputs[fit], y) for y in (soft, gain)]
            out["scores"][valid] = _stack(
                models[0].predict(inputs[valid]), models[1].predict(inputs[valid])
            )
    return out


def _train(source: sup.Archive, direct: dict) -> tuple[dict, dict]:
    x, y, fold = source.dev.scores, source.dev.correct, source.fold
    inputs = direct["inputs"]
    z = _stack(source.oof, direct["oof"])
    oof = np.empty_like(source.oof)
    for outer in np.unique(fold):
        print(f"[rescue] nested development fold {outer + 1}/5", flush=True)
        held = fold == outer
        train = ~held
        inner = _crossfit(x[train], y[train], fold[train], inputs[train])
        oof[held] = _apply(z[held], _project(inner["scores"], inner["gain"]))
    target = _crossfit(x, y, fold)
    wrong = ~y[:, 0]
    models = (source.lite, sup._head(direct))
    # Compare the fused implementation with a real-arithmetic projection on
    # development inputs. Test inputs only contain archived single-head scores.
    base = _stack(models[0].predict(inputs), models[1].predict(inputs))
    arrays = {
        **_fit_teacher(x, y),
        "oof": oof,
        "fold": fold,
        "knots": source.lite.knots,
    }
    checks = {}
    for tag in ("gain", "flat", "q_logit"):
        use = wrong if tag == "q_logit" else np.ones(len(y), bool)
        mapping = _project(z[use], target[tag][use])
        fused = _fuse(models, mapping)
        projected = _apply(base, mapping)
        actual = fused.predict(inputs)
        if not np.allclose(
            actual,
            projected,
            atol=student.PLAN["max_priority_atol"],
            rtol=student.PLAN["max_priority_rtol"],
        ):
            raise ValueError(f"failed development fusion check for {tag}")
        checks[tag] = float(np.max(np.abs(actual - projected)))
        arrays.update(
            {
                tag + "_weight": mapping[0],
                tag + "_offset": mapping[1],
                tag + "_coef": fused.coef,
                tag + "_bias": fused.bias,
            }
        )
    return arrays, checks


def _policies(source: sup.Archive, oof: np.ndarray, rows: list[dict]) -> list[dict]:
    """Lock full capacity, matched Lite and independent OOF stopping quotas."""
    result = []
    for j, h in enumerate(st.HF):
        target = source.dev.correct[:, j + 1].astype(int) - source.dev.correct[:, 0]
        gains = b.prefix_gain(oof[:, j], target, b.order(len(target))).sum(0)
        prices = pair._price_curve(source.raw[h])
        for row in rows:
            if row["hf"] != h:
                continue
            optimized, capacity = b.choose(prices, gains, row["cap_ms"])
            if capacity != row["capacity"]:
                raise ValueError("changed affordable quotas")
            k = optimized if row["rule"] == "optimized" else row["k_lite"]
            result.append(
                {
                    **row,
                    "k_rescue": k,
                    "oof_rescue_pp": 100 * gains[k] / len(target),
                    "price_rescue_ms": b.p90(prices[k]) if k else b.p90(source.anchor),
                }
            )
    return result


def _development(root: Path, source: sup.Archive) -> tuple[dict, list[dict]]:
    folder = root / sup.FOLDER
    run = sup._checked(folder / "run.json", PLAN["supervision_run_sha256"])
    lock = sup._checked(folder / "policy_lock.json", PLAN["supervision_policy_sha256"])
    sup._checked(folder / "direct/manifest.json", PLAN["direct_manifest_sha256"])
    if (
        run["fit"] != PLAN["direct_manifest_sha256"]
        or lock["run"] != PLAN["supervision_run_sha256"]
    ):
        raise ValueError("unmatched supervision run")
    direct = old._read(folder / "direct", run["spec"])
    sup._scores(direct["oof"], fe.N_DEV)
    if not np.array_equal(direct["fold"], source.fold) or not np.array_equal(
        direct["knots"], source.lite.knots
    ):
        raise ValueError("changed folds or student basis")
    sup._check_inputs(direct["inputs"], source.lite, root)
    return direct, lock["policies"]


def _freeze(
    root: Path, out: Path, source: sup.Archive, replay: bool
) -> tuple[dict, list[dict]]:
    direct, rows = _development(root, source)
    spec = {
        "plan": PLAN,
        "distillation": sup.PLAN["policy_sha256"],
        "code": file_hash(Path(__file__)),
    }
    fit = out / "fit"
    lock = out / "policy_lock.json"
    if not fit.exists():
        if replay or lock.exists():
            raise ValueError("missing frozen rescue model")
        arrays, checks = _train(source, direct)
        old._save(fit, spec, checks, arrays)
    data = old._read(fit, spec)
    policies = _policies(source, data["oof"], rows)
    if replay and not lock.exists():
        raise ValueError("missing policy lock")
    b.lock(lock, {"fit": file_hash(fit / "manifest.json"), "policies": policies})
    print(f"[rescue] locked {len(policies)} policies in {out}", flush=True)
    return data, policies


def load_student(out: Path, *, conditional: bool = False) -> student.Student:
    """Return a frozen priority head or a diagnostic conditional logit head.

    Pass the rescue run directory. Invalid fit digests or policies raise ValueError.
    Use student.Gate with the desired fixed partner index for actual inference.
    """
    digest = json.loads((out / "policy_lock.json").read_text())["fit"]
    info = sup._checked(out / "fit/manifest.json", digest)
    if info["spec"]["plan"] != PLAN:
        raise ValueError("different rescue design")
    fit = old._read(out / "fit", info["spec"])
    tag = "q_logit" if conditional else "gain"
    return student.Student(fit["knots"], fit[tag + "_coef"], fit[tag + "_bias"])


def _test(root: Path, data: dict) -> tuple[st.Sample, dict, dict]:
    def read(name: str, manifest: str, digest: str) -> np.ndarray:
        folder = root / name / "test"
        sup._checked(folder / "manifest.json", manifest)
        return sup._scores(
            old._read(folder, {"policy_sha256": digest})["priority"], fe.N_TEST
        )

    lite = read(
        sup.PLAN["source"], sup.PLAN["test_manifest_sha256"], sup.PLAN["policy_sha256"]
    )
    direct = read(
        sup.FOLDER, PLAN["direct_test_sha256"], PLAN["supervision_policy_sha256"]
    )
    z = _stack(lite, direct)

    def score(tag: str) -> np.ndarray:
        return _apply(z, (data[tag + "_weight"], data[tag + "_offset"]))

    sample = b.resampling.test_sample(root / st.FOLDER)
    teacher = _predict_teacher(data, sample.scores)
    priority = {
        NAME: score("gain"),
        pair.LITE: lite,
        pair.DIRECT: direct,
        FLAT: score("flat"),
        TEACHER: teacher["gain"],
    }
    probabilities = {
        **teacher,
        "compact_q": expit(score("q_logit")),
        "prevalence": data["prevalence"],
    }
    return sample, priority, probabilities


def main() -> None:
    """Freeze the gate before evaluation, or replay an existing matched freeze."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-root", type=Path, default=Path("runs"))
    parser.add_argument("--out", type=Path, help="Separate rescue output directory")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--freeze-only", action="store_true")
    mode.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    root = args.out_root
    out = args.out or root / FOLDER
    inputs = (st.FOLDER, sup.PLAN["source"], sup.FOLDER, oracle.FOLDER)
    if out.resolve() == root.resolve() or any(
        out.resolve().is_relative_to((root / name).resolve()) for name in inputs
    ):
        parser.error("keep rescue outputs separate from all source runs")
    source = sup._archive(root, timing._design(False))
    out.mkdir(exist_ok=True, parents=True)
    data, policies = _freeze(root, out, source, args.replay)
    if args.freeze_only:
        return
    from dynamics import fidelity_rescue_report as report

    sample, priority, probabilities = _test(root, data)
    report.evaluate(
        (root, out), source, policies, sample.correct, (priority, probabilities)
    )
    print("[rescue] complete", out / "summary.md")


if __name__ == "__main__":
    main()
