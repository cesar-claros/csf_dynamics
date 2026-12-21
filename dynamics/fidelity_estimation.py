"""Fit and freeze the A16 fidelity gates using only the development archive.

    python -m dynamics.fidelity_estimation

Scoring is a separate command. A completed freeze is never overwritten.
"""

from __future__ import annotations

import argparse
import json
import platform
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

import numpy as np
import scipy
from scipy.linalg import solve

from dynamics import analyze_fidelity_estimation as pilot
from dynamics import fidelity as f
from dynamics import fidelity_study as st
from dynamics import zoo_list

DESIGN = pilot.DESIGN.with_name("fidelity_estimation_test.json")
PLAN = json.loads(DESIGN.read_text())
SOURCE = Path("runs/fidelity_panel")
OUTPUT = Path("runs/fidelity_estimation")
GATES = pilot.GATES
FE = GATES.index("FE-23")
MSR = GATES.index("MSR")
N_DEV, N_TEST = (f.PLAN["images"][key]["n"] for key in ("development", "test"))
FULL = -1


@dataclass(frozen=True)
class Budget:
    """Budget type, percentage or LF multiple, and incremental FE-23 overhead."""

    mode: str
    budget: float
    overhead: float = 0

    def capacity(self, n: int, hf: str, gate: int) -> int:
        """Return the feasible acquisition count for n images and one gate."""
        if self.mode.startswith("rate"):
            return n * int(self.budget) // 100
        cost = self.overhead if gate == FE else 0
        multiple = float(Decimal(str(self.budget)) - Decimal(str(cost)))
        return f.capacity(n, hf, multiple, costs=st.COST)


GRID = tuple(
    Budget(f"{kind}_{mode}", q, extra)
    for kind, rates in (
        ("rate", st.RATES),
        ("compute", pilot.PLAN["secondary_compute_lf_units"]),
    )
    for extra in ([0] if kind == "rate" else [0, *PLAN["extra_fe23_cost_lf_units"]])
    for mode in ("exact", "ceiling")
    for q in rates
    if extra == 0 or q >= 1 + extra
)
PRIMARY = GRID.index(Budget("rate_exact", st.PRIMARY))


def _capacities(n: int) -> np.ndarray:
    return np.array(
        [
            [[spec.capacity(n, h, g) for g in range(len(GATES))] for h in st.HF]
            for spec in GRID
        ]
    )


def calls(n: int, policy: np.ndarray) -> np.ndarray:
    """Translate frozen percentage choices to counts for a new batch size.

    Raises ValueError if a choice falls outside the protocol or its capacity.
    """
    caps = _capacities(n)
    mandatory = np.array([b.mode.endswith("exact") for b in GRID])
    if (
        policy.shape != caps.shape
        or not np.isin(policy, [FULL, *st.RATES]).all()
        or np.any(policy[mandatory] != FULL)
    ):
        raise ValueError("invalid frozen operating point")
    result = np.where(policy == FULL, caps, policy.astype(int) * n // 100)
    if np.any(result > caps):
        raise ValueError("operating point exceeds budget")
    return result


def _policies(priority: np.ndarray, gain: np.ndarray) -> np.ndarray:
    """Optimize stopping by validation gain. Encode capacity separately from rates."""
    n = len(gain)
    caps = _capacities(n)
    rates = pilot.RATES * n // 100
    choices = np.full(caps.shape, FULL, dtype=np.int16)
    for j, y in enumerate(gain.T):
        sizes = np.unique(np.r_[rates, caps[:, j].ravel()])
        selected = f.prefix_counts(
            -priority[:, j], np.column_stack([y == 1, y == -1]), sizes
        )
        increase = (selected[:, :, 0] - selected[:, :, 1]) / n
        for b, spec in enumerate(GRID):
            if spec.mode.endswith("exact"):
                continue
            for g, cap in enumerate(caps[b, j]):
                smaller = int(rates.searchsorted(cap))
                eligible = np.r_[rates[:smaller], cap]
                best = f.best_index(increase[sizes.searchsorted(eligible), g])
                if best < smaller:
                    choices[b, j, g] = pilot.RATES[best]
    return choices


def _cv(sample: st.Sample, fold: np.ndarray) -> tuple[np.ndarray, dict, np.ndarray]:
    """Tune each pilot variant globally from the same five excluded batches."""
    x = sample.scores
    lf = sample.correct[:, 0]
    gain = sample.correct[:, 1:].astype(np.int8) - lf[:, None]
    paths: dict[str, np.ndarray] = {}
    for k in range(pilot.PLAN["folds"]):
        held = fold == k
        for key, v in pilot._paths(x, gain, lf, ~held).items():
            if key not in paths:
                paths[key] = np.empty((len(v), len(x), v.shape[2]))
            paths[key][:, held] = v
    scores = np.empty((*gain.shape, len(GATES)))
    scores[:, :, MSR] = -x[:, :1]
    pairs = {}
    for g, name in enumerate(GATES):
        if g == MSR:
            continue
        shared = name == "Shared-23"
        path = paths["FE-23" if shared else name]
        target = _target(name, gain, lf)
        pair = pilot._select(path, target, shared)
        scores[:, :, g] = pilot._predict(path, pair)
        pairs[name] = pair
    return scores, pairs, gain


def _target(name: str, gain: np.ndarray, lf: np.ndarray) -> np.ndarray:
    if name == "Fix-23":
        return (gain == 1).astype(float)
    if name == "LF-error-23":
        return (~lf[:, None]).astype(float)
    return gain


def _refit(sample: st.Sample, pairs: dict, gain: np.ndarray) -> dict[str, np.ndarray]:
    """Refit all coefficients. Column subsets use the identical training transform."""
    x = sample.scores
    basis = pilot._basis(x, np.ones(len(x), dtype=bool))
    center, scale = basis.mean(0), basis.std(0)
    constant = np.ptp(basis, axis=0) == 0
    scale[constant] = 1
    a = (basis - center) / scale
    a[:, constant] = 0
    n, d = a.shape
    coef = np.zeros((d, len(st.HF), len(GATES)))
    intercept = np.zeros(coef.shape[1:])
    for name, pair in pairs.items():
        g = GATES.index(name)
        width = pilot.WIDTHS.get(name, len(f.CSFS)) * (1 + len(pilot.PLAN["knots"]))
        z = a[:, :width]
        y = _target(name, gain, sample.correct[:, 0])
        intercept[:, g] = y.mean(0)
        gram = (z.T @ z) / n
        rhs = z.T @ (y - y.mean(0)) / n
        # Ridge is linear in y. Apply the pilot's mean/deviation split to slopes.
        path = np.zeros((len(pilot.PENALTIES) + 1, width, y.shape[1]))
        for p in set(pair):
            if p < len(pilot.PENALTIES):
                path[p] = solve(
                    gram + pilot.PENALTIES[p] * np.eye(width), rhs, assume_a="pos"
                )
        coef[:width, :, g] = pilot._predict(path, pair)
    return {
        "reference": np.sort(x, axis=0),
        "center": center,
        "scale": scale,
        "coef": coef,
        "intercept": intercept,
        "knots": np.array(pilot.PLAN["knots"]),
        "csfs": np.asarray(f.CSFS),
        "hf": np.asarray(st.HF),
        "gates": np.asarray(GATES),
    }


def predict(model: dict[str, np.ndarray], x: np.ndarray) -> np.ndarray:
    """Map LF scores in frozen CSF order to case-by-partner-by-gate priorities.

    The model holds sorted development marginals and fitted ridge coefficients.
    Raises ValueError for nonfinite or misordered inputs or an incompatible model.
    """
    if (
        x.ndim != 2
        or x.shape[1] != len(f.CSFS)
        or not np.isfinite(x).all()
        or tuple(model["csfs"]) != f.CSFS
        or tuple(model["hf"]) != st.HF
        or tuple(model["gates"]) != GATES
    ):
        raise ValueError("incompatible LF score matrix or model schema")
    u = np.empty_like(x, dtype=float)
    for j, ref in enumerate(model["reference"].T):
        u[:, j] = (
            ref.searchsorted(x[:, j]) + ref.searchsorted(x[:, j], side="right")
        ) / (2 * len(ref))
    basis = np.maximum(u[:, :, None] - np.r_[0.0, model["knots"]], 0).reshape(
        len(x), -1
    )
    z = (basis - model["center"]) / model["scale"]
    out = (z @ model["coef"].reshape(z.shape[1], -1)).reshape(
        len(x), len(st.HF), len(GATES)
    )
    out += model["intercept"]
    out[:, :, MSR] = -x[:, :1]
    if not np.isfinite(out).all():
        raise ValueError("non-finite priority")
    return out


def _protocol() -> dict:
    if (
        zoo_list.file_hash(pilot.DESIGN) != PLAN["pilot_design_sha256"]
        or zoo_list.file_hash(Path(pilot.__file__)) != PLAN["pilot_analysis_sha256"]
    ):
        raise ValueError("development protocol or pilot code changed")
    return {
        "plan": PLAN,
        "pilot": pilot.PLAN,
        "plan_sha256": zoo_list.file_hash(DESIGN),
        "models": list(st.MODELS),
        "lineages": st.LINEAGE,
        "weights": st.WEIGHTS.tolist(),
        "costs": st.COST,
        "csfs": list(f.CSFS),
        "gates": list(GATES),
        "grid": [asdict(b) for b in GRID],
        "source_sha256": {
            Path(m).name: zoo_list.file_hash(Path(m))
            for m in (__file__, f.__file__, st.__file__)
        },
    }


def freeze(source: Path, out: Path) -> None:
    """Fit solely on source/development and bind all decisions under out/frozen.

    Raises FileExistsError if the freeze already exists and ValueError for
    mismatched inputs or an attempt to write into the source panel.
    """
    if source.resolve() in (out.resolve(), *out.resolve().parents):
        raise ValueError("keep results separate from the source panel")
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("use a new empty destination to fit a new model")
    protocol = _protocol()
    sample, fold = pilot._development(source)
    if len(fold) != N_DEV:
        raise ValueError("unexpected development size")
    scores, pairs, gain = _cv(sample, fold)
    policy = _policies(scores, gain)
    model = _refit(sample, pairs, gain)
    tune = {
        name: {
            "shared": pilot.PENALTIES[i],
            "residual": (*pilot.PENALTIES, "intercept")[j],
        }
        for name, (i, j) in pairs.items()
    }
    folder = out / "frozen"
    folder.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(folder / "model.npz", **model)
    np.savez_compressed(
        folder / "policy.npz",
        policy=policy,
        fold=fold,
        dev_calls=calls(N_DEV, policy),
        test_calls=calls(N_TEST, policy),
    )
    np.savez_compressed(folder / "validation.npz", priority=scores)
    lock = {
        "frozen_utc": datetime.now(UTC).isoformat(),
        "protocol": protocol,
        "n_development": N_DEV,
        "n_test": N_TEST,
        "penalties": tune,
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
        },
        "files": {p.name: zoo_list.file_hash(p) for p in sorted(folder.glob("*.npz"))},
    }
    target = folder / "freeze.json"
    target.write_text(
        json.dumps(lock, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    digest = zoo_list.file_hash(target)
    (folder / "freeze.sha256").write_text(digest + "\n")
    print(f"[FE] {N_DEV} cases, {len(st.HF)} partners, frozen {digest}")


def load_frozen(out: Path) -> tuple[dict[str, np.ndarray], np.ndarray, str]:
    """Load the locked gates and test counts from out after checking their hashes.

    Raises ValueError for a changed freeze, protocol, file or decision.
    """
    folder = out / "frozen"
    path = folder / "freeze.json"
    digest = zoo_list.file_hash(path)
    if (folder / "freeze.sha256").read_text().strip() != digest:
        raise ValueError("changed FE freeze")
    lock = json.loads(path.read_text())
    if lock["protocol"] != _protocol() or set(lock["files"]) != {
        "model.npz",
        "policy.npz",
        "validation.npz",
    }:
        raise ValueError("protocol mismatch")
    for name, expected in lock["files"].items():
        if zoo_list.file_hash(folder / name) != expected:
            raise ValueError(f"changed frozen file {name}")
    with np.load(folder / "model.npz", allow_pickle=False) as z:
        model = dict(z)
    with np.load(folder / "policy.npz", allow_pickle=False) as z:
        test_calls = calls(N_TEST, z["policy"])
        if not np.array_equal(z["test_calls"], test_calls):
            raise ValueError("changed test operating points")
    return model, test_calls, digest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    args = parser.parse_args()
    freeze(args.source, args.out)
