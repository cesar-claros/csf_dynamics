"""Paired, class-stratified evaluation of the frozen FE panel.

    python -m dynamics.fidelity_resampling

All rates for each gate use one sorted order. Repeated images in a bootstrap
draw change the cutoffs, including the probability of a tied boundary case.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from dynamics import fidelity_estimation as fe
from dynamics import fidelity_panel as panel
from dynamics import fidelity_pilot as pilot
from dynamics import fidelity_study as st
from dynamics import zoo_list

BOOT = fe.pilot.PLAN["bootstrap"]
SEED = fe.pilot.PLAN["seed"]


def test_sample(source: Path) -> st.Sample:
    """Validate the partition, model identities and original panel freeze.

    Args:
        source: Original A16 panel folder.
    Returns:
        One aligned 40,000-row table.
    Raises:
        ValueError: For a changed file, split, model or label.
    """
    for name, expected in fe.PLAN["archive"].items():
        if zoo_list.file_hash(source / name) != expected:
            raise ValueError(f"changed panel input {name}")
    dev = panel._saved_cases(source, "development")
    test = panel._saved_cases(source, "test")
    panel._check_partition(dev, test)
    devfiles = json.loads((source / "development" / "manifest.json").read_text())[
        "models"
    ]
    saved = json.loads((source / "test" / "manifest.json").read_text())
    weights = {h: r["weights_sha256"] for h, r in devfiles.items()}
    digest = fe.PLAN["archive"]["choices.json"]
    sample, records = panel._collect(
        source / "test",
        pilot.roster(st.PANEL["hf"]),
        "test",
        test,
        None,
        {},
        weights,
        digest,
        0,
        0,
    )
    if (
        records != saved["models"]
        or saved["choices_sha256"] != digest
        or len(sample.labels) != fe.N_TEST
    ):
        raise ValueError("changed test files")
    return sample


def _frequencies(labels: np.ndarray, draws: int) -> np.ndarray:
    """Store each paired resample as the multiplicity of each original image."""
    n = len(labels)
    sizes = np.unique(labels, return_counts=True)[1]
    if not n or draws < 1 or len(np.unique(sizes)) != 1 or sizes[0] > 255:
        raise ValueError("need positive draw count and balanced classes of size 1–255")
    groups = np.argsort(labels, kind="stable").reshape(-1, int(sizes[0]))
    rng = np.random.default_rng(SEED)
    freq = np.empty((draws, n), dtype=np.uint8)
    for b in range(draws):
        draw = np.take_along_axis(
            groups, rng.integers(groups.shape[1], size=groups.shape), axis=1
        )
        freq[b] = np.bincount(draw.ravel(), minlength=n)
    return freq


def _curve(
    priority: np.ndarray, gain: np.ndarray, calls: np.ndarray, blocks: list[np.ndarray]
) -> np.ndarray:
    """Calculate signed gains at all cutoffs, using the same paired frequency blocks."""
    n = len(gain)
    sizes, inverse = np.unique(calls, return_inverse=True)
    order = np.argsort(-priority, kind="stable")
    values = -priority[order]
    y = gain[order]
    different = np.flatnonzero(y)
    # A prefix of length m includes all gain events at positions strictly below m.
    index = different.searchsorted(np.arange(n + 1))
    left = values.searchsorted(values, side="left")
    right = values.searchsorted(values, side="right")
    out = []
    for block in blocks:
        counts = np.ascontiguousarray(block[order].T)
        mass = np.empty((len(counts), n + 1), dtype=np.int32)
        mass[:, 0] = 0
        np.cumsum(counts, axis=1, dtype=np.int32, out=mass[:, 1:])
        total = np.empty((len(counts), len(different) + 1), dtype=np.int32)
        total[:, 0] = 0
        np.cumsum(
            counts[:, different] * y[different],
            axis=1,
            dtype=np.int32,
            out=total[:, 1:],
        )
        # For zero calls use the first positive block with zero inclusion.
        k = np.maximum(1, sizes)
        cutoff = np.array([row.searchsorted(k) for row in mass]) - 1
        lo, hi = left[cutoff], right[cutoff]
        row_id = np.arange(len(counts))[:, None]
        before = mass[row_id, lo]
        portion = (sizes - before) / (mass[row_id, hi] - before)
        base = total[row_id, index[lo]]
        result = base + portion * (total[row_id, index[hi]] - base)
        out.append(result[:, inverse.ravel()])
    return np.concatenate(out)


def bootstrap(
    sample: st.Sample, priority: np.ndarray, calls: np.ndarray, draws: int
) -> tuple[np.ndarray, np.ndarray]:
    """Resample all budget, partner and gate combinations with frozen policies.

    Args:
        sample: Test correctness and class labels in panel order.
        priority: Case by partner by gate, largest first.
        calls: Budget by partner by gate fixed counts.
        draws: Number of paired resamples.
    Returns:
        Signed gains in correct images (draw by budget by partner by gate)
        and corresponding LF hits per draw.
    Raises:
        ValueError: Invalid labels, priorities or calls.
    """
    n = len(sample.labels)
    if (
        priority.shape != (n, *calls.shape[1:])
        or priority.shape[1] != sample.correct.shape[1] - 1
        or not np.isfinite(priority).all()
        or calls.dtype.kind not in "iu"
        or np.any((calls < 0) | (calls > n))
    ):
        raise ValueError("invalid priorities or calls")
    freq = _frequencies(sample.labels, draws)
    lf = sample.correct[:, 0]
    hits = freq[:, lf].sum(1, dtype=np.int32)
    blocks = [
        np.ascontiguousarray(a.T) for a in np.array_split(freq, max(1, draws // 100))
    ]
    del freq
    gains = sample.correct[:, 1:].astype(np.int8) - lf[:, None]
    result = np.empty((draws, *calls.shape))
    for j, y in enumerate(gains.T):
        for g, p in enumerate(priority[:, j].T):
            result[:, :, j, g] = _curve(p, y, calls[:, j, g], blocks)
        if (j + 1) % 5 == 0:
            print(
                f"[FE] {j + 1}/{len(gains.T)} partners, {draws} paired draws",
                flush=True,
            )
    return result, hits


def run(source: Path, out: Path) -> None:
    """Evaluate the verified model and save paired draws under out/test.

    Args:
        source: Read-only original A16 panel.
        out: FE run with complete frozen/ subdirectory.
    Raises:
        ValueError: Integrity checks fail.
        FileExistsError: A bootstrap result is already present.
    """
    model, calls, digest = fe.load_frozen(out)
    folder = out / "test"
    target = folder / "bootstrap.npz"
    if target.exists():
        raise FileExistsError("the frozen run already has bootstrap draws")
    sample = test_sample(source)
    priority = fe.predict(model, sample.scores)
    folder.mkdir(exist_ok=True)
    net, hits = bootstrap(sample, priority, calls, BOOT["draws"])
    partial = folder / "bootstrap.partial.npz"
    np.savez_compressed(
        partial,
        net=net,
        lf_hits=hits,
        freeze_sha256=digest,
        seed=SEED,
        source_sha256=zoo_list.file_hash(Path(__file__)),
    )
    partial.replace(target)
    (folder / "bootstrap.sha256").write_text(zoo_list.file_hash(target) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=fe.SOURCE)
    parser.add_argument("--out", type=Path, default=fe.OUTPUT)
    args = parser.parse_args()
    run(args.source, args.out)
