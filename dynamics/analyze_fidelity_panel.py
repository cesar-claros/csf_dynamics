"""Paired held-out comparisons for the frozen A16 fidelity panel.

The bootstrap needs only the scores that appear in the prespecified contrasts.
A resample changes case frequencies and therefore its LF cutoffs. Compute these
from the sorted original cases, sharing one draw across all contrasts.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from dynamics import fidelity as f
from dynamics import fidelity_study as st

# Map (score column, HF rate) to target number and per-case signed contribution.
Terms = dict[tuple[int, int], dict[int, np.ndarray]]


def _inclusion(column: np.ndarray, k: int) -> np.ndarray:
    cutoff = np.partition(column, k - 1)[k - 1]
    low, tied = column < cutoff, column == cutoff
    return low + tied * ((k - low.sum()) / tied.sum())


def bootstrap(
    scores: np.ndarray,
    labels: np.ndarray,
    terms: Terms,
    targets: int,
    draws: int,
    seed: int,
) -> np.ndarray:
    """Paired stratified resampling of linear contrasts of routed gains.

    Args:
        scores: Case by CSF matrix in the original LF order.
        labels: True class of each case, with equal stratum sizes.
        terms: For each active (score, percent) give each target's case gains.
        targets: Number of contrasts, including identically zero contrasts.
        draws: Number of paired draws.
        seed: RNG seed.

    Returns:
        A (draws, targets) matrix in accuracy percentage points. The full tied
        block at each boundary gets the same fractional weight per sampled copy.
    """
    n = len(labels)
    sizes = np.unique(labels, return_counts=True)[1]
    if draws < 1 or len(np.unique(sizes)) != 1 or not n or len(scores) != n:
        raise ValueError("need balanced strata and a positive draw count")
    groups = np.argsort(labels, kind="stable").reshape(-1, int(sizes[0]))
    rng = np.random.default_rng(seed)
    indices: dict[
        int, tuple[np.ndarray, np.ndarray, list[tuple[int, list[int], np.ndarray]]]
    ] = {}
    for s, rate in terms:
        if s not in indices:
            order = np.argsort(scores[:, s], kind="stable")
            values = scores[order, s]
            starts = np.r_[0, 1 + np.flatnonzero(values[1:] != values[:-1]), n]
            indices[s] = (order, starts, [])
        order, _, jobs = indices[s]
        vectors = terms[s, rate]
        jobs.append(
            (
                n * rate // 100,
                list(vectors),
                np.stack([v[order] for v in vectors.values()]),
            )
        )
    result = np.zeros((draws, targets))
    for b in range(draws):
        draw = np.take_along_axis(
            groups, rng.integers(groups.shape[1], size=groups.shape), axis=1
        )
        frequency = np.bincount(draw.ravel(), minlength=n)
        for order, edges, jobs in indices.values():
            count = frequency[order]
            cumulative = np.cumsum(count)
            for k, columns, signals in jobs:
                if not k:
                    continue
                boundary = np.searchsorted(cumulative, k)
                block = np.searchsorted(edges, boundary, side="right")
                lo, hi = edges[block - 1], edges[block]
                before = cumulative[lo - 1] if lo else 0
                chosen = count[:hi].astype(float)
                chosen[lo:] *= (k - before) / (cumulative[hi - 1] - before)
                result[b, columns] += np.einsum("ij,j->i", signals[:, :hi], chosen)
    return result * (100 / n)


def contrasts(sample: st.Sample, results: st.Results) -> tuple[dict, list[dict]]:
    """Compute primary G and both signed margins for the two matched pairs.

    Only the exact-rate decisions from development define the contrasts.
    Crossovers require positive margins on both partners. The second calculation
    uses only places where both the gates and the HF correctness differ.
    """
    lookup = {
        (r["budget"], r["hf"]): r
        for r in results.performance
        if r["table"] == "rate_exact"
    }
    acc = {
        (r["budget"], r["hf"], r["csf"]): r["accuracy"]
        for r in results.tables["rate_exact"]
    }
    n = len(sample.labels)
    gains = sample.correct[:, 1:].astype(float) - sample.correct[:, :1]
    terms: Terms = {}

    def add(target: int, rate: int, own: str, other: str, signal: np.ndarray) -> None:
        if own == other:
            return
        for csf, sign in ((own, 1), (other, -1)):
            group = terms.setdefault((f.CSFS.index(csf), rate), {})
            if target not in group:
                group[target] = np.zeros(n)
            group[target] += sign * signal

    for j, h in enumerate(st.HF):
        r = lookup[st.PRIMARY, h]
        add(
            0,
            st.PRIMARY,
            r["partner_csf"],
            r["shared_csf"],
            st.WEIGHTS[j] * gains[:, j],
        )
    primary = next(
        r.copy()
        for r in results.pooled
        if r["table"] == "rate_exact" and r["budget"] == st.PRIMARY
    )
    pairs: list[dict] = []
    for a, b in st.PAIRS:
        ha, hb = st.HF.index(a), st.HF.index(b)
        ca, cb = sample.correct[:, ha + 1], sample.correct[:, hb + 1]
        for q in st.RATES[1:-1]:
            x = lookup[q, a]["partner_csf"]
            y = lookup[q, b]["partner_csf"]
            m1 = 100 * (acc[q, a, x] - acc[q, a, y])
            m2 = 100 * (acc[q, b, y] - acc[q, b, x])
            idx = 1 + 2 * len(pairs)
            add(idx, q, x, y, gains[:, ha])
            add(idx + 1, q, y, x, gains[:, hb])
            k = n * q // 100
            delta = _inclusion(sample.scores[:, f.CSFS.index(x)], k) - _inclusion(
                sample.scores[:, f.CSFS.index(y)], k
            )
            first, second = np.maximum(delta, 0), np.maximum(-delta, 0)
            check = 100 * np.mean(delta * (ca.astype(float) - cb))
            if abs(check - (m1 + m2)) > 1e-10:
                raise ArithmeticError("matched-pair disagreement identity failed")
            pairs.append(
                {
                    "hf_a": a,
                    "hf_b": b,
                    "budget": q,
                    "csf_a": x,
                    "csf_b": y,
                    "same_csf": x == y,
                    "a_own_minus_other_pp": m1,
                    "b_own_minus_other_pp": m2,
                    "strict_crossover": m1 > f.TOL and m2 > f.TOL,
                    "distinct_calls_each": first.sum(),
                    "gate_a_only_hf_a_only_correct": first[ca & ~cb].sum(),
                    "gate_a_only_hf_b_only_correct": first[cb & ~ca].sum(),
                    "gate_b_only_hf_a_only_correct": second[ca & ~cb].sum(),
                    "gate_b_only_hf_b_only_correct": second[cb & ~ca].sum(),
                    "difference_of_differences_pp": check,
                }
            )
    cfg = st.PANEL["bootstrap"]
    print(f"[panel] {cfg['draws']} paired stratified test resamples", flush=True)
    draws = bootstrap(
        sample.scores,
        sample.labels,
        terms,
        1 + 2 * len(pairs),
        cfg["draws"],
        cfg["seed"],
    )
    low, high = np.percentile(draws, cfg["percentiles"], axis=0)
    primary.update(lower_pp=float(low[0]), upper_pp=float(high[0]), bootstrap=cfg)
    for i, row in enumerate(pairs):
        for j, letter in enumerate(("a", "b")):
            row[letter + "_lower_pp"] = low[1 + i * 2 + j]
            row[letter + "_upper_pp"] = high[1 + i * 2 + j]
    return primary, pairs


def report(
    root: Path, sample: st.Sample, results: st.Results, audit: list[dict]
) -> None:
    """Write the prespecified main figure, tables, bootstrap and study summary."""
    primary, pairs = contrasts(sample, results)
    st.write_csv(root / "matched_pairs.csv", pairs)
    exact = results.tables["rate_exact"]
    st.write_csv(
        root / "primary_scores.csv", [r for r in exact if r["budget"] == st.PRIMARY]
    )
    flagged = [r["model"] for r in audit if r["flag"]]
    primary["accuracy_flags"] = flagged
    near_ties = {
        r["model"]: r["test_head_near_ties"]
        for r in audit
        if r.get("test_head_near_ties")
    }
    primary["test_head_near_ties"] = near_ties
    (root / "primary.json").write_text(
        json.dumps(primary, indent=2, allow_nan=False) + "\n"
    )
    _figure(root, results, primary)
    gain = primary["partner_minus_shared_pp"]
    lo, hi = primary["lower_pp"], primary["upper_pp"]
    verdict = (
        "The interval favors partner-specific selection."
        if lo > 0
        else "The interval favors shared selection."
        if hi < 0
        else "The interval includes zero. This comparison does not resolve a gain."
    )
    lines = [
        "# ResNet-18 with 30 HF partners",
        "",
        (
            f"At {st.PRIMARY}% HF use the lineage-weighted test gain is **{gain:+.3f} pp** "
            f"(95% paired interval {lo:+.3f} to {hi:+.3f} pp)."
        ),
        verdict,
        "",
        (
            f"The shared development choice is {primary['shared_csf']}. "
            f"Accuracy is {primary['partner_accuracy']:.3%} with separate choices and "
            f"{primary['shared_accuracy']:.3%} with the common score."
        ),
        "",
        "Check published top-1 deviations above 0.3 pp before interpretation. "
        + (
            "Flagged models include " + ", ".join(flagged) + "."
            if flagged
            else "All models passed."
        ),
        "",
        "## Exact HF use",
        "",
        "| Rate | Shared CSF | Separate | Shared | MSR | Gain (pp) | Hindsight gain (pp) |",
        "|---:|---|---:|---:|---:|---:|---:|",
    ]
    for r in results.pooled:
        if r["table"] == "rate_exact":
            label = r["shared_csf"] if r["budget"] not in (0, 100) else "All tied"
            lines.append(
                f"| {r['budget']}% | {label} | {r['partner_accuracy']:.3%} "
                f"| {r['shared_accuracy']:.3%} | {r['msr_accuracy']:.3%} "
                f"| {r['partner_minus_shared_pp']:+.3f} | {r['hindsight_gain_pp']:.3f} |"
            )
    lines += [
        "",
        "## Matched pairs at the primary rate",
        "",
        "Each margin compares the partner's frozen CSF with its counterpart's choice on the same test cases.",
        "",
    ]
    for pair in pairs:
        if pair["budget"] == st.PRIMARY:
            for tag in ("a", "b"):
                lines.append(
                    f"- {pair['hf_' + tag]} selected {pair['csf_' + tag]} with margin "
                    f"{pair[tag + '_own_minus_other_pp']:+.3f} pp "
                    f"({pair[tag + '_lower_pp']:+.3f} to {pair[tag + '_upper_pp']:+.3f})."
                )
    lines += [
        "",
        "Each lineage contributes one fifth. Each member within it has equal weight.",
        "Intervals vary the test images within class while keeping the panel and development choices fixed.",
        "Hindsight uses test-label maxima and is descriptive. Compute tables use forward proxies and omit gate overhead.",
        "The two pilot partners contributed to development. All models use the same image view.",
    ]
    if near_ties:
        lines += [
            "",
            "## HF test predictions with a numerical near tie",
            "",
            (
                "A post-hoc float64 check verified the following disagreements. "
                "The study kept the original float32 head-on-feature predictions. "
                "See `test/manifest.json` for the image IDs, classes and margins."
            ),
            "",
            *(f"- {model} ({count})" for model, count in near_ties.items()),
        ]
    (root / "summary.md").write_text("\n".join(lines) + "\n")


def _figure(root: Path, results: st.Results, primary: dict) -> None:
    """Each cell names the development CSF and colors its test gain over shared."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.figure import Figure

    rows = {
        (r["hf"], r["budget"]): r
        for r in results.performance
        if r["table"] == "rate_exact"
    }
    keys = sorted(st.HF, key=lambda h: (st.LINEAGE[h], h))
    rates = st.RATES[1:-1]
    gains = np.array(
        [[rows[h, q]["partner_minus_shared_pp"] for q in rates] for h in keys]
    )
    limit = max(0.01, float(np.abs(gains).max()))
    fig = Figure(figsize=(14, 14), facecolor="white")
    FigureCanvasAgg(fig)
    fig.suptitle(
        "Accuracy gained by choosing a CSF for each HF partner",
        fontsize=19,
        x=0.06,
        ha="left",
        y=0.974,
        weight="bold",
    )
    fig.text(
        0.06,
        0.936,
        "Cells show development choices. Color gives held-out accuracy minus the shared choice at each HF call rate.",
        fontsize=12,
    )
    ax = fig.add_axes((0.225, 0.29, 0.655, 0.577))
    cmap = LinearSegmentedColormap.from_list("gain", ["#a23d19", "#f5f7f9", "#145283"])
    im = ax.imshow(
        gains,
        vmin=-limit,
        vmax=limit,
        cmap=cmap,
        aspect="auto",
        interpolation="nearest",
    )
    ax.xaxis.tick_top()
    ax.set_xticks(
        range(len(rates)), [f"{q}%\n{rows[keys[0], q]['shared_csf']}" for q in rates]
    )
    ax.set_yticks(range(len(keys)), [h.removesuffix("-v1") for h in keys])
    ax.tick_params(length=0, pad=6, labelsize=10)
    ax.text(
        -0.015, 1.01, "HF rate\nShared CSF", transform=ax.transAxes, ha="right", size=10
    )
    groups = {
        "resnet_kind": "ResNet",
        "regnet": "RegNet",
        "vgg_kind": "VGG",
        "densenet": "DenseNet",
        "vit": "ViT",
    }
    for i, h in enumerate(keys):
        if i and st.LINEAGE[h] != st.LINEAGE[keys[i - 1]]:
            ax.axhline(i - 0.5, color="#9caeb7", lw=1)
        for j, q in enumerate(rates):
            ax.text(
                j,
                i,
                rows[h, q]["partner_csf"],
                ha="center",
                va="center",
                size=8,
                color="white" if abs(gains[i, j]) > 0.58 * limit else "#182d38",
            )
    for lineage, label in groups.items():
        pos = [i for i, h in enumerate(keys) if st.LINEAGE[h] == lineage]
        ax.text(
            -0.28,
            float(np.mean(pos)),
            label,
            transform=ax.get_yaxis_transform(),
            va="center",
            ha="center",
            rotation=90,
            weight="bold",
            color="#245574",
        )
    ax.spines[:].set_visible(False)
    fig.colorbar(
        im, cax=fig.add_axes((0.903, 0.425, 0.013, 0.31)), label="Test gain (pp)"
    )
    curve = fig.add_axes((0.225, 0.075, 0.655, 0.137))
    pooled = [r for r in results.pooled if r["table"] == "rate_exact"]
    for key, label, color in (
        ("partner_minus_shared_pp", "Frozen choices", "#185281"),
        ("hindsight_gain_pp", "Test hindsight", "#ac4a25"),
    ):
        curve.plot(st.RATES, [r[key] for r in pooled], "o-", label=label, color=color)
    curve.vlines(
        st.PRIMARY, primary["lower_pp"], primary["upper_pp"], color="#185281", lw=2
    )
    curve.axhline(0, lw=0.7, color="grey")
    curve.set(xlabel="HF call rate (%)", ylabel="Lineage-weighted gain (pp)")
    curve.spines[["right", "top"]].set_visible(False)
    curve.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.02), ncols=2)
    fig.text(
        0.225,
        0.018,
        "The vertical interval at 20% uses paired, class-stratified test resamples. All scores tie at 0% and 100%.",
        size=10,
    )
    for ext in ("pdf", "png"):
        fig.savefig(root / f"panel.{ext}", dpi=155)
