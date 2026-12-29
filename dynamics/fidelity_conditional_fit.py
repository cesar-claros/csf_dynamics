"""Development-only training, controls and matched-count OOF diagnostics."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from dynamics import fidelity_conditional_model as model
from dynamics import fidelity_distillation as old
from dynamics import fidelity_oracle as oracle
from dynamics import fidelity_pilot as pilot
from dynamics import fidelity_rescue as rescue
from dynamics import fidelity_student as student
from dynamics import fidelity_study as st
from dynamics import fidelity_supervision as sup
from dynamics import fidelity_supervision_report as pair
from dynamics import fidelity_time_budget as b
from dynamics.zoo_list import file_hash

NAMES = {
    "conditional": model.NAME,
    "rescue": rescue.NAME,
    "lite": pair.LITE,
    "direct": pair.DIRECT,
}
CONTROLS = ("rescue", "lite", "direct")


@dataclass
class Fit:
    """Four fixed policies and their excluded-fold development scores."""

    conditional: model.Model
    controls: dict[str, student.Student]
    rescue_q: student.Student
    scores: dict[str, np.ndarray]
    mapping: rescue.Affine


@torch.inference_mode()
def _logits(
    root: Path, checkpoint: Path | None, packed: np.ndarray
) -> tuple[np.ndarray, dict]:
    """Recompute the original LF classifier on archived features, with parity checks."""
    folder = root / st.FOLDER / "development"
    manifest = json.loads((folder / "manifest.json").read_text())
    if checkpoint is None:
        low = next(e for e in pilot.roster(st.PANEL["hf"]) if e["id"] == pilot.LF)
        checkpoint = Path(torch.hub.get_dir()) / "checkpoints" / Path(low["url"]).name
    digest = file_hash(checkpoint)
    if digest != manifest["models"][pilot.LF]["weights_sha256"]:
        raise ValueError("different LF checkpoint from the panel")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    x = torch.from_numpy(packed)
    features = x[:, : student.FEATURES].contiguous()
    z = torch.cat(
        [
            torch.nn.functional.linear(t, state["fc.weight"], state["fc.bias"])
            for t in features.split(b.BATCH)
        ]
    )
    regenerated = student.inputs(z, features)
    with np.load(folder / f"{pilot.LF}.npz", allow_pickle=False) as f:
        mismatch = int((z.argmax(1).numpy() != f["prediction"]).sum())
    checks = {
        "weights_sha256": digest,
        "lf_mismatches": mismatch,
        "max_input_error": float((regenerated - x).abs().max()),
    }
    if mismatch > len(x) * student.PLAN["max_lf_disagreement"] or not torch.allclose(
        regenerated,
        x,
        atol=student.PLAN["max_priority_atol"],
        rtol=student.PLAN["max_priority_rtol"],
    ):
        raise ValueError(f"development LF reconstruction failed {checks}")
    print("[conditional] reconstructed LF logits", checks, flush=True)
    return z.numpy(), checks


def _spec() -> dict:
    paths = (__file__, model.__file__, rescue.__file__, sup.__file__)
    return {
        "plan": model.PLAN,
        "rescue": rescue.PLAN,
        "supervision": sup.PLAN,
        "code": {Path(p).name: file_hash(Path(p)) for p in paths},
    }


def prepare(
    root: Path, out: Path, source: sup.Archive, checkpoint: Path | None, replay: bool
) -> Fit:
    """Read or fit the four gates with development data only.

    root contains original archives. out holds an independent conditional fit.
    A missing checkpoint defaults to the local torch cache. Replay rejects
    partial fits, changed code or a changed split instead of retraining.
    """
    direct, _ = rescue._development(root, source)
    folder = out / "fit"
    spec = _spec()
    if not folder.exists():
        if replay or (out / "run.json").exists():
            raise ValueError("missing frozen conditional fit")
        packed = direct["inputs"]
        logits, checks = _logits(root, checkpoint, packed)
        conditional, oof, q = model.train(
            packed, logits, source.dev.correct, source.fold
        )
        # Restore exactly the previous development-only fit if present. A
        # fresh HPC checkout can reproduce it from the three existing archives.
        prior = root / rescue.FOLDER
        if (prior / "policy_lock.json").exists():
            baseline, _ = rescue._freeze(root, prior, source, True)
            checks["rescue_source"] = file_hash(prior / "fit/manifest.json")
        else:
            baseline, parity = rescue._train(source, direct)
            checks["rescue_fusion"] = parity
        arrays = {
            "fold": source.fold,
            "logits": logits,
            "oof": oof,
            "oof_q": q,
            "knots": conditional.knots,
            "coef": conditional.coef,
            "bias": conditional.bias,
        }
        for key in (
            "oof",
            "knots",
            "gain_coef",
            "gain_bias",
            "gain_weight",
            "gain_offset",
            "q_logit_coef",
            "q_logit_bias",
        ):
            arrays["rescue_" + key] = baseline[key]
        old._save(folder, spec, checks, arrays)
    data = old._read(folder, spec)
    if not np.array_equal(data["fold"], source.fold):
        raise ValueError("changed conditional folds")

    def restored(tag: str) -> student.Student:
        return student.Student(
            data["rescue_knots"], data[f"rescue_{tag}_coef"], data[f"rescue_{tag}_bias"]
        )

    fit = Fit(
        model.Model(data["knots"], data["coef"], data["bias"]),
        {"lite": source.lite, "direct": sup._head(direct), "rescue": restored("gain")},
        restored("q_logit"),
        {
            "conditional": data["oof"],
            "rescue": data["rescue_oof"],
            "lite": source.oof,
            "direct": direct["oof"],
        },
        (data["rescue_gain_weight"], data["rescue_gain_offset"]),
    )
    for a in (*fit.scores.values(), data["oof_q"]):
        sup._scores(a, len(source.fold))
    _development(out, source, fit, data["oof_q"])
    return fit


def _development(out: Path, source: sup.Archive, fit: Fit, q: np.ndarray) -> None:
    """Compare OOF rankings at original FE-Lite counts before new pricing."""
    idx = b.order(len(q)).reshape(-1, b.BATCH)
    correct = source.dev.correct
    errors = ~correct[:, 0]
    table = []
    for j, h in enumerate(st.HF):
        auc = roc_auc_score(correct[errors, j + 1], q[errors, j])
        ranks = {
            tag: oracle._ranked(correct[idx, 0], correct[idx, j + 1], s[idx, j])
            for tag, s in fit.scores.items()
        }
        prices = oracle._prices(source, h, pair.LITE)
        for m in b.BUDGETS:
            feasible = prices <= m * prices[0]
            k = int(np.flatnonzero(feasible)[-1])
            row = {"hf": h, "budget_lf": m, "q_auroc": auc, "calls_pct": k}
            for tag, rank in ranks.items():
                events = oracle._counts(*rank, k, feasible)
                row[tag + "_pct"] = events["accuracy_pct"].mean()
            row["oracle_pct"] = events["strict_oracle_pct"].mean()
            table.append(row)
    pooled = []
    for m in b.BUDGETS:
        rows = [r for r in table if r["budget_lf"] == m]
        pooled.append(
            {
                "budget_lf": m,
                **{
                    key: st.WEIGHTS @ [r[key] for r in rows]
                    for key in rows[0]
                    if key not in ("hf", "budget_lf")
                },
            }
        )
    st.write_csv(out / "development_by_partner.csv", table)
    st.write_csv(out / "development.csv", pooled)


def export(out: Path, head: model.Model) -> None:
    """Write portable FP32 inference weights for all partners and verify equality."""
    weights = {
        "hf": np.asarray(st.HF),
        "knots": head.knots,
        "coef": head.coef,
        "bias": head.bias,
    }
    path = out / "fe_conditional.npz"
    if not path.exists():
        tmp = path.with_suffix(".partial.npz")
        np.savez_compressed(tmp, **weights)
        tmp.replace(path)
    with np.load(path, allow_pickle=False) as z:
        if any(not np.array_equal(z[k], v) for k, v in weights.items()):
            raise ValueError("different conditional export")
