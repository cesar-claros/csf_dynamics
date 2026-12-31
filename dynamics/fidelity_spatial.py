"""Extract ResNet-18 evidence and evaluate two-stage gates on development only.

Run from code/ with python -m dynamics.fidelity_spatial. See FIDELITY_SPATIAL.md.
"""

from __future__ import annotations

import argparse
import fcntl
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision.models.resnet import ResNet

from dynamics import fidelity_conditional_fit as conditional
from dynamics import fidelity_distillation as store
from dynamics import fidelity_hybrid_fit as hybrid
from dynamics import fidelity_panel as panel
from dynamics import fidelity_pilot as pilot
from dynamics import fidelity_rescue as rescue
from dynamics import fidelity_spatial_model as model
from dynamics import fidelity_spatial_report as report
from dynamics import fidelity_student as student
from dynamics import fidelity_study as st
from dynamics import fidelity_supervision as sup
from dynamics import fidelity_time_budget as budget
from dynamics import fidelity_timing as timing
from dynamics import heads, zoo
from dynamics.zoo_list import file_hash

FOLDER = "fidelity_spatial_dev"
SMOKE = "fidelity_spatial_smoke"


@dataclass
class Development:
    """Aligned controls and inputs from the four existing development archives."""

    sample: st.Sample
    fold: np.ndarray
    packed: np.ndarray
    controls: dict
    quotas: dict
    lf: np.ndarray


def _archives(root: Path) -> Development:
    """Verify development-only arrays, reconstruct the six maximum Lite counts."""
    source = sup._archive(root, timing._design(False))
    direct, _ = rescue._development(root, source)
    base = root / hybrid.PLAN["source"]
    run = sup._checked(base / "run.json", hybrid.PLAN["run_sha256"])
    sup._checked(base / "fit/manifest.json", run["fit"])
    ctrl = store._read(base / "fit", conditional._spec())
    if not np.array_equal(ctrl["fold"], source.fold):
        raise ValueError("conditional and Lite development folds differ")
    scores = {
        "lite": source.oof,
        "rescue": ctrl["rescue_oof"],
        "conditional": ctrl["oof"],
        "direct": direct["oof"],
    }
    raw, _ = hybrid._records(root, source, scores)
    quotas = {}
    for h in st.HF:
        for row in raw[h]["choices"]:
            if row["rule"] == "capacity":
                if row["k_lite"] != row["k_rescue"]:
                    raise ValueError("inconsistent single-head capacities")
                quotas[h, row["budget_lf"]] = row
    if len(quotas) != len(st.HF) * len(budget.BUDGETS):
        raise ValueError("incomplete archived quotas")
    folder = root / st.FOLDER / "development"
    with np.load(folder / f"{pilot.LF}.npz", allow_pickle=False) as data:
        lf = data["prediction"]
    controls = {
        "msr": np.broadcast_to(-source.dev.scores[:, :1], source.oof.shape),
        "lite": source.oof,
        "rescue": ctrl["rescue_oof"],
    }
    print(
        f"[spatial] verified {len(lf)} development cases, {len(quotas)} quotas",
        flush=True,
    )
    return Development(source.dev, source.fold, direct["inputs"], controls, quotas, lf)


def _preflight(args: argparse.Namespace, dev: Development) -> tuple[dict, pilot.Cases]:
    """Check the LF checkpoint and the listed development paths."""
    if args.imagenet_dir is None or not torch.cuda.is_available():
        raise RuntimeError("feature extraction needs CUDA and --imagenet-dir")
    source = args.out_root / st.FOLDER
    manifest = json.loads((source / "development/manifest.json").read_text())
    entry = pilot.roster([])[0]
    digest = manifest["models"][pilot.LF]["weights_sha256"]
    if pilot.weight_hash(entry) != digest:
        raise ValueError(
            f"expected the original LF checkpoint in {torch.hub.get_dir()}"
        )
    cases = panel._saved_cases(source, "development")
    cases.root = args.imagenet_dir / "val"
    if not np.array_equal(cases.labels, dev.sample.labels):
        raise ValueError("development IDs or labels differ")
    for name in cases.ids:
        if not (cases.root / name).is_file():
            raise FileNotFoundError(cases.root / name)
    return entry, cases


def _check_batch(
    dev: Development, ids: np.ndarray, labels: torch.Tensor, values: tuple
) -> dict:
    if not np.array_equal(labels.numpy(), dev.sample.labels[ids]):
        raise ValueError("misaligned development image labels")
    logits, packed, spatial, middle, error = values
    x = packed.cpu().numpy()
    ref = dev.packed[ids]
    if (
        not np.isfinite(x).all()
        or not torch.isfinite(logits).all()
        or not torch.isfinite(spatial).all()
        or not torch.isfinite(middle).all()
        or not torch.isfinite(error).all()
        or middle.shape != (len(ids), model.CHANNELS + 2 * len(model.ENERGY))
        or spatial.shape != (len(ids), len(model.SPATIAL))
    ):
        raise ValueError("nonfinite or malformed LF outputs")
    mismatch = int(np.sum(logits.argmax(1).cpu().numpy() != dev.lf[ids]))
    msr_error = float(
        np.max(np.abs(x[:, student.FEATURES] - dev.sample.scores[ids, 0]))
    )
    projection = float(error.max().item())
    if (
        not np.allclose(
            x,
            ref,
            atol=student.PLAN["max_priority_atol"],
            rtol=student.PLAN["max_priority_rtol"],
        )
        or projection > model.PLAN["max_projection_error"]
        or msr_error > student.PLAN["max_msr_error"]
    ):
        raise ValueError(
            f"LF parity failure: projection {projection}, "
            f"MSR {msr_error}, packed input {np.max(np.abs(x - ref))}"
        )
    return {
        "mismatches": mismatch,
        "max_projection_error": projection,
        "max_msr_error": msr_error,
        "max_input_error": float(np.max(np.abs(x - ref))),
    }


@torch.inference_mode()
def _extract(args: argparse.Namespace, dev: Development) -> tuple[dict, dict]:
    entry, cases = _preflight(args, dev)
    net, transform = zoo.load_model(entry)
    if not isinstance(net, ResNet):
        raise TypeError("expected torchvision ResNet-18")
    net.to(timing.DEVICE).eval()
    batches = budget.order(len(dev.fold)).reshape(-1, budget.BATCH)
    if args.smoke:
        batches = batches[: model.PLAN["smoke_batches"]]
    dataset = Subset(cases.dataset(transform), batches.ravel().tolist())
    loader = DataLoader(dataset, batch_size=budget.BATCH, num_workers=args.workers)
    blocks: dict[str, list] = {"spatial": [], "intermediate": []}
    checks = []
    for i, (ids, (images, labels)) in enumerate(zip(batches, loader, strict=True), 1):
        values = model.forward(net, images.to(timing.DEVICE))
        checks.append(_check_batch(dev, ids, labels, values))
        for name, tensor in zip(blocks, values[2:4], strict=True):
            blocks[name].append(tensor.cpu().numpy())
        if i % 10 == 0 or i == len(batches):
            print(f"[spatial] LF extraction {i}/{len(batches)} batches", flush=True)
    stats = {k: max(c[k] for c in checks) for k in checks[0]}
    stats["mismatches"] = sum(c["mismatches"] for c in checks)
    if stats["mismatches"] > batches.size * student.PLAN["max_lf_disagreement"]:
        raise ValueError(f"changed LF decisions {stats}")
    print(f"[spatial] parity {stats}", flush=True)
    order = np.argsort(batches.ravel())
    arrays = {k: np.concatenate(v)[order] for k, v in blocks.items()}
    arrays["index"] = batches.ravel()[order]
    return arrays, {**stats, "n": batches.size, "hardware": timing._hardware()}


def _spec(root: Path, smoke: bool) -> dict:
    return {
        "study": model.PLAN,
        "smoke": smoke,
        "timing": budget.PLAN,
        "panel": file_hash(root / st.FOLDER / "development/manifest.json"),
        "lite": sup.PLAN["policy_sha256"],
        "direct": rescue.PLAN["direct_manifest_sha256"],
        "conditional": hybrid.PLAN["policy_sha256"],
        "code": {
            Path(p).name: file_hash(Path(p))
            for p in (__file__, model.__file__, student.__file__, report.__file__)
        },
        "spatial": list(model.SPATIAL),
        "intermediate": [
            "layer2_mean_128",
            "layer3_mean_256",
            *[f"layer{i}_{x}" for i in (2, 3) for x in model.ENERGY],
        ],
    }


def _run(args: argparse.Namespace, out: Path, dev: Development) -> None:
    spec = _spec(args.out_root, args.smoke)
    folder = out / "features"
    saved = out / "scores"
    if not folder.exists():
        if args.replay or saved.exists():
            raise ValueError("missing saved features")
        arrays, checks = _extract(args, dev)
        store._save(folder, spec, checks, arrays)
    blocks = store._read(folder, spec)
    if args.smoke:
        print("[spatial] smoke complete", out, flush=True)
        return
    if not np.array_equal(blocks["index"], np.arange(len(dev.fold))):
        raise ValueError("missing development feature rows")
    score_spec = {"features": file_hash(folder / "manifest.json")}
    if not saved.exists():
        if args.replay:
            raise ValueError("missing saved development priorities")
        print("[spatial] fitting nested residuals on five folds", flush=True)
        new = model.crossfit(
            dev.sample, dev.fold, dev.packed, dev.controls["lite"], blocks
        )
        store._save(saved, score_spec, {}, {"fold": dev.fold, **new})
    scores = store._read(saved, score_spec)
    if not np.array_equal(scores["fold"], dev.fold):
        raise ValueError("saved fold mismatch")
    report.write(
        out,
        dev.sample.correct,
        dev.fold,
        {**dev.controls, **{t: scores[t] for t in model.ARMS}},
        dev.quotas,
    )
    print("[spatial] development complete", out, flush=True)


def main() -> None:
    """Check archives, smoke-test extraction, run the full screen or replay on CPU."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-root", type=Path, default=Path("runs"))
    parser.add_argument("--imagenet-dir", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    actions = parser.add_mutually_exclusive_group(required=True)
    for option in ("check", "smoke", "run", "replay"):
        actions.add_argument("--" + option, action="store_true")
    args = parser.parse_args()
    if args.workers < 0:
        parser.error("--workers must be nonnegative")
    with heads.exact():
        dev = _archives(args.out_root)
        if args.check:
            return
        out = args.out_root / (SMOKE if args.smoke else FOLDER)
        out.mkdir(exist_ok=True)
        with (out / ".spatial.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            _run(args, out, dev)


if __name__ == "__main__":
    main()
