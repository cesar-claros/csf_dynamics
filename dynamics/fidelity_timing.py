"""Benchmark resident A16 cascades and replay accuracy under common latency caps.

Run on one exclusive GPU. See FIDELITY_TIMING.md for the protocol and commands.
"""

from __future__ import annotations

import argparse
import json
import platform
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np
import torch
import torchvision
from scipy.stats import spearmanr
from torch import Tensor, nn
from torch.utils.data import DataLoader, Subset

from dynamics import fidelity_estimation as fe
from dynamics import fidelity_live as live
from dynamics import fidelity_panel as panel
from dynamics import fidelity_pilot as pilot
from dynamics import fidelity_study as st
from dynamics import fidelity_time_budget as budget
from dynamics import heads, paper_api, zoo, zoo_list
from dynamics.fidelity_time_budget import BATCH, GATES, PLAN, SEED

DEVICE = torch.device("cuda")
Forward = Callable[[Tensor], tuple[Tensor, Tensor]]


def _resnet18(model: nn.Module) -> Forward:
    """Expose the vector consumed by the classifier without hooks or a second pass."""
    body = nn.Sequential(*list(model.children())[:-1], nn.Flatten(1)).eval()
    head = model.get_submodule("fc")

    def predict(x: Tensor) -> tuple[Tensor, Tensor]:
        features = body(x)
        return head(features), features

    return predict


@dataclass
class Cascade:
    """The inputs resident at serving time for a single LF/HF pair."""

    lf: Forward
    hf: Callable[[Tensor], Tensor]
    gates: dict[str, live.Gate]
    bank: live.FeatureBank | None

    def run(
        self, name: str, images: Tensor, cached: tuple[Tensor, Tensor] | None = None
    ) -> Tensor:
        """Time plain LF, direct HF, scoring alone, LF plus scoring, or the full cascade.

        Only the isolated gate diagnostic takes cached LF outputs. Ranking is
        deterministic for ties. All other actions start from actual images.
        """
        if name == "HF":
            return self.hf(images).argmax(1)
        if name == "LF":
            return self.lf(images)[0].argmax(1)
        action, arg = name.split(":")
        isolated = action == "gate"
        if isolated:
            if cached is None:
                raise ValueError("need LF outputs for the isolated gate")
            logits, features = cached
        else:
            logits, features = self.lf(images)
            prediction = logits.argmax(1)
        gate = self.gates[arg if action in ("prefix", "gate") else action]
        priority = gate(logits, features, self.bank)
        ranking = torch.argsort(priority, descending=True, stable=True)
        if isolated or action == "prefix":
            return ranking
        index = ranking[: int(arg)]
        high = self.hf(images.index_select(0, index)).argmax(1)
        return prediction.index_copy_(0, index, high)


def _timed(fn: Callable[[], Tensor]) -> float:
    """Synchronized elapsed wall time in ms, including host launch and GPU completion."""
    torch.cuda.synchronize(DEVICE)
    start = time.perf_counter_ns()
    result = fn()
    torch.cuda.synchronize(DEVICE)
    elapsed = time.perf_counter_ns() - start
    del result
    return elapsed * 1e-6


def _measure(
    pair: Cascade, batches: list[Tensor], operations: list[str], warmups: int, seed: int
) -> dict[str, list[float]]:
    rng = np.random.default_rng(seed)
    samples: dict[str, list[float]] = {name: [] for name in operations}
    for i in range(-warmups, len(batches)):
        x = batches[max(i, 0)]
        cached = (
            pair.lf(x) if any(name.startswith("gate:") for name in operations) else None
        )
        for j in rng.permutation(len(operations)):
            name = operations[j]
            if i < 0:
                pair.run(name, x, cached)
            else:
                samples[name].append(_timed(partial(pair.run, name, x, cached)))
        torch.cuda.synchronize(DEVICE)
        if len(operations) > 100 and (i + 1) % 5 == 0 and i >= 0:
            print(f"[timing] calibration round {i + 1}/{len(batches)}", flush=True)
    return samples


def _design(smoke: bool) -> dict:
    trial = PLAN["smoke"]
    return {
        "smoke": smoke,
        "partners": trial["hf"] if smoke else list(st.HF),
        "ks": trial["k"] if smoke else list(range(1, BATCH + 1)),
        "calibration": trial["rounds"] if smoke else PLAN["calibration_rounds"],
        "audit": trial["rounds"] if smoke else PLAN["audit_rounds"],
        "warmups": trial["warmups"] if smoke else PLAN["warmups"],
        "anchor": trial["rounds"] if smoke else PLAN["anchor_rounds"],
    }


def _operations(design: dict) -> list[str]:
    return [
        "LF",
        "HF",
        *(f"{s}:{g}" for g in GATES for s in ("gate", "prefix")),
        *(budget.key(g, k) for g in GATES for k in design["ks"]),
    ]


def _audit_ops(choices: list[dict]) -> list[str]:
    actions = {budget.key(r["gate"], r[q]) for r in choices for q in ("k", "capacity")}
    return sorted({"LF", "HF", *actions})


def _batches(
    cases: pilot.Cases, transform: object, n: int, workers: int
) -> list[Tensor]:
    indices = budget.order(len(cases.ids))[: n * BATCH]
    data = Subset(cases.dataset(transform), indices.tolist())
    batches = []
    for i, (images, labels) in enumerate(
        DataLoader(data, batch_size=BATCH, num_workers=workers)
    ):
        if not np.array_equal(
            labels.numpy(),
            np.asarray(cases.labels)[indices[i * BATCH : (i + 1) * BATCH]],
        ):
            raise ValueError("development image order changed")
        batches.append(images.to(DEVICE))
    if len(batches) != n:
        raise ValueError("need disjoint calibration and audit batches")
    return batches


def _check_predictions(source: Path, name: str, observed: Tensor) -> int:
    with np.load(source / "development" / f"{name}.npz", allow_pickle=False) as z:
        expected = z["prediction"][budget.order(fe.N_DEV)[: len(observed)]]
    mismatches = int((observed.cpu().numpy() != expected).sum())
    if mismatches > 1:
        raise ValueError(
            f"{name} has {mismatches} changed predictions on development parity batches"
        )
    return mismatches


def _overlap(a: np.ndarray, b: np.ndarray) -> float:
    def selected(x: np.ndarray) -> np.ndarray:
        ranks = np.argsort(-x.reshape(-1, BATCH), axis=1, kind="stable")
        return np.argsort(ranks, axis=1) < 20

    return float((selected(a) & selected(b)).sum() / selected(a).sum())


@dataclass
class Setup:
    """Staged low-fidelity inference state common to all partners."""

    lf: Forward
    bank: live.FeatureBank
    images: list[Tensor]
    model: dict
    source: Path

    def gates(self, h: str) -> dict[str, live.Gate]:
        """Materialize only the deployed partner's heads on the device."""
        return {g: live.Gate(self.model, st.HF.index(h), g, DEVICE) for g in GATES}

    def verify(self, dev: st.Sample) -> dict:
        """Require numerical agreement with the archive before timing any policies."""
        small = [self.lf(x) for x in self.images[:3]]
        pred = torch.cat([z.argmax(1) for z, _ in small])
        mismatch = _check_predictions(self.source, pilot.LF, pred)
        values = (
            torch.cat([live.scores23(z, x, self.bank) for z, x in small]).cpu().numpy()
        )
        expected = dev.scores[budget.order(fe.N_DEV)[: len(pred)]]
        corr = {
            s: float(spearmanr(values[:, i], expected[:, i]).statistic)
            for i, s in enumerate(pilot.CSFS)
        }
        if not np.isfinite(values).all() or any(
            not np.isfinite(v) or v < PLAN["min_score_spearman"] for v in corr.values()
        ):
            raise ValueError(f"online CSF parity failed on development batches {corr}")
        target = fe.predict(self.model, expected)
        overlaps = {}
        for j, h in enumerate(st.HF):
            for g, gate in self.gates(h).items():
                priority = (
                    torch.cat([gate(z, x, self.bank) for z, x in small]).cpu().numpy()
                )
                if not np.isfinite(priority).all():
                    raise ValueError(f"nonfinite {g} priorities for {h}")
                ref = target[:, j, fe.GATES.index(g)]
                overlaps[f"{h}:{g}"] = _overlap(priority, ref)
        if min(overlaps.values()) < PLAN["min_top20_overlap"]:
            raise ValueError(f"online route parity failed {overlaps}")
        return {"lf_mismatches": mismatch, "spearman": corr, "top20_overlap": overlaps}


def _prepare(
    args: argparse.Namespace, design: dict, entries: dict, model: dict
) -> Setup:
    train, dev, _ = pilot.panel_sets(args.imagenet_dir)
    source = args.out_root / st.FOLDER
    if dev.ids != panel._saved_cases(source, "development").ids:
        raise ValueError("development image order differs from panel")
    low, transform = zoo.load_model(entries[pilot.LF])
    low.to(DEVICE).eval()
    head = zoo.head_of(low, entries[pilot.LF])
    w, b = zoo.head_parameters(head)
    print(
        f"[timing] fitting FE-23 reference statistics on {len(train.ids)} images",
        flush=True,
    )
    reference, _ = pilot._features(
        low, head, transform, train, DEVICE, 128, args.workers, w, b, reference=True
    )
    bank = live.FeatureBank(reference, w, b, DEVICE)
    del reference
    images = _batches(
        dev, transform, design["calibration"] + design["audit"], args.workers
    )
    return Setup(_resnet18(low), bank, images, model, source)


def _anchor(setup: Setup, design: dict) -> list[float]:
    def plain(i: int) -> Tensor:
        return setup.lf(setup.images[i % design["calibration"]])[0].argmax(1)

    for i in range(30):
        plain(i)
    return [_timed(partial(plain, i)) for i in range(design["anchor"])]


def _block(setup: Setup, entry: dict, dev: tuple, run: dict) -> dict:
    h = entry["id"]
    design = run["spec"]["design"]
    offset = design["calibration"]
    seed = SEED + 2 * st.HF.index(h)
    high, _ = zoo.load_model(entry)
    high.to(DEVICE).eval()
    pair = Cascade(setup.lf, high, setup.gates(h), setup.bank)
    pred = torch.cat([pair.run("HF", x) for x in setup.images[:3]])
    mismatch = _check_predictions(setup.source, h, pred)
    torch.cuda.reset_peak_memory_stats(DEVICE)
    times = _measure(
        pair, setup.images[:offset], _operations(design), design["warmups"], seed
    )
    choices = budget.decisions(h, dev, times, run["anchor"])
    audit = _measure(
        pair, setup.images[offset:], _audit_ops(choices), design["warmups"], seed + 1
    )
    return {
        "hf": h,
        "calibration": times,
        "audit": audit,
        "choices": choices,
        "hf_mismatches": mismatch,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(DEVICE),
    }


def _preflight(args: argparse.Namespace, design: dict) -> dict:
    if not torch.cuda.is_available():
        raise RuntimeError("the timing run requires a CUDA allocation")
    if args.imagenet_dir is None:
        raise ValueError("pass --imagenet-dir for the GPU benchmark")
    paper_api.install()
    import src.csfs  # noqa: F401

    source = args.out_root / st.FOLDER
    fe._protocol()
    for name, digest in fe.PLAN["archive"].items():
        if zoo_list.file_hash(source / name) != digest:
            raise ValueError(f"unexpected panel archive {name}")
    manifest = json.loads((source / "development" / "manifest.json").read_text())[
        "models"
    ]
    entries = {e["id"]: e for e in pilot.roster(st.PANEL["hf"])}
    for h in [pilot.LF, *design["partners"]]:
        if pilot.weight_hash(entries[h]) != manifest[h]["weights_sha256"]:
            raise ValueError(
                f"missing or changed {h} in {torch.hub.get_dir()}/checkpoints"
            )
    for h in st.MODELS:
        for split in ("development", "test"):
            path = source / split / f"{h}.npz"
            if not path.is_file():
                raise FileNotFoundError(path)
    print(
        f"[timing] {torch.cuda.get_device_name()} | verified checkpoints | {len(design['partners'])} partners | batch {BATCH}",
        flush=True,
    )
    return entries


def _hardware() -> dict:
    props = torch.cuda.get_device_properties(DEVICE)
    return dict(
        **heads.arithmetic(DEVICE),
        memory=props.total_memory,
        capability=list(torch.cuda.get_device_capability()),
        torch=str(torch.__version__),
        torchvision=str(torchvision.__version__),
        numpy=np.__version__,
        python=platform.python_version(),
        cuda=torch.version.cuda,
        cudnn=torch.backends.cudnn.version(),
        cpu_threads=torch.get_num_threads(),
        cudnn_benchmark=torch.backends.cudnn.benchmark,
    )


def _fit(source: Path, out: Path, replay: bool) -> tuple[dict, str]:
    fit = out / "fit"
    if not fit.exists() and not replay:
        # A failed fit has no published directory and is safe to repeat.
        with tempfile.TemporaryDirectory(dir=out) as staging:
            stage = Path(staging) / "fit"
            fe.freeze(source, stage)
            stage.rename(fit)
    model, _, digest = fe.load_frozen(fit)
    selected = json.loads((fit / "frozen" / "freeze.json").read_text())["penalties"]
    if any(selected[g] != v for g, v in PLAN["penalties"].items()):
        raise ValueError(
            "reconstructed FE gates differ from the frozen development choices"
        )
    return model, digest


def _verify_block(raw: dict, run: dict, dev: tuple, hf: str) -> None:
    design = run["spec"]["design"]
    expected = budget.decisions(hf, dev, raw["calibration"], run["anchor"])
    if raw["hf"] != hf or raw["choices"] != expected:
        raise ValueError(f"changed decisions for {hf}")
    for stage, keys in (
        ("calibration", _operations(design)),
        ("audit", _audit_ops(expected)),
    ):
        if set(raw[stage]) != set(keys):
            raise ValueError(f"incomplete {stage} for {hf}")
        for v in raw[stage].values():
            if len(v) != design[stage]:
                raise ValueError(f"wrong repeat count for {hf}")
            budget.p90(v)


def _load(out: Path, spec: dict, dev: tuple) -> tuple[dict, dict]:
    target = out / "run.json"
    if not target.exists():
        if any((out / "raw").glob("*.json")):
            raise ValueError("missing timing manifest")
        return {}, {}
    run = json.loads(target.read_text())
    if run["spec"] != spec:
        raise ValueError("code, design, hardware or FE fit changed. Use a new --out")
    digest = zoo_list.file_hash(target)
    records = {}
    for h in spec["design"]["partners"]:
        path = out / "raw" / f"{h}.json"
        if path.is_file():
            raw = json.loads(path.read_text())
            if raw["run_sha256"] != digest:
                raise ValueError(f"unmatched run for {h}")
            _verify_block(raw, run, dev, h)
            records[h] = raw
    return run, records


@torch.inference_mode()
def _benchmark(
    args: argparse.Namespace, out: Path, spec: dict, entries: dict, data: tuple
) -> dict:
    model, dev, priorities = data
    development = (priorities, dev.correct)
    run, records = _load(out, spec, development)
    design = spec["design"]
    partners = design["partners"]
    missing = [h for h in partners if h not in records]
    if not missing:
        return records
    if args.replay or (out / "policy_lock.json").exists():
        raise ValueError(f"incomplete timing run, missing {missing}")
    start = time.monotonic()
    setup = _prepare(args, design, entries, model)
    parity = setup.verify(dev)
    print(
        f"[timing] min score correlation={min(parity['spearman'].values()):.5f}, "
        f"min route overlap={min(parity['top20_overlap'].values()):.3f}",
        flush=True,
    )
    anchor = _anchor(setup, design)
    if not run:
        run = {
            "spec": spec,
            "parity": parity,
            "anchor": anchor,
            "setup_seconds": time.monotonic() - start,
        }
        budget.lock(out / "run.json", run)
    print(
        f"[timing] LF p90 {budget.p90(run['anchor']):.3f} ms, current {budget.p90(anchor):.3f} ms",
        flush=True,
    )
    for h in missing:
        print(f"[timing] {len(records) + 1}/{len(partners)} {h}", flush=True)
        start = time.monotonic()
        raw = _block(setup, entries[h], development, run)
        raw.update(
            seconds=time.monotonic() - start,
            run_sha256=zoo_list.file_hash(out / "run.json"),
            session_lf_p90_ms=budget.p90(anchor),
        )
        _verify_block(raw, run, development, h)
        budget.lock(out / "raw" / f"{h}.json", raw)
        records[h] = raw
        print(f"[timing] saved {h} in {raw['seconds']:.1f}s", flush=True)
    return {h: records[h] for h in partners}


def _run(args: argparse.Namespace, out: Path, design: dict, entries: dict) -> None:
    source = args.out_root / st.FOLDER
    dev, _ = fe.pilot._development(source)
    model, digest = _fit(source, out, args.replay)
    with np.load(out / "fit" / "frozen" / "validation.npz", allow_pickle=False) as z:
        priorities = z["priority"]
    hardware = (
        json.loads((out / "run.json").read_text())["spec"]["hardware"]
        if args.replay
        else _hardware()
    )
    modules = [
        __file__,
        budget.__file__,
        live.__file__,
        fe.__file__,
        budget.resampling.__file__,
        pilot.__file__,
        panel.__file__,
        heads.__file__,
        zoo.__file__,
        paper_api.__file__,
    ]
    spec = {
        "design": design,
        "plan": PLAN,
        "fit_sha256": digest,
        "hardware": hardware,
        "code": {Path(p).name: zoo_list.file_hash(Path(p)) for p in modules},
    }
    records = _benchmark(args, out, spec, entries, (model, dev, priorities))
    budget.report(source, out, model, records, args.smoke)


def main() -> None:
    """Run preflight, GPU calibration and audit, or a CPU replay of saved timings."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--imagenet-dir", type=Path)
    parser.add_argument(
        "--out-root", type=Path, default=Path("runs"), help="Parent of fidelity_panel"
    )
    parser.add_argument("--out", type=Path, help="Override timing destination only")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Two partners, four quotas, development only",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--check", action="store_true", help="Validate inputs, no fitting or forwards"
    )
    mode.add_argument(
        "--replay", action="store_true", help="CPU report from complete raw files"
    )
    args = parser.parse_args()
    design = _design(args.smoke)
    out = args.out or args.out_root / (
        "fidelity_timing_smoke" if args.smoke else "fidelity_timing"
    )
    if (args.out_root / st.FOLDER).resolve() in (out.resolve(), *out.resolve().parents):
        parser.error("keep timing outputs outside the panel")
    with heads.exact():
        entries = {} if args.replay else _preflight(args, design)
        if args.check:
            pilot.panel_sets(args.imagenet_dir)
            fe.pilot._development(args.out_root / st.FOLDER)
            print("[timing] check complete", flush=True)
            return
        out.mkdir(parents=True, exist_ok=True)
        # Advisory lock releases on interruption and prevents two jobs sharing one run.
        import fcntl

        with (out / ".running").open("a") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            _run(args, out, design, entries)


if __name__ == "__main__":
    main()
