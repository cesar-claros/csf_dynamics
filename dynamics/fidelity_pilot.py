"""Run the fixed ResNet-18 development pilot in the A16 environment.

    python -m dynamics.fidelity_pilot --imagenet-dir "$IMAGENET1K_DIR" --out-root "$DYN_ROOT"
    python -m dynamics.fidelity_pilot --replay --out-root "$DYN_ROOT"

Each model file is written atomically and can be reused on restart. The test
split is checked by position only. Its images never enter a DataLoader.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torchvision

from dynamics import heads, paper_api, zoo, zoo_list
from dynamics.build_class_sets import list_hash
from dynamics.fidelity import CSFS, HF, LF, PLAN, development_tables, write_report
from dynamics.scores import ALL_CSFS

FOLDER = "fidelity_pilot"
MODELS = (LF, *HF)
IMAGES = PLAN["images"]
CLASSES = IMAGES["label_count"]
PLAN_HASH = hashlib.sha256(json.dumps(PLAN, sort_keys=True).encode()).hexdigest()


@dataclass
class Cases:
    """An ordered set of images. Paths are relative to the split in saved files."""

    root: Path
    ids: list[str]
    labels: list[int]

    def dataset(self, transform: object) -> zoo.ImageFiles:
        return zoo.ImageFiles([self.root / p for p in self.ids], self.labels, transform)


def development_indices(labels: np.ndarray) -> np.ndarray:
    """Return development positions, rejecting any change to the A16 split."""
    dev = zoo.standin_indices(labels)
    test = np.setdiff1d(np.arange(len(labels)), dev)
    for name, positions in (("development", dev), ("test", test)):
        if (
            len(positions) != IMAGES[name]["n"]
            or list_hash(list(map(str, positions)))
            != IMAGES[f"{name}_positions_sha256"]
            or not np.array_equal(
                labels[positions],
                np.repeat(np.arange(CLASSES), IMAGES[name]["per_class"]),
            )
        ):
            raise ValueError(f"unexpected {name} split or class order")
    return dev


def image_sets(root: Path) -> tuple[Cases, Cases]:
    """Only reference and development images are used for the pilot."""
    train, dev, _ = panel_sets(root)
    return train, dev


def panel_sets(root: Path) -> tuple[Cases, Cases, Cases]:
    """Verify both A16 hashes and split the ordered image paths without reading pixels.

    Raises:
        ValueError: If paths, counts, class order or positions differ from A16.
    """

    def checked(split: str, key: str, n: int) -> Cases:
        paths, labels = zoo.id_files(root, split)
        ids = [p.relative_to(root / split).as_posix() for p in paths]
        if (
            len(ids) != n
            or len(set(ids)) != n
            or ids != sorted(ids)
            or list_hash(ids) != IMAGES["a16_sorted_path_sha256"][key]
            or not np.array_equal(labels, np.repeat(np.arange(CLASSES), n // CLASSES))
        ):
            raise ValueError(f"expected A16 {split} with {n} images at {root}")
        return Cases(root / split, ids, labels)

    train = checked("train", "training", IMAGES["training_reference"])
    val = checked("val", "validation", IMAGES["validation"])
    dev = development_indices(np.asarray(val.labels))

    def subset(index: np.ndarray) -> Cases:
        return Cases(
            val.root, [val.ids[i] for i in index], [val.labels[i] for i in index]
        )

    return train, subset(dev), subset(np.setdiff1d(np.arange(len(val.ids)), dev))


def roster(partners: list[dict] | None = None) -> list[dict]:
    """Check local A16 metadata, without downloading or constructing models.

    Raises:
        ValueError: If the model list, CSFs, transforms, costs or labels changed.
    """
    if (
        zoo_list.file_hash(zoo_list.PATH) != PLAN["source_sha256"]
        or torchvision.__version__.split("+")[0] != PLAN["torchvision"]
        or tuple(ALL_CSFS) != CSFS
    ):
        raise ValueError("need the original A16 list, torchvision 0.21.0 and 23 CSFs")
    entries = {e["id"]: e for e in zoo_list.load()}
    result = []
    categories = None
    for spec in [PLAN["lf"], *(PLAN["hf"] if partners is None else partners)]:
        e = entries[spec["id"]]
        weight = torchvision.models.get_model_weights(e["model"])[e["weights"]]
        t = weight.transforms()
        transform = {
            "transform": type(t).__name__,
            "resize": t.resize_size,
            "crop": t.crop_size,
            "interpolation": t.interpolation.name,
            "antialias": t.antialias,
            "mean": t.mean,
            "std": t.std,
        }
        if categories is None:
            categories = weight.meta["categories"]
        if (
            transform != PLAN["transform"]
            or len(categories) != CLASSES
            or weight.meta["categories"] != categories
            or weight.meta["_ops"] != spec["torchvision_ops"]
            or spec.get("lineage", e["lineage"]) != e["lineage"]
        ):
            raise ValueError(f"{e['id']} differs from the frozen A16 specification")
        result.append({**e, "url": weight.url})
    return result


def weight_hash(entry: dict) -> str | None:
    path = Path(torch.hub.get_dir()) / "checkpoints" / Path(entry["url"]).name
    if not path.exists():
        return None
    with path.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    if not digest.startswith(path.stem.rsplit("-", 1)[-1]):
        raise ValueError(f"weight hash mismatch at {path}")
    return digest


def check_near_ties(
    ids: list[str], prediction: np.ndarray, rows: np.ndarray, logits: np.ndarray
) -> list[dict]:
    """Verify HF test disagreements on export and replay, without using labels.

    Args:
        ids: Ordered image IDs.
        prediction: Saved float32 head-on-feature decisions.
        rows: Distinct increasing positions of disagreements.
        logits: Native, reconstructed and float64 head outputs for each position.

    Returns:
        Per-image margins between the two competing classes and numerical checks.

    Raises:
        ValueError: For invalid evidence or a discrepancy outside the row tolerance.
    """
    if (
        rows.ndim != 1
        or rows.dtype.kind not in "iu"
        or not len(rows)
        or rows[0] < 0
        or rows[-1] >= len(ids)
        or np.any(rows[1:] <= rows[:-1])
        or logits.shape != (len(rows), 3, CLASSES)
        or logits.dtype != np.float64
        or not np.isfinite(logits).all()
    ):
        raise ValueError("invalid HF near-tie evidence")
    audit = []
    for i, values in zip(rows, logits, strict=True):
        native, head, reference = values
        a, b, c = values.argmax(axis=1).tolist()
        tolerance = heads.HEAD_LIMIT * max(float(np.abs(native).max()), 1e-12)
        # Every logit must agree across all three computations. Both proposed
        # winners must also be within tolerance of the float64 maximum.
        gaps = {
            "max_abs_gap": float(np.ptp(values, axis=0).max()),
            "native_margin": float(native[a] - native[b]),
            "head_margin": float(head[b] - head[a]),
            "fp64_deficit": float(reference[c] - min(reference[a], reference[b])),
        }
        if a == b or b != prediction[i] or max(gaps.values()) > tolerance:
            raise ValueError(
                f"unresolved head discrepancy for {ids[i]} "
                f"(native {a}, head {b}, fp64 {c}, {gaps}, tolerance {tolerance:.3g})"
            )
        audit.append(
            {
                "id": ids[i],
                "native_top1": a,
                "head_top1": b,
                "fp64_top1": c,
                "tolerance": tolerance,
                **gaps,
            }
        )
    return audit


def _features(
    model: torch.nn.Module,
    head: torch.nn.Module,
    transform: object,
    cases: Cases,
    device: torch.device,
    batch: int,
    workers: int,
    w: torch.Tensor,
    b: torch.Tensor,
    *,
    reference: bool,
    test_hf: bool = False,
) -> tuple[dict, dict]:
    x = zoo.extract(
        model, head, cases.dataset(transform), device, batch, workers, amp=False
    )
    if not np.array_equal(x["labels"].numpy(), cases.labels):
        raise ValueError("extracted labels differ from image order")
    native = x.pop("output")
    logits = x["feature"] @ w.T + b
    if (
        native.shape != (len(cases.ids), CLASSES)
        or logits.shape != native.shape
        or not torch.isfinite(native).all()
        or not torch.isfinite(logits).all()
    ):
        raise ValueError("missing or nonfinite classifier outputs")
    gap = (logits - native).abs().max() / native.abs().max().clamp_min(1e-12)
    mismatches = (logits.argmax(1) != native.argmax(1)).nonzero().flatten()
    if gap > heads.HEAD_LIMIT or (len(mismatches) and not (reference or test_hf)):
        examples = [cases.ids[i] for i in mismatches[:5].tolist()]
        raise ValueError(
            f"head discrepancy (relative {gap:.3g}, "
            f"{len(mismatches)} top-1 mismatches, examples {examples})"
        )
    if test_hf and len(mismatches):
        fp64 = x["feature"][mismatches].double() @ w.double().T + b.double()
        x["tie_rows"] = mismatches
        x["tie_logits"] = torch.stack(
            (native[mismatches].double(), logits[mismatches].double(), fp64), dim=1
        )
    x["logits"] = logits
    return x, {"relative_head_gap": float(gap), "top1_mismatches": len(mismatches)}


def export_model(
    entry: dict,
    train: Cases,
    cases: Cases,
    output: Path,
    device: torch.device,
    batch: int,
    workers: int,
    *,
    split: str = "development",
    plan_hash: str = PLAN_HASH,
    freeze_hash: str | None = None,
) -> None:
    """Export one aligned prediction vector and, only for LF, all 23 scores.

    The caller supplies the same ordered evaluation cases for all weights.
    HF test disagreements require a per-image float64 check before saving.
    Failed fits, unresolved discrepancies and nonfinite scores stop the run.
    """
    if split not in ("development", "test") or (split == "test") != (
        freeze_hash is not None
    ):
        raise ValueError("a frozen policy digest is required for test only")
    began = time.monotonic()
    name = entry["id"]
    print(f"[fidelity] {name} loading", flush=True)
    model, transform = zoo.load_model(entry)
    digest = weight_hash(entry)
    if digest is None:
        raise FileNotFoundError(f"missing torchvision checkpoint for {name}")
    model.to(device).eval()
    head = zoo.head_of(model, entry)
    if head.out_features != CLASSES:
        raise ValueError(f"wrong head width for {name}")
    w, b = zoo.head_parameters(head)
    meta = {
        "model": name,
        "weights": entry["weights"],
        "weights_sha256": digest,
        "plan_sha256": plan_hash,
        "split": split,
        "amp": False,
        "forward": "float32",
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "batch_size": batch,
        "workers": workers,
        "numpy": np.__version__,
    }
    if freeze_hash is not None:
        meta["freeze_sha256"] = freeze_hash
    with heads.exact():
        meta.update(heads.arithmetic(device))
        if name == LF:
            print(f"[fidelity] {name} reference ({len(train.ids)} images)", flush=True)
            fit, meta["reference_checks"] = _features(
                model,
                head,
                transform,
                train,
                device,
                batch,
                workers,
                w,
                b,
                reference=True,
            )
        print(f"[fidelity] {name} {split} ({len(cases.ids)} images)", flush=True)
        data, meta[f"{split}_checks"] = _features(
            model,
            head,
            transform,
            cases,
            device,
            batch,
            workers,
            w,
            b,
            reference=False,
            test_hf=split == "test" and name != LF,
        )
    model.cpu()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    arrays = {
        "ids": np.asarray(cases.ids),
        "labels": np.asarray(cases.labels, dtype=np.int16),
        "prediction": data["logits"].argmax(1).numpy().astype(np.int16),
    }
    if "tie_rows" in data:
        arrays["tie_rows"] = data["tie_rows"].numpy()
        arrays["tie_logits"] = data["tie_logits"].numpy()
        meta["test_checks"]["near_ties"] = check_near_ties(
            cases.ids, arrays["prediction"], arrays["tie_rows"], arrays["tie_logits"]
        )
    if name == LF:
        values, errors, seconds = zoo.timed_scores(
            fit, w, b, data["feature"], data["logits"], CLASSES, device, "float64", name
        )
        if errors or set(values) != set(CSFS):
            raise RuntimeError(f"failed or missing CSFs {errors}, got {list(values)}")
        matrix = np.column_stack([values[s] for s in CSFS])
        if matrix.shape != (len(cases.ids), len(CSFS)) or not np.isfinite(matrix).all():
            raise ValueError("invalid LF score matrix")
        arrays.update(scores=matrix, csfs=np.asarray(CSFS))
        meta.update(score_precision="float64", seconds_by_score=seconds)
    meta["seconds"] = round(time.monotonic() - began, 2)
    meta[f"{split}_accuracy"] = float(np.mean(arrays["prediction"] == arrays["labels"]))
    partial = output.with_suffix(".partial.npz")
    np.savez_compressed(partial, metadata=json.dumps(meta, allow_nan=False), **arrays)
    partial.replace(output)
    print(f"[fidelity] {name} saved in {meta['seconds']}s", flush=True)


def replay(out: Path, dev: Cases | None = None) -> None:
    """Validate all exports in a pilot directory and write the development tables.

    Args:
        out: Directory containing the three model NPZ files.
        dev: Optional source case list for an additional path and label check.

    Raises:
        ValueError: For stale, misaligned, incomplete or invalid inputs.
    """
    n = IMAGES["development"]["n"]
    expected = np.repeat(np.arange(CLASSES), IMAGES["development"]["per_class"])
    ids = None if dev is None else np.asarray(dev.ids)
    metadata = {}
    correct = []
    for name in MODELS:
        path = out / f"{name}.npz"
        with np.load(path, allow_pickle=False) as data:
            meta = json.loads(data["metadata"].item())
            if (
                meta["plan_sha256"] != PLAN_HASH
                or meta["model"] != name
                or meta["split"] != "development"
                or meta["amp"]
                or meta["forward"] != "float32"
                or meta["tf32_matmul"]
                or meta["tf32_convolution"]
                or meta["development_checks"]["top1_mismatches"]
            ):
                raise ValueError(f"unexpected model or extraction settings in {path}")
            if ids is None:
                ids = data["ids"]
            pred = data["prediction"]
            if (
                ids.shape != (n,)
                or not np.array_equal(np.unique(ids), ids)
                or not np.array_equal(data["ids"], ids)
                or not np.array_equal(data["labels"], expected)
                or pred.shape != (n,)
                or pred.dtype.kind not in "iu"
                or np.any((pred < 0) | (pred >= CLASSES))
            ):
                raise ValueError(
                    f"invalid or misaligned image IDs, labels or predictions in {path}"
                )
            correct.append(pred == expected)
            if name == LF:
                scores = data["scores"]
                if (
                    not np.array_equal(data["csfs"], CSFS)
                    or scores.dtype != np.float64
                    or meta["score_precision"] != "float64"
                ):
                    raise ValueError("unexpected LF scores or precision")
            metadata[name] = {**meta, "file_sha256": zoo_list.file_hash(path)}
    tables = development_tables(scores, correct[0], np.column_stack(correct[1:]))
    write_report(out, tables)
    manifest = {
        "plan": PLAN,
        "plan_sha256": PLAN_HASH,
        "models": metadata,
        "rows": {name: len(rows) for name, rows in tables.items()},
    }
    (out / "manifest.json").write_text(
        json.dumps(manifest, indent=2, allow_nan=False) + "\n"
    )
    print(
        f"[pilot] complete {manifest['rows']}\n[pilot] {out / 'summary.md'}", flush=True
    )


def main() -> None:
    """Check the A16 inputs, run on one GPU, or replay existing exports on CPU."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--check",
        action="store_true",
        help="verify inputs without inference or downloads",
    )
    mode.add_argument(
        "--replay", action="store_true", help="use saved development NPZs only"
    )
    parser.add_argument("--imagenet-dir", type=Path, help="A16 root with train and val")
    parser.add_argument("--out-root", type=Path, help=f"parent of {FOLDER}/")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if not args.check and args.out_root is None:
        parser.error("--out-root is required for extraction or replay")
    if args.replay:
        replay(args.out_root / FOLDER)
        return
    if args.imagenet_dir is None or args.workers < 0 or args.batch_size < 1:
        parser.error(
            "supply --imagenet-dir, nonnegative workers and a positive batch size"
        )
    entries = roster()
    paper_api.install()
    import src.csfs  # noqa: F401

    train, dev = image_sets(args.imagenet_dir)
    print(
        f"[pilot] verified {len(train.ids)} reference and {len(dev.ids)} development "
        f"images, {len(CSFS)} CSFs, CUDA available={torch.cuda.is_available()}",
        flush=True,
    )
    for entry in entries:
        cached = weight_hash(entry)
        print(
            f"[pilot] {entry['id']} {cached or 'not cached, run needs download'}",
            flush=True,
        )
    if args.check:
        return
    if not torch.cuda.is_available():
        parser.error("launch extraction on a CUDA node")
    out = args.out_root / FOLDER
    out.mkdir(parents=True, exist_ok=True)
    for entry in entries:
        output = out / f"{entry['id']}.npz"
        if output.exists():
            print(f"[pilot] reusing {output}", flush=True)
        else:
            export_model(
                entry,
                train,
                dev,
                output,
                torch.device("cuda"),
                args.batch_size,
                args.workers,
            )
    replay(out, dev)


if __name__ == "__main__":
    main()
