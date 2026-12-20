"""Run the fixed ResNet-18 study on all 30 prespecified A16 partners.

    python -m dynamics.fidelity_panel --imagenet-dir "$IMAGENET1K_DIR" --out-root "$DYN_ROOT"
    python -m dynamics.fidelity_panel --stage replay --out-root "$DYN_ROOT"

One writer per results directory. No test model runs before the development
policies are saved. CPU replay validates the same freeze without modifying it.
"""

from __future__ import annotations

import argparse
import json
import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from dynamics import fidelity as f
from dynamics import fidelity_pilot as pilot
from dynamics import fidelity_study as study
from dynamics import heads, paper_api, zoo_list
from dynamics.build_class_sets import list_hash


@dataclass
class Export:
    """One aligned prediction vector, metadata and optional LF scores."""

    record: dict
    correct: np.ndarray
    scores: np.ndarray | None


def _read(
    path: Path,
    entry: dict,
    cases: pilot.Cases,
    split: str,
    freeze_hash: str | None,
    expected_weight: str | None,
) -> Export:
    name = entry["id"]
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(data["metadata"].item())
        checks = meta[f"{split}_checks"]
        reused = meta["plan_sha256"] == pilot.PLAN_HASH
        prefix = Path(entry["url"]).stem.rsplit("-", 1)[-1]
        if (
            meta["model"] != name
            or meta["split"] != split
            or meta.get("freeze_sha256") != freeze_hash
            or (reused and (name not in pilot.MODELS or split != "development"))
            or (not reused and meta["plan_sha256"] != study.PANEL_HASH)
            or meta["weights"] != entry["weights"]
            or not meta["weights_sha256"].startswith(prefix)
            or (
                expected_weight is not None
                and meta["weights_sha256"] != expected_weight
            )
            or meta["torchvision"].split("+")[0] != f.PLAN["torchvision"]
            or meta["amp"]
            or meta["forward"] != "float32"
            or meta["tf32_matmul"]
            or meta["tf32_convolution"]
            or not 0 <= checks["relative_head_gap"] <= heads.HEAD_LIMIT
        ):
            raise ValueError(
                f"incompatible model, split, freeze or arithmetic in {path}"
            )
        pred = data["prediction"]
        n = len(cases.ids)
        if (
            not np.array_equal(data["ids"], cases.ids)
            or not np.array_equal(data["labels"], cases.labels)
            or pred.shape != (n,)
            or pred.dtype.kind not in "iu"
            or np.any((pred < 0) | (pred >= pilot.CLASSES))
        ):
            raise ValueError(f"misaligned IDs, labels or predictions in {path}")
        evidence = {"tie_rows", "tie_logits"}
        if (
            checks["top1_mismatches"]
            or "near_ties" in checks
            or evidence.intersection(data.files)
        ):
            if split != "test" or name == f.LF or not evidence.issubset(data.files):
                raise ValueError(
                    f"unexpected or undocumented head discrepancy in {path}"
                )
            audit = pilot.check_near_ties(
                cases.ids, pred, data["tie_rows"], data["tie_logits"]
            )
            if len(audit) != checks["top1_mismatches"] or audit != checks.get(
                "near_ties"
            ):
                raise ValueError(f"inconsistent HF near-tie audit in {path}")
        correct = pred == np.asarray(cases.labels)
        if not np.isclose(
            meta[f"{split}_accuracy"], correct.mean(), atol=1e-12, rtol=0
        ):
            raise ValueError(f"stored accuracy mismatch in {path}")
        scores = None
        if name == f.LF:
            scores = data["scores"]
            if (
                meta["score_precision"] != "float64"
                or not np.array_equal(data["csfs"], f.CSFS)
                or scores.shape != (n, len(f.CSFS))
                or scores.dtype != np.float64
                or not np.isfinite(scores).all()
                or not 0
                <= meta["reference_checks"]["relative_head_gap"]
                <= heads.HEAD_LIMIT
            ):
                raise ValueError(f"invalid LF confidence matrix or reference in {path}")
    return Export({**meta, "file_sha256": zoo_list.file_hash(path)}, correct, scores)


def pilot_sources(
    folder: Path, entries: list[dict], dev: pilot.Cases, weights: dict[str, str | None]
) -> dict[str, Path]:
    """Return verified pilot NPZs, without relying on the pilot's fitted choices.

    Missing files can be regenerated. Reject present but inconsistent exports.
    """
    paths = {name: folder / f"{name}.npz" for name in pilot.MODELS}
    available = {name: path for name, path in paths.items() if path.is_file()}
    if not available:
        return {}
    manifest = json.loads((folder / "manifest.json").read_text())
    if manifest["plan"] != f.PLAN or manifest["plan_sha256"] != pilot.PLAN_HASH:
        raise ValueError("pilot manifest does not match the original pilot plan")
    by_id = {e["id"]: e for e in entries}
    for name, path in available.items():
        model = _read(path, by_id[name], dev, "development", None, weights[name])
        if (
            model.record != manifest["models"][name]
            or model.record["plan_sha256"] != pilot.PLAN_HASH
        ):
            raise ValueError(f"pilot manifest mismatch for {name}")
    return available


def _save_json(path: Path, record: dict) -> None:
    partial = path.with_suffix(".partial.json")
    partial.write_text(
        json.dumps(record, sort_keys=True, indent=1, allow_nan=False) + "\n"
    )
    partial.replace(path)


def freeze(
    root: Path, records: dict, results: study.Results, create: bool
) -> tuple[list[dict], str]:
    """Bind decisions to the exact development files before any test prediction.

    On resume, reproduce the decisions and require equality instead of updating
    a prior freeze. A lost freeze cannot be recreated over test predictions.
    """
    target = root / "choices.json"
    lock = {
        "panel_sha256": study.PANEL_HASH,
        "development_sha256": {h: meta["file_sha256"] for h, meta in records.items()},
        "score_order": list(f.CSFS),
        "policies": results.policies,
    }
    if not target.exists():
        if not create or any((root / "test").glob("*.npz")):
            raise ValueError(
                "missing choices.json, restore the original freeze or use a fresh root"
            )
        _save_json(target, lock)
    saved = json.loads(target.read_text())
    if saved != lock:
        raise ValueError(
            "frozen choices or development files changed, use a fresh output root"
        )
    return saved["policies"], zoo_list.file_hash(target)


def _collect(
    folder: Path,
    entries: list[dict],
    split: str,
    cases: pilot.Cases,
    train: pilot.Cases | None,
    sources: dict[str, Path],
    weights: dict[str, str | None],
    freeze_hash: str | None,
    batch: int,
    workers: int,
) -> tuple[study.Sample, dict]:
    folder.mkdir(parents=True, exist_ok=True)
    records = {}
    correct = []
    scores = None
    for i, entry in enumerate(entries, 1):
        name = entry["id"]
        path = folder / f"{name}.npz"
        if path.exists():
            action = "resume"
        elif name in sources:
            action = "pilot"
            partial = path.with_suffix(".partial.npz")
            shutil.copyfile(sources[name], partial)
            if zoo_list.file_hash(partial) != zoo_list.file_hash(sources[name]):
                raise ValueError(f"copy failed for {name}")
            partial.replace(path)
        else:
            if train is None:
                raise FileNotFoundError(
                    f"missing {path}, cannot replay or change the frozen development set"
                )
            if not torch.cuda.is_available():
                raise RuntimeError("use a CUDA allocation for extraction")
            action = "new"
            pilot.export_model(
                entry,
                train,
                cases,
                path,
                torch.device("cuda"),
                batch,
                workers,
                split=split,
                plan_hash=study.PANEL_HASH,
                freeze_hash=freeze_hash,
            )
        export = _read(path, entry, cases, split, freeze_hash, weights[name])
        for tie in export.record[f"{split}_checks"].get("near_ties", []):
            print(
                f"[panel] {name} verified HF near tie, kept float32 head prediction "
                f"{tie}",
                flush=True,
            )
        records[name] = export.record
        correct.append(export.correct)
        if name == f.LF:
            scores = export.scores
        print(f"[panel] {split} {i}/{len(entries)} {name} {action}", flush=True)
    if tuple(records) != study.MODELS or scores is None:
        raise ValueError("incomplete or reordered roster")
    return study.Sample(
        scores, np.asarray(cases.labels), np.column_stack(correct)
    ), records


def _saved_cases(root: Path, split: str) -> pilot.Cases:
    with np.load(root / split / f"{f.LF}.npz", allow_pickle=False) as data:
        ids, labels = data["ids"], data["labels"]
    expected = np.repeat(np.arange(pilot.CLASSES), pilot.IMAGES[split]["per_class"])
    if (
        not np.array_equal(labels, expected)
        or ids.shape != expected.shape
        or not np.array_equal(np.unique(ids), ids)
    ):
        raise ValueError(f"invalid archived {split} cases")
    return pilot.Cases(Path(), ids.tolist(), labels.tolist())


def _check_partition(dev: pilot.Cases, test: pilot.Cases) -> None:
    ids = sorted(dev.ids + test.ids)
    if (
        len(set(ids)) != pilot.IMAGES["validation"]
        or list_hash(ids) != pilot.IMAGES["a16_sorted_path_sha256"]["validation"]
    ):
        raise ValueError("development and test must partition the A16 validation list")
    labels = np.repeat(np.arange(pilot.CLASSES), len(ids) // pilot.CLASSES)
    idx = pilot.development_indices(labels)
    if [ids[i] for i in idx] != dev.ids:
        raise ValueError("wrong development positions")


def _accuracy_check(
    entries: list[dict], dev: study.Sample, test: study.Sample, test_files: dict
) -> list[dict]:
    counts = dev.correct.sum(axis=0) + test.correct.sum(axis=0)
    audit = []
    for entry, hits in zip(entries, counts, strict=True):
        observed = 100 * int(hits) / (len(dev.labels) + len(test.labels))
        gap = observed - entry["acc1"]
        flag = abs(gap) > 0.3 + 1e-12
        audit.append(
            {
                "model": entry["id"],
                "top1_pct": observed,
                "published_pct": entry["acc1"],
                "difference_pp": gap,
                "flag": flag,
                "test_head_near_ties": test_files[entry["id"]]["test_checks"][
                    "top1_mismatches"
                ],
            }
        )
        if flag:
            print(
                f"[panel] WARNING {entry['id']} differs from published by {gap:+.3f} pp"
            )
    return audit


def run(
    root: Path,
    imagenet: Path | None,
    pilot_dir: Path,
    stage: str,
    batch: int,
    workers: int,
    check: bool = False,
) -> None:
    """Run one or both stages, or verify and replay the archived panel on CPU.

    Args:
        root: Study folder under the selected output root.
        imagenet: Extracted A16 images, unnecessary for archived replay.
        pilot_dir: The original pilot directory, read only.
        stage: all, development, test or replay.
        batch: Forward pass batch size.
        workers: Data loader workers.
        check: Inspect metadata, cache and development sources only.
    """
    if pilot.PLAN_HASH != study.PANEL["pilot_plan_sha256"]:
        raise ValueError("the shared pilot configuration changed")
    entries = pilot.roster(study.PANEL["hf"])
    if tuple(e["id"] for e in entries) != study.MODELS:
        raise ValueError("unexpected panel entries")
    replay = stage == "replay"
    locked = (root / "choices.json").exists()
    if not check and stage in ("test", "replay") and not locked:
        raise ValueError("run development first to create choices.json")
    sources: dict[str, Path] = {}
    weights: dict[str, str | None]
    train = None
    if replay:
        weights = {name: None for name in study.MODELS}
        dev = _saved_cases(root, "development")
    else:
        if imagenet is None:
            raise ValueError("A16 images are required for extraction")
        paper_api.install()
        import src.csfs  # noqa: F401

        train, dev, test = pilot.panel_sets(imagenet)
        weights = {e["id"]: pilot.weight_hash(e) for e in entries}
        missing = [k for k, v in weights.items() if v is None]
        if not locked:
            sources = pilot_sources(pilot_dir, entries, dev, weights)
        print(
            f"[panel] {len(entries)} weights, {len(f.CSFS)} scores, "
            f"{len(dev.ids)} development, {len(test.ids)} test, "
            f"CUDA available={torch.cuda.is_available()}",
            flush=True,
        )
        if missing:
            print(f"[panel] uncached weights require download: {', '.join(missing)}")
        else:
            print("[panel] all checkpoints cached and verified", flush=True)
        print(
            "[panel] verifying prior freeze"
            if locked
            else f"[panel] verified pilot exports: {', '.join(sources) or 'none'}",
            flush=True,
        )
        if check and not locked:
            return
    development, dev_files = _collect(
        root / "development",
        entries,
        "development",
        dev,
        None if locked else train,
        sources,
        weights,
        None,
        batch,
        workers,
    )
    fitted = study.evaluate(development)
    policies, digest = freeze(
        root, dev_files, fitted, create=not check and stage in ("all", "development")
    )
    if check:
        print(f"[panel] verified prior choices sha256 {digest}", flush=True)
        return
    study.write_tables(root / "development", fitted)
    _save_json(
        root / "development" / "manifest.json",
        {
            "models": dev_files,
            "choices_sha256": digest,
            "panel": study.PANEL,
            "plan": f.PLAN,
        },
    )
    print(
        f"[panel] frozen {len(policies)} decisions, choices sha256 {digest}", flush=True
    )
    if stage == "development":
        return

    if replay:
        test = _saved_cases(root, "test")
    _check_partition(dev, test)
    expected = {k: v["weights_sha256"] for k, v in dev_files.items()}
    for name, weight in weights.items():
        if weight is not None and expected[name] != weight:
            raise ValueError(f"checkpoint changed between splits for {name}")
    heldout, test_files = _collect(
        root / "test",
        entries,
        "test",
        test,
        train,
        {},
        expected,
        digest,
        batch,
        workers,
    )
    manifest = root / "test" / "manifest.json"
    record = {"models": test_files, "choices_sha256": digest}
    if manifest.exists() and json.loads(manifest.read_text()) != record:
        raise ValueError("test files differ from the recorded panel")
    if zoo_list.file_hash(root / "choices.json") != digest:
        raise ValueError("choices changed during extraction")
    _save_json(manifest, record)
    audit = _accuracy_check(entries, development, heldout, test_files)
    study.write_csv(root / "accuracy_check.csv", audit)
    results = study.evaluate(heldout, policies)
    study.write_tables(root / "test", results)
    from dynamics.analyze_fidelity_panel import report

    report(root, heldout, results, audit)
    print(f"[panel] complete {root / 'summary.md'}", flush=True)


def main() -> None:
    """Launch the experiment from a CSF Dynamics checkout."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--stage", choices=["all", "development", "test", "replay"], default="all"
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="validate A16 inputs without inference or downloads",
    )
    parser.add_argument(
        "--out-root", type=Path, required=True, help="parent of fidelity_panel/"
    )
    parser.add_argument(
        "--pilot-dir", type=Path, help="default: <out-root>/fidelity_pilot"
    )
    parser.add_argument("--imagenet-dir", type=Path)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.stage == "replay" and args.check:
        parser.error(
            "--check inspects extraction inputs, use it without --stage replay"
        )
    if args.stage != "replay" and args.imagenet_dir is None:
        parser.error("--imagenet-dir is required except with --stage replay")
    if args.workers < 0 or args.batch_size < 1:
        parser.error("use nonnegative workers and a positive batch size")
    run(
        args.out_root / study.FOLDER,
        args.imagenet_dir,
        args.pilot_dir or args.out_root / pilot.FOLDER,
        args.stage,
        args.batch_size,
        args.workers,
        args.check,
    )


if __name__ == "__main__":
    main()
