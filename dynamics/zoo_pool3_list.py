"""Amendment A18, part 2: the list of the models of the third pool.

    python -m dynamics.zoo_pool3_list draw --results-file results-imagenet.csv
    python -m dynamics.zoo_pool3_list freeze --results-file results-imagenet.csv

Needs the libraries of `dynamics.zoo_pool3.VERSIONS` and the results file of timm
1.0.31. `draw` prints the models and writes nothing. `freeze` writes
`dynamics/frozen/a18_models.json` once. No weight is downloaded: each network is
made with random weights for the head check.

Three sources. Source T: the timm modules of `zoo_pool3_tags.TIMM_LINEAGES`,
which have eligible weights and no model in the list of amendment A17. Tier X1:
the repositories of the Hugging Face hub in `zoo_pool3_tags.HUB`. Tier X2: the
OpenMMLab families of `zoo_pool3_tags.MM_LINEAGES`.

A weight is eligible as in amendment A17 (ImageNet-1k only, supervised from a
random start, no distillation, 1,000 classes, at most 384 px, a published
accuracy), with three changes: a head that is equal to one linear layer is
accepted (`dynamics.heads`), the preprocessing is the one of the published
accuracy, and each library has its own loader. Each lineage takes two weights in
the order of a seeded permutation, with different architecture names.

Protocol: ../documentation/third_pool_frozen_rule_amendment_2026-11-27.md
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from unittest import mock

import torch

from dynamics import heads, zoo_pool3
from dynamics import zoo_pool3_tags as tags
from dynamics import zoo_timm_list as zl

HERE = Path(__file__).resolve().parent
PATH = HERE / "frozen" / "a18_models.json"
SEED = 18
PER_LINEAGE = 2
MAX_SIZE = 384
N_CLASSES = 1000
SOURCES = ("T", "X1", "X2")
#: A crop fraction of the results file of timm has three decimals.
CROP_ROUNDING = 0.0006
#: The interpolation codes of the image library in a hub configuration.
RESAMPLE = {2: "bilinear", 3: "bicubic"}
#: The mean and the standard deviation of ImageNet, the default of the hub.
DEFAULT_MEAN, DEFAULT_STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
MM_INDEX = "the model index of mmpretrain " + zoo_pool3.VERSIONS["mmpretrain"]


def timm_candidates(results: dict[tuple[str, int], dict]) -> list[dict]:
    """Every weight of source T that the metadata of timm makes eligible."""
    import timm
    from timm.data import resolve_data_config
    from timm.models import get_pretrained_cfg, model_entrypoint

    zoo_pool3.require("timm")
    rows = []
    for name in sorted(timm.list_pretrained()):
        architecture, tag = name.split(".", 1)
        module = model_entrypoint(architecture).__module__.rsplit(".", 1)[-1]
        if (module not in tags.TIMM_LINEAGES or not zl.tag_eligible(tag)
                or any(mark in architecture for mark in tags.NAME_MARKS)):
            continue
        config = get_pretrained_cfg(name).to_dict()
        if config.get("num_classes") != N_CLASSES:
            continue
        data = resolve_data_config(pretrained_cfg=config, use_test_size=True)
        _, height, width = data["input_size"]
        row = results.get((name, height))
        if row is not None:
            crop = float(row["crop_pct"])
            if abs(crop - data["crop_pct"]) < CROP_ROUNDING:
                crop = data["crop_pct"]
            size, mode = int(row["img_size"]), row["interpolation"]
            accuracy, source, basis = float(row["top1"]), zl.RESULTS_URL, "results row"
        else:
            fact = tags.ROWS.get(name, {})
            size, crop, mode = height, data["crop_pct"], data["interpolation"]
            accuracy, source = fact.get("published_top1"), fact.get(
                "published_top1_source")
            basis = "weight configuration"
        if height != width or size > MAX_SIZE:
            continue
        rows.append({
            "id": name, "library": "timm", "source": "T", "model": name,
            "architecture": architecture, "family": module,
            "lineage": tags.TIMM_LINEAGES[module], "acc1": accuracy,
            "acc1_source": source, "crop_size": [size],
            "preprocessing": {"kind": "timm", "input_size": size, "crop_pct": crop,
                              "interpolation": mode, "basis": basis},
            "mean": list(data["mean"]), "std": list(data["std"])})
    return rows


def hub_steps(family: str, processor: dict) -> tuple[list[list], int]:
    """The preprocessing steps of an image processor of the hub, and the size of
    the image that the network takes.

    Raises:
        ValueError: If the processor is not one that this function knows.
    """
    kind = processor.get("image_processor_type") or processor.get(
        "feature_extractor_type", "")
    mode = RESAMPLE[processor.get("resample", 3)]
    size = processor.get("size")
    if "ConvNext" in kind:
        side = size["shortest_edge"] if isinstance(size, dict) else int(size)
        crop = processor.get("crop_pct", 224 / 256)
        if side < 384:
            return [["resize_short", int(side / crop), mode],
                    ["center_crop", side]], side
        return [["resize", [side, side], mode]], side
    if "Perceiver" in kind:
        side = size["height"] if isinstance(size, dict) else int(size)
        crop = processor.get("crop_size", 256)
        crop = crop["height"] if isinstance(crop, dict) else int(crop)
        return [["crop_share", side / crop], ["resize", [side, side], mode]], side
    raise ValueError(f"no preprocessing rule for the processor {kind!r} of {family}")


def hub_candidates() -> list[dict]:
    """Every repository of tier X1 with its facts from the hub."""
    rows = []
    for repository, (lineage, architecture, kind, config_kind, keyword) in sorted(
            tags.HUB.items()):
        name = repository.split("/", 1)[1]
        fact, hub = tags.ROWS.get(name, {}), tags.HUB_FACTS.get(repository)
        if hub is None or lineage in tags.NOT_TAKEN:
            continue
        processor = hub["preprocessor"]
        steps, size = (hub["steps"], hub["size"]) if "steps" in hub else hub_steps(
            lineage, processor)
        if size > MAX_SIZE:
            continue
        rows.append({
            "id": name, "library": "transformers", "source": "X1",
            "model": repository, "revision": hub["revision"],
            "weight_format": hub["weight_format"], "class": kind,
            "config_class": config_kind, "config": hub["config"], "keyword": keyword,
            "architecture": architecture, "family": lineage, "lineage": lineage,
            "acc1": fact.get("published_top1"),
            "acc1_source": fact.get("published_top1_source"), "crop_size": [size],
            "preprocessing": {"kind": "steps", "steps": steps,
                              "basis": hub.get("basis", "image processor of the "
                                               "repository")},
            "mean": list(processor.get("image_mean", DEFAULT_MEAN)),
            "std": list(processor.get("image_std", DEFAULT_STD))})
    return rows


def mm_steps(pipeline: list[dict]) -> tuple[list[list], int]:
    """The preprocessing steps of a test pipeline of mmpretrain, and the size of
    the image that the network takes.

    Raises:
        ValueError: If the pipeline has a step that this function does not know.
    """
    steps: list[list] = []
    size = 0
    for step in pipeline:
        kind = step["type"]
        if kind in ("LoadImageFromFile", "PackInputs"):
            continue
        if kind in ("ResizeEdge", "Resize") and step.get("backend") != "pillow":
            raise ValueError(f"the step {kind} does not use the pillow backend")
        if kind == "ResizeEdge" and step.get("edge", "short") == "short":
            steps.append(["resize_short", int(step["scale"]),
                          step.get("interpolation", "bilinear")])
        elif kind == "Resize" and not step.get("keep_ratio", False):
            scale = step["scale"]
            width, height = (scale, scale) if isinstance(scale, int) else scale
            size = int(height)
            steps.append(["resize", [int(height), int(width)],
                          step.get("interpolation", "bilinear")])
        elif kind == "CenterCrop":
            size = int(step["crop_size"])
            steps.append(["center_crop", size])
        else:
            raise ValueError(f"no preprocessing rule for the step {dict(step)}")
    return steps, size


def mm_candidates() -> list[dict]:
    """Every weight of tier X2 that the model index of mmpretrain makes eligible."""
    from mmengine.config import Config
    from mmpretrain import list_models
    from mmpretrain.apis import ModelHub

    zoo_pool3.require("mmpretrain")
    rows = []
    with mock.patch.object(Config, "_is_lazy_import",
                           staticmethod(lambda filename: False)):
        for name in sorted(list_models()):
            prefix = name.split("-", 1)[0]
            if prefix not in tags.MM_LINEAGES or "in1k" not in name or any(
                    mark in name for mark in tags.MM_MARKS):
                continue
            meta = ModelHub.get(name)
            data = getattr(meta.metadata, "training_data", None)
            if data not in (None, "ImageNet-1k", ["ImageNet-1k"]):
                continue
            accuracy = next((result.metrics.get("Top 1 Accuracy")
                             for result in meta.results or []
                             if result.dataset == "ImageNet-1k"), None)
            config = meta.config
            processor = config.get("data_preprocessor") or config.model.get(
                "data_preprocessor")
            steps, size = mm_steps([dict(step) for step in
                                    config.test_dataloader.dataset.pipeline])
            if size > MAX_SIZE or not processor.get("to_rgb", False):
                continue
            rows.append({
                "id": name, "library": "mmpretrain", "source": "X2", "model": name,
                "weights": meta.weights, "architecture": name.split("_", 1)[0],
                "family": prefix, "lineage": tags.MM_LINEAGES[prefix],
                "acc1": accuracy, "acc1_source": MM_INDEX, "crop_size": [size],
                "preprocessing": {"kind": "steps", "steps": steps,
                                  "basis": "test pipeline of the packaged "
                                           "configuration"},
                "mean": [value / 255 for value in processor["mean"]],
                "std": [value / 255 for value in processor["std"]]})
    return rows


def candidates(results: dict[tuple[str, int], dict]) -> list[dict]:
    return [*timm_candidates(results), *hub_candidates(), *mm_candidates()]


def head_spec(model: torch.nn.Module, family: str) -> dict:
    """The head of a network: every layer with one output for each class that is
    a linear layer or a 1 by 1 convolution. Several layers combine by the rule of
    the family.

    Raises:
        ValueError: If no layer is found, or if several are found for a family
            with no rule.
    """
    names = [name for name, module in model.named_modules()
             if isinstance(module, (torch.nn.Linear, torch.nn.Conv2d))
             and heads.outputs(module) == N_CLASSES]
    if not names:
        raise ValueError("the network has no layer with one output for each class")
    if len(names) == 1:
        return {"layers": names, "combine": "one"}
    if family not in tags.COMBINE:
        raise ValueError(f"{len(names)} layers have one output for each class, and "
                         "the family has no rule to combine them")
    return {"layers": names, **tags.COMBINE[family]}


def examine(row: dict) -> tuple[str, dict]:
    """The checks of one weight with random weights (no download).

    Returns:
        The reason that removes the weight (an empty text if it stays), and the
        facts that the network gives: the head, the size of its feature, the
        type by the code test, and the number of parameters.
    """
    if row["acc1"] is None:
        return "no published accuracy for the weight", {}
    reason = tags.not_eligible(row["id"])
    if reason:
        return reason, {}
    torch.manual_seed(0)
    try:
        model = zoo_pool3.network(row, pretrained=False)
        spec = head_spec(model, row["family"])
    except Exception as error:  # noqa: BLE001 - a network that cannot be made
        return f"the network cannot be made: {type(error).__name__}: {error}", {}
    kind = zl.arch_type_of(model)
    heads.randomize(model, spec)
    reason = heads.problem(model, spec, row["crop_size"][0], N_CLASSES)
    if reason:
        return reason, {}
    head = heads.from_spec(model, spec)
    return "", {"head": spec, "feature_dim": head.in_features,
                "head_layers": [type(layer).__name__ for layer in head.layers],
                "arch_type_code_test": kind,
                "params_m": round(sum(p.numel() for p in model.parameters()) / 1e6, 2)}


def draw(rows: list[dict], check: Callable[[dict], tuple[str, dict]] = examine,
         per_lineage: int = PER_LINEAGE, seed: int = SEED
         ) -> tuple[list[dict], list[dict]]:
    """The models of the pool, and the weights that a check removed.

    Returns:
        The chosen entries (by source, then by lineage name, each lineage in its
        walk order), and one row for each weight that was looked at and removed.
    """
    by_id = {row["id"]: row for row in rows}
    chosen: list[dict] = []
    removed: list[dict] = []
    for source in SOURCES:
        part = [row for row in rows if row["source"] == source]
        for lineage in sorted({row["lineage"] for row in part}):
            names = [row["id"] for row in part if row["lineage"] == lineage]
            taken: list[str] = []
            for position, name in enumerate(zl.walk_order(names, lineage, seed)):
                row = by_id[name]
                if row["architecture"] in {by_id[t]["architecture"] for t in taken}:
                    continue
                reason, facts = check(row)
                if reason:
                    removed.append({"id": name, "source": source,
                                    "lineage": lineage, "reason": reason})
                    continue
                taken.append(name)
                chosen.append({**row, **facts, "order": position,
                               **({"batch_size": tags.BATCH[lineage]}
                                  if lineage in tags.BATCH else {})})
                if len(taken) == per_lineage:
                    break
    return chosen, removed


def with_tags(chosen: list[dict]) -> list[dict]:
    """The entries with `arch_type`, `recipe_tag`, and the source of each."""
    out = []
    for entry in chosen:
        fixed = tags.TYPE_FIXES.get(entry["lineage"])
        recipe, fields, source, evidence = tags.recipe(entry["id"])
        out.append({**entry,
                    "arch_type": fixed[0] if fixed else entry["arch_type_code_test"],
                    "arch_type_note": fixed[1] if fixed else "",
                    "recipe_tag": recipe, "recipe_fields": fields,
                    "recipe_source": source, "recipe_evidence": evidence})
    return out


def pilot_of(models: list[dict]) -> list[str]:
    """The models of the pilot, each the first of its kind in the order of the
    list: source T with one linear layer as the head, source T with a head of
    another form, and one model of each other library."""
    def plain(entry: dict) -> bool:
        return entry["head_layers"] == ["Linear"]

    kinds = (lambda e: e["source"] == "T" and plain(e),
             lambda e: e["source"] == "T" and not plain(e),
             lambda e: e["source"] == "X1", lambda e: e["source"] == "X2")
    return [found["id"] for kind in kinds
            if (found := next((entry for entry in models if kind(entry)), None))]


def table(results_file: Path) -> dict:
    """The content of the frozen file."""
    chosen, removed = draw(candidates(zl.read_results(results_file)))
    models = with_tags(chosen)
    return {"amendment": "A18", "versions": zoo_pool3.VERSIONS,
            "results_file": zl.RESULTS_URL, "results_sha256": zl.RESULTS_SHA256,
            "seed": SEED, "per_lineage": PER_LINEAGE, "pilot": pilot_of(models),
            "models": models, "removed": removed, "not_taken": tags.NOT_TAKEN}


def load(path: Path | str = PATH) -> list[dict]:
    return json.loads(Path(path).read_text())["models"]


def pilot(path: Path | str = PATH) -> list[str]:
    return json.loads(Path(path).read_text())["pilot"]


def file_hash(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("step", choices=("draw", "freeze"))
    parser.add_argument("--results-file", required=True,
                        help="results/results-imagenet.csv of timm " + zl.TIMM)
    args = parser.parse_args()
    if args.step == "freeze":
        if PATH.exists():
            raise SystemExit(f"{PATH.name} exists: the list is made once "
                             f"(sha256 {file_hash(PATH)})")
        content = table(Path(args.results_file))
        PATH.write_text(json.dumps(content, indent=1) + "\n")
        print(f"wrote {PATH.name}, sha256 {file_hash(PATH)}; "
              f"{len(content['models'])} models")
        return
    rows = candidates(zl.read_results(Path(args.results_file)))
    chosen, removed = draw(rows)
    lineages = {entry["lineage"] for entry in chosen}
    print(f"{len(rows)} eligible weights by the metadata; {len(chosen)} chosen in "
          f"{len(lineages)} lineages; {len(removed)} removed by a check")
    for entry in chosen:
        print(f"{entry['source']:2s} {entry['lineage']:13s} {entry['id']:36s} "
              f"{entry['crop_size'][0]:4d} px  top-1 {entry['acc1']:.2f}  "
              f"{entry['arch_type_code_test']:13s} {entry['head']['combine']:7s} "
              f"feature {entry['feature_dim']}")
    for row in removed:
        print(f"removed {row['source']:2s} {row['lineage']:13s} {row['id']:36s} "
              f"{row['reason']}")


if __name__ == "__main__":
    main()
