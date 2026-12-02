"""Amendment A19: the list of the models of the new population.

    python -m dynamics.zoo_pool4_list draw --results-file results-imagenet.csv
    python -m dynamics.zoo_pool4_list freeze --results-file results-imagenet.csv

Needs timm 1.0.31 and its results file. `draw` prints the models and writes
nothing. `freeze` writes `dynamics/frozen/a19_models.json` once. No weight is
downloaded: each network is made with random weights for the head check.

A weight is eligible if its name marks one of the five kinds of
`dynamics.zoo_pool4_tags` (training with more than the ImageNet-1k labels from a
random start), if it has 1,000 classes, a square evaluation size of at most
384 px, a published accuracy at that size in the results file of timm, at most
`MAX_PARAMS_M` million parameters, no place in the lists of amendments A16, A17,
and A18, and if the head check passes. The head can be equal to one linear layer
(`dynamics.heads`).

The lineage of a model follows the rule of amendments A17 and A18: the timm
module, and the lineage of amendment A16 for the architectures that torchvision
has. Each cell of a lineage and a kind takes two weights, in the order of a seeded
permutation, with different architecture names.

Protocol: ../documentation/new_population_tabpfn_rule_amendment_2026-12-02.md
"""
from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from pathlib import Path

import torch

from dynamics import heads, zoo_pool3, zoo_pool3_list
from dynamics import zoo_pool3_tags as tags3
from dynamics import zoo_pool4_tags as tags
from dynamics import zoo_timm_list as zl

HERE = Path(__file__).resolve().parent
PATH = HERE / "frozen" / "a19_models.json"
EARLIER = ("a16_models.json", "a17_models.json", "a18_models.json")
#: The lists of the 215 models of the fit of the frozen rules.
FIT_LISTS = ("a16_models.json", "a17_models.json")
SEED = 19
PER_CELL = 2
MAX_SIZE = 384
N_CLASSES = 1000
SOURCE = "E"
CROP_ROUNDING = zoo_pool3_list.CROP_ROUNDING


def earlier(files: tuple[str, ...] = EARLIER) -> list[dict]:
    """The entries of the frozen lists of earlier amendments."""
    rows: list[dict] = []
    for name in files:
        content = json.loads((HERE / "frozen" / name).read_text())
        rows += content["models"] if isinstance(content, dict) else content
    return rows


def lineage_of(module: str, architecture: str) -> str:
    """The lineage of a timm model, with the names of the earlier amendments."""
    return tags3.TIMM_LINEAGES.get(module, zl.lineage_of(module, architecture)[1])


def candidates(results: dict[tuple[str, int], dict]) -> list[dict]:
    """Every weight that the metadata of timm makes eligible (no head check)."""
    import timm
    from timm.data import resolve_data_config
    from timm.models import get_pretrained_cfg, model_entrypoint

    zoo_pool3.require("timm")
    used = {str(entry.get("model", entry["id"])) for entry in earlier()}
    fit_lineages = {entry["lineage"] for entry in earlier(FIT_LISTS)}
    rows = []
    for name in sorted(timm.list_pretrained()):
        architecture, tag = name.split(".", 1)
        if not tags.tag_eligible(architecture, tag) or name in used:
            continue
        config = get_pretrained_cfg(name).to_dict()
        if config.get("num_classes") != N_CLASSES:
            continue
        data = resolve_data_config(pretrained_cfg=config, use_test_size=True)
        _, height, width = data["input_size"]
        row = results.get((name, height))
        if height != width or height > MAX_SIZE or row is None:
            continue
        crop = float(row["crop_pct"])
        if abs(crop - data["crop_pct"]) >= CROP_ROUNDING or (
                row["interpolation"] != data["interpolation"]):
            continue
        params = float(row["param_count"].replace(",", ""))
        if params > tags.MAX_PARAMS_M:
            continue
        module = model_entrypoint(architecture).__module__.rsplit(".", 1)[-1]
        lineage = lineage_of(module, architecture)
        rows.append({
            "id": name, "library": "timm", "source": SOURCE, "model": name,
            "architecture": architecture, "tag": tag, "family": module,
            "lineage": lineage, "kind": tags.kind_of(architecture, tag),
            "lineage_in_fit": lineage in fit_lineages,
            "acc1": float(row["top1"]), "acc1_source": zl.RESULTS_URL,
            "crop_size": [height],
            "preprocessing": {"kind": "timm", "input_size": height,
                              "crop_pct": data["crop_pct"],
                              "interpolation": data["interpolation"],
                              "basis": "results row"},
            "mean": list(data["mean"]), "std": list(data["std"])})
    return rows


def head_spec(model: torch.nn.Module, family: str) -> dict:
    """The head of a network, as `zoo_pool3_list.head_spec`, with the rules of
    this list for the families with a second head for distillation."""
    names = [name for name, module in model.named_modules()
             if isinstance(module, (torch.nn.Linear, torch.nn.Conv2d))
             and heads.outputs(module) == N_CLASSES]
    if len(names) > 1 and family in tags.COMBINE:
        return {"layers": names, **tags.COMBINE[family]}
    return zoo_pool3_list.head_spec(model, family)


def examine(row: dict) -> tuple[str, dict]:
    """The checks of one weight with random weights (no download): the reason
    that removes the weight (an empty text if it stays), and the facts that the
    network gives."""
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
         per_cell: int = PER_CELL, seed: int = SEED) -> tuple[list[dict], list[dict]]:
    """The models of the list, and the weights that a check removed.

    Returns:
        The chosen entries (by lineage name, then by kind in the order of
        `zoo_pool4_tags.KINDS`, each cell in its walk order), and one row for each
        weight that was looked at and removed.
    """
    by_id = {row["id"]: row for row in rows}
    chosen: list[dict] = []
    removed: list[dict] = []
    for lineage in sorted({row["lineage"] for row in rows}):
        for kind in tags.KINDS:
            names = [row["id"] for row in rows
                     if row["lineage"] == lineage and row["kind"] == kind]
            taken: list[str] = []
            for position, name in enumerate(
                    zl.walk_order(names, f"{lineage}/{kind}", seed)):
                row = by_id[name]
                if row["architecture"] in {by_id[t]["architecture"] for t in taken}:
                    continue
                reason, facts = check(row)
                if reason:
                    removed.append({"id": name, "lineage": lineage, "kind": kind,
                                    "reason": reason})
                    continue
                taken.append(name)
                chosen.append({**row, **facts, "order": position})
                if len(taken) == per_cell:
                    break
    return chosen, removed


def with_tags(chosen: list[dict]) -> list[dict]:
    """The entries with `arch_type`, `recipe_tag`, and the source of each.

    Raises:
        ValueError: If a model has no recipe row.
    """
    missing = [entry["id"] for entry in chosen if entry["id"] not in tags.ROWS]
    if missing:
        raise ValueError("no recipe row for: " + ", ".join(missing))
    out = []
    for entry in chosen:
        fixed = tags.TYPE_FIXES.get(entry["lineage"])
        row = tags.ROWS[entry["id"]]
        out.append({**entry,
                    "arch_type": fixed[0] if fixed else entry["arch_type_code_test"],
                    "arch_type_note": fixed[1] if fixed else "",
                    "recipe_tag": tags.recipe_tag(row),
                    "recipe_fields": {field: row[field]
                                      for field in tags.RECIPE_FIELDS},
                    "recipe_source": row["source"],
                    "recipe_evidence": row["evidence"]})
    return out


def pilot_of(models: list[dict]) -> list[str]:
    """The four models of the pilot: for the transformers and for the
    convolutional models, the first model of the list and the model with the
    largest number of parameters."""
    ids: list[str] = []
    for kind in ("transformer", "convolutional"):
        part = [entry for entry in models if entry["arch_type"] == kind]
        if part:
            ids += [part[0]["id"], max(part, key=lambda e: e["params_m"])["id"]]
    return list(dict.fromkeys(ids))


def table(results_file: Path) -> dict:
    """The content of the frozen file."""
    chosen, removed = draw(candidates(zl.read_results(results_file)))
    models = with_tags(chosen)
    return {"amendment": "A19", "versions": dict(zoo_pool3.VERSIONS),
            "results_file": zl.RESULTS_URL, "results_sha256": zl.RESULTS_SHA256,
            "seed": SEED, "per_cell": PER_CELL, "max_params_m": tags.MAX_PARAMS_M,
            "kinds": list(tags.KINDS), "pilot": pilot_of(models), "models": models,
            "removed": removed}


def load(path: Path | str = PATH) -> list[dict]:
    return json.loads(Path(path).read_text())["models"]


def pilot(path: Path | str = PATH) -> list[str]:
    return json.loads(Path(path).read_text())["pilot"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("step", choices=("draw", "freeze"))
    parser.add_argument("--results-file", required=True,
                        help="results/results-imagenet.csv of timm " + zl.TIMM)
    parser.add_argument("--no-head-check", action="store_true",
                        help="draw only: list the first weights of each cell with "
                             "no network made")
    args = parser.parse_args()
    results = zl.read_results(Path(args.results_file))
    if args.step == "freeze":
        if PATH.exists():
            raise SystemExit(f"{PATH.name} exists: the list is made once "
                             f"(sha256 {zl.file_hash(PATH)})")
        content = table(Path(args.results_file))
        PATH.write_text(json.dumps(content, indent=1) + "\n")
        print(f"wrote {PATH.name}, sha256 {zl.file_hash(PATH)}; "
              f"{len(content['models'])} models")
        return
    rows = candidates(results)
    check = (lambda row: ("", {})) if args.no_head_check else examine
    chosen, removed = draw(rows, check)
    lineages = {entry["lineage"] for entry in chosen}
    print(f"{len(rows)} eligible weights by the metadata; {len(chosen)} chosen in "
          f"{len(lineages)} lineages; {len(removed)} removed by a check")
    if not args.no_head_check and all(entry["id"] in tags.ROWS for entry in chosen):
        chosen = with_tags(chosen)
        print("pilot: " + ", ".join(pilot_of(chosen)))
    for entry in chosen:
        print(f"{entry['lineage']:20s} {entry['kind']:15s} {entry['id']:58s} "
              f"{entry['crop_size'][0]:4d} px  top-1 {entry['acc1']:.2f}  "
              f"{entry.get('params_m', 0):7.1f} M  "
              f"{'fit' if entry['lineage_in_fit'] else 'new'}  "
              f"{entry.get('arch_type', ''):13s} "
              f"{entry.get('recipe_tag', '' if entry['id'] in tags.ROWS else 'NO RECIPE ROW')}")
    for row in removed:
        print(f"removed {row['lineage']:18s} {row['kind']:15s} {row['id']:55s} "
              f"{row['reason']}")


if __name__ == "__main__":
    main()
