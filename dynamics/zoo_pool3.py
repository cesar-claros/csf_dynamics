"""Amendment A18, part 2: the networks of the third pool, from three libraries.

    python -m dynamics.zoo_pool3 --weights random
    python -m dynamics.zoo_pool3 --weights real --device cuda

One loader for each library: timm (families that amendment A17 did not use),
Hugging Face `transformers`, and OpenMMLab `mmpretrain`. Each loader gives a
network with one tensor of logits as its output, and the preprocessing of the
published accuracy of the weight. The command is the check of the list: for each
model, the head on its captured input must give the output of the network on a
batch of noise images. `--weights random` builds the networks with no download
(the build). `--weights real` downloads the weights (the HPC, before the pilot).
It needs no data, and it gives no result on the questions of the protocol.

Protocol: ../documentation/third_pool_frozen_rule_amendment_2026-11-27.md
"""
from __future__ import annotations

import argparse
import pickle
import time
import traceback
from unittest import mock

import torch
from PIL import Image
from torchvision import transforms
from torchvision.transforms import InterpolationMode

from dynamics import heads

#: The versions of the libraries of the list. A loader refuses another version.
VERSIONS = {"timm": "1.0.31", "transformers": "5.24.1", "mmpretrain": "1.2.0",
            "mmengine": "0.10.7", "mmcv": "2.2.0"}
#: The packages that a library needs with a fixed version.
NEEDS = {"timm": ("timm",), "transformers": ("transformers",),
         "mmpretrain": ("mmpretrain", "mmengine", "mmcv")}
MODES = {"bilinear": InterpolationMode.BILINEAR, "bicubic": InterpolationMode.BICUBIC}
#: The host of the weights of OpenMMLab. Their file names end in the first
#: characters of the SHA-256 of the file, which the download checks.
MM_HOST = "https://download.openmmlab.com/"


def require(library: str) -> None:
    """Stops if a package of a library is not the version of the list.

    Raises:
        RuntimeError: If a package has another version.
    """
    import importlib

    for name in NEEDS[library]:
        found = importlib.import_module(name).__version__
        if found != VERSIONS[name]:
            raise RuntimeError(f"the list needs {name} {VERSIONS[name]}, not {found}")


class Logits(torch.nn.Module):
    """A network of another library with one tensor of logits as its output.

    A network that gives the logits of several heads (Conformer) gives their sum,
    which is the output that its library uses for the prediction.
    """

    def __init__(self, net: torch.nn.Module, keyword: str | None = None) -> None:
        super().__init__()
        self.net, self.keyword = net, keyword

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        out = self.net(**{self.keyword: images}) if self.keyword else self.net(images)
        out = getattr(out, "logits", out)
        if isinstance(out, (list, tuple)):
            out = torch.stack(list(out)).sum(dim=0)
        return out


class CropShare:
    """The central square with a share of the short side, as the image processor
    of Perceiver does it: the side is `int(share * short side)`, and the corner is
    the floor of half of the rest."""

    def __init__(self, share: float) -> None:
        self.share = share

    def __call__(self, image: Image.Image) -> Image.Image:
        width, height = image.size
        side = int(self.share * min(width, height))
        left, top = (width - side) // 2, (height - side) // 2
        return image.crop((left, top, left + side, top + side))


def steps_transform(steps: list[list], mean: list[float], std: list[float]):
    """The preprocessing of a weight from the steps of its list entry.

    Steps: `["resize_short", size, mode]` (the short side, with the ratio kept),
    `["resize", [height, width], mode]`, `["center_crop", size]`, and
    `["crop_share", share]`.

    Raises:
        ValueError: If a step is not known.
    """
    parts: list = []
    for step in steps:
        kind = step[0]
        if kind == "resize_short":
            parts.append(transforms.Resize(int(step[1]), MODES[step[2]]))
        elif kind == "resize":
            parts.append(transforms.Resize([int(side) for side in step[1]],
                                           MODES[step[2]]))
        elif kind == "center_crop":
            parts.append(transforms.CenterCrop(int(step[1])))
        elif kind == "crop_share":
            parts.append(CropShare(float(step[1])))
        else:
            raise ValueError(f"unknown preprocessing step: {kind}")
    return transforms.Compose([*parts, transforms.ToTensor(),
                               transforms.Normalize(mean, std)])


def timm_config(entry: dict) -> dict:
    """The evaluation settings of a timm weight, with the crop fraction of the
    published accuracy.

    Raises:
        ValueError: If the size or the interpolation is not the one of the list.
    """
    from timm.data import resolve_data_config
    from timm.models import get_pretrained_cfg

    config = resolve_data_config(
        pretrained_cfg=get_pretrained_cfg(entry["model"]).to_dict(),
        use_test_size=True)
    wanted = entry["preprocessing"]
    found = (config["input_size"][1], config["input_size"][2], config["interpolation"])
    if found != (wanted["input_size"], wanted["input_size"], wanted["interpolation"]):
        raise ValueError(f"the preprocessing of {entry['id']} is {found}, and the "
                         f"list has {wanted}")
    return {**config, "crop_pct": wanted["crop_pct"]}


def transform(entry: dict):
    """The preprocessing of the published accuracy of one weight."""
    wanted = entry["preprocessing"]
    if wanted["kind"] == "timm":
        from timm.data import create_transform

        return create_transform(**timm_config(entry))
    return steps_transform(wanted["steps"], entry["mean"], entry["std"])


def mm_state(url: str, full_pickle: bool = False) -> dict:
    """The weights of one OpenMMLab file. The download checks the hash in the
    file name. The file is read with the loader of torch that accepts tensors
    only, unless `full_pickle` is set.

    Raises:
        ValueError: If the file is not on the host of OpenMMLab.
        RuntimeError: If the file needs the full pickle loader.
    """
    if not url.startswith(MM_HOST):
        raise ValueError(f"not a file of {MM_HOST}: {url}")
    try:
        state = torch.hub.load_state_dict_from_url(
            url, map_location="cpu", check_hash=True, weights_only=not full_pickle)
    except pickle.UnpicklingError as error:
        raise RuntimeError(
            "the file needs the full pickle loader of torch, which can run code "
            f"of the file. Run again with --full-pickle to accept it. ({error})"
        ) from error
    return state.get("state_dict", state)


def network(entry: dict, pretrained: bool, full_pickle: bool = False
            ) -> torch.nn.Module:
    """The network of one entry, with the output as one tensor of logits.

    Args:
        pretrained: With the published weights (a download), or with random
            weights (no download).

    Raises:
        RuntimeError: If a library has another version, or if weights of the
            network are missing in the file.
    """
    library = entry["library"]
    require(library)
    if library == "timm":
        import timm

        return timm.create_model(entry["model"], pretrained=pretrained).eval()
    if library == "transformers":
        import transformers

        kind = getattr(transformers, entry["class"])
        if pretrained:
            net = kind.from_pretrained(
                entry["model"], revision=entry["revision"],
                use_safetensors=entry["weight_format"] == "safetensors")
        else:
            net = kind(getattr(transformers, entry["config_class"]).from_dict(
                entry["config"]))
        return Logits(net, entry["keyword"]).eval()
    from mmengine.config import Config
    from mmpretrain import get_model

    # One base file of mmpretrain 1.2.0 (RepLKNet) has an import, and mmengine
    # 0.10.7 then refuses the file. The patch reads every file in the plain way.
    with mock.patch.object(Config, "_is_lazy_import",
                           staticmethod(lambda filename: False)):
        net = get_model(entry["model"], pretrained=False)
    if pretrained:
        result = net.load_state_dict(mm_state(entry["weights"], full_pickle),
                                     strict=False)
        if result.missing_keys:
            raise RuntimeError(f"the file has no weights for: "
                               f"{', '.join(result.missing_keys[:5])}")
        if result.unexpected_keys:
            print(f"[pool3] {entry['id']}: {len(result.unexpected_keys)} keys of "
                  f"the file are not in the network, first: "
                  f"{result.unexpected_keys[0]}", flush=True)
    return Logits(net).eval()


def load(entry: dict, full_pickle: bool = False) -> tuple[torch.nn.Module, object]:
    """The network of one entry with its weights, and its preprocessing."""
    return network(entry, True, full_pickle), transform(entry)


def check(entry: dict, pretrained: bool, device: torch.device,
          full_pickle: bool = False) -> str:
    """The head check of one model on a batch of noise images: the reason of a
    failure, or an empty text. With random weights the layers of the head get
    random values first, so that the check is not a check of zeros."""
    model = network(entry, pretrained, full_pickle)
    if not pretrained:
        heads.randomize(model, entry["head"])
    transform(entry)                    # the preprocessing can be made
    return heads.problem(model.to(device), entry["head"], entry["crop_size"][0])


def main() -> None:
    from dynamics import zoo_pool3_list

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--weights", choices=("random", "real"), required=True)
    parser.add_argument("--models", nargs="+", default=["all"], metavar="ID")
    parser.add_argument("--list-file", default=str(zoo_pool3_list.PATH))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available()
                        else "cpu")
    parser.add_argument("--full-pickle", action="store_true",
                        help="read OpenMMLab files with the full pickle loader")
    args = parser.parse_args()
    listed = zoo_pool3_list.load(args.list_file)
    wanted = listed if args.models == ["all"] else [
        entry for entry in listed if entry["id"] in args.models]
    device = torch.device(args.device)
    print(f"[pool3] device: {heads.arithmetic(device)}. The head check runs with "
          "exact float32 arithmetic (no TF32).", flush=True)
    failures = []
    for entry in wanted:
        began = time.time()
        try:
            reason = check(entry, args.weights == "real", device, args.full_pickle)
        except Exception:  # noqa: BLE001 - continue with the next model
            reason = traceback.format_exc()
        print(f"[pool3] {entry['id']} ({entry['library']}): "
              f"{'pass' if not reason else 'FAIL: ' + reason}, "
              f"{time.time() - began:.0f}s", flush=True)
        if reason:
            failures.append(entry["id"])
    print(f"[pool3] {len(wanted) - len(failures)} of {len(wanted)} models pass the "
          f"head check with {args.weights} weights"
          + (f"; failures: {', '.join(failures)}" if failures else ""), flush=True)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
