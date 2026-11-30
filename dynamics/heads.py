"""Amendment A18, part 2: a classifier that is equal to one linear layer.

Amendment A17 demanded one linear layer as the classifier of a network. Three
other forms are the same function of a captured feature:

- a 1 by 1 convolution on a pooled feature map (one vector for each image);
- the weighted sum of several linear layers, each on its own feature, which is
  one linear layer on the joined feature;
- a linear layer on a feature with more dimensions of size 1 (one query of a
  decoder).

A `Head` holds the layers and one coefficient for each layer. Its feature is the
joined input of the layers. Its weight has the columns of each layer times the
coefficient, and its bias is the weighted sum of the biases. The head check
compares this linear form with the output of the network.

Protocol: ../documentation/third_pool_frozen_rule_amendment_2026-11-27.md
"""
from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Self

import torch
from torch import nn

#: How the outputs of the layers make the output of the network: `one` layer, the
#: `mean` or the `sum` of the layers, or a sum with the `softmax` of a parameter
#: of the network as the coefficients.
COMBINE = ("one", "mean", "sum", "softmax")
#: Largest relative difference of the head check.
HEAD_LIMIT = 1e-5


def width(layer: nn.Module) -> int:
    """The number of values that a layer of a head takes for each image.

    Raises:
        ValueError: If the layer is not linear on one vector for each image.
    """
    if isinstance(layer, nn.Linear):
        return layer.in_features
    if (isinstance(layer, nn.Conv2d) and layer.kernel_size == (1, 1)
            and layer.stride == (1, 1) and layer.padding == (0, 0)
            and layer.groups == 1):
        return layer.in_channels
    raise ValueError(f"a layer of the head is a {type(layer).__name__}, which is "
                     "not a linear layer or a 1 by 1 convolution")


def outputs(layer: nn.Module) -> int:
    return layer.out_features if isinstance(layer, nn.Linear) else layer.out_channels


@dataclass
class Head:
    """Layers that are together one linear layer on their joined input."""

    layers: list[nn.Module]
    coefficients: list[float]

    def __post_init__(self) -> None:
        if not self.layers or len(self.layers) != len(self.coefficients):
            raise ValueError("a head needs one coefficient for each layer")
        if len({outputs(layer) for layer in self.layers}) != 1:
            raise ValueError("the layers of the head have different outputs")
        for layer in self.layers:
            width(layer)

    @property
    def in_features(self) -> int:
        return sum(width(layer) for layer in self.layers)

    @property
    def out_features(self) -> int:
        return outputs(self.layers[0])

    def parameters(self) -> tuple[torch.Tensor, torch.Tensor]:
        """The weight and the bias of the one linear layer, in float32 on the CPU.
        A layer with no bias has a bias of 0."""
        weights, bias = [], torch.zeros(self.out_features)
        for layer, coefficient in zip(self.layers, self.coefficients):
            weights.append(coefficient * layer.weight.detach().float().cpu().flatten(1))
            if layer.bias is not None:
                bias = bias + coefficient * layer.bias.detach().float().cpu()
        return torch.cat(weights, dim=1) if len(weights) > 1 else weights[0], bias


def as_head(head: Head | nn.Module) -> Head:
    """A `Head` as it is, and one layer as a head with the coefficient 1."""
    return head if isinstance(head, Head) else Head([head], [1.0])


def from_spec(model: nn.Module, spec: dict) -> Head:
    """The head that a list entry names.

    Args:
        spec: `layers` (names of submodules of the network), `combine` (one of
            `COMBINE`), and for `softmax` the name `parameter` of the parameter
            with one value for each layer.

    Raises:
        ValueError: If the entry does not fit the network.
    """
    names, combine = list(spec["layers"]), spec["combine"]
    if combine not in COMBINE:
        raise ValueError(f"unknown way to combine the layers of a head: {combine}")
    layers = [model.get_submodule(name) for name in names]
    if combine == "one":
        if len(layers) != 1:
            raise ValueError("`one` needs one layer")
        coefficients = [1.0]
    elif combine == "mean":
        coefficients = [1.0 / len(layers)] * len(layers)
    elif combine == "sum":
        coefficients = [1.0] * len(layers)
    else:
        values = model.get_parameter(spec["parameter"]).detach().double().cpu()
        if values.shape != (len(layers),):
            raise ValueError("the parameter of the head does not have one value "
                             "for each layer")
        coefficients = values.softmax(dim=-1).tolist()
    return Head(layers, coefficients)


class Capture:
    """Collects the joined input of a head for each pass of the network.

        with Capture(head) as capture:
            output = model(images)
            feature = capture.take()
    """

    def __init__(self, head: Head | nn.Module) -> None:
        self.head = as_head(head)
        self.seen: list[list[torch.Tensor]] = [[] for _ in self.head.layers]
        self.handles: list = []

    def __enter__(self) -> Self:
        for position, layer in enumerate(self.head.layers):
            self.handles.append(layer.register_forward_pre_hook(
                lambda module, inputs, position=position:
                self.seen[position].append(inputs[0].detach())))
        return self

    def __exit__(self, *error) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles = []

    def take(self) -> torch.Tensor:
        """The joined feature of the last pass, one row for each image.

        Raises:
            ValueError: If a layer did not run once, or if its input is not one
                vector for each image.
        """
        parts = []
        for layer, seen in zip(self.head.layers, self.seen):
            if len(seen) != 1:
                seen.clear()
                raise ValueError("the head does not take one vector for each "
                                 "image, once for each batch")
            feature = seen.pop()
            flat = feature.flatten(1)
            # More dimensions are accepted only if all but one have the size 1.
            if flat.shape[1] != width(layer):
                raise ValueError("the head does not take one vector for each "
                                 "image, once for each batch")
            parts.append(flat)
        return torch.cat(parts, dim=1) if len(parts) > 1 else parts[0]


@contextmanager
def exact() -> Iterator[None]:
    """Float32 arithmetic with no TF32 inside the block.

    On recent GPUs torch lets cuDNN compute a convolution with a 10-bit mantissa
    (TF32), which is its default. A head that is a 1 by 1 convolution then differs
    from its linear form by about 1e-4 of the largest output, and a matrix
    product does not (its TF32 is off by default). The head check tests the form
    of the head, so it runs with exact float32 arithmetic.
    """
    flags = (torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32)
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32 = flags


def arithmetic(device: torch.device) -> dict:
    """The GPU and the TF32 settings of a pass, for the record of a result file."""
    return {"gpu": (torch.cuda.get_device_name(device) if device.type == "cuda"
                    else device.type),
            "tf32_convolution": bool(torch.backends.cudnn.allow_tf32),
            "tf32_matmul": bool(torch.backends.cuda.matmul.allow_tf32)}


def randomize(model: nn.Module, spec: dict, seed: int = 0) -> None:
    """Random values for the layers of a head and for its parameter, so that a
    check with a network that has no trained weights is not a check of zeros."""
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name in spec["layers"]:
            layer = model.get_submodule(name)
            layer.weight.copy_(0.05 * torch.randn(layer.weight.shape,
                                                  generator=generator))
            if layer.bias is not None:
                layer.bias.copy_(0.05 * torch.randn(layer.bias.shape,
                                                    generator=generator))
        if spec["combine"] == "softmax":
            values = model.get_parameter(spec["parameter"])
            values.copy_(torch.randn(values.shape, generator=generator))


def problem(model: nn.Module, spec: dict, size: int, n_classes: int = 1000,
            batch: int = 2, seed: int = 0, limit: float = HEAD_LIMIT) -> str:
    """Why the head check fails for a network, or an empty text if it passes.

    The linear form of the head on its captured input must give the output of
    the network (largest difference relative to the largest output). The pass
    runs with exact float32 arithmetic (`exact`).
    """
    try:
        head = from_spec(model, spec)
    except (AttributeError, ValueError) as error:
        return f"the head of the list does not fit the network: {error}"
    generator = torch.Generator().manual_seed(seed)
    images = torch.randn(batch, 3, size, size, generator=generator)
    device = next(model.parameters()).device
    try:
        with torch.no_grad(), exact(), Capture(head) as capture:
            output = model.eval()(images.to(device))
            feature = capture.take().double().cpu()
    except ValueError as error:
        return str(error)
    except Exception as error:  # noqa: BLE001 - any failure of the pass is a reason
        return f"the pass at {size} px fails: {type(error).__name__}"
    if not isinstance(output, torch.Tensor) or output.shape != (batch, n_classes):
        return f"the output is not one row of {n_classes} values for each image"
    weight, bias = head.parameters()
    again = feature @ weight.double().T + bias.double()
    output = output.double().cpu()
    scale = float(output.abs().max().clamp_min(1e-12))
    gap = float((again - output).abs().max()) / scale
    return "" if gap <= limit else (
        f"the head on its input differs from the output (relative {gap:.1e})")
