"""Captured operators and the DSL function each one is.

A mapping receives every argument of the operator's schema, defaults included, and must
account for all of them. Anything it does not recognise is a rejection. It returns the
result shape implied by the DSL function, which the caller compares with the captured one.
"""

from dataclasses import dataclass
from typing import Any, Callable

import torch

from ._diagnostics import Rejection


@dataclass(frozen=True)
class Scalar:
    """A Python number in an operand slot. The DSL has no literal operand, so it is
    declared as a rank 0 tensor."""

    value: bool | int | float


@dataclass(frozen=True)
class Call:
    function: str
    operands: tuple[torch.fx.Node | Scalar, ...]
    attribute: str | None  # written after the operands
    shape: tuple[int, ...]


def shape_of(node: torch.fx.Node) -> tuple[int, ...]:
    return tuple(node.meta["val"].shape)


def bind(node: torch.fx.Node) -> dict[str, Any]:
    """Every argument of the operator by schema name, with defaults filled in."""
    bound = {}
    for i, arg in enumerate(node.target._schema.arguments):
        if i < len(node.args):
            bound[arg.name] = node.args[i]
        elif arg.name in node.kwargs:
            bound[arg.name] = node.kwargs[arg.name]
        else:
            bound[arg.name] = arg.default_value
    return bound


def matmul(self, other) -> Call:
    a, b = shape_of(self), shape_of(other)
    if len(a) != 2 or len(b) != 2:
        raise Rejection("RANK_UNSUPPORTED", f"matmul of ranks {len(a)} and {len(b)}; both must be 2")
    return Call("matmul", (self, other), None, (a[0], b[1]))


def relu(self) -> Call:
    return Call("relu", (self,), None, shape_of(self))


def binary(function: str, x1, x2, alpha=1) -> Call:
    """PyTorch and the DSL broadcast alike: axes align from the last, and an extent of 1
    or a missing axis repeats."""
    if alpha != 1:
        raise Rejection("ARGUMENT_UNSUPPORTED", f"{function} with alpha other than 1",
                        "Write the multiplication as an operation of its own.")
    # Capture keeps the tensor overload for `x * 0.5`, with the number as its operand.
    operands = tuple(x if isinstance(x, torch.fx.Node) else Scalar(x) for x in (x1, x2))
    shapes = [() if isinstance(x, Scalar) else shape_of(x) for x in operands]
    return Call(function, operands, None, tuple(torch.broadcast_shapes(*shapes)))


def reduction(function: str, self, dim=None, keepdim=False, dtype=None) -> Call:
    """`dim` None or empty reduces every axis in PyTorch. The DSL refuses an empty list and
    reduces every axis when none is given."""
    if dtype not in (None, torch.float32):
        raise Rejection("ARGUMENT_UNSUPPORTED", f"{function} with another dtype than its input")
    shape = shape_of(self)
    dims = [dim] if isinstance(dim, int) else dim or range(len(shape))
    axes = sorted({d % len(shape) for d in dims}) if shape else []
    attributes = []
    if len(axes) < len(shape):
        attributes.append(f"axis={axes[0] if len(axes) == 1 else axes}")
    if keepdim and shape:
        attributes.append("keepdims=true")
    kept = [1 if a in axes else d for a, d in enumerate(shape) if keepdim or a not in axes]
    return Call(function, (self,), ", ".join(attributes) or None, tuple(kept))


def logsumexp(self, dim, keepdim) -> Call:
    # PyTorch fails on this call when it runs, but capture gives it a shape.
    if not dim and not keepdim and shape_of(self):
        raise Rejection("ARGUMENT_UNSUPPORTED", "logsumexp with an empty list of axes", "Name the axes.")
    return reduction("logsumexp", self, dim, keepdim)


def broadcast_to(node, self, **_) -> Call:
    """The captured shape is written, so a -1 is already resolved."""
    shape = shape_of(node)
    return Call("broadcast_to", (self,), str(list(shape)), shape)


def _permute(self, axes) -> Call:
    shape = shape_of(self)
    axes = [a % len(shape) for a in axes] if shape else []
    return Call("permute_dims", (self,), str(axes), tuple(shape[a] for a in axes))


def permute(self, dims) -> Call:
    return _permute(self, dims)


def transpose(self, dim0, dim1) -> Call:
    axes = list(range(len(shape_of(self))))
    if axes:
        axes[dim0], axes[dim1] = axes[dim1], axes[dim0]
    return _permute(self, axes)


def matrix_transpose(self) -> Call:
    """`x.t()`, `x.T` and `x.mT`, which agree on a matrix and differ on other ranks."""
    if len(shape_of(self)) != 2:
        raise Rejection("RANK_UNSUPPORTED", f"transpose of rank {len(shape_of(self))} without named axes",
                        "Use permute or transpose(dim0, dim1).")
    return _permute(self, [1, 0])


def reshape(node, self, **_) -> Call:
    """Reshape and view keep row-major logical order whatever the storage order is, which
    is the DSL's rule. The captured shape is written, so a -1 is already resolved."""
    shape = shape_of(node)
    return Call("reshape", (self,), str(list(shape)), shape)


# expand_as is absent on purpose. It reads only the shape of its second operand, so that
# operand's producer would be left without a consumer, which the DSL takes for a result.
MAPPINGS: dict[str, Callable[..., Call]] = {
    "aten.matmul.default": lambda node, **a: matmul(**a),
    "aten.mm.default": lambda node, self, mat2: matmul(self, mat2),
    "aten.relu.default": lambda node, **a: relu(**a),
    "aten.add.Tensor": lambda node, self, other, alpha: binary("add", self, other, alpha),
    "aten.sub.Tensor": lambda node, self, other, alpha: binary("subtract", self, other, alpha),
    # `1 - x` is captured as rsub(x, 1).
    "aten.rsub.Scalar": lambda node, self, other, alpha: binary("subtract", other, self, alpha),
    "aten.mul.Tensor": lambda node, self, other: binary("multiply", self, other),
    # Division with a rounding mode is another overload.
    "aten.div.Tensor": lambda node, self, other: binary("divide", self, other),
    "aten.maximum.default": lambda node, self, other: binary("maximum", self, other),
    "aten.minimum.default": lambda node, self, other: binary("minimum", self, other),
    "aten.sum.default": lambda node, **a: reduction("sum", **a),
    "aten.sum.dim_IntList": lambda node, **a: reduction("sum", **a),
    "aten.mean.default": lambda node, **a: reduction("mean", **a),
    "aten.mean.dim": lambda node, **a: reduction("mean", **a),
    "aten.prod.default": lambda node, **a: reduction("prod", **a),
    "aten.prod.dim_int": lambda node, **a: reduction("prod", **a),
    "aten.amax.default": lambda node, **a: reduction("max", **a),
    "aten.amin.default": lambda node, **a: reduction("min", **a),
    "aten.max.default": lambda node, **a: reduction("max", **a),
    "aten.min.default": lambda node, **a: reduction("min", **a),
    "aten.logsumexp.default": lambda node, **a: logsumexp(**a),
    "aten.expand.default": broadcast_to,
    "aten.broadcast_to.default": broadcast_to,
    "aten.permute.default": lambda node, **a: permute(**a),
    "aten.transpose.int": lambda node, **a: transpose(**a),
    "aten.t.default": lambda node, **a: matrix_transpose(**a),
    "aten.numpy_T.default": lambda node, **a: matrix_transpose(**a),
    "aten.mT.default": lambda node, **a: matrix_transpose(**a),
    "aten.reshape.default": reshape,
    "aten.view.default": reshape,
}


HINTS = {
    "aten.expand_as.default": "Use x.expand(y.shape).",
    "aten.max.other": "Use torch.maximum.",
    "aten.min.other": "Use torch.minimum.",
    "aten.reciprocal.default": "PyTorch captures 1 / x and 2 / x this way. Pass the numerator as a tensor argument.",
}


def translate(node: torch.fx.Node) -> Call:
    mapping = MAPPINGS.get(str(node.target))
    if mapping is None:
        raise Rejection("OPERATION_UNSUPPORTED", "no translation for this operation", HINTS.get(str(node.target)))
    call = mapping(node, **bind(node))
    if call.shape != shape_of(node):
        raise Rejection("RESULT_MISMATCH", f"PyTorch gives shape {list(shape_of(node))} and the translation "
                        f"{list(call.shape)}", "This is a fault in the exporter.")
    return call
