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
class Call:
    function: str
    operands: tuple[torch.fx.Node, ...]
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


def _same_shape(function: str, self, other) -> Call:
    # Capture keeps the tensor overload for `x * 0.5`, with a number as its operand.
    if not isinstance(other, torch.fx.Node):
        raise Rejection("SCALAR_OPERAND", f"{function} with a Python number, which the DSL cannot write",
                        "Pass the value as a tensor of the other operand's shape.")
    a, b = shape_of(self), shape_of(other)
    if a != b:
        raise Rejection("BROADCAST_UNSUPPORTED", f"{function} of shapes {list(a)} and {list(b)}; they must be equal")
    return Call(function, (self, other), None, a)


def add(self, other, alpha) -> Call:
    if alpha != 1:
        raise Rejection("ARGUMENT_UNSUPPORTED", "add with alpha other than 1")
    return _same_shape("add", self, other)


def multiply(self, other) -> Call:
    return _same_shape("multiply", self, other)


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


MAPPINGS: dict[str, Callable[..., Call]] = {
    "aten.matmul.default": lambda node, **a: matmul(**a),
    "aten.mm.default": lambda node, self, mat2: matmul(self, mat2),
    "aten.relu.default": lambda node, **a: relu(**a),
    "aten.add.Tensor": lambda node, **a: add(**a),
    "aten.mul.Tensor": lambda node, **a: multiply(**a),
    "aten.permute.default": lambda node, **a: permute(**a),
    "aten.transpose.int": lambda node, **a: transpose(**a),
    "aten.t.default": lambda node, **a: matrix_transpose(**a),
    "aten.numpy_T.default": lambda node, **a: matrix_transpose(**a),
    "aten.mT.default": lambda node, **a: matrix_transpose(**a),
    "aten.reshape.default": reshape,
    "aten.view.default": reshape,
}


def translate(node: torch.fx.Node) -> Call:
    mapping = MAPPINGS.get(str(node.target))
    if mapping is None:
        raise Rejection("OPERATION_UNSUPPORTED", "no translation for this operation")
    call = mapping(node, **bind(node))
    if call.shape != shape_of(node):
        raise Rejection("RESULT_MISMATCH", f"PyTorch gives shape {list(shape_of(node))} and the translation "
                        f"{list(call.shape)}", "This is a fault in the exporter.")
    return call
