"""Captured operators and the DSL function each one is.

A mapping receives every argument of the operator's schema, defaults included, and must
account for all of them. Anything it does not recognise is a rejection. It returns the
result shape implied by the DSL function, which the caller compares with the captured one.
"""

import math
import sys
from dataclasses import dataclass, replace
from typing import Any, Callable

import torch

from ._diagnostics import Rejection


@dataclass(frozen=True)
class Scalar:
    """A Python number in an operand slot."""

    value: bool | int | float

    def __post_init__(self):
        # The DSL has no literal for infinity or NaN, and reads a larger integer as infinity.
        if not abs(self.value) <= sys.float_info.max:
            raise Rejection("ARGUMENT_UNSUPPORTED", "a number that is infinite, NaN or beyond the range of a float",
                            "Pass it as a tensor of rank 0.")

    def __str__(self):
        # True and False are 1 and 0 in arithmetic, and the DSL has only numbers there.
        return repr(int(self.value) if isinstance(self.value, bool) else self.value)


@dataclass(frozen=True)
class Call:
    function: str
    #: A `Call` here is an operation the DSL needs and PyTorch did not capture on its own.
    operands: "tuple[torch.fx.Node | Scalar | Call, ...]"
    attribute: str | None
    shape: tuple[int, ...]
    #: An argument the DSL has no place for, which changes values but no shape, dtype or
    #: dependency. It is reported and written in a comment.
    omitted: str | None = None
    #: What leaving it out does to TileCone's figures, if anything. Also written in the comment.
    omitted_cost: str | None = None
    #: What else to say when one captured operation is written as several.
    split_note: str | None = None

    def written(self, names: list[str]) -> str:
        """The DSL expression, given the operands' names and numbers."""
        if self.function == "slice":
            return f"{names[0]}[{self.attribute}]"
        parts = [*names, self.attribute] if self.attribute else [*names]
        if self.function == "einsum":
            parts = [self.attribute, *names]
        return f"{self.function}({', '.join(parts)})"


def shape_of(value: torch.fx.Node | Call) -> tuple[int, ...]:
    return value.shape if isinstance(value, Call) else tuple(value.meta["val"].shape)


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


def batch_axes(what: str, *tensors) -> tuple[int, ...]:
    """The axes before the last two. A tensor may lack the first of them. PyTorch also repeats
    an extent of 1, which the DSL's products do not."""
    batches = [shape_of(t)[:-2] for t in tensors]
    longest = max(batches, key=len)
    if any(b != longest[len(longest) - len(b):] for b in batches):
        shapes = ", ".join(str(list(shape_of(t))) for t in tensors)
        raise Rejection("ARGUMENT_UNSUPPORTED", f"{what} of shapes {shapes}, which repeats a batch axis",
                        "Expand that tensor to the batch axes of the others first.")
    return longest


def matmul(self, other) -> Call:
    """The DSL's `matmul` takes equal batch axes up to rank 4. Batch axes that only one
    operand has, or more of them, are written as the contraction."""
    a, b = shape_of(self), shape_of(other)
    if min(len(a), len(b)) < 2:
        raise Rejection("RANK_UNSUPPORTED", f"matmul of ranks {len(a)} and {len(b)}; both must be at least 2",
                        "Add an axis with unsqueeze, and remove it from the result.")
    batch = batch_axes("matmul", self, other)
    shape = (*batch, a[-2], b[-1])
    if len(a) == len(b) <= 4:
        return Call("matmul", (self, other), None, shape)
    labels = "abcdef"[:len(batch)]
    left, right = (labels[len(shape) - len(x):] for x in (a, b))
    return Call("einsum", (self, other), f'"{left}mk,{right}kn->{labels}mn"', shape)


def attention(query, key, value, attn_mask, dropout_p, is_causal, scale, enable_gqa) -> Call:
    """softmax(query @ key.mT * scale) @ value, as PyTorch documents it."""
    if attn_mask is not None or is_causal:
        # Masked elements are not read. Whole rows would be reported, and as exact.
        raise Rejection("ARGUMENT_UNSUPPORTED", "scaled_dot_product_attention with a mask. It removes dependencies, and "
                        "TileCone's softmax would report whole rows", "Leave the mask out to see attention without one.")
    # A dropout_p other than 0 is random, and rejected before translation.
    if enable_gqa:
        raise Rejection("ARGUMENT_UNSUPPORTED", "scaled_dot_product_attention with enable_gqa")
    batch_axes("query, key and value", query, key, value)
    # PyTorch may run this without an error, and its result is then no attention at all.
    if shape_of(key)[-2] != shape_of(value)[-2]:
        raise Rejection("ARGUMENT_UNSUPPORTED", f"scaled_dot_product_attention with {shape_of(key)[-2]} keys and "
                        f"{shape_of(value)[-2]} values", "Pass one value for each key.")
    scores = matmul(query, last_two_swapped(key))
    # The DSL's `softmax` and `multiply` keep the shape.
    scaled = Call("multiply", (scores, Scalar(1 / math.sqrt(shape_of(query)[-1]) if scale is None else scale)), None, scores.shape)
    weights = Call("softmax", (scaled,), f"axis={len(scores.shape) - 1}", scores.shape)
    return replace(matmul(weights, value), split_note="PyTorch may run scaled_dot_product_attention as one kernel that "
                   "never writes them")


def linear(input, weight, bias) -> Call:
    """The weight is [out, in] in both. The DSL's `linear` takes an input of rank 2 or 3 and
    no bias, so other ranks are written as the contraction and the bias as an addition."""
    x, w = shape_of(input), shape_of(weight)
    if len(w) != 2:
        raise Rejection("RANK_UNSUPPORTED", f"linear with a weight of rank {len(w)}; it must be 2")
    shape = (*x[:-1], w[0])
    if len(x) in (2, 3):
        product = Call("linear", (input, weight), None, shape)
    else:
        batch = "abcdefg"[:len(x) - 1]
        product = Call("einsum", (input, weight), f'"{batch}k,nk->{batch}n"', shape)
    if bias is None:
        return product
    # PyTorch fails when it runs a bias that enlarges the result, but may capture it.
    b = shape_of(bias)
    if len(b) > len(shape) or any(e not in (1, s) for e, s in zip(reversed(b), reversed(shape))):
        raise Rejection("ARGUMENT_UNSUPPORTED", f"linear with a bias of shape {list(b)} for a result of shape {list(shape)}",
                        "Use a bias with one element per output.")
    return Call("add", (product, bias), None, shape)


def pointwise(function: str, self, omitted: str | None = None) -> Call:
    return Call(function, (self,), None, shape_of(self), omitted)


def gelu(self, approximate) -> Call:
    return pointwise("gelu", self, None if approximate == "none" else f"approximate={approximate}")


def softmax(self, dim, dtype) -> Call:
    if dtype not in (None, torch.float32):
        raise Rejection("ARGUMENT_UNSUPPORTED", "softmax with another dtype than its input")
    shape = shape_of(self)
    if not shape:
        raise Rejection("RANK_UNSUPPORTED", "softmax of a tensor of rank 0")
    # PyTorch fails on another axis when it runs, but captures it.
    if not -len(shape) <= dim < len(shape):
        raise Rejection("ARGUMENT_UNSUPPORTED", f"softmax along axis {dim} of a tensor of rank {len(shape)}")
    return Call("softmax", (self,), f"axis={dim % len(shape)}", shape)


def normalization(function: str, input, normalized_shape, weight, bias, eps) -> Call:
    """Statistics over the last axes. Capture refuses a weight or bias of another shape."""
    if bias is not None and weight is None:
        raise Rejection("ARGUMENT_UNSUPPORTED", f"{function} with a bias and no weight", "Add the bias afterwards.")
    shape = shape_of(input)
    axes = list(range(len(shape) - len(normalized_shape), len(shape)))
    # Without an epsilon in either, nothing is left out.
    omitted = None if eps == 0 else f"eps={eps}" if eps is not None else "eps, at PyTorch's default for the dtype"
    return Call(function, tuple(x for x in (input, weight, bias) if x is not None),
                f"axis={axes[0] if len(axes) == 1 else axes}", shape, omitted,
                "TileCone does not count its addition, one FLOP per normalized group")


def is_dropout(node: torch.fx.Node) -> bool:
    """`dropout` and its variants, in place or not. In place, dropout that is off writes nothing."""
    name = str(node.target).removeprefix("aten.").removesuffix(".default").rstrip("_")
    return name in ("dropout", "feature_dropout", "alpha_dropout", "feature_alpha_dropout")


def returns_its_input(node: torch.fx.Node) -> bool:
    """Dropout that is off, and `x.float()` where x is float32: PyTorch returns the same
    tensor, not a copy."""
    if is_dropout(node):
        a = bind(node)
        # PyTorch refuses to run another p even when dropout is off, but captures it.
        return 0 <= a["p"] <= 1 and (not a["train"] or a["p"] == 0)
    if str(node.target) != "aten.to.dtype":
        return False
    a = bind(node)
    return not a["copy"] and a["memory_format"] is None and a["self"].meta["val"].dtype == a["dtype"]


def cast(self, dtype, non_blocking, copy, memory_format) -> Call:
    """A copy with the same dtype. Any other result dtype is reported by the check on every
    tensor."""
    if memory_format is not None:
        raise Rejection("ARGUMENT_UNSUPPORTED", "a cast with a memory format")
    return Call("identity", (self,), None, shape_of(self))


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


def last_two_swapped(self) -> Call:
    rank = len(shape_of(self))
    return _permute(self, [*range(rank - 2), rank - 1, rank - 2])


def matrix_transpose(self) -> Call:
    """`x.t()` and `x.T`, which agree on a matrix and differ on other ranks."""
    if len(shape_of(self)) != 2:
        raise Rejection("RANK_UNSUPPORTED", f"transpose of rank {len(shape_of(self))} without named axes",
                        "Use permute or transpose(dim0, dim1).")
    return _permute(self, [1, 0])


def slicing(self, dim, start, end, step) -> Call:
    """One axis, as PyTorch captures it. Bounds are written as the elements they select."""
    shape = list(shape_of(self))
    dim %= len(shape)
    start, end, step = slice(start, end, step).indices(shape[dim])
    items = [":"] * len(shape)
    if (start, end, step) != (0, shape[dim], 1):
        items[dim] = f"{start}:{end}" + (f":{step}" if step != 1 else "")
    shape[dim] = len(range(start, end, step))
    return Call("slice", (self,), ", ".join(items), tuple(shape))


def contiguous(self, memory_format) -> Call:
    # The schema gives its default as the number of the format, which is 0.
    if memory_format not in (0, torch.contiguous_format):
        raise Rejection("ARGUMENT_UNSUPPORTED", "contiguous with a memory format")
    return Call("contiguous", (self,), None, shape_of(self))


def reshape(node, self, **_) -> Call:
    """Reshape, view and the operations that add, remove or merge axes keep row-major
    logical order whatever the storage order is, which is the DSL's rule. The captured shape
    is written, so a -1 is already resolved."""
    shape = shape_of(node)
    return Call("reshape", (self,), str(list(shape)), shape)


def squeeze(node, self, dim) -> Call:
    # PyTorch fails on a repeated axis when it runs, but captures it.
    rank = max(len(shape_of(self)), 1)
    if len({d % rank for d in dim}) < len(dim):
        raise Rejection("ARGUMENT_UNSUPPORTED", "squeeze with a repeated axis")
    return reshape(node, self)


# expand_as, view_as and reshape_as are absent on purpose. They read only the shape of their
# second operand, so its producer would be left without a consumer, which the DSL takes for a
# result.
MAPPINGS: dict[str, Callable[..., Call]] = {
    "aten.matmul.default": lambda node, **a: matmul(**a),
    "aten.linear.default": lambda node, **a: linear(**a),
    "aten.mm.default": lambda node, self, mat2: matmul(self, mat2),
    "aten.bmm.default": lambda node, self, mat2: matmul(self, mat2),
    "aten.scaled_dot_product_attention.default": lambda node, **a: attention(**a),
    "aten.relu.default": lambda node, self: pointwise("relu", self),
    "aten.abs.default": lambda node, self: pointwise("abs", self),
    "aten.neg.default": lambda node, self: pointwise("negative", self),
    "aten.exp.default": lambda node, self: pointwise("exp", self),
    "aten.log.default": lambda node, self: pointwise("log", self),
    "aten.sqrt.default": lambda node, self: pointwise("sqrt", self),
    "aten.rsqrt.default": lambda node, self: pointwise("rsqrt", self),
    "aten.sigmoid.default": lambda node, self: pointwise("sigmoid", self),
    "aten.tanh.default": lambda node, self: pointwise("tanh", self),
    "aten.silu.default": lambda node, self: pointwise("silu", self),
    "aten.gelu.default": lambda node, **a: gelu(**a),
    "aten.pow.Tensor_Scalar": lambda node, self, exponent: binary("pow", self, exponent),
    "aten.pow.Tensor_Tensor": lambda node, self, exponent: binary("pow", self, exponent),
    "aten.pow.Scalar": lambda node, self, exponent: binary("pow", self, exponent),
    "aten.softmax.int": lambda node, **a: softmax(**a),
    # cudnn_enable selects a kernel.
    "aten.layer_norm.default": lambda node, input, normalized_shape, weight, bias, eps, cudnn_enable:
        normalization("layer_norm", input, normalized_shape, weight, bias, eps),
    "aten.rms_norm.default": lambda node, input, normalized_shape, weight, eps:
        normalization("rms_norm", input, normalized_shape, weight, None, eps),
    "aten.to.dtype": lambda node, **a: cast(**a),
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
    "aten.mT.default": lambda node, **a: last_two_swapped(**a),
    "aten.reshape.default": reshape,
    "aten.view.default": reshape,
    "aten.unsqueeze.default": reshape,
    "aten.squeeze.default": reshape,
    "aten.squeeze.dim": reshape,
    "aten.squeeze.dims": squeeze,
    "aten.flatten.using_ints": reshape,
    "aten.unflatten.int": reshape,
    "aten.slice.Tensor": lambda node, **a: slicing(**a),
    # `x[:, :]` and `x[...]`, which select everything.
    "aten.alias.default": lambda node, self: Call("identity", (self,), None, shape_of(self)),
    "aten.contiguous.default": lambda node, **a: contiguous(**a),
}


HINTS = {
    "aten.to.device": "Every tensor here is on the CPU. Use x.to(torch.float32), or leave it out.",
    "aten.type_as.default": "Every tensor here is float32, so leave it out.",
    "aten.square.default": "Use x * x.",
    "aten.log_softmax.int": "Use x - x.logsumexp(dim, keepdim=True).",
    "aten.expand_as.default": "Use x.expand(y.shape).",
    "aten.view_as.default": "Use x.view(y.shape).",
    "aten.reshape_as.default": "Use x.reshape(y.shape).",
    "aten.select.int": "An index drops its axis. Use x[i:i + 1], or x[-1:] for the last, then reshape.",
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
