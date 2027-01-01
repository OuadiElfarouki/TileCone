import array
import functools
import itertools
import math
import random

import pytest
import torch
import torch.nn as nn

import tilecone
from tilecone import ExportError, _capture
from tilecone._program import Source

import fixtures


def t(*shape, dtype=torch.float32):
    return torch.ones(shape, dtype=dtype)


def codes(target, *args) -> list[str]:
    with pytest.raises(ExportError) as failure:
        tilecone.capture(target, args)
    assert all(d.severity == "error" for d in failure.value.diagnostics)
    return [d.code for d in failure.value.diagnostics]


def body(program) -> list[str]:
    return [line for line in program.dsl.splitlines() if not line.startswith("#")]


# ---------------------------------------------------------------- translation


def test_mlp_source():
    assert body(tilecone.capture(fixtures.MLP(), (t(3, 5),))) == [
        "X = Tensor(3, 5, dtype=float32)",
        "W1 = Parameter(5, 7, dtype=float32)",
        "W2 = Parameter(7, 2, dtype=float32)",
        "matmul_1 = matmul(X, W1)",
        "relu_1 = relu(matmul_1)",
        "matmul_2 = matmul(relu_1, W2)",
    ]


@pytest.mark.parametrize("function, shape, line", [
    (lambda x: x + x, (3, 5), "add_1 = add(x, x)"),
    (lambda x: torch.add(x, x, alpha=1), (3, 5), "add_1 = add(x, x)"),
    (lambda x: x * x, (3, 5), "multiply_1 = multiply(x, x)"),
    (lambda x: torch.relu(x), (3, 5), "relu_1 = relu(x)"),
    (lambda x: torch.relu(x), (), "relu_1 = relu(x)"),
    (lambda x: torch.mm(x, x), (4, 4), "matmul_1 = matmul(x, x)"),
    (lambda x: x.permute(2, 0, 1), (2, 3, 5), "permute_dims_1 = permute_dims(x, [2, 0, 1])"),
    (lambda x: x.permute(-1, 0, -2), (2, 3, 5), "permute_dims_1 = permute_dims(x, [2, 0, 1])"),
    (lambda x: x.transpose(-1, 0), (2, 3, 5), "permute_dims_1 = permute_dims(x, [2, 1, 0])"),
    (lambda x: x.t(), (3, 5), "permute_dims_1 = permute_dims(x, [1, 0])"),
    (lambda x: x.T, (3, 5), "permute_dims_1 = permute_dims(x, [1, 0])"),
    (lambda x: x.mT, (3, 5), "permute_dims_1 = permute_dims(x, [1, 0])"),
    (lambda x: x.reshape(-1, 3), (2, 3, 5), "reshape_1 = reshape(x, [10, 3])"),
    (lambda x: x.view(30), (2, 3, 5), "reshape_1 = reshape(x, [30])"),
    (lambda x: x.reshape(()), (1,), "reshape_1 = reshape(x, [])"),
    (lambda x: x.unsqueeze(-1), (3, 5), "reshape_1 = reshape(x, [3, 5, 1])"),
    (lambda x: x[:, None], (3, 5), "reshape_1 = reshape(x, [3, 1, 5])"),
    (lambda x: x.squeeze(), (1, 3, 1), "reshape_1 = reshape(x, [3])"),
    (lambda x: x.squeeze(-1), (1, 3, 1), "reshape_1 = reshape(x, [1, 3])"),
    (lambda x: x.squeeze((0, 2)), (1, 3, 1), "reshape_1 = reshape(x, [3])"),
    (lambda x: x.flatten(1), (2, 3, 5), "reshape_1 = reshape(x, [2, 15])"),
    (lambda x: x.unflatten(-1, (2, -1)), (3, 4), "reshape_1 = reshape(x, [3, 2, 2])"),
    (lambda x: x[1:3], (4, 5), "slice_1 = x[1:3, :]"),
    (lambda x: x[..., -2:], (4, 5), "slice_1 = x[:, 3:5]"),
    (lambda x: x[:, 1:99], (4, 5), "slice_1 = x[:, 1:5]"),
    (lambda x: x[:, ::2], (4, 5), "slice_1 = x[:, 0:5:2]"),
    (lambda x: x[:], (4, 5), "slice_1 = x[:, :]"),
    (lambda x: x[:, :], (4, 5), "identity_1 = identity(x)"),
    (lambda x: x.to(torch.float32, copy=True), (3, 5), "identity_1 = identity(x)"),
    (lambda x: -x, (3, 5), "negative_1 = negative(x)"),
    (lambda x: torch.exp(x), (3, 5), "exp_1 = exp(x)"),
    (lambda x: torch.rsqrt(x), (3, 5), "rsqrt_1 = rsqrt(x)"),
    (lambda x: nn.functional.silu(x), (3, 5), "silu_1 = silu(x)"),
    (lambda x: nn.functional.gelu(x), (3, 5), "gelu_1 = gelu(x)"),
    (lambda x: x ** x, (3, 5), "pow_1 = pow(x, x)"),
    (lambda x: x.softmax(-1), (3, 5), "softmax_1 = softmax(x, axis=1)"),
    (lambda x: torch.softmax(x, 0, dtype=torch.float32), (3, 5), "softmax_1 = softmax(x, axis=0)"),
    (lambda x: nn.functional.layer_norm(x, (5,), eps=0.0), (3, 5), "layer_norm_1 = layer_norm(x, axis=1)"),
    (lambda x: x.expand(2, -1, 5), (3, 1), "broadcast_to_1 = broadcast_to(x, [2, 3, 5])"),
    (lambda x: torch.broadcast_to(x, (2, 3)), (), "broadcast_to_1 = broadcast_to(x, [2, 3])"),
    (lambda x: x.sum(), (3, 5), "sum_1 = sum(x)"),
    (lambda x: x.sum(dim=[]), (3, 5), "sum_1 = sum(x)"),
    (lambda x: x.sum(), (), "sum_1 = sum(x)"),
    (lambda x: x.sum(0, keepdim=True), (), "sum_1 = sum(x)"),
    (lambda x: x.sum(None, keepdim=True), (3, 5), "sum_1 = sum(x, keepdims=true)"),
    (lambda x: x.sum((-1, 0)), (2, 3, 5), "sum_1 = sum(x, axis=[0, 2])"),
    (lambda x: x.sum(0, dtype=torch.float32), (3, 5), "sum_1 = sum(x, axis=0)"),
    (lambda x: x.mean(), (3, 5), "mean_1 = mean(x)"),
    (lambda x: x.mean(-1, keepdim=True), (3, 5), "mean_1 = mean(x, axis=1, keepdims=true)"),
    (lambda x: x.prod(), (3, 5), "prod_1 = prod(x)"),
    (lambda x: x.prod(-2), (3, 5), "prod_1 = prod(x, axis=0)"),
    (lambda x: x.amax(1), (3, 5), "max_1 = max(x, axis=1)"),
    (lambda x: x.amax(), (3, 5), "max_1 = max(x)"),
    (lambda x: x.max(), (3, 5), "max_1 = max(x)"),
    (lambda x: x.amin(0), (3, 5), "min_1 = min(x, axis=0)"),
    (lambda x: x.min(), (3, 5), "min_1 = min(x)"),
    (lambda x: x.logsumexp(1, keepdim=True), (3, 5), "logsumexp_1 = logsumexp(x, axis=1, keepdims=true)"),
    (lambda x: x.split(2, -1)[1], (3, 5), "slice_1 = x[:, 2:4]"),
    (lambda x: x.split(2, -1)[2], (3, 5), "slice_1 = x[:, 4:5]"),
    (lambda x: x.split([1, 4], 1)[-1], (3, 5), "slice_1 = x[:, 1:5]"),
    (lambda x: x.chunk(2, dim=1)[1], (3, 5), "slice_1 = x[:, 3:5]"),
    (lambda x: x[0], (1, 5), "reshape_1 = reshape(x, [5])"),
    (lambda x: torch.cat([x, x], -1), (3, 5), "concat_1 = concat([x, x], axis=1)"),
])
def test_each_mapping(function, shape, line):
    program = tilecone.capture(function, (t(*shape),))
    assert body(program)[1:] == [line]
    assert program.output == line.split(" ")[0]


@pytest.mark.parametrize("function, line", [
    (lambda x, y: x + y, "add_1 = add(x, y)"),
    (lambda x, y: y - x, "subtract_1 = subtract(y, x)"),
    (lambda x, y: x * y, "multiply_1 = multiply(x, y)"),
    (lambda x, y: x / y, "divide_1 = divide(x, y)"),
    (lambda x, y: torch.maximum(x, y), "maximum_1 = maximum(x, y)"),
    (lambda x, y: torch.minimum(y, x), "minimum_1 = minimum(y, x)"),
])
@pytest.mark.parametrize("a, b, shape", [
    ((3, 5), (3, 5), (3, 5)), ((3, 5), (5,), (3, 5)), ((3, 1), (2, 1, 5), (2, 3, 5)), ((3, 5), (), (3, 5)),
])
def test_broadcasting(function, line, a, b, shape):
    program = tilecone.capture(function, (t(*a), t(*b)))
    assert body(program)[2:] == [line]
    assert program.operations[0].shape == shape


@pytest.mark.parametrize("function, line", [
    (lambda x: x * 0.5, "multiply_1 = multiply(x, 0.5)"),
    (lambda x: 2 + x, "add_1 = add(x, 2)"),
    (lambda x: x - 1, "subtract_1 = subtract(x, 1)"),
    (lambda x: 1 - x, "subtract_1 = subtract(1, x)"),
    (lambda x: x * -1e-06, "multiply_1 = multiply(x, -1e-06)"),
    (lambda x: x / x.shape[0], "divide_1 = divide(x, 3)"),
    (lambda x: x * True, "multiply_1 = multiply(x, 1)"),
])
def test_a_number_is_an_operand(function, line):
    program = tilecone.capture(function, (t(3, 5),))
    assert body(program)[1:] == [line]
    assert [i.name for i in program.inputs] == ["x"] and program.diagnostics == ()
    assert program.operations[0].operands == tuple(line.split("(")[1][:-1].split(", "))


@pytest.mark.parametrize("number", [math.inf, -math.inf, math.nan])
def test_a_number_without_a_literal_is_rejected(number):
    with pytest.raises(ExportError) as failure:
        tilecone.capture(lambda x: x * number, (t(3),))
    [problem] = failure.value.diagnostics
    assert problem.code == "ARGUMENT_UNSUPPORTED" and "rank 0" in str(problem)
    given = tilecone.capture(lambda x, y: x * y, (t(3), torch.tensor(number)))
    assert body(given)[-1] == "multiply_1 = multiply(x, y)"


@pytest.mark.parametrize("shape, line", [
    ((3, 5), "linear_1 = linear(input, weight)"),
    ((2, 3, 5), "linear_1 = linear(input, weight)"),
    ((5,), 'einsum_1 = einsum("k,nk->n", input, weight)'),
    ((2, 2, 3, 5), 'einsum_1 = einsum("abck,nk->abcn", input, weight)'),
])
def test_linear(shape, line):
    program = tilecone.capture(nn.Linear(5, 7, bias=False), (t(*shape),))
    assert body(program)[1:] == ["weight = Parameter(7, 5, dtype=float32)", line]
    assert program.operations[0].shape == (*shape[:-1], 7) and program.diagnostics == ()

    biased = tilecone.capture(nn.Linear(5, 7), (t(*shape),))
    product = line.split(" ")[0]
    split = f"written as {product.split('_')[0]} and add, so {product} is an intermediate that TileCone counts"
    assert body(biased)[3:] == [line, f"add_1 = add({product}, bias)  # {split}"]
    assert biased.output == "add_1"
    assert {(o.target, o.node) for o in biased.operations} == {("aten.linear.default", "linear")}
    assert [(d.code, d.message) for d in biased.diagnostics] == [("OPERATION_SPLIT", split)]


@pytest.mark.parametrize("left, right, line", [
    ((2, 3, 5), (2, 5, 7), "matmul_1 = matmul(x, y)"),
    ((2, 4, 3, 5), (2, 4, 5, 7), "matmul_1 = matmul(x, y)"),
    # Batch axes that one operand lacks, and more than the DSL's matmul takes.
    ((2, 3, 5), (5, 7), 'einsum_1 = einsum("amk,kn->amn", x, y)'),
    ((3, 5), (2, 5, 7), 'einsum_1 = einsum("mk,akn->amn", x, y)'),
    ((2, 4, 3, 5), (4, 5, 7), 'einsum_1 = einsum("abmk,bkn->abmn", x, y)'),
    ((2, 1, 4, 3, 5), (2, 1, 4, 5, 7), 'einsum_1 = einsum("abcmk,abckn->abcmn", x, y)'),
])
def test_batched_matmul(left, right, line):
    assert body(tilecone.capture(lambda x, y: x @ y, (t(*left), t(*right))))[-1] == line


def test_attention_is_written_out():
    args = (t(2, 3, 4), t(2, 5, 4), t(2, 5, 6))
    program = tilecone.capture(lambda q, k, v: nn.functional.scaled_dot_product_attention(q, k, v), args)
    assert body(program)[3:] == [
        "permute_dims_1 = permute_dims(k, [0, 2, 1])",
        "matmul_1 = matmul(q, permute_dims_1)",
        "multiply_1 = multiply(matmul_1, 0.5)",
        "softmax_1 = softmax(multiply_1, axis=2)",
        "matmul_2 = matmul(softmax_1, v)  # written as permute_dims, matmul, multiply, softmax and matmul, so "
        "permute_dims_1, matmul_1, multiply_1, softmax_1 are intermediates that TileCone counts. PyTorch may run "
        "scaled_dot_product_attention as one kernel that never writes them",
    ]
    [split] = [d for d in program.diagnostics if d.code == "OPERATION_SPLIT"]
    assert body(program)[-1].endswith(f"  # {split.message}")
    # Written by hand, the same operations are captured one by one, so nothing is split.
    by_hand = tilecone.capture(lambda q, k, v: (q @ k.mT * 0.5).softmax(-1) @ v, args)
    assert body(program)[:-1] + ["matmul_2 = matmul(softmax_1, v)"] == body(by_hand)


def test_causal_attention_is_one_operation():
    args = (t(2, 3, 4), t(2, 5, 4), t(2, 5, 6))
    hidden = "its scores, [2, 3, 5] with the masked ones, are computed inside it, and TileCone neither shows nor counts them"
    for scale, clause in ((None, ""), (0.5, "without scale=0.5; ")):
        program = tilecone.capture(lambda q, k, v: attend(q, k, v, is_causal=True, scale=scale), args)
        assert body(program)[3:] == [
            f"scaled_dot_product_attention_1 = scaled_dot_product_attention(q, k, v, is_causal=true)  # {clause}{hidden}"]
        assert ("ARGUMENT_OMITTED" in [d.code for d in program.diagnostics]) == bool(clause)
        [found] = [d for d in program.diagnostics if d.code == "INTERMEDIATE_NOT_COUNTED"]
        assert found.message == f"scaled_dot_product_attention_1: {hidden}"


@pytest.mark.parametrize("module", [
    nn.TransformerEncoderLayer(8, 2, 16, batch_first=True),
    type("Attention", (nn.MultiheadAttention,), {"forward": lambda self, x, src_mask, is_causal: nn.MultiheadAttention.forward(
        self, x, x, x, attn_mask=src_mask, is_causal=is_causal, need_weights=False)[0]})(8, 2, batch_first=True),
])
def test_the_library_modules_reach_causal_attention(module):
    """They ask for the mask as a tensor too, and do not read it."""
    program = tilecone.capture(module.eval(), (t(2, 3, 8), nn.Transformer.generate_square_subsequent_mask(3)), {"is_causal": True})
    assert "scaled_dot_product_attention" in [o.function for o in program.operations]
    assert not any("src_mask" in o.operands for o in program.operations)
    assert any("does not use input src_mask" in d.message for d in program.diagnostics)


@pytest.mark.parametrize("masked", [
    lambda x: (x @ x.mT).masked_fill(torch.ones(3, 3).tril() == 0, -math.inf).softmax(-1) @ x,
    lambda x: attend(x, x, x, attn_mask=torch.ones(3, 3).tril().bool()),
])
def test_a_written_mask_is_rejected_with_the_call_to_use(masked):
    with pytest.raises(ExportError) as failure:
        tilecone.capture(masked, (t(3, 4),))
    assert any("is_causal=True" in (d.hint or "") for d in failure.value.diagnostics)


def test_attention_as_one_call_has_the_tensors_of_the_written_one():
    x = (t(2, 16, 64),)
    programs = [tilecone.capture(m(64, 4).eval(), x) for m in (fixtures.MultiHead, fixtures.FusedMultiHead)]
    assert [len(p.inputs) + len(p.operations) for p in programs] == [30, 30]


def test_dropout_that_is_off_is_left_out():
    off = [nn.Dropout(0.1), nn.Dropout(0.1, inplace=True), nn.Dropout1d(0.1), nn.AlphaDropout(0.1), nn.FeatureAlphaDropout(0.1)]
    for module in [*(nn.Sequential(nn.ReLU(), d).eval() for d in off), nn.Sequential(nn.ReLU(), nn.Dropout(0.0))]:
        program = tilecone.capture(module, (t(2, 3, 5),))
        assert body(program)[1:] == ["relu_1 = relu(input)"] and program.diagnostics == ()


def test_a_bias_must_fit_the_result():
    linear = lambda x, w, b: nn.functional.linear(x, w, b)
    assert tilecone.capture(linear, (t(3, 5), t(7, 5), t(3, 7))).operations[-1].shape == (3, 7)
    # PyTorch does not run the first two. It runs the third, whose result has rank 1.
    assert codes(linear, t(1, 1, 5), t(7, 5), t(3, 7)) == ["ARGUMENT_UNSUPPORTED"]
    assert codes(linear, t(5), t(7, 5), t(3, 7)) == ["ARGUMENT_UNSUPPORTED"]
    assert codes(linear, t(5), t(7, 5), t(1, 7)) == ["ARGUMENT_UNSUPPORTED"]


NOT_COUNTED = "TileCone does not count its addition, one FLOP per normalized group"


@pytest.mark.parametrize("module, shape, line, omitted", [
    (nn.LayerNorm(5), (3, 5), "layer_norm_1 = layer_norm(input, weight, bias, axis=1)", "eps=1e-05"),
    (nn.LayerNorm(5, bias=False, eps=1e-6), (3, 5), "layer_norm_1 = layer_norm(input, weight, axis=1)", "eps=1e-06"),
    (nn.LayerNorm((3, 5), elementwise_affine=False), (2, 3, 5), "layer_norm_1 = layer_norm(input, axis=[1, 2])", "eps=1e-05"),
    (nn.RMSNorm(5, eps=1e-6), (2, 3, 5), "rms_norm_1 = rms_norm(x, weight, axis=2)", "eps=1e-06"),
    (nn.RMSNorm(5), (3, 5), "rms_norm_1 = rms_norm(x, weight, axis=1)", "eps, at PyTorch's default for the dtype"),
    (nn.GELU(approximate="tanh"), (3, 5), "gelu_1 = gelu(input)", "approximate=tanh"),
])
def test_an_argument_that_changes_only_values_is_reported(module, shape, line, omitted):
    program = tilecone.capture(module, (t(*shape),))
    # TileCone charges either gelu alike, but would charge an epsilon's addition, and the file says so.
    cost = [NOT_COUNTED] if omitted.startswith("eps") else []
    assert body(program)[-1] == f"{line}  # {'; '.join([f'without {omitted}', *cost])}"
    [found] = program.diagnostics
    assert found.code == "ARGUMENT_OMITTED" and omitted in found.message
    assert (NOT_COUNTED in found.message) == bool(cost)


def test_a_cast_to_the_same_dtype_is_the_same_tensor():
    program = tilecone.capture(lambda x: (x.float() * x).float(), (t(3, 5),))
    assert body(program)[1:] == ["multiply_1 = multiply(x, x)"]
    assert program.output == "multiply_1" and program.diagnostics == ()
    assert codes(lambda x: x.float(), t(3)) == ["OUTPUT_IS_INPUT"]


def test_contiguous_copies_only_what_is_not():
    program = tilecone.capture(lambda x: x.t().contiguous(), (t(3, 5),))
    assert body(program)[1:] == ["permute_dims_1 = permute_dims(x, [1, 0])", "contiguous_1 = contiguous(permute_dims_1)"]
    # PyTorch returns the same tensor here and captures nothing.
    assert codes(lambda x: x.contiguous(), t(3, 5)) == ["OUTPUT_IS_INPUT"]


def test_operand_order():
    square = (t(4, 4), t(4, 4))
    assert body(tilecone.capture(lambda a, b: a @ b, square))[-1] == "matmul_1 = matmul(a, b)"
    assert body(tilecone.capture(lambda a, b: b @ a, square))[-1] == "matmul_1 = matmul(b, a)"


def test_lines_point_at_statements_and_source():
    program = tilecone.capture(fixtures.MLP(), (t(3, 5),))
    lines = program.dsl.splitlines()
    for entry in [*program.inputs, *program.operations]:
        assert lines[entry.line - 1].startswith(entry.name + " = ")
    assert [o.target for o in program.operations] == ["aten.matmul.default", "aten.relu.default", "aten.matmul.default"]
    assert all(o.location.startswith("fixtures.py:") for o in program.operations)


def test_equal_weights_stay_two_and_a_tied_weight_is_one():
    class Two(nn.Module):
        def __init__(self, tied):
            super().__init__()
            self.a = nn.Parameter(t(4, 4))
            self.b = self.a if tied else nn.Parameter(t(4, 4))

        def forward(self, x):
            return x @ self.a @ self.b

    apart = tilecone.capture(Two(False), (t(3, 4),))
    assert [i.name for i in apart.inputs] == ["x", "a", "b"]
    assert apart.diagnostics == ()
    tied = tilecone.capture(Two(True), (t(3, 4),))
    assert [i.name for i in tied.inputs] == ["x", "a"]
    assert [o.operands[1] for o in tied.operations] == ["a", "a"]
    assert [d.code for d in tied.diagnostics] == ["PARAMETER_HAS_TWO_NAMES"]


def test_unused_values_are_reported():
    def f(x, spare, flag=True):
        torch.exp(x)
        return x + x

    program = tilecone.capture(f, (t(3), t(2)))
    assert [o.function for o in program.operations] == ["add"]
    assert [i.name for i in program.inputs] == ["x", "spare"]
    assert sorted(d.code for d in program.diagnostics) == ["ARGUMENT_DEFAULTED", "INPUT_UNUSED", "OPERATION_DROPPED"]


def test_a_parameter_the_call_does_not_read_is_reported():
    class Spare(fixtures.Inner):
        def __init__(self):
            super().__init__()
            self.spare = nn.Parameter(t(2))
            self.tied = self.weight

    program = tilecone.capture(Spare(), (t(3, 4),))
    assert [i.name for i in program.inputs] == ["x", "weight"]
    assert [d.code for d in program.diagnostics] == ["PARAMETER_HAS_TWO_NAMES", "PARAMETER_NOT_READ"]
    assert "spare" in program.diagnostics[1].message and "tied" not in program.diagnostics[1].message


def test_a_dropped_consumer_does_not_hide_the_output():
    def f(x):
        y = x + x
        torch.relu(y)
        return y

    assert tilecone.capture(f, (t(3),)).output == "add_1"


def test_hooks_are_part_of_the_computation():
    module = nn.ReLU()
    module.register_forward_hook(lambda m, i, o: o + o)
    assert [o.function for o in tilecone.capture(module, (t(3),)).operations] == ["relu", "add"]


def test_star_arguments_and_mode():
    program = tilecone.capture(lambda *xs: xs[0] + xs[1], (t(3), t(3)))
    assert [i.name for i in program.inputs] == ["xs_0", "xs_1"]
    assert "Module mode" not in program.dsl
    assert "# Module mode: eval." in tilecone.capture(nn.ReLU().eval(), (t(3),)).dsl
    assert "# Module mode: training." in tilecone.capture(nn.ReLU(), (t(3),)).dsl


@pytest.mark.parametrize("function, row", [
    (lambda x: x[1], "1:2, :"), (lambda x: x[-1], "2:3, :"), (lambda x: x.select(1, 2), ":, 2:3"), (lambda x: x.unbind()[2], "2:3, :"),
])
def test_an_index_is_a_slice_and_a_reshape(function, row):
    program = tilecone.capture(function, t(3, 5))
    kept = [5] if row.endswith(":") else [3]
    assert body(program)[1:] == [f"slice_1 = x[{row}]", f"reshape_1 = reshape(slice_1, {kept})  # written as slice and "
                                 "reshape, so slice_1 is an intermediate that TileCone counts"]


def test_stack_adds_the_axis_before_joining():
    program = tilecone.capture(lambda x, y: torch.stack((x, y), 1), (t(3, 5), t(3, 5)))
    assert body(program)[2:4] == ["reshape_1 = reshape(x, [3, 1, 5])", "reshape_2 = reshape(y, [3, 1, 5])"]
    assert body(program)[4].startswith("concat_1 = concat([reshape_1, reshape_2], axis=1)  # written as")


def test_only_the_parts_of_a_split_that_are_read_are_written():
    program = tilecone.capture(lambda x: torch.relu(x.chunk(3, -1)[1]), t(2, 6))
    assert body(program)[1:] == ["slice_1 = x[:, 2:4]", "relu_1 = relu(slice_1)"] and program.diagnostics == ()
    assert [(o.target, o.node) for o in program.operations][0] == ("aten.chunk.default", "chunk")
    # Nothing reads any part, which is worth saying.
    unread = tilecone.capture(lambda x: (x.unbind(), x + x)[1], t(2, 6))
    assert body(unread)[1:] == ["add_1 = add(x, x)"]
    assert [(d.code, d.target) for d in unread.diagnostics] == [("OPERATION_DROPPED", "aten.unbind.int")]


# ------------------------------------------------- arguments, results, dtypes


def test_one_tensor_is_not_wrapped_in_a_tuple():
    assert tilecone.capture(torch.nn.ReLU(), t(3)).dsl == tilecone.capture(torch.nn.ReLU(), (t(3),)).dsl


def test_arguments_by_name():
    def f(x, scale=None, *rest, flag=False, z, factor=2, **more):
        return (x @ more["w"]) * factor + z if flag else x

    # Declared in the order of the call, not of the signature. The shapes tell them apart.
    program = tilecone.capture(f, t(3, 5), {"w": t(5, 2), "flag": True, "z": t(3, 1), "factor": 3})
    assert body(program) == [
        "x = Tensor(3, 5, dtype=float32)", "w = Tensor(5, 2, dtype=float32)", "z = Tensor(3, 1, dtype=float32)",
        "matmul_1 = matmul(x, w)", "multiply_1 = multiply(matmul_1, 3)", "add_1 = add(multiply_1, z)"]
    assert [d.message.split()[1] for d in program.diagnostics if d.code == "ARGUMENT_FIXED"] == ["flag", "factor"]
    assert [d.message.split()[1] for d in program.diagnostics if d.code == "ARGUMENT_DEFAULTED"][:1] == ["scale"]
    with pytest.raises(ExportError) as failure:
        tilecone.capture(lambda x, y: x, t(3), {"y": [t(3)]})
    assert [d.code for d in failure.value.diagnostics] == ["INPUT_UNSUPPORTED"]


def test_an_argument_by_name_stays_one():
    """A hook and a wrapper can tell `f(x, y)` from `f(x, y=y)`. The shapes cannot."""
    def subtract(a, b):
        return a - b

    @functools.wraps(subtract)
    def swapped(b, a):
        return subtract(a, b)

    x, y = t(3), t(3)
    assert body(tilecone.capture(swapped, (), {"b": y, "a": x})) == [
        "b = Tensor(3, dtype=float32)", "a = Tensor(3, dtype=float32)", "subtract_1 = subtract(a, b)"]

    class Subtract(nn.Module):
        def forward(self, x, y):
            return x - y

    hooked = Subtract()
    hooked.register_forward_pre_hook(lambda module, args: tuple(2 * a for a in args))
    assert body(tilecone.capture(hooked, x, {"y": y}))[2:] == ["multiply_1 = multiply(x, 2)", "subtract_1 = subtract(multiply_1, y)"]
    hooked = Subtract()
    hooked.register_forward_pre_hook(lambda module, args, kwargs: (args, {k: 2 * v for k, v in kwargs.items()}), with_kwargs=True)
    assert body(tilecone.capture(hooked, x, {"y": y}))[2:] == ["multiply_1 = multiply(y, 2)", "subtract_1 = subtract(x, multiply_1)"]


def test_the_order_of_keywords_is_kept():
    def first_for_both(module, args, kwargs):
        first = next(iter(kwargs.values()))
        return args, {"x": first, "y": first}

    class Add(nn.Module):
        def forward(self, x, y):
            return x + y

    module = Add()
    module.register_forward_pre_hook(first_for_both, with_kwargs=True)
    for name, other in ("yx", "xy"):
        program = tilecone.capture(module, (), {name: t(3), other: t(3)})
        assert body(program)[2:] == [f"add_1 = add({name}, {name})"]
        assert [d.message for d in program.diagnostics if d.code == "INPUT_UNUSED"] == [f"the result does not use input {other}"]


def test_one_tensor_for_several_arguments_is_declared_once():
    x = t(4, 4)
    program = tilecone.capture(lambda a, b, c, d: a @ b + c @ d, (x, t(4, 4), x, x))
    assert body(program) == [
        "a = Tensor(4, 4, dtype=float32)  # also passed as c and d", "b = Tensor(4, 4, dtype=float32)",
        "matmul_1 = matmul(a, b)", "matmul_2 = matmul(a, a)", "add_1 = add(matmul_1, matmul_2)"]
    assert [d.code for d in program.diagnostics] == ["ARGUMENTS_ARE_ONE_TENSOR"]


def test_the_result_to_show_is_chosen_by_position():
    def f(x):
        h = torch.relu(x)
        return {"y": h @ x, "rest": (None, h)}

    assert tilecone.capture(f, t(4, 4), output=0).output == "matmul_1"
    program = tilecone.capture(f, t(4, 4), output=1)
    assert body(program)[1:] == ["relu_1 = relu(x)"]
    assert [d.code for d in program.diagnostics] == ["RESULT_LEFT_OUT", "OPERATION_DROPPED"]
    assert ("# The call returns 2 tensors. This program computes the one at position 1. Work that only the others need is "
            "left out.") in program.dsl.splitlines()
    for choice in (None, 2, -1, 1.0, True):
        with pytest.raises(ExportError) as failure:
            tilecone.capture(f, t(4, 4), output=choice)
        [problem] = failure.value.diagnostics
        assert problem.code == "OUTPUT_NOT_CHOSEN" and "0 of shape [4, 4], 1 of shape [4, 4]" in problem.message
    # One tensor, however it is wrapped or repeated, needs no choice.
    for alone in (lambda x: (x + x,), lambda x: {"y": x + x, "n": 3}, lambda x: (x + x, None), lambda x: (x + x,) * 2):
        program = tilecone.capture(alone, t(3))
        assert program.diagnostics == () and "left out" not in program.dsl


HALF = [torch.float16, torch.bfloat16]


@pytest.mark.parametrize("dtype", HALF)
def test_half_precision_is_written_as_such(dtype):
    name = str(dtype).removeprefix("torch.")
    program = tilecone.capture(nn.Sequential(nn.LayerNorm(5), nn.Linear(5, 7), nn.GELU()).to(dtype), t(3, 5, dtype=dtype))
    assert {i.dtype for i in program.inputs} == {o.dtype for o in program.operations} == {name}
    assert body(program)[0] == f"input = Tensor(3, 5, dtype={name})"


def test_casts():
    half = t(3, 5, dtype=torch.bfloat16)
    program = tilecone.capture(lambda x: x.softmax(-1, dtype=torch.float32).to(x.dtype) * x, half)
    assert body(program)[1:4] == [
        "astype_1 = astype(x, dtype=float32)",
        "softmax_1 = softmax(astype_1, axis=1)  # written as astype and softmax, so astype_1 is an intermediate that TileCone counts",
        "astype_2 = astype(softmax_1, dtype=bfloat16)"]
    assert [o.dtype for o in program.operations] == ["float32", "float32", "bfloat16", "bfloat16"]
    # Both sides promote these to float32.
    assert tilecone.capture(lambda x, y: x + y, (half, t(5, dtype=torch.float16))).operations[0].dtype == "float32"
    # PyTorch keeps bfloat16 beside a float32 of rank 0, and joins what TileCone does not.
    assert codes(lambda x, y: x * y, half, t()) == ["DTYPE_UNSUPPORTED"]
    assert codes(lambda x, y: torch.cat((x, y)), half, t(3, 5)) == ["DTYPE_UNSUPPORTED"]


layer_norm = nn.functional.layer_norm


@pytest.mark.parametrize("function, shapes", [
    (lambda x, y: x @ y, [(3, 4), (4, 5)]),
    (lambda x, y: x.mm(y), [(3, 4), (4, 5)]),
    (lambda x, y: x.bmm(y), [(2, 3, 4), (2, 4, 5)]),
    (lambda x, w: nn.functional.linear(x, w), [(3, 4), (2, 4)]),
    (lambda x, w, b: nn.functional.linear(x, w, b), [(3, 4), (2, 4), (2,)]),
    (lambda x, w, b: nn.functional.linear(x, w, b), [(2, 2, 3, 4), (2, 4), (2,)]),
    (lambda x, w, b: layer_norm(x, (4,), w, b), [(3, 4), (4,), (4,)]),
])
def test_products_of_different_dtypes_are_rejected(function, shapes):
    """PyTorch fails when it runs them, and captures some, such as a float32 module on a half input."""
    for dtypes in itertools.product([torch.float32, *HALF], repeat=len(shapes)):
        if len(set(dtypes)) > 1:
            [code] = codes(function, *(t(*s, dtype=d) for s, d in zip(shapes, dtypes)))
            assert code in ("DTYPE_UNSUPPORTED", "CAPTURE_REFUSED")


def test_a_half_input_to_a_float32_module_is_rejected():
    assert codes(nn.Linear(4, 2), t(3, 4, dtype=torch.float16)) == ["DTYPE_UNSUPPORTED"]


def test_meta_tensors_are_enough():
    """Capture reads shapes and dtypes, so neither weights nor inputs need memory."""
    module = nn.Linear(5, 7, device="meta")
    x = torch.empty(3, 5, device="meta")
    assert tilecone.capture(module, x).dsl == tilecone.capture(nn.Linear(5, 7), t(3, 5)).dsl
    assert codes(lambda x, y: x @ y, x, x.t()) == ["INPUTS_SHARE_STORAGE"]


def test_an_input_in_another_storage_order_is_reported():
    flat = [tilecone.capture(nn.Flatten(), x) for x in (t(2, 3, 5).transpose(1, 2), t(2, 5, 3))]
    [note] = flat[0].diagnostics
    assert note.code == "NOT_ROW_MAJOR" and flat[1].diagnostics == ()
    assert body(flat[0]) == [body(flat[1])[0] + "  # not stored in row-major order, which TileCone assumes", body(flat[1])[1]]

    class Transposed(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = nn.Parameter(t(3, 4).mT)

        def forward(self, x):
            return x * self.w.reshape(-1)

    [note] = tilecone.capture(Transposed(), t(12)).diagnostics
    assert note.code == "NOT_ROW_MAJOR" and note.message.startswith("parameter w is")


def groups(module, *args) -> dict[str, int]:
    return {g.name: len(g.operations) for g in tilecone.capture(module.eval(), args or (t(3, 8),)).groups}


class Calls(nn.Module):
    """Submodules `a` and `b`, called as `forward` says."""

    def __init__(self, function, a=None, b=None):
        super().__init__()
        self.function, self.a, self.b = function, a or fixtures.FeedForward(8), b or fixtures.FeedForward(8)

    def forward(self, x):
        return self.function(self, x)


def test_groups_are_the_submodules_with_several_operations():
    program = tilecone.capture(fixtures.Block(8, 2).eval(), t(2, 3, 8))
    named = {g.name: g.operations for g in program.groups}
    assert list(named) == ["attn", "mlp"]
    # A linear layer with a bias is two of them. The parts of `chunk` are the attention's own.
    assert named["mlp"] == ("linear_3", "add_4", "gelu_1", "linear_4", "add_5")
    assert {"slice_1", "slice_2", "slice_3", "softmax_1"} <= {*named["attn"]}
    # The two normalizations and the two sums are the block's own.
    assert {o.name for o in program.operations} - {*named["attn"], *named["mlp"]} == {"layer_norm_1", "layer_norm_2", "add_3", "add_6"}
    # Names are for the page. The DSL has none.
    assert "mlp." not in program.dsl and tilecone.capture(lambda x: torch.relu(x) + 1, t(3)).groups == ()


def test_groups_of_one_wrapped_module_are_the_parts_of_that_module():
    wrapped = nn.Sequential(nn.Sequential(fixtures.Block(8, 2)))
    assert groups(wrapped, t(2, 3, 8)) == {"0.0.attn": 20, "0.0.mlp": 5}
    # A single part that holds everything and has no parts of its own.
    assert groups(nn.Sequential(nn.ReLU(), nn.ReLU())) == {}


def test_each_call_of_a_submodule_is_a_group():
    assert groups(Calls(lambda s, x: s.a(s.a(x) + x))) == {"a": 5, "a (2)": 5}
    # One module under two names goes by one of them.
    shared = fixtures.FeedForward(8)
    assert groups(Calls(lambda s, x: s.b(x) + s.a(x), shared, shared)) == {"b": 5, "a": 5}
    assert groups(Calls(lambda s, x: s.a[1](s.a[0](x) + x), nn.ModuleList([fixtures.FeedForward(8), fixtures.FeedForward(8)]))) == {"a.0": 5, "a.1": 5}
    # Work whose result nothing uses is in no group.
    assert groups(Calls(lambda s, x: (s.a(x), s.b(x) + x)[1])) == {"b": 5}
    # The second call says so even when the first is left out.
    second = tilecone.capture(Calls(lambda s, x: (s.a(x) * 2, s.a(x + 1) * 2)).eval(), t(3, 8), output=1)
    assert [g.name for g in second.groups] == ["a (2)"]


def test_a_group_never_takes_the_name_of_another_module():
    """The result shown needs only `head`, whose own `mlp` is not the model's."""
    class Head(nn.Module):
        def __init__(self):
            super().__init__()
            self.mlp, self.out = fixtures.FeedForward(8), fixtures.FeedForward(8)

        def forward(self, x):
            return self.out(self.mlp(x))

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.head, self.mlp = Head(), fixtures.FeedForward(8)

        def forward(self, x):
            return self.head(x), self.mlp(x)

    assert [g.name for g in tilecone.capture(Model().eval(), t(3, 8), output=0).groups] == ["head.mlp", "head.out"]


class Weights(nn.Module):
    def forward(self, q, k):
        return torch.softmax(q @ k.mT * 0.5, -1)


weights = Weights()


def test_a_module_without_a_path_goes_by_its_class():
    """PyTorch records an expression such as `G['__import_package_dot_layers'].weights`."""
    local = Weights()
    for function in (lambda x: weights(x, x) + 1, lambda x: local(x, x) + 1, lambda x, *, m=local: m(x, x) + 1):
        program = tilecone.capture(function, t(3, 3))
        assert [(g.name, len(g.operations)) for g in program.groups] == [("Weights", 4)]
    def names(function, **options):
        return [g.name for g in tilecone.capture(function, t(3, 3), **options).groups]

    assert names(lambda x: weights(weights(x, x), x)) == ["Weights", "Weights (2)"]
    # Two modules of one class, each called twice.
    assert names(lambda x: weights(local(weights(local(x, x), x), x), x)) == [
        "Weights #1", "Weights #2", "Weights #1 (2)", "Weights #2 (2)"]
    # Alone in the result shown, a module needs no number.
    assert names(lambda x: (weights(x, x) + 1, local(x, x) + 1), output=1) == ["Weights"]
    # One module through two variables is one module.
    same = weights
    assert names(lambda x: weights(same(weights(x, x), x), x)) == ["Weights", "Weights (2)", "Weights (3)"]
    # A module registered under a blank name has none to show.
    blank = nn.Sequential()
    blank.add_module(" ", fixtures.FeedForward(8))
    blank.add_module("b", fixtures.FeedForward(8))
    assert [g.name for g in tilecone.capture(blank.eval(), t(3, 8)).groups] == ["FeedForward", "b"]
    # A path however it is reached, or the class.
    [group] = tilecone.capture(Calls(lambda s, x: s.get_submodule("a")(x) + x).eval(), t(3, 8)).groups
    assert group.name in ("a", "FeedForward")


# ------------------------------------------------------------------ rejection


attend = nn.functional.scaled_dot_product_attention


def write_intermediate(x):
    y = x + x
    y.mul_(x)
    return y


def write_unused(x):
    (x + x).relu_()
    return x * x


@pytest.mark.parametrize("function, args, code", [
    (write_intermediate, (t(3),), "MUTATION"),
    (write_unused, (t(3),), "MUTATION"),
    (lambda x: x.add_(x), (t(3),), "MUTATION"),
    (lambda x: x + torch.rand_like(x), (t(3),), "RANDOM"),
    (lambda x: torch.add(x, x, alpha=2), (t(3),), "ARGUMENT_UNSUPPORTED"),
    (lambda x: torch.sub(x, x, alpha=2), (t(3),), "ARGUMENT_UNSUPPORTED"),
    (lambda x: torch.add(x, 1, alpha=2), (t(3),), "ARGUMENT_UNSUPPORTED"),
    (lambda x: torch.rsub(x, 1, alpha=2), (t(3),), "ARGUMENT_UNSUPPORTED"),
    (lambda x: x * 1j, (t(3),), "DTYPE_UNSUPPORTED"),
    (lambda x: torch.div(x, 2, rounding_mode="floor"), (t(3),), "OPERATION_UNSUPPORTED"),
    (lambda x, y: x.expand_as(y), (t(5), t(3, 5)), "OPERATION_UNSUPPORTED"),
    (lambda x: x.sum(0, dtype=torch.float64), (t(3),), "DTYPE_UNSUPPORTED"),
    (lambda x: x.sum(0), (t(3, dtype=torch.int64),), "DTYPE_UNSUPPORTED"),
    (lambda x: x.sum(0), (t(0, 3),), "SHAPE_EMPTY"),
    (lambda x: x.var(1), (t(3, 5),), "OPERATION_UNSUPPORTED"),
    (lambda x: x[3:1], (t(4, 5),), "SHAPE_EMPTY"),
    (lambda x: x.squeeze((0, -3)), (t(1, 3, 5),), "ARGUMENT_UNSUPPORTED"),
    (lambda x: x.contiguous(memory_format=torch.channels_last), (t(2, 3, 4, 5),), "ARGUMENT_UNSUPPORTED"),
    (lambda x: x.to(torch.float32, memory_format=torch.channels_last), (t(2, 3, 4, 5),), "ARGUMENT_UNSUPPORTED"),
    (lambda x, y: x.view_as(y), (t(2, 6), t(3, 4)), "OPERATION_UNSUPPORTED"),
    (lambda x, w: nn.functional.linear(x, w), (t(3, 5), t(5)), "RANK_UNSUPPORTED"),
    (lambda x: torch.max(x, x), (t(3),), "OPERATION_UNSUPPORTED"),
    (lambda x: x.logsumexp([]), (t(3, 5),), "ARGUMENT_UNSUPPORTED"),
    (lambda x: x * torch.tensor(2.0), (t(3),), "CONSTANT_UNSUPPORTED"),
    (lambda x, y: x @ y, (t(1, 3, 5), t(2, 5, 7)), "ARGUMENT_UNSUPPORTED"),
    (lambda x, y: x @ y, (t(3, 5), t(5)), "RANK_UNSUPPORTED"),
    (lambda x: x.T, (t(2, 3, 5),), "RANK_UNSUPPORTED"),
    (lambda q, v: attend(q, q, v, is_causal=True), (t(2, 3, 4), t(3, 4)), "ARGUMENT_UNSUPPORTED"),
    (lambda q, mask: attend(q, q, q, mask), (t(3, 4), t(3, 3)), "ARGUMENT_UNSUPPORTED"),
    (lambda q: attend(q, q, q, dropout_p=0.1), (t(3, 4),), "RANDOM"),
    # PyTorch runs the next one and returns something else than attention.
    (lambda q, k, v: attend(q, k, v), (t(2, 3, 4), t(2, 5, 4), t(2, 7, 4)), "ARGUMENT_UNSUPPORTED"),
    (lambda q, k: attend(q, k, k), (t(2, 3, 4), t(1, 5, 4)), "ARGUMENT_UNSUPPORTED"),
    (lambda x: torch.dropout(x * x, 2.0, False), (t(3),), "RANDOM"),
    (lambda q: attend(q, q, q, enable_gqa=True), (t(1, 2, 3, 4),), "ARGUMENT_UNSUPPORTED"),
    (nn.Sequential(nn.ReLU(), nn.Dropout(0.1)), (t(3),), "RANDOM"),
    (lambda x: torch.sin(x), (t(3),), "OPERATION_UNSUPPORTED"),
    (lambda x: x.softmax(3), (t(3, 5),), "ARGUMENT_UNSUPPORTED"),
    (lambda x: x.softmax(0), (t(),), "RANK_UNSUPPORTED"),
    (lambda x: x.softmax(0, dtype=torch.float64), (t(3),), "DTYPE_UNSUPPORTED"),
    (lambda x: x.log_softmax(0), (t(3),), "OPERATION_UNSUPPORTED"),
    (lambda x: x.to(torch.float32, copy=True).double(), (t(3),), "DTYPE_UNSUPPORTED"),
    (lambda x, b: nn.functional.layer_norm(x, (5,), None, b), (t(3, 5), t(5)), "ARGUMENT_UNSUPPORTED"),
    (lambda x, w: nn.functional.layer_norm(x, (5,), w), (t(3, 5), t(1)), "CAPTURE_REFUSED"),
    (nn.GroupNorm(2, 4), (t(2, 4, 3),), "OPERATION_UNSUPPORTED"),
    (nn.BatchNorm1d(5), (t(3, 5),), "MUTATION"),
    (lambda x: x.clone(), (t(3),), "OPERATION_UNSUPPORTED"),
    (lambda x: x * x.sum().item(), (t(3),), "OPERATION_UNSUPPORTED"),
    (lambda x: x + x if x.sum() > 0 else x, (t(3),), "CAPTURE_REFUSED"),
    (lambda x: x + x if random.random() < 2 else x, (t(3),), "CAPTURE_REFUSED"),
    (lambda x: torch.relu(x), (t(3, dtype=torch.float64),), "DTYPE_UNSUPPORTED"),
    (lambda x: x.view(torch.int32), (t(3),), "DTYPE_UNSUPPORTED"),
    (lambda x: torch.relu(x), (t(0, 3),), "SHAPE_EMPTY"),
    (lambda x: x, (t(3),), "OUTPUT_IS_INPUT"),
    (lambda x: (x + x, x * x), (t(3),), "OUTPUT_NOT_CHOSEN"),
    (lambda x: x.chunk(2), (t(4),), "OUTPUT_NOT_CHOSEN"),
    (lambda x: None, (t(3),), "OUTPUT_UNSUPPORTED"),
    (lambda x: 3, (t(3),), "OUTPUT_UNSUPPORTED"),
    (lambda x, n: x + x, (t(3), 2), "INPUT_UNSUPPORTED"),
    (lambda x: x + x, (t(3).to_sparse(),), "INPUT_UNSUPPORTED"),
    (lambda x: x + x, (), "INPUT_UNSUPPORTED"),
    (torch.relu, (t(3),), "CALLABLE_UNSUPPORTED"),
    (nn.ReLU().forward, (t(3),), "CALLABLE_UNSUPPORTED"),
])
def test_rejections(function, args, code):
    assert codes(function, *args) == [code]


def test_a_number_divided_by_a_tensor_is_rejected_with_a_hint():
    with pytest.raises(ExportError) as failure:
        tilecone.capture(lambda x: 2 / x, (t(3),))
    [problem] = failure.value.diagnostics
    assert problem.code == "OPERATION_UNSUPPORTED" and "numerator" in problem.hint


def test_a_module_that_cannot_be_inspected_raises_an_export_error():
    module = nn.ReLU()
    module.forward = torch.relu
    assert codes(module, t(3)) == ["CALLABLE_UNSUPPORTED"]


def test_a_module_torch_export_cannot_read_raises_an_export_error():
    class Old(fixtures.Inner):
        def named_parameters(self, prefix="", recurse=True):
            return super().named_parameters(prefix, recurse)

    assert codes(Old(), t(3, 4)) == ["CAPTURE_REFUSED"]


def test_max_along_an_axis_also_returns_indices():
    assert "OPERATION_UNSUPPORTED" in codes(lambda x: x.max(1).values, t(3, 5))


def test_a_sparse_parameter_is_rejected():
    module = fixtures.Inner()
    module.weight = nn.Parameter(t(4, 4).to_sparse())
    assert codes(module, t(3, 4)) == ["INPUT_UNSUPPORTED"]


def test_view_with_another_dtype_of_the_same_size_is_not_a_reshape():
    assert codes(lambda x: x.view(torch.int32).view(torch.float32), t(3)) == ["DTYPE_UNSUPPORTED", "OPERATION_UNSUPPORTED"]


def test_shared_memory_is_rejected():
    a = t(4, 4)
    assert codes(lambda x, y: x @ y, a, a.detach()) == ["INPUTS_SHARE_STORAGE"]
    assert codes(lambda x, y: x + y, a, a.t()) == ["INPUTS_SHARE_STORAGE"]
    module = fixtures.Inner()
    assert codes(module, module.weight.detach()) == ["INPUTS_SHARE_STORAGE"]


def test_shared_memory_behind_two_storage_objects_is_rejected():
    raw = array.array("f", range(12))
    part = lambda first, count: torch.frombuffer(raw, dtype=torch.float32, offset=4 * first, count=count)
    assert codes(lambda x, y: x * y, part(0, 6), part(0, 6)) == ["INPUTS_SHARE_STORAGE"]
    assert codes(lambda x, y: x * y, part(5, 6), part(0, 6)) == ["INPUTS_SHARE_STORAGE"]
    # One storage inside another, with a third tensor in between.
    assert codes(lambda x, y, z: x.sum() + y.sum() + z.sum(), part(0, 12), part(2, 2), part(6, 2)) == ["INPUTS_SHARE_STORAGE"]
    assert tilecone.capture(lambda x, y: x * y, (part(6, 6), part(0, 6)))
    module = fixtures.Inner()
    module.weight = nn.Parameter(part(0, 12)[:4].view(2, 2))
    assert codes(module, part(0, 4).view(2, 2)) == ["INPUTS_SHARE_STORAGE"]


class Empty(fixtures.Inner):
    """A container that holds nothing, which Python takes for false."""

    def __len__(self):
        return 0


def test_a_module_that_is_false_is_checked_like_any_other():
    module = Empty()
    assert not module
    assert codes(module, module.weight.detach()) == ["INPUTS_SHARE_STORAGE"]
    module.again = module.weight
    program = tilecone.capture(module, (t(3, 4),))
    assert [i.role for i in program.inputs] == ["input", "parameter"]
    assert "PARAMETER_HAS_TWO_NAMES" in [d.code for d in program.diagnostics]


def test_autocast_is_rejected():
    with torch.autocast("cpu", dtype=torch.bfloat16):
        assert codes(lambda a, b: a @ b, t(3, 5), t(5, 7)) == ["AUTOCAST_ACTIVE"]

    def inside(a, b):
        with torch.autocast("cpu", dtype=torch.bfloat16):
            return a @ b

    assert "OPERATION_UNSUPPORTED" in codes(inside, t(3, 5), t(5, 7))


class Buffered(nn.Module):
    def __init__(self, write):
        super().__init__()
        self.register_buffer("seen", t(3))
        self.write = write

    def forward(self, x):
        if self.write:
            self.seen += 1
            return x + x
        return x + self.seen


def test_buffers_and_constants_are_rejected():
    assert codes(Buffered(True), t(3)) == ["MUTATION"]
    assert codes(Buffered(False), t(3)) == ["BUFFER_UNSUPPORTED"]
    captured = t(3)
    assert codes(lambda x: x + captured, t(3)) == ["CONSTANT_UNSUPPORTED"]
    module = fixtures.Inner()
    assert codes(lambda x: module(x), t(3, 4)) == ["CONSTANT_UNSUPPORTED"]


class Counter(nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = 0

    def forward(self, x):
        self.calls += 1
        return x + x if self.calls == 1 else x * x


def closure_counter():
    calls = 0

    def f(x):
        nonlocal calls
        calls += 1
        return x + x

    return f


def test_python_state_is_rejected():
    assert codes(Counter(), t(3)) == ["PYTHON_STATE"]
    assert codes(closure_counter(), t(3)) == ["PYTHON_STATE"]

    def local_state(x):
        values = {"x": x}
        values["y"] = x
        return values["x"] + values["y"]

    assert tilecone.capture(local_state, (t(3),))


def test_compiled_module_is_rejected():
    assert codes(torch.compile(nn.ReLU()), t(3)) == ["CALLABLE_UNSUPPORTED"]


def test_every_problem_is_reported_with_its_line():
    def f(x):
        y = torch.sin(x)
        return y.clone()

    with pytest.raises(ExportError) as failure:
        tilecone.capture(f, (t(3),))
    first, second = failure.value.diagnostics
    assert (first.code, second.code) == ("OPERATION_UNSUPPORTED", "OPERATION_UNSUPPORTED")
    start = f.__code__.co_firstlineno
    assert [first.location, second.location] == [f"test_export.py:{start + 1}", f"test_export.py:{start + 2}"]


def test_a_refused_capture_keeps_the_cause_and_shares_nothing_from_it():
    with pytest.raises(ExportError) as failure:
        tilecone.capture(lambda x: x + x if x.sum() > 0 else x, (t(3),))
    assert failure.value.__cause__ is not None
    assert "/" not in str(failure.value)


def test_untested_torch_is_rejected(monkeypatch):
    monkeypatch.setattr(torch, "__version__", "2.99.0")
    assert codes(lambda x: x + x, t(3)) == ["TORCH_UNTESTED"]


def chain(n):
    def f(x):
        for _ in range(n):
            x = torch.relu(x)
        return x

    return f


def test_limits_accept_the_limit_and_reject_one_more(monkeypatch):
    assert len(tilecone.capture(chain(64), (t(3),)).operations) == 64
    assert codes(chain(65), t(3)) == ["LIMIT_OPERATIONS"]
    assert tilecone.capture(lambda x: x + x, (t(*[1] * 8),))
    assert codes(lambda x: x + x, t(*[1] * 9)) == ["LIMIT_RANK"]
    # 33 layers are 33 captured operations and 66 in the DSL.
    layers = lambda n: nn.Sequential(*[nn.Linear(2, 2) for _ in range(n)])
    assert len(tilecone.capture(layers(32), (t(1, 2),)).operations) == 64
    assert codes(layers(33), t(1, 2)) == ["LIMIT_OPERATIONS"]
    # 2^51 elements of 4 bytes are one byte too many.
    assert tilecone.capture(lambda x: x.expand(2**25, 2**25), (t(1),))
    assert codes(lambda x: x.expand(2**26, 2**25), t(1)) == ["LIMIT_TENSOR"]
    assert tilecone.capture(lambda x: x.expand(2**26, 2**25), (t(1, dtype=torch.bfloat16),))
    with monkeypatch.context() as patch:
        patch.setattr(_capture, "MAX_TENSOR_BYTES", 12)
        assert tilecone.capture(lambda x: x + x, (t(3),))
        assert codes(lambda x: x + x, t(4)) == ["LIMIT_TENSOR"]
    monkeypatch.setattr(_capture, "MAX_EDGES", 4)
    assert tilecone.capture(lambda x: x + x + x, (t(3),))
    assert codes(lambda x: x + x + x + x, t(3)) == ["LIMIT_EDGES"]


@pytest.mark.parametrize("clause", ["a; b", "a\nb"])
def test_a_comment_clause_keeps_to_one_line_and_one_clause(clause):
    source = Source([])
    line = source.assign("y", "relu(x)")
    with pytest.raises(ValueError):
        source.comment(line, clause)


def test_an_intermediate_that_only_the_dsl_has_is_limited(monkeypatch):
    """The scores of attention are 8 by 8, between inputs and a result of 8 elements."""
    call = (lambda q, k, v: attend(q, k, v), (t(8, 1), t(8, 1), t(8, 1)))
    monkeypatch.setattr(_capture, "MAX_TENSOR_BYTES", 256)
    assert tilecone.capture(*call)
    monkeypatch.setattr(_capture, "MAX_TENSOR_BYTES", 255)
    with pytest.raises(ExportError) as failure:
        tilecone.capture(*call)
    [problem] = failure.value.diagnostics
    assert problem.code == "LIMIT_TENSOR" and "intermediate" in problem.message
    assert problem.target == "aten.scaled_dot_product_attention.default"


# ------------------------------------------------------- the caller and files


def test_the_caller_is_unchanged():
    module = nn.Sequential(nn.ReLU(), fixtures.Inner().eval())
    x = torch.randn(3, 4)
    before = [v.clone() for v in [x, *module.parameters()]]
    modes = [m.training for m in module.modules()]
    state, python_state = torch.get_rng_state(), random.getstate()
    assert "# Module mode: mixed training and eval." in tilecone.capture(module, (x,)).dsl
    assert all(torch.equal(a, b) for a, b in zip(before, [x, *module.parameters()]))
    assert [m.training for m in module.modules()] == modes
    assert torch.equal(torch.get_rng_state(), state) and random.getstate() == python_state


def test_save_replaces_the_file_or_leaves_it(tmp_path, monkeypatch):
    program = tilecone.capture(lambda x: x + x, (t(3),))
    path = tmp_path / "program.tc"
    path.write_text("before")
    path.chmod(0o640)
    with monkeypatch.context() as patch:
        patch.setattr("os.replace", lambda *_: (_ for _ in ()).throw(OSError("full")))
        with pytest.raises(OSError):
            program.save(path)
    assert path.read_text() == "before" and list(tmp_path.iterdir()) == [path]
    program.save(path)
    assert path.read_bytes() == program.dsl.encode("utf-8")
    assert path.stat().st_mode & 0o777 == 0o640 and list(tmp_path.iterdir()) == [path]


def test_a_saved_file_keeps_the_notices_that_change_figures(tmp_path):
    """Someone given only the file still learns what TileCone counts that PyTorch may not."""
    args = (t(2, 3, 4), t(2, 5, 4), t(2, 5, 6))
    program = tilecone.capture(lambda q, k, v: nn.functional.layer_norm(
        nn.functional.scaled_dot_product_attention(q, k, v), (6,)), args)
    program.save(tmp_path / "attention.tc")
    saved = (tmp_path / "attention.tc").read_text()
    kept = [d for d in program.diagnostics if d.code in ("OPERATION_SPLIT", "ARGUMENT_OMITTED")]
    assert [d.code for d in kept] == ["OPERATION_SPLIT", "ARGUMENT_OMITTED"]
    assert "one kernel that never writes them" in saved and NOT_COUNTED in saved
    # Only these two. Notices about the call, such as an unused input, change no figure of the text.
    unused = tilecone.capture(lambda x, y: x + 1, (t(3), t(3)))
    assert [d.code for d in unused.diagnostics] == ["INPUT_UNUSED"]
    assert "  #" not in unused.dsl


def test_fixtures_are_current_and_repeatable():
    assert fixtures.generate() == fixtures.generate()
    assert fixtures.differences() == []
