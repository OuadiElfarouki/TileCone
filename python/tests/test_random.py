"""Random programs against their export. Dependencies are compared in
`tests/pytorch/random.test.ts`, which reads the programs from the shared fixtures."""

import re
from dataclasses import replace

import pytest

import random_programs
from tilecone import ExportError
from tilecone._mappings import MAPPINGS, Call, attention, binary, cat, linear, normalization, part, shape_of, softmax


def test_every_supported_operation_is_drawn():
    """An operation added to the exporter needs an entry in `random_programs.OPERATIONS`."""
    assert random_programs.OPERATIONS.keys() == MAPPINGS.keys()
    exported = {o.target for e in random_programs.examples() for o in e.program.operations}
    assert exported == MAPPINGS.keys()


@pytest.mark.parametrize("operation", random_programs.OPERATIONS)
def test_the_export_computes_the_same_values(operation):
    for example in random_programs.examples():
        if example.operation == operation:
            dsl = example.program.dsl
            assert random_programs.difference(example.drawn, dsl) is None, f"seed {example.seed}\n{dsl}"


@pytest.mark.parametrize("operation", [o for o in random_programs.OPERATIONS if random_programs.refused(o, most=1)])
def test_a_call_that_does_not_run_is_rejected(operation):
    for drawn in random_programs.refused(operation, most=12):
        with pytest.raises(ExportError) as failure:
            drawn.capture()
        # That code reports a fault in the exporter, not in the call.
        assert "RESULT_MISMATCH" not in [d.code for d in failure.value.diagnostics]


def everywhere(function, node, self):
    """A reduction that ignores its axes, with the shape PyTorch gives."""
    whole = Call(function, (self,), None, ())
    return Call("broadcast_to", (whole,), str(list(shape_of(node))), shape_of(node))


#: Several of these are noticed only by one form of the operation, such as a negative operand.
FAULTS = {
    "swapped operands": ("aten.sub.Tensor", lambda node, self, other, alpha: binary("subtract", other, self)),
    "wrong axis": ("aten.softmax.int", lambda node, **a: replace(softmax(**a), attribute="axis=0")),
    "missing operand": ("aten.add.Tensor", lambda node, self, other, alpha: Call("identity", (self,), None, shape_of(node))),
    "nothing for relu": ("aten.relu.default", lambda node, self: Call("identity", (self,), None, shape_of(self))),
    "relu for abs": ("aten.abs.default", lambda node, self: Call("relu", (self,), None, shape_of(self))),
    "every axis for a norm": ("aten.layer_norm.default", lambda node, input, normalized_shape, weight, bias, eps, cudnn_enable:
                              replace(normalization("layer_norm", input, normalized_shape, weight, bias, eps),
                                      attribute=f"axis={list(range(len(shape_of(input))))}")),
    "every axis for amin": ("aten.amin.default", lambda node, self, dim, keepdim: everywhere("min", node, self)),
    "batch axes of linear": ("aten.linear.default", lambda node, **a: swapped_batch(linear(**a))),
    "wrong axis in attention": ("aten.scaled_dot_product_attention.default",
                                lambda node, **a: inside(attention(**a), "softmax", attribute="axis=0")),
    "no scale in attention": ("aten.scaled_dot_product_attention.default",
                              lambda node, **a: attention(**{**a, "scale": 1.0 if a["scale"] is None else a["scale"]})),
    "no mask in attention": ("aten.scaled_dot_product_attention.default", lambda node, **a: attention(**{**a, "is_causal": False})),
    "wrong order in cat": ("aten.cat.default", lambda node, tensors, dim: cat(node, tensors[::-1], dim)),
    "first part of a split": ("aten.split.Tensor", lambda node, self, dim, **_:
                              replace(call := part(node, self, dim), attribute=re.sub(r"\d+:(\d+)", lambda m: "0:" + str(call.shape[dim]), call.attribute))),
    "unmentioned epsilon": ("aten.rms_norm.default", lambda node, input, normalized_shape, weight, eps:
                            replace(normalization("rms_norm", input, normalized_shape, weight, None, eps),
                                    omitted=None if eps is None else f"eps={eps}")),
}


def inside(call, function, **changes):
    """Change the nested calls of one function."""
    operands = tuple(inside(o, function, **changes) if isinstance(o, Call) else o for o in call.operands)
    return replace(call, operands=operands, **(changes if call.function == function else {}))


def swapped_batch(call):
    """`linear` of a rank 4 input is an einsum. Exchange two of its batch axes."""
    if call.function == "add":
        return replace(call, operands=(swapped_batch(call.operands[0]), *call.operands[1:]))
    if call.function != "einsum" or not call.attribute.startswith('"abc'):
        return call
    return replace(call, attribute=call.attribute.replace("->abc", "->bac"))


@pytest.mark.parametrize("fault", FAULTS)
def test_a_wrong_translation_is_noticed(monkeypatch, fault):
    operation, wrong = FAULTS[fault]
    monkeypatch.setitem(MAPPINGS, operation, wrong)

    def noticed(drawn):
        try:
            return random_programs.difference(drawn, drawn.capture().dsl) is not None
        except AssertionError:
            return True

    assert any(noticed(drawn) for _, drawn in random_programs.chosen(operation))
