"""Random PyTorch programs, compared with their export.

Every operator the exporter accepts has an entry in `OPERATIONS`, which draws one valid use
of it. A program is a few random operations, then one of the operator under test. Entries label
the forms of a use, such as a reduction over some of the axes, and `chosen` keeps programs until
every form has one. A program is compared in two ways:

- Values: `evaluate` runs the exported text, reading only the DSL and its comments.
- Dependencies: `reference` finds which input elements each output element reads. The
  corpus written to `tests/fixtures/pytorch/random.jsonl` holds them, and
  `tests/pytorch/random.test.ts` compares them with TileCone.
"""

import functools
import json
import math
import multiprocessing
import os
import random
import re
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field, replace
from typing import Callable

import torch
import torch.nn.functional as F

import tilecone

CANDIDATES = 200
LEAST_PROGRAMS = 3
MAX_ELEMENTS = 48
NUMBERS = (2, 3, 0.5, 1.5)


@dataclass(frozen=True)
class Step:
    run: Callable
    #: A function with positive derivatives that reads the same elements as `run`. The
    #: derivatives of `run` itself vanish in places, as those of `maximum` do.
    reads: Callable
    #: Result n of an earlier step, or ~n for input n.
    operands: tuple[int, ...]
    #: What this use has that another may not. `Draw.forms` adds what applies to any operation.
    forms: tuple[str, ...] = ()


@dataclass
class Draw:
    """A program under construction, with its values, so that each step is known to run."""

    r: random.Random
    #: Let axes be out of range or repeated.
    careless: bool = False
    #: What the program is captured in. Values are compared in float64 whatever it is.
    dtype: torch.dtype = torch.float32
    inputs: list[torch.Tensor] = field(default_factory=list)
    steps: list[Step] = field(default_factory=list)
    values: list[torch.Tensor] = field(default_factory=list)

    def value(self, ref: int) -> torch.Tensor:
        return self.values[ref] if ref >= 0 else self.inputs[~ref]

    def shape(self, ref: int) -> tuple[int, ...]:
        return tuple(self.value(ref).shape)

    def new(self, shape, signed=True) -> int:
        """Another input. Its values are all different, so that a swap shows."""
        values = [self.r.uniform(0.5, 1.5) * (self.r.choice([1, -1]) if signed else 1) for _ in range(math.prod(shape))]
        self.inputs.append(torch.tensor(values, dtype=torch.float64).reshape(shape))
        return ~(len(self.inputs) - 1)

    def pick(self, ranks=range(5), suits=lambda value: True) -> int:
        """An operand, preferably the latest result."""
        known = [ref for ref in [*range(len(self.steps)), *(~i for i in range(len(self.inputs)))]
                 if len(self.shape(ref)) in ranks and suits(self.value(ref))]
        latest = len(self.steps) - 1
        if latest in known and self.r.random() < 0.8:
            return latest
        if known and self.r.random() < 0.8:
            return self.r.choice(known)
        rank = self.r.choice([n for n in ranks if n <= 4])
        shape = [self.r.choice([1, 2, 2, 3, 3, 4]) for _ in range(rank)]
        return self.new(shape, signed=suits is not positive)

    def axis(self, rank: int) -> int:
        rank = max(rank, 1)  # PyTorch takes axis 0 of a tensor of rank 0.
        if self.careless and self.r.random() < 0.5:
            return self.r.choice([-rank - 1, rank, rank + 1])
        return self.r.randrange(-rank, rank)

    def axes(self, rank: int, least=0) -> list[int]:
        chosen = self.r.sample(range(rank), self.r.randint(min(least, rank), rank))
        if self.careless and self.r.random() < 0.5:
            chosen.append(self.r.choice([*chosen, rank, -rank - 1]))
        return [a - rank if 0 <= a < rank and self.r.random() < 0.3 else a for a in chosen]

    def add(self, operation: str) -> bool:
        """Append one use of the operation, unless its result is unusable here."""
        inputs = len(self.inputs)
        step = OPERATIONS[operation](self)
        try:
            result = step.run(*map(self.value, step.operands))
        except (RuntimeError, IndexError):
            # `view` depends on the memory layout of its operand.
            result = None
        large = any(x.numel() > MAX_ELEMENTS for x in self.inputs[inputs:])
        if large or result is None or result.numel() > MAX_ELEMENTS or not result.isfinite().all() or result.abs().max() > 1e4:
            del self.inputs[inputs:]
            return False
        self.steps.append(step)
        self.values.append(result)
        return True

    def forms(self) -> set[str]:
        """The forms of the last operation."""
        step = self.steps[-1]
        first = self.value(step.operands[0])
        if first.numel() == 1:
            # It says little about axes, order or shapes, so it covers no other form.
            return {"rank 0" if first.ndim == 0 else "one element"}
        negative = any((self.value(ref) < 0).any() for ref in step.operands)
        return {f"rank {first.ndim}", "negative operand" if negative else "positive operands", *step.forms}

    def function(self, part: str = "run") -> Callable:
        steps = [(getattr(s, part), s.operands) for s in self.steps]

        def program(*x):
            values = []
            for run, operands in steps:
                values.append(run(*[values[ref] if ref >= 0 else x[~ref] for ref in operands]))
            return values[-1]

        return program

    def traceable(self) -> bool:
        """Capture traces tensors without values, and PyTorch lays a few results out in another
        order for them, such as `2 ** x.t()`. A `view` of one then runs but is not captured."""
        try:
            self.function()(*(torch.ones(x.shape, dtype=self.dtype, device="meta") for x in self.inputs))
        except RuntimeError:
            return False
        return True

    def capture(self) -> tilecone.Program:
        return tilecone.capture(self.function(), tuple(torch.ones(x.shape, dtype=self.dtype) for x in self.inputs))


# --------------------------------------------------------------------- operations


def unary(function, suits=lambda value: True):
    return lambda d: Step(function, lambda a: a * 1.1, (d.pick(suits=suits),))


def positive(value):
    return bool((value > 0.01).all())


def gelu(d):
    approximate = d.r.choice(["none", "tanh"])
    return Step(lambda a: F.gelu(a, approximate=approximate), lambda a: a * 1.1, (d.pick(),), (approximate,))


def with_number(function, suits=lambda value: True, form="number"):
    def draw(d):
        number = d.r.choice(NUMBERS)
        return Step(lambda a: function(a, number), lambda a: a * 1.1, (d.pick(suits=suits),), (form,))
    return draw


def broadcasting(function, first=lambda value: True, numbers=()):
    """Two operands whose shapes broadcast, or one and a number on the sides in `numbers`."""
    def draw(d):
        if numbers and d.r.random() < 0.3:
            if d.r.choice(numbers) == "right":
                return with_number(function, form="number on the right")(d)
            return with_number(lambda a, n: function(n, a), form="number on the left")(d)
        a = d.pick(suits=first)
        shape = d.shape(a)
        fits = [ref for ref in [*range(len(d.steps)), *(~i for i in range(len(d.inputs)))] if broadcasts(shape, d.shape(ref))]
        if fits and d.r.random() < 0.4:
            b = d.r.choice(fits)
        else:
            b = d.new([d.r.choice([1, e]) for e in shape][d.r.choice([0, 0, d.r.randint(0, len(shape))]):], signed=first is not positive)
        if first(d.value(b)) and d.r.random() < 0.5:
            a, b = b, a
        result = torch.broadcast_shapes(d.shape(a), d.shape(b))
        repeated = [side for side, ref in (("left", a), ("right", b)) if d.value(ref).numel() < math.prod(result)]
        return Step(function, lambda a, b: a + b, (a, b), (f"repeats {' and '.join(repeated) or 'neither'}",))
    return draw


def broadcasts(a, b) -> bool:
    return all(x == y or 1 in (x, y) for x, y in zip(reversed(a), reversed(b)))


def reduce_all(function):
    return lambda d: Step(function, lambda a: a.sum(), (d.pick(),))


def reduced(shape, axes, keepdim) -> list[str]:
    """Which axes a reduction takes, and whether a wrong choice of them would show."""
    axes = {a % len(shape) for a in axes if -len(shape) <= a < len(shape)}
    of = lambda chosen: math.prod(e for a, e in enumerate(shape) if (a in axes) == chosen)
    some = "no" if not axes else "indistinct" if of(True) == 1 or of(False) == 1 else "single" if len(axes) == 1 else "several"
    forms = [f"{some} axes{', kept' if keepdim else ''}"]
    if some in ("single", "several"):
        forms += ["with the first axis" if 0 in axes else "without the first axis", "with the last axis" if len(shape) - 1 in axes else "without the last axis"]
    return forms


def reduce(function, least=0):
    def draw(d):
        a = d.pick()
        axes, keepdim = d.axes(len(d.shape(a)), 0 if d.careless else least), d.r.random() < 0.5
        return Step(lambda a: function(a, axes, keepdim), lambda a: a.sum(axes, keepdim), (a,), tuple(reduced(d.shape(a), axes, keepdim)))
    return draw


def reduce_one(function):
    def draw(d):
        a = d.pick()
        axis, keepdim = d.axis(len(d.shape(a))), d.r.random() < 0.5
        return Step(lambda a: function(a, axis, keepdim), lambda a: a.sum(axis, keepdim), (a,), tuple(reduced(d.shape(a), [axis], keepdim)))
    return draw


def matrix_product(function):
    def draw(d):
        a = d.pick([2])
        b = d.pick([2], lambda value: value.shape[0] == d.shape(a)[1])
        if d.shape(b)[0] != d.shape(a)[1]:
            b = d.new([d.shape(a)[1], d.r.choice([1, 2, 3, 4])])
        return Step(function, function, (a, b))
    return draw


def batched_product(d):
    """Batch axes that both operands have, or only one of them."""
    batch = [d.r.choice([1, 2, 2, 3]) for _ in range(d.r.randint(0, 3))]
    rows, inner, columns = (d.r.choice([1, 2, 3]) for _ in range(3))
    left, right = [batch, batch[d.r.choice([0, d.r.randint(0, len(batch))]):]][::d.r.choice([1, -1])]
    a = d.new([*left, rows, inner])
    if d.r.random() < 0.5:
        a = d.pick(range(2, 6))
        *left, rows, inner = d.shape(a)
        right = left[d.r.choice([0, d.r.randint(0, len(left))]):]
    b = d.new([*right, inner, columns])
    return Step(torch.matmul, torch.matmul, (a, b), (f"batch axes {len(left)} and {len(right)}",))


def attention(d):
    query = d.pick(range(2, 5))
    *batch, _, width = d.shape(query)
    causal = d.r.random() < 0.4
    if d.r.random() < 0.3:
        key = value = query
        form = "one tensor"
    elif causal:
        # The DSL's operation takes equal batch axes. The mask starts at the first row and key, however many there are.
        length = d.r.choice([1, 2, 3, 4])
        key, value = d.new([*batch, length, width]), d.new([*batch, length, d.r.choice([1, 2, 3])])
        form = f"batch axes {len(batch)}"
    else:
        # Any of the three may lack batch axes that another has.
        longest = [*(d.r.choice([1, 2]) for _ in range(d.r.randint(0, 2 - len(batch)))), *batch]
        some = [longest[d.r.choice([0, d.r.randint(0, len(longest))]):] for _ in range(2)]
        length = d.r.choice([1, 2, 3])
        key, value = d.new([*some[0], length, width]), d.new([*some[1], length, d.r.choice([1, 2, 3])])
        form = f"batch axes {len(batch)}, {len(some[0])} and {len(some[1])}"
    scale = d.r.choice([None, 0.7, 0.0])

    def reads(q, k, v):
        scores = q @ k.mT
        seen = torch.ones_like(scores).tril() if causal else 1
        return ((scores * seen + (scores * seen).sum(-1, keepdim=True)) * seen) @ v

    return Step(lambda q, k, v: F.scaled_dot_product_attention(q, k, v, scale=scale, is_causal=causal), reads, (query, key, value),
                (f"{form}{', causal' if causal else ''}", f"scale {scale}"))


def linear(d):
    a = d.pick(range(1, 5))
    out = d.r.choice([1, 2, 3, 4])
    operands = [a, d.new([out, d.shape(a)[-1]])]
    if d.r.random() < 0.6:
        operands.append(d.new(d.r.choice([[out], [out], [1], []] + ([[3, out], [2, 1, 1, 1, out]] if d.careless else []))))
    bias = f"bias {['alone', 'per output'][d.value(operands[2]).numel() > 1]}, rank {d.value(operands[2]).ndim}" if len(operands) > 2 else "no bias"
    return Step(F.linear, F.linear, tuple(operands), (bias,))


def softmax(d):
    a = d.pick(range(1, 5))
    axis = d.axis(len(d.shape(a)))
    return Step(lambda a: a.softmax(axis), lambda a: a + a.sum(axis, keepdim=True), (a,), tuple(reduced(d.shape(a), [axis], True)))


def normalization(function, most_weights, epsilons):
    def draw(d):
        a = d.pick(range(1, 5))
        shape = d.shape(a)[-d.r.randint(1, len(d.shape(a))):]
        axes, eps = tuple(range(-len(shape), 0)), d.r.choice(epsilons)
        weights = [d.new(shape) for _ in range(d.r.randint(0, most_weights))]

        def reads(a, weight=1, bias=0):
            return (a + a.sum(axes, keepdim=True)) * weight + bias

        forms = (*reduced(d.shape(a), axes, True), f"eps {eps}", f"{len(weights)} weights over {'one axis' if len(shape) == 1 else 'several axes'}")
        return Step(lambda a, *weights: function(a, shape, *weights, eps=eps), reads, (a, *weights), forms)
    return draw


def cast(d):
    """`x.float()` in the captured program and nothing in the float64 one."""
    a = d.pick()
    if d.r.random() < 0.5:
        def there_and_back(a):
            if a.dtype == torch.float64:
                return a.to(a.dtype, copy=True)  # Laid out in memory as the casts leave it.
            return a.to(torch.float32 if a.dtype == torch.bfloat16 else torch.bfloat16).to(a.dtype)
        return Step(there_and_back, lambda a: a * 1.1, (a,), ("another dtype",))
    copy = a < 0 or d.r.random() < 0.6
    return Step(lambda a: a.to(a.dtype, copy=copy), lambda a: a * 1.1, (a,), ("the same dtype",))


def expand(function):
    def draw(d):
        a = d.pick()
        shape = [d.r.choice([1, 2, 3]) if e == 1 else e for e in d.shape(a)]
        if len(shape) < 4 and d.r.random() < 0.5:
            shape.insert(0, d.r.choice([1, 2, 3]))
        forms = {"adds an axis"} if len(shape) > len(d.shape(a)) else set()
        forms |= {"repeats an axis" for old, new in zip(reversed(d.shape(a)), reversed(shape)) if old != new}
        return Step(lambda a: function(a, shape), lambda a: function(a, shape), (a,), tuple(forms))
    return draw


def view(function, arguments, ranks=range(5), forms=lambda old, new, *given: ()):
    """An operation that moves elements. `arguments` draws what follows its operand, and
    `forms` labels it from the shapes before and after. The stand-in copies first, since
    `view` depends on the memory layout of its operand."""
    def draw(d):
        a = d.pick(ranks)
        given = arguments(d, d.shape(a))
        try:
            labels = forms(d.shape(a), tuple(function(d.value(a), *given).shape), *given)
        except (RuntimeError, IndexError):
            labels = ()
        return Step(lambda a: function(a, *given), lambda a: function(a.contiguous(), *given), (a,), tuple(labels))
    return draw


def factors(d, shape):
    """Another shape with as many elements."""
    left, extents = math.prod(shape), []
    while left > 1:
        extents.append(d.r.choice([n for n in range(2, left + 1) if left % n == 0]))
        left //= extents[-1]
    for _ in range(d.r.randint(0, 4 - min(len(extents), 4))):
        if d.r.random() < 0.4:
            extents.insert(d.r.randint(0, len(extents)), 1)
    if extents and d.r.random() < 0.3:
        extents[d.r.randrange(len(extents))] = -1
    return (extents,)


def permutation(d, shape):
    axes = d.r.sample(range(len(shape)), len(shape))
    return ([a - len(shape) if d.r.random() < 0.3 else a for a in axes],)


def flattened(d, shape):
    start = d.r.randrange(max(len(shape), 1))
    return start, d.axis(len(shape)) if d.careless else d.r.randint(start, max(len(shape) - 1, 0))


def unflattened(d, shape):
    axis = d.r.randrange(len(shape))
    first = d.r.choice([n for n in range(1, shape[axis] + 1) if shape[axis] % n == 0])
    return axis - len(shape) if d.r.random() < 0.3 else axis, (first, -1)


def subscript(d, shape):
    """One slice that leaves something out, unless the axis has a single element."""
    axis = d.r.randrange(len(shape))
    extent = shape[axis]
    start = d.r.randrange(extent)
    stop = d.r.randint(start + 1, extent + 2)
    step = d.r.choice([1, 1, 2, 3])
    if d.r.random() < 0.3:
        start -= extent
    return ((slice(None),) * axis + (slice(start, stop, step),),)


def an_axis(d, shape):
    """An axis and its extent, or a guess where the axis is out of range."""
    axis = d.axis(len(shape))
    return axis, shape[axis] if -len(shape) <= axis < len(shape) else 2


def index_of(d, extent):
    return d.r.randrange(-extent, extent)


def one_index(d, shape):
    axis, extent = an_axis(d, shape)
    return axis, index_of(d, extent + (1 if d.careless else 0))


def even_parts(d, shape):
    """The size of each part, the axis, and which part."""
    axis, extent = an_axis(d, shape)
    size = d.r.randint(1, extent)
    return size, axis, index_of(d, math.ceil(extent / size))


def sized_parts(d, shape):
    axis, extent = an_axis(d, shape)
    cuts = sorted(d.r.sample(range(1, extent), d.r.randint(0, min(extent - 1, 2))))
    sizes = [end - start for start, end in zip([0, *cuts], [*cuts, extent])]
    return sizes, axis, index_of(d, len(sizes))


def chunks(d, shape):
    axis, extent = an_axis(d, shape)
    count = d.r.randint(1, extent + 1)
    return count, axis, index_of(d, math.ceil(extent / math.ceil(extent / count)))


def taken(old, new, *given):
    """Which of its axes an operation cuts, and which part it takes."""
    axis, index = given[-2:]
    return ["the last axis" if axis % len(old) == len(old) - 1 else "another axis", "from the end" if index < 0 else "from the start",
            "all of it" if math.prod(new) == math.prod(old) else "the first" if index == 0 else "a later one"]


def joined(function, new_axis):
    """`cat`, whose tensors may differ along the axis, and `stack`, which adds one."""
    def draw(d):
        a = d.pick(range(4) if new_axis else range(1, 5))
        shape = d.shape(a)
        axis = d.axis(len(shape) + new_axis)
        operands = [a]
        for _ in range(d.r.randint(0, 2)):
            if d.r.random() < 0.3:
                operands.append(a)
                continue
            other = list(shape)
            if not new_axis and -len(shape) <= axis < len(shape):
                other[axis] = d.r.choice([1, 2, 3])
            operands.append(d.new(other))
        d.r.shuffle(operands)
        run = lambda *x: function(x, axis)
        return Step(run, run, tuple(operands), (f"{len(operands)} tensors, {len(set(operands))} distinct",
                                                "the first axis" if axis % (len(shape) + new_axis or 1) == 0 else "another axis",
                                                "from the end" if axis < 0 else "from the start"))
    return draw


def moves(old, new, *given):
    """Whether the elements change places, and whether an axis is counted from the end."""
    index = torch.arange(math.prod(old)).reshape(old)
    axes = [a for g in given for a in (g if isinstance(g, (list, tuple)) else [g])]
    moved = index.permute(*given) if isinstance(given[0], list) else index.transpose(*given)
    return ["moves" if moved.flatten().tolist() != index.flatten().tolist() else "stays", "from the end" if min(axes, default=0) < 0 else "from the start"]


def reshaped(old, new, *given):
    axes = [a for g in given for a in (g if isinstance(g, (list, tuple)) else [g])]
    return ["changes" if old != new else "same shape", "negative" if min(axes, default=0) < 0 else "not negative"]


def sliced(old, new, index):
    chosen = index[-1]
    extent = old[len(index) - 1]
    return [f"step {chosen.step}" if new[len(index) - 1] > 1 else "one element", "from the end" if chosen.start < 0 else "from the start",
            "past the end" if chosen.stop > extent else "within", f"axis {len(index) - 1}"]


#: Captured operator: draw one use of it.
OPERATIONS: dict[str, Callable[[Draw], Step]] = {
    "aten.matmul.default": batched_product,
    "aten.scaled_dot_product_attention.default": attention,
    "aten.linear.default": linear,
    "aten.mm.default": matrix_product(torch.mm),
    "aten.bmm.default": lambda d: replace(batched_product(d), run=torch.bmm),
    "aten.relu.default": unary(torch.relu),
    "aten.abs.default": unary(torch.abs),
    "aten.neg.default": unary(torch.neg),
    "aten.exp.default": unary(torch.exp),
    "aten.log.default": unary(torch.log, positive),
    "aten.sqrt.default": unary(torch.sqrt, positive),
    "aten.rsqrt.default": unary(torch.rsqrt, positive),
    "aten.sigmoid.default": unary(torch.sigmoid),
    "aten.tanh.default": unary(torch.tanh),
    "aten.silu.default": unary(F.silu),
    "aten.gelu.default": gelu,
    "aten.pow.Tensor_Scalar": with_number(lambda a, n: a ** n, positive),
    "aten.pow.Tensor_Tensor": broadcasting(torch.pow, first=positive),
    "aten.pow.Scalar": with_number(lambda a, n: n ** a),
    "aten.softmax.int": softmax,
    "aten.layer_norm.default": normalization(F.layer_norm, 2, (1e-5, 0.5)),
    "aten.rms_norm.default": normalization(F.rms_norm, 1, (None, 1e-5, 0.5)),
    "aten.to.dtype": cast,
    "aten.add.Tensor": broadcasting(lambda a, b: a + b, numbers=("left", "right")),
    "aten.sub.Tensor": broadcasting(lambda a, b: a - b, numbers=("right",)),
    "aten.rsub.Scalar": with_number(lambda a, n: n - a),
    "aten.mul.Tensor": broadcasting(lambda a, b: a * b, numbers=("left", "right")),
    "aten.div.Tensor": broadcasting(lambda a, b: a / b, numbers=("right",)),
    "aten.maximum.default": broadcasting(torch.maximum),
    "aten.minimum.default": broadcasting(torch.minimum),
    "aten.sum.default": reduce_all(torch.sum),
    "aten.sum.dim_IntList": reduce(torch.sum),
    "aten.mean.default": reduce_all(torch.mean),
    "aten.mean.dim": reduce(torch.mean),
    "aten.prod.default": reduce_all(torch.prod),
    "aten.prod.dim_int": reduce_one(torch.prod),
    "aten.amax.default": reduce(torch.amax),
    "aten.amin.default": reduce(torch.amin),
    "aten.max.default": reduce_all(torch.max),
    "aten.min.default": reduce_all(torch.min),
    "aten.logsumexp.default": reduce(torch.logsumexp, least=1),
    "aten.expand.default": expand(lambda a, shape: a.expand(shape)),
    "aten.broadcast_to.default": expand(torch.broadcast_to),
    "aten.permute.default": view(torch.permute, permutation, forms=moves),
    "aten.transpose.int": view(torch.transpose, lambda d, s: (d.axis(len(s)), d.axis(len(s))), forms=lambda old, new, *axes: moves(old, new, *axes) if old else ()),
    "aten.t.default": view(torch.t, lambda d, s: (), [2]),
    "aten.numpy_T.default": view(lambda a: a.T, lambda d, s: (), [2]),
    "aten.mT.default": view(lambda a: a.mT, lambda d, s: (), range(2, 5)),
    "aten.reshape.default": view(torch.reshape, factors, forms=reshaped),
    "aten.view.default": view(lambda a, shape: a.view(shape), factors, forms=reshaped),
    "aten.unsqueeze.default": view(torch.unsqueeze, lambda d, s: (d.axis(len(s) + 1),), forms=reshaped),
    "aten.squeeze.default": view(torch.squeeze, lambda d, s: (), forms=reshaped),
    "aten.squeeze.dim": view(torch.squeeze, lambda d, s: (d.axis(len(s)),), forms=reshaped),
    "aten.squeeze.dims": view(lambda a, axes: a.squeeze(axes), lambda d, s: (tuple(d.axes(len(s))),), forms=reshaped),
    "aten.flatten.using_ints": view(torch.flatten, flattened, forms=reshaped),
    "aten.unflatten.int": view(lambda a, axis, sizes: a.unflatten(axis, sizes), unflattened, range(1, 4), forms=reshaped),
    "aten.slice.Tensor": view(lambda a, index: a[index], subscript, range(1, 5), sliced),
    "aten.select.int": view(lambda a, axis, index: a.select(axis, index), one_index, range(1, 5), taken),
    "aten.split.Tensor": view(lambda a, size, axis, i: a.split(size, axis)[i], even_parts, range(1, 5), taken),
    "aten.split_with_sizes.default": view(lambda a, sizes, axis, i: a.split(sizes, axis)[i], sized_parts, range(1, 5), taken),
    "aten.chunk.default": view(lambda a, count, axis, i: a.chunk(count, axis)[i], chunks, range(1, 5), taken),
    "aten.unbind.int": view(lambda a, axis, index: a.unbind(axis)[index], one_index, range(1, 5), taken),
    "aten.cat.default": joined(torch.cat, new_axis=False),
    "aten.stack.default": joined(torch.stack, new_axis=True),
    "aten.alias.default": view(lambda a: a[...], lambda d, s: ()),
    # PyTorch returns an argument that is contiguous already, which leaves nothing to export.
    "aten.contiguous.default": view(lambda a: a.transpose(0, -1).contiguous(), lambda d, s: ()),
}


def draw(operation: str, seed: int) -> Draw:
    """A program that ends in the operation. The same arguments give the same program."""
    r = random.Random(f"{operation} {seed}")
    for _ in range(100):
        program = Draw(r, dtype=r.choice([torch.float32, torch.float16, torch.bfloat16]))
        for _ in range(r.randint(0, 4)):
            program.add(r.choice(list(OPERATIONS)))
        if program.add(operation) and program.traceable():
            return program
    raise AssertionError(f"no usable program for {operation}")


@functools.cache
def chosen(operation: str) -> list[tuple[int, Draw]]:
    """Seeds and programs that together have every form found among the candidates."""
    kept, seen = [], set()
    for seed in range(CANDIDATES):
        drawn = draw(operation, seed)
        if len(kept) < LEAST_PROGRAMS or not drawn.forms() <= seen:
            kept.append((seed, drawn))
            seen |= drawn.forms()
    return kept


def refused(operation: str, most: int) -> list[Draw]:
    """Single uses of the operation that PyTorch refuses to run, for their axes or shapes."""
    found = []
    for seed in range(100):
        drawn = Draw(random.Random(f"refused {operation} {seed}"), careless=True)
        step = OPERATIONS[operation](drawn)
        drawn.steps.append(step)
        try:
            step.run(*map(drawn.value, step.operands))
        except (RuntimeError, IndexError):
            found.append(drawn)
        if len(found) == most:
            break
    return found


# --------------------------------------------------------------------- comparison


def _axes(x, axis) -> tuple[int, ...]:
    return tuple(range(x.ndim)) if axis is None else (axis,) if isinstance(axis, int) else tuple(axis)


def _reduction(function):
    return lambda x, axis=None, keepdims=False: function(x, _axes(x, axis), keepdims)


def _prod(x, axes, keepdims):
    for axis in axes:
        x = x.prod(axis, keepdim=True)
    return x if keepdims else x.squeeze(axes)


def _statistics(x, axis, mean):
    return mean(x, _axes(x, axis), True)


def _layer_norm(x, weight=1, bias=0, *, axis, eps):
    centred = x - x.mean(_axes(x, axis), True)
    return centred / (centred.square().mean(_axes(x, axis), True) + eps).sqrt() * weight + bias


def _rms_norm(x, weight=1, *, axis, eps):
    eps = torch.finfo(x.dtype).eps if eps is None else eps
    return x / (x.square().mean(_axes(x, axis), True) + eps).sqrt() * weight


def _causal_attention(query, key, value, *, is_causal, scale):
    scores = query @ key.mT * (query.shape[-1] ** -0.5 if scale is None else scale)
    later = torch.arange(key.shape[-2]) > torch.arange(query.shape[-2])[:, None]
    return torch.where(later, -math.inf, scores).softmax(-1) @ value


#: What each DSL function computes, from its definition and not from the exporter.
DSL = {
    "true": True,
    "matmul": lambda a, b: a @ b,
    "linear": lambda x, w: x @ w.mT,
    "einsum": torch.einsum,
    "relu": lambda x: x.clamp(min=0),
    "abs": torch.abs, "negative": torch.neg, "exp": torch.exp, "log": torch.log, "sqrt": torch.sqrt,
    "rsqrt": lambda x: 1 / x.sqrt(),
    "sigmoid": lambda x: 1 / (1 + (-x).exp()),
    "tanh": torch.tanh,
    "silu": lambda x: x / (1 + (-x).exp()),
    "gelu": lambda x, approximate="none": F.gelu(x, approximate=approximate),
    # The operators also take a number on either side.
    "pow": lambda a, b: a ** b, "add": lambda a, b: a + b, "subtract": lambda a, b: a - b,
    "multiply": lambda a, b: a * b, "divide": lambda a, b: a / b, "maximum": torch.maximum, "minimum": torch.minimum,
    "scaled_dot_product_attention": _causal_attention,
    "softmax": lambda x, axis: x.exp() / x.exp().sum(axis, keepdim=True),
    "layer_norm": _layer_norm, "rms_norm": _rms_norm,
    "sum": _reduction(torch.sum), "mean": _reduction(torch.mean), "prod": _reduction(_prod),
    "max": _reduction(torch.amax), "min": _reduction(torch.amin),
    "logsumexp": _reduction(lambda x, axes, keepdims: x.exp().sum(axes, keepdims).log()),
    "broadcast_to": torch.broadcast_to, "permute_dims": torch.permute, "reshape": torch.reshape,
    "identity": lambda x: x, "contiguous": lambda x: x,
    "concat": lambda tensors, axis: torch.cat(tensors, axis),
    # Values are compared in float64, so a cast leaves them as they are.
    "astype": lambda x, dtype: x, "float32": None, "float16": None, "bfloat16": None,
}


def evaluate(dsl: str, inputs: list[torch.Tensor]) -> torch.Tensor:
    """The value of the last statement. Inputs are declared in the order of the arguments."""
    names, given = {}, iter(inputs)
    for line in dsl.splitlines():
        if line.startswith("#"):
            continue
        statement, _, comment = line.partition("  # ")
        # Other clauses say what TileCone counts, which changes no value.
        comment = next((c for c in comment.split("; ") if c.startswith("without ")), "")
        name, expression = statement.split(" = ", 1)
        if expression.startswith("Tensor("):
            shape = tuple(int(n) for n in re.findall(r"\d+(?=, )", expression))
            value = next(given)
            assert value.shape == shape, f"{name} is declared {shape} for an input of shape {tuple(value.shape)}"
            names[name] = value
            continue
        scope = {**DSL, **names}
        function = expression.split("(")[0]
        if function in ("layer_norm", "rms_norm"):
            # The comment is the only record of an omitted epsilon, and none is drawn as 0.
            assert comment, f"{name} does not say that its epsilon is left out"
            eps = None if "default" in comment else float(comment.removeprefix("without eps="))
            scope[function] = functools.partial(DSL[function], eps=eps)
        elif function == "scaled_dot_product_attention":
            scale = float(comment.removeprefix("without scale=")) if comment else None
            scope[function] = functools.partial(DSL[function], scale=scale)
        elif comment:
            scope[function] = functools.partial(DSL[function], approximate=comment.removeprefix("without approximate="))
        names[name] = eval(expression, {"__builtins__": {}}, scope)
    return names[name]


def difference(drawn: Draw, dsl: str) -> str | None:
    """How the exported text computes something else than the program."""
    expected, found = drawn.values[-1], evaluate(dsl, drawn.inputs)
    if found.shape != expected.shape:
        return f"shape {tuple(found.shape)} for {tuple(expected.shape)}"
    if not torch.allclose(found, expected, rtol=1e-8, atol=1e-8):
        return f"values differ by up to {(found - expected).abs().max()}"
    return None


def _jacobian(function, inputs) -> list[torch.Tensor]:
    """Per input, a row for each output element and a column for each input element."""
    inputs = tuple(inputs)
    outputs = function(*inputs).numel()
    return [j.reshape(outputs, -1) for j in torch.autograd.functional.jacobian(function, inputs)]


def reference(drawn: Draw) -> list[torch.Tensor]:
    """Which elements of each input every output element reads."""
    # From positive values, so that no derivative of a stand-in cancels another.
    needed = [j != 0 for j in _jacobian(drawn.function("reads"), [x.abs() for x in drawn.inputs])]
    # The stand-ins are written by hand. PyTorch's own derivatives show what one leaves out.
    for reads, derivative in zip(needed, _jacobian(drawn.function(), drawn.inputs)):
        assert reads[derivative.nan_to_num(0) != 0].all(), "a stand-in reads less than its operation"
    return needed


@dataclass(frozen=True)
class Example:
    operation: str
    seed: int
    drawn: Draw
    program: tilecone.Program


def _exported(operation: str) -> list[tilecone.Program]:
    torch.set_num_threads(1)
    return [drawn.capture() for _, drawn in chosen(operation)]


@functools.cache
def examples() -> list[Example]:
    """Capture takes nearly all the time, so it runs in a few processes. They draw the same
    programs again, since a program holds functions that cannot be sent."""
    with ProcessPoolExecutor(min(4, os.cpu_count() or 1), multiprocessing.get_context("spawn")) as pool:
        exported = list(pool.map(_exported, OPERATIONS))
    return [Example(o, seed, drawn, program) for o, programs in zip(OPERATIONS, exported)
            for (seed, drawn), program in zip(chosen(o), programs, strict=True)]


@functools.cache
def corpus() -> str:
    """One program a line, so that a change shows which ones it touches."""
    lines = []
    for example in examples():
        lines.append(json.dumps({
            "operation": example.operation,
            "seed": example.seed,
            "dsl": example.program.dsl,
            "output": {"name": example.program.output, "shape": list(example.drawn.values[-1].shape)},
            # Row by row, 1 where the output element reads the input element.
            "inputs": [{"name": i.name, "shape": list(x.shape), "needed": ["".join("01"[b] for b in row) for row in needed.tolist()]}
                       for i, x, needed in zip(example.program.inputs, example.drawn.inputs, reference(example.drawn), strict=True)],
        }))
    return "\n".join(lines) + "\n"
