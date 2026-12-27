"""Programs shared with the TypeScript tests.

    python tests/fixtures.py           write tests/fixtures/pytorch/ at the repository root
    python tests/fixtures.py --check   fail if those files differ from a new export

Each fixture is the exported DSL and what TileCone must find in it. Shapes, dtypes,
operands and roles come from the capture. The regions a tile needs are written here by
hand from the definition of the computation, so a wrong translation cannot agree with
them by construction. `random.jsonl` holds programs from `random_programs.py`, with the
dependencies PyTorch finds.
"""

import json
import sys
from pathlib import Path

import torch
import torch.nn as nn

import random_programs
import tilecone

DIRECTORY = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "pytorch"


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.W1 = nn.Parameter(torch.ones(5, 7))
        self.W2 = nn.Parameter(torch.ones(7, 2))

    def forward(self, X):
        return torch.relu(X @ self.W1) @ self.W2


def views(x, y):
    """[2, 3, 5] -> [3, 2, 5] -> [3, 10], then arithmetic that uses y three times."""
    return x.permute(1, 0, 2).reshape(3, -1) + y * y + y


def broadcasting(x, y, z):
    """x is [2, 3, 5], y is [3, 1] and z is [5]."""
    return (x + y) * z


def reductions(x):
    """Each row less its mean, halved, then the largest over the first axis."""
    return ((x - x.mean(-1, keepdim=True)) * 0.5).amax(0)


def arithmetic(x, y):
    """x is [2, 3] and y is [3]."""
    return torch.minimum(torch.maximum(1 - x, y) / 2, y.expand(2, 3))


def every_reduction(a, b, c, d, e):
    """[3], plus [3] times [3], plus [1, 1], plus rank 0."""
    return a.sum((0, 2)) + b.logsumexp(-1) * c.prod(0) + d.amin(-1, keepdim=True) + e.sum().sum()


class Projection(nn.Module):
    """nn.Linear with a bias, on a batch, then its output split into two heads."""

    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(5, 6)

    def forward(self, x):
        return self.proj(x).unflatten(-1, (2, 3)).transpose(1, 2).contiguous()


def slices(x, w):
    """x is [2, 2, 4, 6]. Rows 1 and 2, every other column, by w [5, 3]."""
    return nn.functional.linear(x[...][:, :, 1:3][..., ::2], w).flatten(0, 1).unsqueeze(1).squeeze(1)


class Normalized(nn.Module):
    """Layer norm over the last two axes, RMS norm over the last, softmax over the middle one."""

    def __init__(self):
        super().__init__()
        self.ln = nn.LayerNorm((3, 5))
        self.rms = nn.RMSNorm(5)

    def forward(self, x):
        return self.rms(self.ln(x)).transpose(1, 2).softmax(-1)


def written_rms(x, gain):
    return x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-6) * gain


def pointwise(x, y):
    F = nn.functional
    return torch.exp(-F.silu(x)) + torch.log(torch.sqrt(torch.abs(torch.sigmoid(F.gelu(torch.tanh(x)))))) + 2 ** x ** y


def pair(a, b):
    return a @ b.t()


class Inner(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(4, 4))

    def forward(self, x):
        return torch.relu(x @ self.weight)


class Names(nn.Module):
    """Arguments and parameters whose names the DSL cannot use as they are."""

    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(Inner(), Inner())
        self.layers_0_weight = nn.Parameter(torch.ones(4, 4))

    def forward(self, true, Tensor, relu_1):
        return self.layers(true @ Tensor) @ self.layers_0_weight + relu_1


#: name: (callable, inputs, {output tile: {tensor: boxes}})
FIXTURES = {
    "gemm": (lambda A, B: A @ B, (torch.ones(3, 5), torch.ones(5, 7)),
             {"1:3,2:4": {"A": ["1:3,0:5"], "B": ["0:5,2:4"]}}),
    # A row band and a column band. They share A[1:3, 0:2], which counts once: 8 + 8 - 4.
    "shared_operand": (lambda A: A @ A, (torch.ones(4, 4),),
                       {"1:3,0:2": {"A": ["0:4,0:2", "1:3,0:4"]}}),
    "mlp": (MLP(), (torch.ones(3, 5),),
            {"1:3,0:1": {"X": ["1:3,0:5"], "W1": ["0:5,0:7"], "W2": ["0:7,0:1"]}}),
    # Row 1, columns 4 to 6 of [3, 10] is x[0, 1, 4] and x[1, 1, 0:2].
    "views": (views, (torch.ones(2, 3, 5), torch.ones(3, 10)),
              {"1:2,4:7": {"x": ["0:1,1:2,4:5", "1:2,1:2,0:2"], "y": ["1:2,4:7"]}}),
    # y has one column and no first axis, z only the last axis.
    "broadcasting": (broadcasting, (torch.ones(2, 3, 5), torch.ones(3, 1), torch.ones(5)),
                     {"1:2,0:2,3:5": {"x": ["1:2,0:2,3:5"], "y": ["0:2,0:1"], "z": ["3:5"]}}),
    # The mean needs whole rows and the maximum both of them. The number is one element of rank 0.
    "reductions": (reductions, (torch.ones(2, 3, 5),),
                   {"1:2,2:4": {"x": ["0:2,1:2,0:5"], "scalar_1": [""]}}),
    "arithmetic": (arithmetic, (torch.ones(2, 3), torch.ones(3)),
                   {"1:2,0:2": {"x": ["1:2,0:2"], "y": ["0:2"], "scalar_1": [""], "scalar_2": [""]}}),
    # Column 1 of the [1, 3] result. d and e reach every column.
    "every_reduction": (every_reduction, (torch.ones(2, 3, 5), torch.ones(3, 4), torch.ones(4, 3),
                                          torch.ones(1, 6), torch.ones(2)),
                        {"0:1,1:2": {"a": ["0:2,1:2,0:5"], "b": ["1:2,0:4"], "c": ["0:4,1:2"],
                                     "d": ["0:1,0:6"], "e": ["0:2"]}}),
    # Batch 1, head 1, position 2, element 0 is output 3 of the layer at x[1, 2].
    "projection": (Projection(), (torch.ones(2, 4, 5),),
                   {"1:2,1:2,2:3,0:1": {"x": ["1:2,2:3,0:5"], "proj_weight": ["3:4,0:5"], "proj_bias": ["3:4"]}}),
    # Row 2 of the [4, 2, 5] result is x[1, 0]. Its position 1 is row 2, read at columns 0, 2 and 4.
    "slices": (slices, (torch.ones(2, 2, 4, 6), torch.ones(5, 3)),
               {"2:3,1:2,4:5": {"x": ["1:2,0:1,2:3,0:1", "1:2,0:1,2:3,2:3", "1:2,0:1,2:3,4:5"], "w": ["4:5,0:3"]}}),
    # The result is [2, 5, 3]. The softmax needs every row and the RMS norm every column.
    "normalized": (Normalized(), (torch.ones(2, 3, 5),),
                   {"1:2,2:4,0:1": {"x": ["1:2,0:3,0:5"], "ln_weight": ["0:3,0:5"], "ln_bias": ["0:3,0:5"], "rms_weight": ["2:4"]}}),
    # One batch of a norm over two axes: all of x there, but only the tile's part of the weight.
    "norm_two_axes": (nn.LayerNorm((3, 5)), (torch.ones(2, 3, 5),),
                      {"1:2,0:2,2:4": {"input": ["1:2,0:3,0:5"], "weight": ["0:2,2:4"], "bias": ["0:2,2:4"]}}),
    "written_rms": (written_rms, (torch.ones(3, 5), torch.ones(5)),
                    {"1:2,2:4": {"x": ["1:2,0:5"], "gain": ["2:4"], "scalar_1": [""], "scalar_2": [""]}}),
    "pointwise": (pointwise, (torch.ones(3, 5), torch.ones(5)),
                  {"1:2,2:4": {"x": ["1:2,2:4"], "y": ["2:4"], "scalar_1": [""]}}),
    # a @ b.t(): a column of the result is a row of b.
    "transposed": (pair, (torch.ones(3, 5), torch.ones(4, 5)),
                   {"0:1,2:4": {"a": ["0:1,0:5"], "b": ["2:4,0:5"]}}),
    "names": (Names(), (torch.ones(3, 4), torch.ones(4, 4), torch.ones(3, 4)),
              {"0:1,1:2": {"true_2": ["0:1,0:4"], "Tensor_2": ["0:4,0:4"], "relu_1": ["0:1,1:2"],
                           "layers_0_weight": ["0:4,0:4"], "layers_1_weight": ["0:4,0:4"],
                           "layers_0_weight_2": ["0:4,1:2"]}}),
}


def generate() -> dict[str, str]:
    files = {}
    for name, (target, inputs, tiles) in FIXTURES.items():
        program = tilecone.capture(target, inputs)
        expectation = {
            "inputs": [{"name": i.name, "role": i.role, "shape": i.shape, "dtype": i.dtype} for i in program.inputs],
            "operations": [{"name": o.name, "function": o.function, "operands": o.operands, "shape": o.shape,
                            "dtype": o.dtype, "line": o.line} for o in program.operations],
            "output": program.output,
            "tiles": tiles,
        }
        files[f"{name}.tc"] = program.dsl
        files[f"{name}.json"] = json.dumps(expectation, indent=2) + "\n"
    return files


def every_file() -> dict[str, str]:
    return generate() | {"random.jsonl": random_programs.corpus()}


def differences() -> list[str]:
    files = every_file()
    present = {p.name: p.read_text(encoding="utf-8") for p in DIRECTORY.glob("*")}
    return sorted(n for n in files.keys() | present.keys() if files.get(n) != present.get(n))


if __name__ == "__main__":
    if "--check" in sys.argv:
        changed = differences()
        sys.exit(f"fixtures differ from a new export: {', '.join(changed)}" if changed else 0)
    DIRECTORY.mkdir(parents=True, exist_ok=True)
    for file, text in every_file().items():
        (DIRECTORY / file).write_text(text, encoding="utf-8", newline="\n")
