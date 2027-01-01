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
import math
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


class BiasedMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.up, self.down = nn.Linear(5, 7), nn.Linear(7, 2)

    def forward(self, x):
        return self.down(torch.relu(self.up(x)))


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


def attention(q, k, v):
    return nn.functional.scaled_dot_product_attention(q, k, v)


def causal_attention(q, k, v):
    return nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)


class MultiHead(nn.Module):
    """Self-attention over two heads, written out as in most model code."""

    def __init__(self, width=4, heads=2, dropout=0.1):
        super().__init__()
        self.heads = heads
        self.q, self.k, self.v, self.out = (nn.Linear(width, width) for _ in range(4))
        self.dropout = nn.Dropout(dropout)

    def split(self, x):
        return x.view(*x.shape[:2], self.heads, -1).transpose(1, 2)

    def forward(self, x):
        q, k, v = self.split(self.q(x)), self.split(self.k(x)), self.split(self.v(x))
        weights = (q @ k.transpose(-2, -1) / math.sqrt(q.size(-1))).softmax(-1)
        heads = self.dropout(weights) @ v
        return self.out(heads.transpose(1, 2).reshape(x.shape))


class FusedMultiHead(MultiHead):
    def forward(self, x):
        q, k, v = self.split(self.q(x)), self.split(self.k(x)), self.split(self.v(x))
        return self.out(attention(q, k, v).transpose(1, 2).reshape(x.shape))


class SwiGLU(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate, self.up = (nn.Linear(4, 6, bias=False) for _ in range(2))
        self.down = nn.Linear(6, 4, bias=False)

    def forward(self, x):
        return self.down(nn.functional.silu(self.gate(x)) * self.up(x))


class Attention(nn.Module):
    def __init__(self, width, heads, causal=False):
        super().__init__()
        self.qkv, self.proj, self.heads, self.causal = nn.Linear(width, 3 * width), nn.Linear(width, width), heads, causal

    def forward(self, x):
        batch, tokens, width = x.shape
        q, k, v = (t.view(batch, tokens, self.heads, -1).transpose(1, 2) for t in self.qkv(x).chunk(3, -1))
        y = nn.functional.scaled_dot_product_attention(q, k, v, is_causal=self.causal)
        return self.proj(y.transpose(1, 2).reshape(batch, tokens, width))


class FeedForward(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.fc, self.act, self.proj = nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width)

    def forward(self, x):
        return self.proj(self.act(self.fc(x)))


class Block(nn.Module):
    """A pre-norm transformer block, whose submodules become operation groups."""

    def __init__(self, width, heads, causal=False):
        super().__init__()
        self.ln_1, self.attn = nn.LayerNorm(width), Attention(width, heads, causal)
        self.ln_2, self.mlp = nn.LayerNorm(width), FeedForward(width)

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        return x + self.mlp(self.ln_2(x))


def packed(parts):
    """Self-attention over two heads of two features, with Q, K and V from one product with w [12, 4]."""
    def f(x, w):
        qkv = nn.functional.linear(x, w)
        if parts == "unbind":
            q, k, v = qkv.reshape(2, 3, 3, 2, 2).permute(2, 0, 3, 1, 4).unbind(0)
        else:
            q, k, v = (t.view(2, 3, 2, 2).transpose(1, 2) for t in (qkv.chunk(3, -1) if parts == "chunk" else qkv.split(4, dim=2)))
        return attention(q, k, v).transpose(1, 2).reshape(2, 3, 4)
    return f


def rotary(x, cos, sin):
    """Position embedding that pairs feature i with i + 2."""
    return x * cos + torch.cat((-x[..., 2:], x[..., :2]), -1) * sin


def rotary_interleaved(x, cos, sin):
    """Position embedding that pairs features 0 and 1, then 2 and 3."""
    return x * cos + torch.stack((-x[..., 1::2], x[..., ::2]), -1).flatten(-2) * sin


def decode(q, k, v, past_k, past_v):
    """One query against three cached positions and its own, returning the longer cache too."""
    k, v = torch.cat((past_k, k), 2), torch.cat((past_v, v), 2)
    return attention(q, k, v), (k, v)


def shared_batch(x, w):
    """x is [2, 2, 3, 4] and w is [2, 4, 5], one matrix for each value of x's second axis."""
    return x @ w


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


#: Output feature 1 is feature 1 of head 0, and row p * 4 + 1 of w for part p. The scores need
#: both features of that head, in rows 0 and 1 for Q and rows 4 and 5 for K. V is read at row 9.
PACKED = {"1:2,0:1,1:2": {"x": ["1:2,0:3,0:4"], "w": ["0:2,0:4", "4:6,0:4", "9:10,0:4"]}}
CACHE = (torch.ones(1, 2, 1, 4), torch.ones(1, 2, 1, 4), torch.ones(1, 2, 1, 6), torch.ones(1, 2, 3, 4), torch.ones(1, 2, 3, 6))


#: name: (callable, inputs, {output tile: {tensor: boxes}}), then other arguments of `capture`.
FIXTURES = {
    "gemm": (lambda A, B: A @ B, (torch.ones(3, 5), torch.ones(5, 7)),
             {"1:3,2:4": {"A": ["1:3,0:5"], "B": ["0:5,2:4"]}}),
    # A row band and a column band. They share A[1:3, 0:2], which counts once: 8 + 8 - 4.
    "shared_operand": (lambda A: A @ A, (torch.ones(4, 4),),
                       {"1:3,0:2": {"A": ["0:4,0:2", "1:3,0:4"]}}),
    "mlp": (MLP(), (torch.ones(3, 5),),
            {"1:3,0:1": {"X": ["1:3,0:5"], "W1": ["0:5,0:7"], "W2": ["0:7,0:1"]}}),
    "biased_mlp": (BiasedMLP(), (torch.ones(3, 5),),
                   {"1:3,0:1": {"x": ["1:3,0:5"], "up_weight": ["0:7,0:5"], "up_bias": ["0:7"],
                                "down_weight": ["0:1,0:7"], "down_bias": ["0:1"]}}),
    # Row 1, columns 4 to 6 of [3, 10] is x[0, 1, 4] and x[1, 1, 0:2].
    "views": (views, (torch.ones(2, 3, 5), torch.ones(3, 10)),
              {"1:2,4:7": {"x": ["0:1,1:2,4:5", "1:2,1:2,0:2"], "y": ["1:2,4:7"]}}),
    # y has one column and no first axis, z only the last axis.
    "broadcasting": (broadcasting, (torch.ones(2, 3, 5), torch.ones(3, 1), torch.ones(5)),
                     {"1:2,0:2,3:5": {"x": ["1:2,0:2,3:5"], "y": ["0:2,0:1"], "z": ["3:5"]}}),
    # The mean needs whole rows and the maximum both of them.
    "reductions": (reductions, (torch.ones(2, 3, 5),),
                   {"1:2,2:4": {"x": ["0:2,1:2,0:5"]}}),
    "arithmetic": (arithmetic, (torch.ones(2, 3), torch.ones(3)),
                   {"1:2,0:2": {"x": ["1:2,0:2"], "y": ["0:2"]}}),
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
                    {"1:2,2:4": {"x": ["1:2,0:5"], "gain": ["2:4"]}}),
    "pointwise": (pointwise, (torch.ones(3, 5), torch.ones(5)),
                  {"1:2,2:4": {"x": ["1:2,2:4"], "y": ["2:4"]}}),
    # Batch 1, head 0, query 1, columns 2 and 3: that query, every key of the head, and every
    # value of the head at those columns.
    "attention": (attention, (torch.ones(2, 2, 3, 4), torch.ones(2, 2, 5, 4), torch.ones(2, 2, 5, 6)),
                  {"1:2,0:1,1:2,2:4": {"q": ["1:2,0:1,1:2,0:4"], "k": ["1:2,0:1,0:5,0:4"], "v": ["1:2,0:1,0:5,2:4"]}}),
    # The output layer mixes the heads, so every weight but its own is read whole.
    "multi_head": (MultiHead().eval(), (torch.ones(2, 3, 4),),
                   {"1:2,0:1,1:3": {"x": ["1:2,0:3,0:4"], "out_weight": ["1:3,0:4"], "out_bias": ["1:3"],
                                    **{f"{n}_weight": ["0:4,0:4"] for n in "qkv"}, **{f"{n}_bias": ["0:4"] for n in "qkv"}}}),
    "swiglu": (SwiGLU(), (torch.ones(3, 4),),
               {"1:2,0:1": {"x": ["1:2,0:4"], "gate_weight": ["0:6,0:4"], "up_weight": ["0:6,0:4"], "down_weight": ["0:1,0:6"]}}),
    **{f"packed_{parts}": (packed(parts), (torch.ones(2, 3, 4), torch.ones(12, 4)), PACKED) for parts in ("split", "chunk", "unbind")},
    # Feature 1 is paired with feature 3, or with feature 0.
    "rotary": (rotary, (torch.ones(2, 3, 4), torch.ones(3, 4), torch.ones(3, 4)),
               {"1:2,0:1,1:2": {"x": ["1:2,0:1,1:2", "1:2,0:1,3:4"], "cos": ["0:1,1:2"], "sin": ["0:1,1:2"]}}),
    "rotary_interleaved": (rotary_interleaved, (torch.ones(2, 3, 4), torch.ones(3, 4), torch.ones(3, 4)),
                           {"1:2,0:1,1:2": {"x": ["1:2,0:1,0:2"], "cos": ["0:1,1:2"], "sin": ["0:1,1:2"]}}),
    # Every position of the head, cached or new. Only the tile's columns of the values.
    "decode": (decode, CACHE,
               {"0:1,1:2,0:1,0:2": {"q": ["0:1,1:2,0:1,0:4"], "k": ["0:1,1:2,0:1,0:4"], "past_k": ["0:1,1:2,0:3,0:4"],
                                    "v": ["0:1,1:2,0:1,0:2"], "past_v": ["0:1,1:2,0:3,0:2"]}}, {"output": 0}),
    # Attention mixes the tokens and the normalizations the features, so only the last product is cut.
    "block": (Block(64, 4).eval(), (torch.ones(2, 16, 64),),
              {"1:2,0:4,0:16": {"x": ["1:2,0:16,0:64"], "mlp_proj_weight": ["0:16,0:256"], "mlp_proj_bias": ["0:16"],
                                "mlp_fc_weight": ["0:256,0:64"], "mlp_fc_bias": ["0:256"],
                                "attn_qkv_weight": ["0:192,0:64"], "attn_qkv_bias": ["0:192"],
                                "attn_proj_weight": ["0:64,0:64"], "attn_proj_bias": ["0:64"],
                                **{f"{n}_{part}": ["0:64"] for n in ("ln_1", "ln_2") for part in ("weight", "bias")}}}),
    # Rows 1 and 2 see keys 0 to 2, of five. The values only at the tile's columns.
    "causal_attention": (causal_attention, (torch.ones(2, 2, 4, 4), torch.ones(2, 2, 5, 4), torch.ones(2, 2, 5, 6)),
                         {"1:2,0:1,1:3,2:4": {"q": ["1:2,0:1,1:3,0:4"], "k": ["1:2,0:1,0:3,0:4"], "v": ["1:2,0:1,0:3,2:4"]}}),
    # As `block`, but the tile's four tokens need only themselves and the earlier ones, which are none.
    "causal_block": (Block(64, 4, causal=True).eval(), (torch.ones(2, 16, 64),),
                     {"1:2,0:4,0:16": {"x": ["1:2,0:4,0:64"], "mlp_proj_weight": ["0:16,0:256"], "mlp_proj_bias": ["0:16"],
                                       "mlp_fc_weight": ["0:256,0:64"], "mlp_fc_bias": ["0:256"],
                                       "attn_qkv_weight": ["0:192,0:64"], "attn_qkv_bias": ["0:192"],
                                       "attn_proj_weight": ["0:64,0:64"], "attn_proj_bias": ["0:64"],
                                       **{f"{n}_{part}": ["0:64"] for n in ("ln_1", "ln_2") for part in ("weight", "bias")}}}),
    # PyTorch's own modules, called as they usually are. All of the layer but its last product is mixed.
    "library_attention": (nn.MultiheadAttention(4, 2, batch_first=True).eval(), (torch.ones(2, 3, 4),) * 3,
                          {"1:2,0:1,1:3": {"query": ["1:2,0:3,0:4"], "in_proj_weight": ["0:12,0:4"], "in_proj_bias": ["0:12"],
                                           "out_proj_weight": ["1:3,0:4"], "out_proj_bias": ["1:3"]}}, {"output": 0}),
    "library_encoder": (nn.TransformerEncoderLayer(4, 2, 6, batch_first=True, norm_first=True, dtype=torch.bfloat16).eval(),
                        (torch.ones(2, 3, 4, dtype=torch.bfloat16),),
                        {"1:2,0:1,1:3": {"src": ["1:2,0:3,0:4"], "linear2_weight": ["1:3,0:6"], "linear2_bias": ["1:3"],
                                         "linear1_weight": ["0:6,0:4"], "linear1_bias": ["0:6"],
                                         **{f"{n}_{part}": ["0:4"] for n in ("norm1", "norm2") for part in ("weight", "bias")},
                                         "self_attn_in_proj_weight": ["0:12,0:4"], "self_attn_in_proj_bias": ["0:12"],
                                         "self_attn_out_proj_weight": ["0:4,0:4"], "self_attn_out_proj_bias": ["0:4"]}}),
    "shared_batch": (shared_batch, (torch.ones(2, 2, 3, 4), torch.ones(2, 4, 5)),
                     {"0:2,1:2,2:3,0:2": {"x": ["0:2,1:2,2:3,0:4"], "w": ["1:2,0:4,0:2"]}}),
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
    for name, (target, inputs, tiles, *options) in FIXTURES.items():
        program = tilecone.capture(target, inputs, **(options[0] if options else {}))
        expectation = {
            "inputs": [{"name": i.name, "role": i.role, "shape": i.shape, "dtype": i.dtype} for i in program.inputs],
            "operations": [{"name": o.name, "function": o.function, "operands": o.operands, "shape": o.shape,
                            "dtype": o.dtype, "line": o.line} for o in program.operations],
            "output": program.output,
            "groups": [{"name": g.name, "operations": g.operations} for g in program.groups],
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
