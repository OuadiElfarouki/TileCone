# tilecone for Python

Open one call of a small PyTorch computation in TileCone, from a notebook or a script:

```python
import torch, tilecone

def layer(x, w1, w2):
    return torch.relu(x @ w1) @ w2

tilecone.show(layer, (torch.ones(3, 5), torch.ones(5, 7), torch.ones(7, 2)))
```

In a notebook, TileCone appears below the cell with a tile on the output. In a script it opens in the default
browser, as it does from a notebook with `browser=True`. No server keeps running and nothing is uploaded.

- The submodules of a module appear as groups under their own paths, such as `attn` and `mlp`. In a long graph they
  start folded into one node each: right-click one and choose **Unfold on canvas** to see inside.
- A saved notebook shows the output again without running the cell, once the notebook is trusted. Each output adds
  about 0.5 MB to the notebook file. `height=` sets its height in pixels, 640 by default.
- A page opened from a script is served once, so reloading it fails. Save it to keep it.
- Edits made in the page are not saved. **export** below its editor writes a workspace file. The editor starts
  closed: press **source** on the left edge.

From a terminal, without writing a script:

```sh
tilecone show model.py:Attention --input 2,16,64
```

This opens what `tilecone.show(Attention().eval(), torch.ones(2, 16, 64))` opens. `tilecone show --help` lists the
options.

- It runs `model.py` as `python model.py` does, except for the part under `if __name__ == "__main__"`.
- The name is a function of tensors, a module, or a class or function that makes a module without arguments. For
  a class that needs some, add `def example(): return Attention(64, 4)` to the file and show `model.py:example`.
- `--input` is repeated for each input tensor, in order. `--dtype bfloat16` applies to the inputs, and to the module
  unless its parameters already have several dtypes.
- `--save attention.html` or `--save attention.tc` writes the file and opens nothing.
- Modules are put in eval mode, since dropout that is on is rejected.
- Arguments by name, one tensor passed twice, tensors without axes, and files that use relative imports need the call
  in Python.

`capture` takes the same arguments as `show` and returns the program, to read, show or save:

```python
program = tilecone.capture(layer, (torch.ones(3, 5), torch.ones(5, 7), torch.ones(7, 2)))
print(program.dsl)
program.show()
program.save("layer.html")  # the same page, to keep or send to someone
program.save("layer.tc")    # the DSL alone, without groups, for **open** in the web app
```

```text
# Captured from one PyTorch call. Shapes and Python branches are those of that call.
x = Tensor(3, 5, dtype=float32)
w1 = Tensor(5, 7, dtype=float32)
w2 = Tensor(7, 2, dtype=float32)
matmul_1 = matmul(x, w1)
relu_1 = relu(matmul_1)
matmul_2 = matmul(relu_1, w2)
```

Both take a `torch.nn.Module` or a Python function, and the tensor or tuple of tensors to call it
with. A module's registered parameters become `Parameter` declarations. Capture runs your Python code, so
use it on code you trust. It sends nothing anywhere, and the program holds no tensor values. A page or a saved
file holds the DSL, a page also the paths or class names of submodules, and nothing else of your code.

Arguments by name go in a dict, as for `torch.export.export`. TileCone shows one result, so a call that
returns several tensors needs `output`, the position of the one to show, counting tensors only:

```python
attention = torch.nn.MultiheadAttention(64, 4, batch_first=True).eval()
x = torch.ones(2, 16, 64)
tilecone.capture(attention, (x, x, x), {"need_weights": False})
tilecone.capture(attention, (x, x, x), output=0)  # leaves out the attention weights it also returns
```

Work that only the other results need is left out of the program and of TileCone's figures. The first lines of the
DSL say so, a `RESULT_LEFT_OUT` notice gives their shapes, and `show` prints it.

A tensor passed for several arguments, like `x` here, is declared once. Other values, such as
`need_weights`, are fixed at what they were in the call.

`program.inputs` and `program.operations` say which argument, parameter or captured operation each DSL
line came from, with a source line where PyTorch recorded one. `program.groups` holds the operations of each
submodule call that has several. `program.diagnostics` holds notices,
such as an input the result does not use. The kinds that change what TileCone's figures mean,
`ARGUMENT_OMITTED`, `OPERATION_SPLIT` and `INTERMEDIATE_NOT_COUNTED`, are also comments on their DSL line, so a saved file keeps them.

## What it accepts

Python 3.12, PyTorch 2.14 to 2.16, and float32, float16 and bfloat16 tensors. Capture reads shapes and
dtypes only, so tensors on the `meta` device are enough. Other devices are accepted, but have not been tested.

| PyTorch | DSL | Condition |
| --- | --- | --- |
| `@`, `matmul`, `mm`, `bmm` | `matmul`, or `einsum` above rank 4 or when one operand has fewer batch axes | Ranks of at least 2. A batch axis of extent 1 is not repeated: expand it first |
| `scaled_dot_product_attention` | `permute_dims`, `matmul`, `multiply`, `softmax`, `matmul` | As many values as keys. No mask, dropout or `enable_gqa` |
| The same with `is_causal=True` | `scaled_dot_product_attention` | Equal batch axes: expand them first. A `scale` is left out |
| `nn.Dropout` and its variants, in eval mode or with `p=0` | nothing | Dropout that is on is random and is rejected |
| `relu`, `gelu`, `silu`, `sigmoid`, `tanh`, `exp`, `log`, `sqrt`, `rsqrt`, `abs`, `-x` | the same names, `negative` | |
| `**`, `pow` | `pow` | |
| `softmax` | `softmax` | Another `dtype` is an `astype` before it |
| `nn.LayerNorm`, `layer_norm` | `layer_norm` | Not a bias without a weight. The epsilon is left out |
| `nn.RMSNorm`, `rms_norm` | `rms_norm` | The epsilon is left out |
| `+`, `-`, `*`, `/` | `add`, `subtract`, `multiply`, `divide` | `alpha` 1, no `rounding_mode`. A number divided by a tensor, `1 / x`, is rejected |
| `maximum`, `minimum` | `maximum`, `minimum` | |
| `expand`, `broadcast_to` | `broadcast_to` | The resulting shape is written, not -1 |
| `sum`, `mean`, `prod`, `logsumexp` | the same names | Another `dtype` is an `astype` before it |
| `amax`, `amin`, `max()`, `min()` | `max`, `min` | `max(dim)` also returns indices and is rejected |
| `permute`, `transpose` | `permute_dims` | |
| `t`, `.T`, `.mT` | `permute_dims` | Rank 2 for `t` and `.T` |
| `reshape`, `view`, `flatten`, `unflatten`, `squeeze`, `unsqueeze`, `x[:, None]` | `reshape` | The resulting shape is written, not -1 |
| `x[1:3]`, `x[:, ::2]` | a subscript, one per sliced axis | |
| `x[0]`, `x[:, -1]`, `select` | a subscript, then `reshape` to drop the axis | |
| `split`, `chunk`, `unbind` | a subscript for each part that is used | |
| `cat`, `stack` | `concat`, after a `reshape` of each tensor for `stack` | Tensors of one dtype |
| `x.float()`, `x.to(dtype)` | `astype`, nothing when `x` has that dtype, or `identity` with `copy=True` | |
| `x[...]`, `contiguous` | `identity`, `contiguous` | No memory format |
| `nn.Linear`, `linear` | `linear`, then `add` for a bias | Weight of rank 2, and a bias that broadcasts to the result |

Arithmetic broadcasts as in PyTorch. A Python number, as in `x * 0.5`, is written as a number:
`multiply(x, 0.5)`. A number takes the dtype of the tensor beside it. `True` and `False` are written as 1 and 0. Infinity and NaN are rejected, because the DSL
has no literal for them.

The DSL has no place for a normalization's epsilon or for `gelu`'s approximation. They change values, but
no shape or dependency, so the line carries a comment such as `# without approximate=tanh` and an
`ARGUMENT_OMITTED` notice says so. TileCone does not count the epsilon's addition, one FLOP per normalized
group, so a norm written out with its epsilon totals slightly more. The comment and the notice both say this:
`# without eps=1e-05; TileCone does not count its addition, one FLOP per normalized group`.

A bias makes `nn.Linear` two operations. The result before the bias is then an intermediate tensor that
TileCone shows and counts, and an `OPERATION_SPLIT` notice and a comment on the bias's line name it. The
DSL's `linear` takes an input of rank 2 or 3, so for other ranks the product is written as an `einsum`.

Without a mask, `scaled_dot_product_attention` is written as its documented definition. PyTorch may run it as one kernel that
never writes those intermediates, which the `OPERATION_SPLIT` notice and the comment on its last line say.

With `is_causal=True` it is one operation in the DSL too, so that a tile needs the keys and values up to its last
row and no more. Its scores are then computed inside it, and TileCone neither shows nor counts them. An
`INTERMEDIATE_NOT_COUNTED` notice and a comment say so.

Other masks remove dependencies too, and TileCone's `softmax` would report whole rows and mark them exact. So an
`attn_mask` is rejected, and so are `tril`, `triu` and `masked_fill`. Use `is_causal=True` for a causal one. **A mask
that you add to scores yourself is not recognised**: it is an ordinary tensor to the exporter, and whole rows are
reported. `nn.MultiheadAttention` with `need_weights=False` and `nn.TransformerEncoderLayer` take
`is_causal=True` together with the mask, which PyTorch then does not read. The encoder layer has to be captured with
gradients enabled, as without them PyTorch replaces it by one kernel that is rejected.

TileCone assumes that inputs and parameters are stored in row-major order. One that is not, such as a
transposed tensor, gets a `NOT_ROW_MAJOR` notice and a comment. A `reshape` of it may copy in PyTorch where TileCone sees a
view. Regions, bytes and FLOPs stay the same.

Limits: 64 operations, 128 operands, rank 8, and 2^53 - 1 bytes in any one tensor, which is TileCone's own
limit. Two different tensors must not share memory.

Anything else raises `ExportError`, whose `diagnostics` list each problem with a stable `code`. There is
no partial program. Attention masks other than `is_causal=True` and convolutions are not supported.

A function that writes Python state outliving the call, such as a counter, is rejected. One that only
reads such state, for example a flag, is captured along the branch it took.

## Why strict capture?

TileCone uses `torch.export.export(..., strict=True)` and reads the graph before decomposition.
The signature identifies parameters, buffers and user inputs. Operator overloads and schemas
let the translator check arguments and reject writes that decomposition can hide. In the capture
study, FX shape propagation ran the function on real values and sometimes changed caller state.
A failed strict capture therefore stops without retrying through FX.

## Development

The package is a [uv](https://docs.astral.sh/uv/) project. `uv.lock` pins torch from PyTorch's
CPU index. From the repository root:

```sh
uv sync --project python --extra test    # python/.venv, with tilecone installed editable
npm install && npm run build:viewer      # the page that `show` fills in; again after a change to the app
uv run --project python --with jupyterlab jupyter lab
uv run --project python pytest python
uv run --project python python python/tests/fixtures.py          # rewrite tests/fixtures/pytorch after a deliberate change
uv run --project python python python/tests/fixtures.py --check  # fail if they are out of date
npx vitest run tests/pytorch             # read them with the TileCone compiler; needs no Python
```

An operator added to the exporter also needs an entry in `tests/random_programs.py`, which draws random
uses of it and labels their forms. The Python tests compare their values with PyTorch, and the TypeScript tests their dependencies.
