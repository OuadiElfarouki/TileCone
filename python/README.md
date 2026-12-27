# tilecone for Python

Translates one call of a small PyTorch computation into TileCone DSL, to paste into the TileCone
editor. It is optional: the web app does not need Python.

```python
import torch, tilecone

def layer(x, w1, w2):
    return torch.relu(x @ w1) @ w2

program = tilecone.capture(layer, (torch.ones(3, 5), torch.ones(5, 7), torch.ones(7, 2)))
print(program.dsl)
program.save("layer.tc")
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

`capture` takes a `torch.nn.Module` or a Python function, and a tuple of tensors to call it with. A
module's registered parameters become `Parameter` declarations. Capture runs your Python code, so use
it on code you trust. It sends nothing anywhere and the result holds no tensor values.

`program.inputs` and `program.operations` say which argument, parameter or captured operation each DSL
line came from, with a source line where PyTorch recorded one. `program.diagnostics` holds notices,
such as an input the result does not use.

## What it accepts

Python 3.12 and PyTorch 2.16, on CPU, with float32 tensors and one returned tensor.

| PyTorch | DSL | Condition |
| --- | --- | --- |
| `@`, `matmul`, `mm` | `matmul` | Both operands of rank 2 |
| `relu` | `relu` | |
| `+`, `-`, `*`, `/` | `add`, `subtract`, `multiply`, `divide` | `alpha` 1, no `rounding_mode`. A number divided by a tensor, `1 / x`, is rejected |
| `maximum`, `minimum` | `maximum`, `minimum` | |
| `expand`, `broadcast_to` | `broadcast_to` | The resulting shape is written, not -1 |
| `sum`, `mean`, `prod`, `logsumexp` | the same names | No `dtype` other than float32 |
| `amax`, `amin`, `max()`, `min()` | `max`, `min` | `max(dim)` also returns indices and is rejected |
| `permute`, `transpose` | `permute_dims` | |
| `t`, `.T`, `.mT` | `permute_dims` | Rank 2 |
| `reshape`, `view` | `reshape` | The resulting shape is written, not -1 |

Arithmetic broadcasts as in PyTorch. A Python number, as in `x * 0.5`, is declared as an input of rank 0
with its value in a comment, because the DSL has no number operand. TileCone therefore lists it among
the inputs and counts its 4 bytes. A `SCALAR_AS_INPUT` notice says so.

Limits: 64 operations, 128 operands, rank 8 and 4,096 bytes of DSL.

Anything else raises `ExportError`, whose `diagnostics` list each problem with a stable `code`. There is
no partial program. `nn.Linear`, slicing, softmax, normalization and batched `matmul` are not
supported yet.

A function that writes Python state outliving the call, such as a counter, is rejected. One that only
reads such state, for example a flag, is captured along the branch it took.

## Development

From the repository root, in an environment of your choice:

```sh
uv pip install --extra-index-url https://download.pytorch.org/whl/cpu \
  --index-strategy unsafe-best-match "torch==2.16.0+cpu" -e "./python[test]"
python -m pytest python
python python/tests/fixtures.py          # rewrite tests/fixtures/pytorch after a deliberate change
python python/tests/fixtures.py --check  # fail if they are out of date
npx vitest run tests/pytorch             # read them with the TileCone compiler; needs no Python
```
