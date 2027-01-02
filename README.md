# TileCone

*Symbolic dependence and tiling analysis for tensor programs.*

TileCone takes a small tensor program - one layer, or a short sequence of operations - and answers
two questions about it without computing a single tensor value:

- **What does this tile need?** Select a region of any tensor and see its **Backward Cone** (every
  upstream element it depends on), its **Forward Cone** (every downstream element it can influence)
  and its **Co-access Surface** (the elements of other operands it is combined with in the same
  term of a computation).
- **What does this tiling cost?** Divide tensors into tiles, each tile one task, and see what every
  task reads and computes, which producer tasks supply it, and what the whole plan costs in FLOPs,
  recomputed work and bytes moved.

For `C[M,N] = A[M,K] @ B[K,N]`, the tile `C[64:128, 0:64]` depends on `A[64:128, :]` and
`B[:, 0:64]`: a row band and a column band, and nothing else. The engine works on shapes, dtypes
and integer index regions, so the same answer holds for any values.

```bash
npm install
npm run dev      # http://localhost:5173
npm test         # unit and integration suite
npm run test:e2e # browser journeys (Playwright, Chromium)
npm run build    # typecheck + production bundle
```

The source panel has built-in examples: multi-head attention, KV-cache and grouped-query decode,
a SwiGLU block, MoE dispatch, and three worked experiments on tile size, fusion and a split
`layer_norm`. Expand **Operations** below the editor to jump to an operation and select a tile
of its output.

The canvas has two tools. **tiles**, the default, draws and edits tiles on the tensors.
**arrange** moves cards, operations and groups, and opens a card's options on right-click.
Clicking an operation on the canvas switches to **arrange**; `Esc` returns to **tiles**.

To name a stage, Ctrl/Cmd-click its operations in the list or on the canvas, or click its first
and Shift-click its last to take every operation on a path between them. Then right-click the
selection and choose **Group**; the menu says why when a selection cannot be grouped.
**Fold on canvas** draws a group as one node, which says what it hides.

`P` switches between the two views and `?` lists the shortcuts.

The optional [Python package](python/README.md) opens a PyTorch module or function here with one call,
below a notebook cell or in the browser, or with one command in a terminal.

Use **open** below the editor to load a UTF-8 `.tc` file, including one saved by that package. TileCone selects a tile of the first
output when it has elements. A saved `.json` workspace restores its own selection and draft.
Both files open locally in the browser.

## Two views

**Dependencies** shows facts about the graph. Draw tiles on the tensor cards, on one tensor or
several, and each relation gets its own mark: a solid fill for the Backward Cone, a ruling for the
Forward Cone, a stipple for the Co-access Surface, and a dashed hatch for any region that is an
over-approximation. **What it needs** and **What it feeds** show groups of up to three tensors in full.
Longer groups show two rows until expanded. Edit an existing tile to compare the slices, bytes,
work and operand reuse with its previous range. Above twelve tiles the inspector traces merged
regions, so only the previous range is available for comparison. Dependency notes explain which contraction to stage or which axis a softmax needs whole.

Forward Cone rows say whether the tile **completes** a downstream region or only **partly**
contributes to it: a tile covering part of a contracted axis reaches an output without determining
any element of it. And the Co-access Surface is not the Forward Cone read backwards. For
`C = A @ B`, the block `A[0:4, 0:4]` reaches `C[0:4, :]`, and that band reads all of `B`; but the
block is only ever multiplied against `B[0:4, :]`.

Clicking a "uses per element" figure shades an operand by how many outputs use each element,
which shows where a convolution's windows overlap or a `take` reads more than once.

Use **axes** beside the grid slider to set a tile extent for a shared dimension such as `M`.
In **Plan**, the fields at the bottom of the canvas set the tile of the tensor you are studying, at
any size. The tensors it is computed from take the tiles its tasks read and follow it when it
changes. Under **Tiled tensors** each says whether it follows or is fixed; editing one fixes it, and
**follow** makes it follow again.
A click or drag inside a shortened edge cell keeps the full tile size for the plan.
After a drag, the inspector shows the task where you pressed. The tooltip follows the
outline under the pointer, which may end over a different task.

**Plan** shows what a declared tiling does. Tiling a tensor writes it to memory. A tensor left
untiled is computed inside each task that reads it, so fusion is simply the absence of a tiling,
and its cost shows up as recomputed work. For the two-layer MLP in the [API example](#headless-use):

| Plan | Tasks | FLOPs | Recomputed | Read | Written | Intensity |
|---|---|---|---|---|---|---|
| `H` 64×128, `Y` 64×64 | 24 | 67.11M | 0 | 1.8 MB | 320 KB | 31.03 FLOP/B |
| `Y` 64×64, `H` fused | 8 | 100.66M | 33.55M | 1.6 MB | 64 KB | 56.89 FLOP/B |
| `Y` 64×128, `H` fused | 4 | 67.11M | 0 | 1.1 MB | 64 KB | 56.89 FLOP/B |

Fusing `H` stops writing and re-reading it, but with 64-wide `Y` tiles two tasks compute each row
band of `H`. Full-width `Y` tiles compute each band once.

From there the Plan view can:

- follow a task to the producer tasks it needs, level by level up to the graph inputs, and replay
  a whole family of tasks on the canvas, or a chain of producer tasks feeding one another;
- divide a contraction's reduction into steps, show what one step reads and the accumulator it
  builds, and check the largest step against a byte budget you state. The laws behind those
  figures are shown as expressions, such as `2 · tile[M] · chunk[K] · tile[N]` FLOPs per step;
- keep two plans beside the current one, including chunks, loop order and accumulator dtype.
  **Restore** also brings back which tiles follow a consumer, even when only ownership
  changed. Compare largest steps under the same budget, see
  exact changes in logical reads, writes and recomputation, and, where available, see a pair
  of tasks computing a shared slice of an intermediate whose recomputation changed. If an
  intermediate’s contribution is uncertain, the comparison can show the total change alone.
  For an over-budget step, **use** applies a verified chunk when available. **Explore alternatives**
  opens the budget search without running it.
- search for the plans within the budget that no other plan beats on recomputed work, FLOPs, bytes moved
  and the size of the largest task and step;
- show a lower bound on time under **Time bound and hardware rates**. Enter a FLOP rate and
  bandwidth to see the terms. One accounts for the largest task, since a plan cannot finish
  before that task completes.

These are logical figures for the plan as declared, not measured traffic: execution order,
working sets and reductions split across tasks are not modelled.

## Exact, or marked as a bound

Every dependency region is either exact or a superset of the true one, marked with its reason
(`"strided conv"`, `"reshape run cap exceeded"`) and drawn hatched. It is never a subset: a region
that left out a real dependency would be a bug, and most of the test suite exists to rule that
out. Every figure derived from regions carries its own status:

| Shown | Meaning |
|---|---|
| a plain number | exact |
| `≤` | an upper bound, from an over-approximated region |
| `≥` | a lower bound under stated assumptions |
| `~` | approximate in an unknown direction |
| `unknown` | no number, e.g. work without a cost model or a count outside the safe integer range |

Regions are unions of boxes that may overlap. In `C = matmul(A, A)` a tile of `C` reads a row band
and a column band of `A` that share a square; storing them disjointly would report fragments no
operand reads. Counts are taken on the set, so a shared element is counted once.

An empty slice holds no elements. Broadcasting to an empty axis gives an empty result, a
contraction with zero terms reads no operands, and edge padding cannot extend an empty axis.

## Writing a graph

One statement per line. Scalars bind symbolic dimensions, `Tensor` declares an input and
`Parameter` a weight; axes may be named, and extents are expressions over the symbols.

```
B = 1
S = 128
H = 4
D = 32
E = H*D

X  = Tensor(batch=B, seq=S, emb=E, dtype=float16)
Wq = Parameter(emb=E, proj=E, dtype=float16)

Qp = einsum("bse,ef->bsf", X, Wq)
Q4 = reshape(Qp, [B, S, H, D])
Qh = permute_dims(Q4, [0, 2, 1, 3])
Sc = einsum("bhqd,bhkd->bhqk", Qh, Qh)
P  = softmax(Sc, axis=-1)
```

Names follow the [Python Array API Standard](https://data-apis.org/array-api/), and
`torch.nn.functional` for network operations the standard does not cover, with one spelling per
thing (`axis`, not `dim`). Supported: contractions (`einsum`, `matmul`, `linear`), elementwise
operations with broadcasting and numbers (`divide(X, 2)`), reductions, `softmax`, causal `scaled_dot_product_attention`, `layer_norm`, `rms_norm`, reshapes,
permutations, slicing, `pad`, `concat`, `split`, convolutions, pooling, `cumulative_sum`, `take`
and `astype`. Anything else can be carried as `opaque(..., op="BatchNormalization", shapes=...)`,
which is assumed to read every input element and is marked as a bound.

Not supported yet: batch broadcasting in `matmul`, einsum ellipsis, `reshape` with `-1`, negative
slice steps, infix arithmetic (`A @ B`), `conv_transpose`, batch and group norm, `where`,
`argmax`/`topk`, and comparisons. A name is bound once, so `X = relu(X)` is an error.

Errors are reported all at once, in source order. Extents are checked as expressions, so `M*2`
against `N*2` builds when `M` and `N` hold the same value, with a warning that they need not.

## Headless use

`core/` and `parse/` import no React or browser API, so everything above is available as a
library:

```ts
import { compileDSL } from "./src/parse/compiler";
import { executeQuery } from "./src/core/executor";
import { box, fromBox } from "./src/core/region";
import { tilePlan } from "./src/core/plan/plan";
import { planReport } from "./src/core/plan/interfaces";

const gemm = compileDSL(`
  A = Tensor(256, 512, dtype=float16)
  B = Tensor(512, 256, dtype=float16)
  C = matmul(A, B)
`);
executeQuery(gemm.resolved, { tensorId: "C", region: fromBox(box([64, 128], [0, 64])) })
  .backward!.tensors.get("A"); // 64:128, 0:512, exact

const mlp = compileDSL(`
  X  = Tensor(256, 128, dtype=float16)
  W1 = Parameter(128, 512, dtype=float16)
  W2 = Parameter(512, 128, dtype=float16)
  H  = matmul(X, W1)
  Y  = matmul(H, W2)
`);
planReport(tilePlan(mlp.resolved, { H: [64, 128], Y: [64, 64] })).total; // the first row above
```

## How it is tested

Answers are checked against a brute-force oracle, not against the analytic rules. Every element of
every tensor gets an id, ids propagate through each operation's pointwise semantics, and the
analytic region must equal that set when exact and contain it when not. The oracle covers every
registered operation, random graphs, the built-in examples, the fallback branches (their thresholds
are parameters, lowered until brute force can reach them) and tile plans. A few browser journeys
cover what unit tests cannot: pointer capture, real key events, the analysis Worker.

## Where things are

```
src/
  core/        the headless engine: regions, the operation registry, propagation, plans
  parse/       the DSL: lexer, parser, signatures, compiler
  examples/    built-in graphs
  view/        presentation model shared by the Worker and the store
  worker/      compilation, layout and plan analysis off the UI thread
  state/       the Zustand store
  components/  React and canvas drawing
tests/         mirrors src/; tests/corpus/ holds the oracle
```

Imports only point down that list, and a test fails on any that does not. `SYSTEM.md` is the
architecture: the invariants, the data flow, and how each figure is computed. The [documentation map](docs/README.md)
lists the maintained guides. The [roadmap](docs/roadmap.md) tracks product priorities and
first-use testing.
