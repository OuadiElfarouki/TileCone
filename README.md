# TileCone

*Symbolic dependence and tiling analysis for tensor programs.*

TileCone analyses a small tensor program - a layer, or a short sequence of operations - written in
a line-oriented DSL. Select a region of any tensor and it reports:

- the **Backward Cone**: every element, in every upstream tensor, that the region depends on;
- the **Forward Cone**: every downstream element the region can influence;
- the **Co-access Surface**: the elements of other operands that the region is combined with in
  the same term of a computation.

Declare a tiling instead, and it reports what each tile's task reads and computes, which producer
tasks supply it, and what the plan costs in tasks, FLOPs, recomputed work and bytes moved.

No tensor values are computed. The engine works on shapes, dtypes and integer index regions. A
dependency region is either exact or a marked over-approximation with its reason, and every figure
derived from regions carries its own status: exact, an upper bound, approximate, or unknown (see
[Exact answers and bounds](#exact-answers-and-bounds)).

For `C[M,N] = A[M,K] @ B[K,N]`, the tile `C[64:128, 0:64]` has a Backward Cone of `A[64:128, :]`
and `B[:, 0:64]`: a row band and a column band, and nothing else.

```bash
npm install
npm run dev      # http://localhost:5173
npm test         # unit and integration suite
npm run test:e2e # browser journeys (Playwright, Chromium)
npm run build    # typecheck + production bundle
```

Press `?` in the app for the shortcut sheet.

## The two views

The inspector is split by what a figure rests on. The switch between the two views sits at the top
of the canvas, beside a line saying what a press on the canvas does in the current one, since the
same drag draws a tile in one view and divides a tensor into tasks in the other. `P` switches.

| View | Question | What its figures are |
|---|---|---|
| **Dependencies** | What do the drawn tiles need, feed and share? | Facts about the graph: exact, or a bound with its reason named. |
| **Plan** | How does a declared tiling divide the work? | Exact for that tiling, or a bound with its reason named. |

Neither view assumes an execution you did not state. Which tensors are written to memory and which
are computed where they are needed is a choice a plan makes, and the Plan view is where it is made.

### Dependencies

Draw a tile on any tensor card. Tiles may sit on several tensors at once, which is how two tensors'
demands on a shared input are compared.

The canvas gives each relation its own mark: a solid fill for the Backward Cone (`U` toggles it), a
ruling for the Forward Cone (`D`), a dot stipple for the Co-access Surface (`E`), and a dashed hatch
for any region that is a conservative over-approximation. Hue identifies which tile a mark belongs
to.

The panel lists each tensor in each cone with its slice expression first, then its element and
byte footprint and how many operations away it is. For a tile on a computed tensor it also reports
FLOPs and the cone's byte footprint, duplicate graph-input demand once two tiles can be compared,
and plain-language notes on the constraint each operation puts on tiling or fusion - the
contraction that must be staged, the axis a softmax needs whole. Forward Cone rows say whether the
tile **completes** a downstream region or only **partly** contributes to it: a tile covering part
of a contracted axis reaches an output without determining any element of it.

The Co-access Surface is not the Forward Cone read backwards. For `C = A @ B`, the Forward Cone of
`A[0:4, 0:4]` is `C[0:4, :]`, and that band reads all of `B`. But the block only ever meets
`B[0:4, :]` in a term of the product: those are the elements it is multiplied against. Whether they
must be held at the same time depends on how an execution stages the computation, which co-access
does not assume. It is exact for `einsum` (so `matmul` and `linear`), elementwise operations,
convolutions, `concat` and `take`; `layer_norm` and `rms_norm` fall back to a marked bound.

### Plan

A plan divides produced tensors into regular tiles. Each tile is a **task**: it computes one
complete tile, including its whole reduction. Tiling a tensor is what writes it to memory. A task
reads tiled tensors and graph inputs, and computes any untiled tensor between them itself, so an
untiled intermediate is fused into the tasks that read it and recomputed by each of them.

Under **Tiled tensors**, **tile tensor** lets you choose a produced tensor and enter a tile
extent for each axis before making any canvas gesture. Existing tiles have independent, named
axis fields: Enter or leaving a field applies, and Escape abandons the edit. Any positive whole
number is accepted; a shorter edge task covers the remainder. Editing a tile ends an active replay.

Dragging on an untiled tensor also divides it at the extents drawn; after that, clicking inspects the
task under the pointer. The first click also tiles the tensors its operation reads, so a plan
starts with one operation per task. **fuse** beside a tiled intermediate fuses it into its
consumers, and **materialize** under "Computed in this task" writes it back. On a graph output the
same button reads **stop writing**: untiling an output leaves it unwritten rather than fusing it.

For the inspected task, the panel shows its FLOPs, what it reads from each tensor in operand order
(graph inputs marked as such), which producer
tasks supply that, the untiled tensors it computes, and how many of its outputs use each operand
element ("64 uses per element"). Clicking those figures, here or under Dependencies, turns on the
**reuse lens**: the operand's card is shaded by that count per element, one violet ramp from zero
to the largest, with a legend under the row and the count at the pointer in the card's tooltip.
A GEMM band reads as one flat shade; a convolution's overlapping windows, a shared operand's
crossing bands or a `take`'s widened counts show where elements are used more. Escape, or clicking
the figures again, turns it off. A producer found only through an
over-approximated region is marked as a possible dependency rather than a definite one. For each
tiled tensor and for the whole plan it reports:

| Figure | Meaning |
|---|---|
| tasks, dependencies | task count, and producer tasks summed over tasks |
| FLOPs, recomputed | work summed over tasks, and the part of it more than one task does |
| read, distinct read | bytes each task reads, summed; and the same demand with each element once |
| written | every tiled tensor, once |
| intensity | FLOPs ÷ (read + written) |

These are logical figures for the plan as declared - each task reads its own demand, with no reuse
between tasks, and each tiled tensor is written once - not measured memory traffic. FLOPs, and so
what counts as recomputed, follow each operation's cost formula rather than a minimum over all
algorithms. Per tensor read, the panel also gives demand duplication (summed over distinct) and how
many tasks read each producer tile. For the MLP in the headless example below:

| Plan | Tasks | Dependencies | FLOPs | Recomputed | Read | Written | Intensity |
|---|---|---|---|---|---|---|---|
| `H` 64×128, `Y` 64×64 | 24 | 32 | 67.11M | 0 | 1.8 MB | 320 KB | 31.03 FLOP/B |
| `Y` 64×64, `H` fused | 8 | 0 | 100.66M | 33.55M | 1.6 MB | 64 KB | 56.89 FLOP/B |
| `Y` 64×128, `H` fused | 4 | 0 | 67.11M | 0 | 1.1 MB | 64 KB | 56.89 FLOP/B |

Fusing `H` stops writing and re-reading it, but with 64-wide `Y` tiles two tasks compute each row
band of `H`. Full-width `Y` tiles compute each band once.

Clicking a producer task inspects it and keeps a trail above the heading (`Z (0, 0) › Y (0, 3)`):
any step returns there, and Alt+← returns to the last. **Upstream, to the inputs** breaks the task
down level by level to the graph's inputs: for every tensor above it, the producer tasks it requires
(`8/16`), the input it reads, or the work fused into the tasks one level down. Pointing at a row
outlines those tasks on the card.

**keep** saves the current plan with its figures, and the whole-plan rows gain a column for it, so
up to two kept plans read beside the current one. Under each kept plan a line states what the
current plan changes from it ("fuses H into its consumers and retiles Y 64×64 → 64×128") and which
figures that leaves lower and higher. Each kept plan can be restored as the current tiling, which
undoes like any other plan edit.

**replay** walks the inspected task's family on the graph: what each task reads and computes, with
the part it shares with the inspected task drawn on top, and a trail of the tiles walked so far.
The tasks follow listing order, row by row, which is not an execution order, one task per step. A
family of more than 512 tasks is walked in 512 contiguous runs, so no task is skipped, and the
replay bar says how many tasks each run holds. Playback sweeps the family in about ten seconds;
pause and step to study one task. When the replay ends it holds the last step on the
graph. Its controls sit on the canvas, beside the view switch: ‹ and › step once, ▶ / ❚❚ (or Space) play and
pause, the slider moves to any step, and **clear** fades the overlay. While it shows, the inspected task's own paint
steps back so the run is the subject. **depth** changes what a step is. At 1 a step is one of the family's tasks. At 2
a step is one task producing a tile it reads - for `Z = Y @ A`, one Y task feeding one Z task - and
it moves with the elements of the other operands it is combined with in that Z task (the one block
of A it is multiplied against, not A's whole column), plus what the Y task reads, drawn fainter. At
3 a step is a task one level further up, and so on. Those tasks compute whole tiles. The controls
name each step as a path, `Z (0, 0) ← Y (0, 3)`.

Share links include the current tiling, inspected task, kept tilings and Plan view. Kept
figures are recomputed when the link is opened. Producer details are paged, with total counts
shown even for large sets.

**Steps.** A task whose tile is the result of a contraction sums over the contraction's reduced
axes, and a plan can divide them. Under each tiled tensor a **chunk** field takes how many elements
of a reduced axis one step reduces (`all` for the whole axis); the row then shows the steps per
task, and the largest step and accumulator over the tensor's tasks. For the inspected task, the
**Steps** section walks the steps: what one reads from each tensor, the untiled tensors it needs,
its FLOPs, and the accumulator they build, complete after the last. The step shown is painted on
the cards at full strength over the task's fainter whole demand. Work after the contraction - a
bias, an activation, a cast - applies to the finished sum and is read once per task. A tensor
whose tasks perform no contraction has one step per task, and says why. A view of the
contraction's result that reads one box per box - a permutation, a unit-stride slice, a
broadcast - is passed through like the work after it; a reshape or a strided slice is not.
Beside the chunks, **accumulate in** sets the dtype a task's running sum is held in, and with two
or more reduced axes **order** sets the loop order, typed as the axis names, outermost first.
**closed forms** under a tensor's steps lists its laws as expressions over tile and chunk
extents, such as `2 · tile[M] · chunk[K] · tile[N]` FLOPs per step, each with its figure at the
current plan: the laws of a full tile and chunk under the conditions they hold, and the
tensor's sums over all its tasks, which hold always. A tensor they do not cover says why. For tasks with multiple steps, **Computed over the whole task** expands the fused computations and their materialize controls.

In Plan, **New tile grid** is a secondary default-density control for untiled tensors; it never
changes existing plan tiles and disappears when all produced tensors are tiled. Dependencies
retains the global grid-density slider. At window widths up to 1000 px, the source sits above
the canvas beside the inspector, preserving panel preferences and editor focus.

**Budget.** The **budget** line above the tiled tensors takes two byte counts you state: what a
task may hold of its operands per step, and optionally what an accumulator may take. Figures they
bound are marked `within` or `over`. Editable limits preserve the exact byte count when you leave a field. "Within" is by payload: padding and alignment are not counted.
Nothing models where a kernel holds anything; the default per-step budget is the 99 KiB of shared
memory a block may allocate on the RTX PRO 6000 Blackwell, which is unverified.

**Plans within the budget** lists, on request, the plans no other plan beats on recomputed FLOPs,
bytes moved, the FLOPs of the largest task and largest step, total FLOPs and distinct bytes moved,
trying power-of-two tile extents and the largest chunks that fit. The last two are what the time
bound reads besides the largest task, so a plan dropped as beaten is never faster by the bound
than the plan that beats it. **these tensors** keeps which tensors are tiled; **every fusion choice** also tries
fusing and materializing intermediates. **use** makes a row the current plan and undoes like any
plan edit. A row reads `current` only when its tiling, chunks, reduction order and accumulator dtype match the current plan. Under the rows the sweep states what it did not look at; rows chosen from a capped chunk search are marked because untried chunkings may improve them. Task count is shown but not compared: fewer tasks is not better in itself, and the largest task
is what grows when work is gathered into few of them. With a rate stated the rows are ordered by
the time bound; without one, a line says they are in the comparison order, which is not an order
by speed, and one task computing a whole output usually leads it because it moves the fewest
bytes. The sweep chooses tile extents and chunks only:
a declared loop order and accumulator dtype are kept, the accumulator limit is checked in the
declared dtype, and using a row leaves them as they were.

**Rates.** Under the plan's totals, **rates** takes a peak FLOP rate and a memory bandwidth,
typed as `36 TFLOP/s`, `1.8 TB/s` or a number. With one stated the plan shows `time ≥`: the
larger of FLOPs over the FLOP rate and distinct bytes read plus written over the bandwidth,
with each term and which one is the larger. With a FLOP rate it also shows a **largest task**
term: the FLOPs of the task that does the most, over one SM's share of the rate (the rate divided
by the **SMs** field, which defaults to the preset's 188; state your GPU's count when the rate is
another machine's). Times are rounded down, since each is a lower bound. A plan cannot finish before its largest task, so a plan that puts all
the work in one task gets a bound that many tasks would beat. It is a lower bound under those stated rates, not a
predicted run time, and a plan whose work is only an upper bound has no bound. Rates travel in
share links and workspace files.

A reduction split across tasks, working sets and execution order are not modelled.

## Writing a graph

One statement per line, `#` comments, single assignment. Scalars bind symbolic dimensions;
`Tensor` declares an input and `Parameter` a weight. Axes may be named, and a dimension may be
arithmetic over bound symbols. A symbol may also be derived from the ones above it (`E = H*D`);
it sizes dimensions under its own name, and its value follows from the definition.

```
B = 1
H = 4
S = 128
D = 32
E = H*D

X  = Tensor(batch=B, seq=S, emb=E, dtype=float16)
Wq = Parameter(emb=E, proj=E, dtype=float16)

Qp = einsum("bse,ef->bsf", X, Wq)
Q4 = reshape(Qp, [B, S, H, D])
Qh = permute_dims(Q4, [0, 2, 1, 3])
Sc = einsum("bhqd,bhkd->bhqk", Qh, Qh)
P  = softmax(Sc, axis=-1)
Pq = P[:, :, 0:S/2]
Y  = sum(X, axis=emb)
```

### Functions and their parameters

Function names and keywords follow the [Python Array API Standard](https://data-apis.org/array-api/)
(the part NumPy, PyTorch, JAX and CuPy share), and `torch.nn.functional` for the network operations
the standard does not cover. Each concept has one spelling: `axis`, not `dim`; `keepdims`, not
`keepdim`; `float16`, not `fp16`. An error for another library's spelling names this one.

Every function has a signature, read like a Python one:

```
conv2d(input, weight, *, stride=…, padding=…, dilation=…, groups=…)
sum(x, *, axis=…, keepdims=…)
layer_norm(x, weight=None, bias=None, *, axis=…)
```

Parameters before `*` may be given by position or by name; those after it only by name.
Arguments bind by Python's rules, and a parameter given twice, a keyword the function does not
take, or a required one left out is an error that names it and shows the signature.

A value is written in one of a few forms, and the form is defined once for every function that
takes it:

| Value | Written as | Example |
|---|---|---|
| axis | an int, negative from the end, or an axis name | `axis=-1`, `axis=seq` |
| axes | one axis or a list; left out means every axis where a function says so | `sum(X)`, `axis=[0, seq]` |
| spatial | one int for every spatial axis, or one per axis | `stride=2`, `stride=[2, 1]` |
| padding | one int, one per spatial axis, or a `[lo, hi]` pair per spatial axis | `padding=1`, `padding=[[0, 1], [1, 1]]` |
| pad_width | NumPy's forms: one int, one `[lo, hi]` pair, or a pair per axis | `pad(X, 1)`, `pad(X, [0, 2])` |
| extent | an int or an expression over the size symbols | `[B, S, H*D]`, `split(X, D)` |
| dtype | a bare word | `astype(X, bfloat16)` |
| free text | a quoted string | `einsum("ij,jk->ik", A, B)` |

Slicing uses subscript notation, `X[a:b:c, ...]`, with NumPy's rules: a part left out takes its
default, a negative bound counts from the end, and axes past the last item are taken whole.
Bounds may be expressions (`X[:, 0:S/2]`). An integer index, which would drop its axis, is an
error that names the range keeping it.

Ctrl/Cmd+Enter runs the source. Every independent error is reported in one pass, in source order,
each underlining the part it is about. Extents an operation needs to match are checked as
expressions, not only as numbers: `M*2` against `N*2` builds when `M` and `N` are bound to the
same value, with a warning that another value of either breaks it. Clicking a diagnostic selects
what it is about in the source. Once built, each size parameter (`M = 256`) gets a value box under the editor
that rewrites the number in the source (a derived symbol gets none), with a stepper that doubles a power of two, moves other even
values by 32 and odd ones by 1; a run that only changes sizes keeps
the cards where you placed them, their views, and the viewport. The source panel carries built-in examples, among them
multi-head attention, KV-cache and grouped-query decode steps, a SwiGLU feed-forward block and MoE
expert dispatch. Three of them are worked experiments: tile size and reuse in a GEMM, fusion and
recomputation in an MLP, and splitting a layer_norm's normalised axis. Running one opens the Plan
view on a plan with two others kept beside it, and the source's comments state the question and
what the figures show. The share button encodes the source, the tiles and the view settings in a link.

The **grid** control under the canvas sets about how many tiles cross each axis (`≈20 per axis` by
default, down to single elements). The tile is a power of two decided by the axis's length alone,
so an axis of one length is gridded alike on every card and editing one tensor never re-grids
another; each card's header shows its tile as rows × columns. Under the pointer, the card outlines
the box a click would take. **snap** off cuts exact element ranges instead of whole tiles.

**Alt+→** and **Alt+↓** grow the selected tile's right or bottom edge one grid step, and **Alt+←**
and **Alt+↑** shrink it back. While you grow it, the cards outline what the larger tile needs that
the starting tile did not, and a Growth section under the Axes table lists it per tensor: one more
column block of a GEMM tile needs no more of A and a whole band of B.

## What's supported

| | |
|---|---|
| | |
|---|---|
| **Contraction** | `einsum(subscripts, *operands)` (incl. diagonals and traces), `matmul(x1, x2)` (rank 2, 3 or 4), `linear(input, weight)` |
| **Elementwise** | `add` `multiply` `maximum` `minimum` (two or more operands), `subtract` `divide` `pow`, `relu` `gelu` `silu` `sigmoid` `tanh` `exp` `log` `sqrt` `rsqrt` `negative` `abs`, with NumPy broadcasting |
| **Reduction** | `sum` `mean` `prod` `max` `min` `logsumexp`, each `(x, *, axis, keepdims)` |
| **Normalisation** | `softmax(x, *, axis)`, `layer_norm(x, weight, bias, *, axis)`, `rms_norm(x, weight, *, axis)` |
| **Shape** | `reshape(x, shape)`, `permute_dims(x, axes)`, `X[a:b:c]`, `pad(x, pad_width, *, mode)` (constant/reflect/edge), `concat(arrays, *, axis)`, `split(x, sizes, *, axis)`, `broadcast_to(x, shape)`, `identity`, `contiguous` |
| **Spatial** | `conv1d` `conv2d` `conv3d` (grouped, strided, dilated, padded), `max_pool1d…3d`, `avg_pool1d…3d` |
| **Other** | `cumulative_sum(x, *, axis, reverse)`, `take(x, indices, *, axis, index_values)`, `astype(x, dtype)` |
| **Barrier** | `opaque`: an operation whose shapes are known and whose semantics are not |

Dtypes are `float32` `float16` `bfloat16` `float8` `int64` `int32` `uint8` `int8` `bool`.
Operations that compute from several tensors promote (`float16 + float32 → float32`, following
PyTorch); operations that only move data require a match, since one output buffer has no result
type to infer.

**Not supported yet.** `matmul` needs matching ranks (no 3D @ 2D, no batch broadcast); einsum has
no ellipsis; `reshape` takes no `-1`; slices have no negative steps or integer indices; there is no
infix arithmetic (`A @ B`); there is no `conv_transpose`,
batch/group norm, `where`, `argmax`/`topk`, or comparison operator; a name is bound once, so
`X = relu(X)` is an error.

Anything missing can still be carried, rather than blocking the graph it sits in:

```
H = opaque(X, S, op="BatchNormalization", shapes=[[N, C]])
```

A barrier declares its output shapes and nothing else. Every output element is assumed to read
every input element: the weakest true statement about an operation nobody has described, so it is
a superset by construction, marked inexact with the original name as its reason. Cards show that
name rather than `opaque`. A barrier's own arithmetic cannot be bounded, so a FLOP total that spans
one is reported as `unknown`; byte figures through it remain upper bounds.

## Exact answers and bounds

A `Region` is a union of half-open axis-aligned boxes carrying an `exact` flag:

- `exact: true` - the region is **precisely** the dependency set.
- `exact: false` - the region is a **superset**, never a subset, and always carries a reason
  (`"strided conv"`, `"diagonal einsum"`, `"reshape run cap exceeded"`, …). The canvas hatches
  these so an over-approximation is never shown as an exact answer. Past a box cap a region is
  coarsened by merging neighbours into their hulls rather than collapsed to one bounding box.

A region that is a strict *subset* of the true dependency set is a critical bug, because it omits
real dependencies. Most of the test suite exists to rule that out.

**Boxes may overlap.** In `C = matmul(A, A)` a tile of `C` reads a row band and a column band of
`A`, and they share a square. Storing the region disjointly would clip that square out of one band
and report three fragments, two of which no operand reads. The rule that makes overlap safe:
**cardinality is measured on the set.** Elements, bytes, percentages and FLOPs count a shared
element once, so summing the visible boxes exceeds the element total whenever they overlap - a row
states that difference as `N shared`.

Every figure carries its own status, shown beside it:

| Shown | Meaning |
|---|---|
| a plain number | exact |
| `≤` | an upper bound, from an over-approximated region |
| `≥` | a lower bound under its stated assumptions |
| `~` | approximate in an unknown direction: a ratio of bounds, or a sampled estimate |
| `unknown` | no number, e.g. a FLOP total across a barrier |

The headless plan API also provides exact closed forms for contractions with supported pointwise
epilogues (`core/plan/closed-forms.ts`), including edge tiles and final chunks, and family
totals such as the bytes a GEMM reads, `2·M·K·ceil(N/BN) + 2·K·N·ceil(M/BM)`. The API includes
readable interior laws, author-facing axis labels and overridable chunk variables with full-axis
defaults. Shape-preserving unary operations, casts and one bias/residual add are supported after
the contraction. Unsupported mappings and extents that have no expression across bindings return
a reason. The Plan panel lists the full-tile laws and the family sums (**closed forms**) and the
time bound (**rates**); the general forms with edge tiles are in the API only.

`planTimeBound(work, rates)` in `core/plan/time-bound.ts` computes `max(FLOPs / flopsPerSecond,
(readDistinct + written) / bytesPerSecond)`. It is conditional: the counted arithmetic must be
executed, all counted logical traffic must cross the boundary described by the bandwidth, and
supplied rates must be ceilings for the corresponding work. It is not an unconditional GPU
runtime prediction; cache-served intermediates need not cross a device-memory boundary. Each
rate can establish its own term. The API reports both terms and their limiting modeled lower
term when both are known; otherwise it marks the result partial. Only when no rate at all is
given is there no result. An unusable term is `unknown` and does not discard a known bound
from the other channel. Summed traffic is reported separately as a scenario, not a runtime upper
bound. Preset rates remain unset. An optional `taskFlopsPerSecond` adds `terms.largestTask`,
`Work.largestTask` over that rate, assuming no task runs faster than it.

## Headless API

`compileDSL` is the checked boundary for user-authored programs, and exposes the symbolic executor:

```ts
import { compileDSL } from "./src/parse/compiler";
import { box, fromBox } from "./src/core/region";

const program = compileDSL(`
  A = Tensor(256, 512, dtype=float16)
  B = Tensor(512, 256, dtype=float16)
  C = matmul(A, B)
`);

const cone = program.executor.upstream("C", fromBox(box([64, 128], [0, 64])));
cone.tensors.get("A"); // region 64:128, 0:512, exact
```

`downstream`, `entangled`, and the frontier-bounded `upstreamWithin` / `downstreamWithin` sit
beside it. Use `tryCompileDSL` to get diagnostics as data instead of an exception.

Plans are checked against the resolved graph:

```ts
import { tilePlan } from "./src/core/plan/plan";
import { interfaceOf, planReport, supplyOf } from "./src/core/plan/interfaces";

const mlp = compileDSL(`
  X  = Tensor(256, 128, dtype=float16)
  W1 = Parameter(128, 512, dtype=float16)
  W2 = Parameter(512, 128, dtype=float16)
  H  = matmul(X, W1)
  Y  = matmul(H, W2)
`);

const plan = tilePlan(mlp.resolved, { H: [64, 128], Y: [64, 64] });
const supply = supplyOf(plan, { tensorId: "Y", coord: [1, 0] }); // four H producer tasks
const family = interfaceOf(plan, "Y"); // per tensor read: summed, distinct, duplication, fan-out
const report = planReport(plan); // each family's work, and the plan's total

// Y's tasks compute the rows of H they need instead of reading H's tasks.
// H is still tiled, so its tasks and writes are still counted.
const fused = tilePlan(mlp.resolved, { H: [64, 128], Y: [64, 64] }, {}, { Y: ["H"] });
```

The fourth argument declares, per consuming tensor, which tiled tensors its tasks recompute rather
than read. The app does not expose it yet.

`core/` and `parse/` import no React or browser API, so the oracle and any CLI run without a DOM.

## Testing

Correctness is checked against a **brute-force oracle** (`tests/corpus/oracle.ts`) rather than
against the analytic rules themselves. Every element of every tensor gets a unique id; id-sets
propagate using each operation's *pointwise semantics* (`oracleDeps`), never its box-level rule. The
analytic region must then **equal** the oracle set when `exact`, and **contain** it when not.

The oracle covers:

- every operation in the registry. `listOps()` drives a coverage test against a fixture table, so
  a newly registered operation fails the suite until it has one;
- random 5–15 node graphs, including diamonds, and the built-in examples at small shapes;
- the fallback branches, whose thresholds are parameters so they can be lowered to shapes brute
  force can enumerate;
- bounded cones, against an oracle that cuts at the same frontier pointwise;
- tile plans: what each task reads and computes, producer sets, and each family's summed and
  distinct bytes and fan-out, on random graphs with some tensors left untiled.

A separate registry-wide law checks that `forward` and `backward` agree about whether the dependency
relation between a given input box and output box is empty, which needs no oracle and so applies to
every operation at any size.

A few journeys also run in a real browser (`e2e/`, Playwright): resizing a card and cancelling or
undoing it, selecting a diagnostic in the editor, replaying while the inspected task changes, and
restoring a shared link in a fresh browser. They cover what the unit suite cannot reach - pointer
capture, real key events, textarea selection, the analysis Worker and the clipboard - and
complement it rather than repeat it. `npm run test:e2e` starts the dev server in the `e2e` mode,
which exposes the store to the page for setup and assertions; no other build carries it.

## Layout

```
src/
  core/          headless engine
    region.ts    the box algebra everything rests on
    iteration.ts an operation's loop axes, and the projections its relations are
    graph.ts     IR, validation, topological order, shape inference
    propagate.ts backward/forward walk, transitive or stopped at a frontier
    ops/         the operation registry; einsum carries the contractions
      kinds.ts   the value kinds every attribute is declared as
    metrics.ts   FLOPs, bytes, intensity
    plan/        tile families, tasks, producer/consumer joins
  parse/         lexer -> AST -> graph, JSON front end, compiler facade
    signatures.ts  the DSL's functions, as signatures over the registry
    bind.ts      binding a call's arguments to a signature
  examples/      built-in graphs
  view/          presentation model shared by the Worker and the store; no React
  worker/        compilation, layout and plan/reuse analysis off the UI thread
  state/         the Zustand store and its action slices
  components/    React and canvas drawing
tests/           mirrors src/; tests/corpus/ holds the oracle and whole-engine suites
```

Imports only point down that list - `core`, `parse` ← `examples` ← `view` ← `worker`, `state` ←
`components` - and `tests/corpus/layers.test.ts` fails on any that does not.

See `SYSTEM.md` for the architecture and implementation invariants. `docs/README.md` classifies the
remaining design documents so historical plans are not mistaken for the live system contract.
