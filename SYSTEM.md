# TileCone System Architecture

This document describes TileCone as it is implemented today. It is an engineering map of the system: where source text becomes an executable graph, how tensor regions propagate through operations, and how the React UI turns those results into an interactive visualization.

For an introduction - purpose, setup, the two views and a DSL example - see `README.md`. This document focuses on boundaries, invariants, data flow, and extension points. `docs/README.md` records which supporting documents are current, historical, local-only, or disposable.

## 1. Purpose and execution model

TileCone is a symbolic tensor-dependency explorer. Given a tensor graph and a selected region of one tensor, it answers two questions:

- **Backward Cone** (upstream): which input and intermediate elements can influence this region?
- **Forward Cone** (downstream): which later elements can be influenced by this region?

TileCone does **not** execute tensor values. Its interpreter operates on shapes, dtypes, index transformations, and regions of integer index space. FLOPs and memory traffic are estimates derived from that symbolic execution.

The top-level flow is:

```text
DSL source
    │
    ▼
parser ──► unresolved Graph + source map
    │
    ▼
graph resolver
    ├── validates structure, attributes, arity, shapes, and dtypes
    ├── topologically orders nodes
    └──► ResolvedGraph
              │
              ▼
       checked queries (executeQuery, executeBoundedQuery)
          ├── backward propagation
          ├── forward propagation
          └── region-aware metrics
              │
              ▼
        Zustand UI state
          ├── graph layout and tensor canvases
          ├── selection composition
          └── inspector and diagnostics
```

The core is deliberately headless. Parsing, graph resolution, propagation, and metrics do not depend on React or browser APIs.

## 2. Source layout

```text
src/
├── core/
│   ├── graph.ts          graph IR validation and resolution
│   ├── coordinates.ts    exact mixed-radix stepping with row-major carry and borrow
│   ├── executor.ts       checked public query boundary
│   ├── propagate.ts      generic forward/backward worklist, transitive or stopped at a frontier
│   ├── reach.ts          the paths joining a cone's tensors to the tile: shortest, longest, computing, count
│   ├── entangle.ts       what a region is combined with, per operation
│   ├── region.ts         exact and conservative region algebra
│   ├── iteration.ts      an operation's loop axes and access maps, and the projections of a box of them
│   ├── metrics.ts        FLOP and byte estimates, and the layouts that make an operation a view
│   ├── demand.ts         summed and distinct demand on one tensor from several readers, and across drawn tiles
│   ├── contribution.ts   whether a tile completes its forward cone, or only adds to it
│   ├── cone-change.ts    what one cone holds of each tensor that another does not
│   ├── tally.ts          a count per element as weighted boxes, and its measurement
│   ├── multiplicity.ts   how many outputs of each operation in a cone read each operand element
│   ├── expand.ts         composite-to-primitive graph rewrites
│   ├── notes.ts          plain-language dependency constraints
│   ├── shapes.ts         symbolic dimensions and shape errors
│   ├── dim-algebra.ts    canonical forms of dimension expressions, and equality for every binding
│   ├── order.ts          text ordering that does not depend on the locale
│   ├── dtypes.ts         canonical dtypes, byte widths, and the promotion lattice
│   ├── ops/              operation semantics, attribute kinds, registry, barriers, and fallback thresholds
│   └── plan/
│       ├── tile-family.ts  regular tilings: tails, lazy coordinates, the tiles a box meets
│       ├── plan.ts         tile families checked against a graph, and each task's demand
│       ├── interfaces.ts   producer/consumer joins, family demand, and what a plan costs
│       ├── steps.ts        a task's reduction divided into steps, and what each step reads
│       ├── input-tiles.ts  the tiles operands take from the tile of the result that reads them
│       ├── chunking.ts     the chunks that keep a step within a byte limit in the fewest steps
│       ├── closed-forms.ts exact laws for direct staged contractions, in their own variables
│       ├── repetition.ts   an example slice two tasks compute in one plan and not in another
│       ├── time-bound.ts   the conditional time bound: compute, memory and largest-task terms
│       ├── presets.ts      machines a budget and an SM count can be taken from
│       ├── sweep.ts        the plans within a stated budget that no other beats
│       ├── replay.ts       a family's tasks one by one, and what each shares with the inspected task
│       └── limits.ts       the plan subsystem's work bounds and output caps (`PlanLimits`)
├── parse/
│   ├── lexical.ts        identifier, string, and comment rules, shared with the highlighter
│   ├── ast.ts            DSL syntax tree
│   ├── parser.ts         text -> AST, recovering per line
│   ├── signatures.ts     the DSL's functions, as signatures over the registry
│   ├── bind.ts           a call's arguments bound to a signature, and the DSL's dtype spellings
│   ├── lower.ts          AST -> Graph: binding, subscripts and name resolution
│   ├── wording.ts        resolver messages restated in the source's terms
│   ├── dsl.ts            facade over the above, plus the serializer
│   ├── compiler.ts       three-phase facade and collected diagnostics
│   ├── source.ts         source spans, source maps, per-argument spans
├── view/               presentation model: pure functions and data, no React, no store
│   ├── tensor/
│   │   ├── tensor-view.ts    visible-axis and hidden-axis view configuration: project, slice, unfold
│   │   ├── fold.ts           unfolded panels: stride order, gaps, hit-testing
│   │   ├── fold-layout.ts    shared nesting and size budgets for layout and validation
│   │   ├── deck.ts           a slice card's deck: how many sheets lie behind the slice
│   │   ├── tiling.ts         tile-size policy, and the grid control's stops and labels
│   │   ├── axis-grid.ts      grid tiles per named size, and the canvas grid as each tensor takes it
│   │   ├── tile-spec.ts      a tensor's own per-axis tile and what a gesture selects
│   │   ├── card-size.ts      tensor-card measurement and per-card scale, usable in either realm
│   │   ├── drawing-scale.ts  px per element of the cards while part of the graph is folded
│   │   ├── grid.ts           grid geometry: cells, region rects, snapping, nudging, paint types
│   │   ├── raster.ts         per-card and viewport-wide backing-store budgets
│   │   ├── shape-label.ts    axis-name, symbolic, and numeric shape readings
│   │   ├── seeds.ts          default extents: drawn planes, starter tiles, first plan divisions
│   │   ├── gesture.ts        what a drag selects, and what a Plan-view gesture does
│   │   ├── movement.ts       rigid tile movement through valid snapped or element origins
│   │   ├── layers.ts         the card's paint stack as data: cones, stipples, seeds, plan paint
│   │   ├── replay-paint.ts   family-replay paint over the plan
│   │   ├── replay-slice.ts   the slice a card shows while a replay plays
│   │   └── menus.ts          the axis table's menu and a card's view menu
│   ├── graph/
│   │   ├── base-layout.ts    structural placement with Dagre
│   │   ├── folds.ts          which tensors a long graph hides, and in which operation
│   │   ├── collapse.ts       how a collapsed operation group is drawn: its node, what it hides, folds cut at its edge
│   │   ├── group-activity.ts what a collapsed group's hidden tensors take part in: roles, counts, ≈, fold counts
│   │   ├── tidy.ts           closing the empty bands that folding in place or moving nodes leaves
│   │   ├── graph-scene.ts    the scene's vocabulary and live routed-scene projection
│   │   ├── viewport.ts       fit, zoom bounds, centring, and the insets the chrome takes
│   │   ├── graph-geometry.ts collision constraints and connector routing
│   │   ├── overview-labels.ts  low-zoom label placement
│   │   └── node-layout.ts    graph-node offset contracts
│   ├── workspace.ts      shared vocabulary: selection parts, directions, views, and their pure helpers
│   ├── canvas-gestures.ts  the table of what a press on the canvas does, by target, tool, view and keys
│   ├── menu.ts           a menu as data: actions, choices and separators, bound by id
│   ├── operation-groups.ts  which operations may form a group, and the Operations list order
│   ├── demand.ts         a shared-demand row in words, for both views that show one
│   ├── multiplicity.ts   a read-multiplicity row in words
│   ├── reach.ts          a cone row's reach in words
│   ├── reuse-lens.ts     the reuse lens: its scope, its validated ramp, and readings
│   ├── plan-work.ts      the whole-plan figures as rows, and a tiling in words
│   ├── palette.ts        validated categorical hues and canvas surfaces
│   ├── format.ts         presentation-only numeric formatting
│   ├── selection-range.ts  range syntax for editable selection parts
│   ├── tile-change.ts    which tile the last edit changed, and what changed with it, in words
│   ├── shortcuts.ts      the single manifest of key bindings and help copy
│   └── dsl-highlight.ts  source-editor syntax tokens
├── worker/             the off-thread realm: imports core, parse, and view only
│   ├── analysis.worker.ts  compiler, layout, plan, and reuse host
│   ├── analysis-jobs.ts   plan jobs, shared by the Worker and the main realm's fallbacks
│   ├── layout-jobs.ts     compile and placement jobs, the ones that load Dagre
│   └── analysis-protocol.ts  structured-cloneable Worker messages and artifacts
├── state/
│   ├── store.ts          the Zustand store: initial state and the action slices
│   ├── types.ts          the State type and the store's setter and getter types
│   ├── actions/          action slices: workspace, selection, view, plan, layout
│   ├── analysis.ts       per-part propagation merged into the aggregate
│   ├── selection-edit.ts selection transactions and keeping a moved tile on screen
│   ├── plan.ts           plan derivation and task inspection
│   ├── load.ts           installing a compiled graph, an example, or a shared workspace
│   ├── history.ts        workspace undo snapshots
│   ├── compile-epoch.ts  the request version that makes a build cancellable
│   ├── share.ts          workspace link encoding and decoding
│   ├── page-program.ts   opening the program of a page written by the Python package
│   └── analysis-worker-client.ts  compile/layout/query request correlation, cancellation, and lifecycle
├── components/         React
│   ├── graph/GraphView.tsx  graph rendering and highlighting
│   ├── graph/useGraphViewport.ts  the transform: fit, glide, wheel, zoom, and pan
│   ├── graph/usePlacementCarry.ts  keeping the view on its content when the placement changes
│   ├── graph/useArrangeTween.ts  a group edit's move to its placement, shown over 250 ms
│   ├── graph/useGraphGestures.ts  node move/resize transactions, capture, commit, and cancellation; moves sets with their frames
│   ├── graph/useMarkingRectangle.ts  Shift-drag on empty canvas: the rectangle that marks the operations it touches
│   ├── card/
│   │   ├── TensorCard.tsx    a tensor's card: title, canvas, hidden-axis controls, menu
│   │   ├── useCardGesture.ts drawing and moving a tile on the canvas, and hover previews
│   │   ├── useCardPaint.ts   the card's paint layers and its canvas backing stores
│   │   ├── draw-grid.ts      canvas drawing: fills, rulings, stipples, hatches, heat, lattice, marks
│   │   ├── useLensPaint.ts   the reuse lens's paint for one card, derived from store state
│   │   └── deal.ts           the slice deck's deal animation
│   ├── inspector/
│   │   ├── Inspector.tsx     the panel: which sections each view shows
│   │   ├── tiles.tsx         the tile header, the tiles list, and range editing
│   │   ├── cones.tsx         the Backward and Forward Cone sections
│   │   ├── notes.tsx         dependency notes
│   │   ├── operand-reuse.tsx the Operand reuse section, for drawn tiles and for a plan task
│   │   ├── empty-panel.tsx   the Dependencies panel with nothing drawn
│   │   ├── inspector-analysis.ts  memoized inspector derivation and costly-probe gating
│   │   ├── AxisEditor.tsx    every axis of the inspected tile
│   │   ├── PlanPanel.tsx     the Plan view: composes its sections, and the inspected task's heading
│   │   ├── PlanOverview.tsx  tiled tensors and their work, the whole plan, kept plans
│   │   ├── PlanTileControls.tsx  tile extents per axis, and tiling another tensor
│   │   ├── PlanSteps.tsx     steps per tensor and per task
│   │   ├── PlanBudgetRates.tsx the budget line and the rates line
│   │   ├── PlanLaws.tsx      closed forms under a staged tensor
│   │   ├── PlanSweep.tsx     plans within the budget
│   │   ├── PlanTaskReads.tsx what the inspected task reads and computes
│   │   ├── PlanLineage.tsx   the task's dependencies to the graph's inputs
│   │   ├── Fold.tsx          a panel section that opens from its heading
│   │   ├── PlanFamily.tsx    the family's demand and dependency matrix
│   │   ├── PlanReplay.tsx    the replay's depth control and transport
│   │   ├── usePlanRun.ts     the plan's evaluation as the panel reads it
│   │   └── usePlanReplay.ts  the replay's playback timers; the frames come from the store
│   ├── chrome/           SidePanel, PanelFrame, WorkspaceHeader, ViewModeBar, ShapeReading,
│   │                     GridControls, SizeTiles, ExtentInput, TileExtentField, LayoutControls, ShortcutsDialog, OptionsMenu, DraftField, CopyButton, clipboard
│   ├── hooks/            useKeyboard, useCanvasGrid, useFocusPolicy, useDismiss, useFrameThrottle, useDebounced, useDragGuard, useOperationSelection, useOperationGroupMenu, useLitTensors
│   └── pointer.ts        which presses start a gesture
├── examples/             built-in DSL examples
├── App.tsx               UI composition and URL-state bootstrap
└── main.tsx              entry point; applies the stored theme before paint
```

The folders are layers, and imports only point down:

```text
core, parse  <-  examples  <-  view  <-  worker, state  <-  components  <-  App, main
```

`view` is what both realms share: the Worker measures cards and lays out the graph with it, the
store derives tiles and snapping from it, and the components draw with it. It therefore imports
neither React nor the store. `tests/corpus/layers.test.ts` walks every import in `src/` and fails
on one that points up or sideways, or on a package a layer is not allowed to use (React outside
`components`, zustand outside `state`).

Tests live outside `src/`, in `tests/`, which mirrors the source tree: `tests/core/` holds the
engine's tests, `tests/view/tensor/` the tensor view model's, and so on. Many suites are about a
topic that spans several files - `figures` and `view-traffic` both exercise `metrics.ts` -
so the mirror is by folder, not file by file. `tests/corpus/` holds what exercises
the whole engine or the whole tree rather than one module: the brute-force oracle (with the
exhaustive `points` and `tallyAt` helpers), the per-operation oracles it runs on
(`op-oracles.ts`), the op fixtures, the harness, short forms of the
checked queries (`queries.ts`), the registry laws, the fallback, frontier, multiplicity and
shared-operand suites, and the layering check. `tests/parse/helpers.ts` holds `parseDSL`, the
unresolved graph of a program through `compileDSL`.

`python/` is an optional package, independent of the app: it captures one call of a small PyTorch
computation with strict `torch.export`, rejects what it cannot represent, and writes DSL for one tensor
of its result. It knows operator names, shapes and dtypes, and leaves dependencies, costs and plans to `core`. Its usage and
supported operations are in `python/README.md`. The two sides meet in `tests/fixtures/pytorch/`,
written by `python/tests/fixtures.py`: `tests/pytorch/exporter.test.ts` compiles each program and
compares it with the captured graph and with regions derived by hand, without needing Python.
`random.jsonl` there holds random programs from `python/tests/random_programs.py`, covering the
forms of each supported operator, with the input elements PyTorch reads for every output element.
`tests/pytorch/random.test.ts` compares those dependencies with TileCone's, so the unit suite also
checks a change to the engine against PyTorch. `tests/pytorch/plan-costs.test.ts` compares what
plans of an exported MLP and attention cost with the same plans of programs written by hand, and
with figures derived from the shapes. The Python tests compare the values. The
`exporter` CI job runs the Python tests and fails when the fixtures differ from a new export.

The package also carries the app, so that one call in a notebook or a script shows the graph.
`viewer.config.ts` (`npm run build:viewer`) builds it as a single compressed HTML page, about 0.5 MB, with
its styles and Workers inside, and `python/src/tilecone/_show.py` writes the program into that page as
JSON. A notebook gets the page in a sandboxed frame without an origin of its own; a script serves it once
on 127.0.0.1; saving to `.html` writes it to a file. Notebook policies such as VS Code's allow a frame to
start Workers from `data:` URLs only, so this build starts them that way. When `main.tsx` finds a program in
its page, `state/page-program.ts` opens it in place of the workspace session: the source panel starts closed,
no workspace is saved in the browser, and **share** is absent because the page has no address to link to.

`tilecone show model.py:Attention --input 2,16,64` (`python/src/tilecone/_cli.py`) gives the same program from a
terminal. It runs the file, makes the module when the name is a class or function that needs no arguments, puts it
in eval mode, and then calls `capture` and `show` or `save`. It translates nothing itself.

The page also names the submodules of the captured module and the operations of each, one entry per call.
The exporter reads them from the module stack that `torch.export` records, looking inside a module that only
wraps another. A module that a function finds by itself, which the exporter accepts only without parameters, has
no path and goes by its class, with a number (`Rotary #2`) where the page names two modules of that class. `moduleGroups` (`view/operation-groups.ts`) makes
operation groups of those that can be one node and that folding would not draw as one node anyway. They start
folded when the graph, after its usual folds, still fits below `FOLD_BELOW` (never without a Worker, where that is
not known yet). From then on they are ordinary groups, which the reader may rename or ungroup, so a group's name
is no record of the module it came from. An entry that cannot be read is left out with a notice, and the program
opens without it. The DSL carries no module names, so a `.tc` file opens without groups.

## 3. Core intermediate representation

The graph IR in `src/core/graph.ts` consists of three principal records:

- `Tensor`: identity, name, shape, dtype, optional axis names and semantic role: what an author or a tool defines. What resolution derives - numeric extents, symbolic extents and their proof flags, the producer - is on `ResolvedTensor` only, so an unresolved graph cannot carry a stale copy of it.
- `Node`: operation name, input/output tensor IDs, attributes, and an optional display label.
- `Graph`: node and tensor tables plus symbolic parameter bindings.

There are two meaningful graph phases.

### Unresolved graph

The parser creates the structural graph. Declared inputs and weights already have shapes and dtypes, while operation outputs are placeholders awaiting inference. Tensor references, attributes, and node ordering have not yet been trusted.

### Resolved graph

`resolveGraph` clones the input graph and then establishes the invariants required by execution:

1. Parameters are positive safe integers. Derived symbols evaluate in declaration order, over
   the names before them, to positive safe integers.
2. Node and tensor IDs are unique and all references exist.
3. Every operation exists in the registry.
4. Static arity constraints hold. Arity that depends on attributes is checked once the
   attributes are canonical (item 8).
5. Attributes pass the operation's kinds (`ops/kinds.ts`), and the set is **closed**: an
   attribute the operation does not declare is an error, not an ignored key. A misspelling
   would otherwise resolve to a different graph without a diagnostic, and every region and
   metric downstream would describe a graph the user did not write. The check happens once
   at the registry boundary rather than in each `OpSpec`, so a new operation cannot forget
   it. Only the context-free half of a kind runs here - is the value one of its written
   forms - because what a value means can depend on the operands: `axis=seq` names an axis
   of an input, and `stride=2` is one stride per spatial axis.
6. Tensor producers are unique and the node graph is acyclic.
7. Symbolic dimensions resolve to concrete shapes. A dimension may be arithmetic over
   parameters (`H*D`, `E/H`, `(H+D)*2`), so a relationship holds where it is used rather
   than being precomputed into a literal that silently stops agreeing. Division must come
   out whole: an axis is a whole number of elements, so an inexact one means the stated
   relationship does not actually hold. An authored dimension is at least 1, whether it is
   written as a literal, bound to a parameter, or falls out of arithmetic: a tensor with an
   empty axis holds no elements, so it has no regions to relate, and declaring one is a slip
   rather than a question with an answer. Slice bounds are evaluated by the same grammar
   (`resolveInteger`) but may be zero or negative, since `X[-S:]` counts from the end.
8. In topological order, each node's attributes are made canonical from its inputs'
   resolved shapes, axis names and the bound parameters: non-negative axis indices, one
   entry per spatial axis, `[lo, hi]` pairs, and defaults filled in. The resolved node
   carries these and the source graph keeps what was written, so `toDSL` writes `axis=seq`
   and `padding=1` back unchanged; operation code reads only canonical values. Every
   operation hook runs on a resolved node, so no hook normalises an axis or checks a
   spatial attribute's length again: the kinds have done it (`expand.ts` reads the
   resolved node's attributes for the same reason).
   Attribute-dependent arity is checked against them, and each operation then infers the
   expected number of output shapes and dtypes.
9. All inferred extents are non-negative safe integers and all dtypes are supported.
10. Extents an operation requires to be equal are checked as expressions, not only as
    numbers. Each operation lists them (`symEqualities`): a contraction's two sides, a
    reshape's element counts, concatenated and broadcast axes, split sizes against the cut
    axis. `dim-algebra.ts` puts both sides into a canonical form, a polynomial over the
    parameters with exact rational coefficients and monomial divisors. A pair whose forms
    differ is a warning on `ResolvedGraph.warnings`, not an error: `M*2` against `N*2`
    resolves when `M == N` and fails for every other binding, so the graph is valid as bound
    but a parameter control can break it. A parameter against a literal is held to the same
    rule. A derived symbol is expanded into its definition once per resolution and cached,
    and each comparison budgets expression visits and polynomial work. Coefficient bit
    lengths, safe integer exponents, term counts and structural key sizes are bounded;
    exceeding a limit answers undecided. Opaque quotient identities serialize monomials
    with compact exponents rather than expanding powers into repeated symbol text. Pairs are compared
    across every operand, not against the first, so an operand of unknown extent hides no
    mismatch between the others. The compiler returns warnings with a successful build, as diagnostics of severity
    `warning` with their spans, and the Worker's compile artifact carries them to the editor. Composite-expansion undo snapshots diagnostics and the load error with both source texts and the resolved graph, preserving build warnings or failed-draft errors with their original spans. The check runs over a second set of symbolic shapes in
    which every extent with no known expression is an opaque symbol. That covers
    convolution spatial axes, `slice`, `pad` and barrier outputs, and a pair that depends on
    one is left undecided rather than refuted. A division by a sum is opaque on the same
    terms.
    To prove a broadcast output extent, the resolver omits axes proven to be one and
    requires the remaining expressions to agree. A coincidental match can change which
    operand determines the width after rebinding, so laws that require that width are unavailable.
11. Consumer indexes, producer links, and a stable topological order are built.

Resolution is referentially transparent: it operates on a clone rather than mutating the caller's graph. The resulting `ResolvedGraph` is the only graph form accepted by symbolic execution. Its tensor map contains `ResolvedTensor` values with required numeric `resolved` and symbolic `symShape` dimensions, refined once at the resolution boundary and preserved through Worker hydration. Task lineage is a discriminated union: only `kind: "tasks"` rows carry required task counts and coordinate covers. Its `shapeParameters` lists the bindings read by declared dimension resolution and registry-owned shape inference, in declaration order. These semantic reads include operation shape attributes without relying on displayed symbolic extents or scanning unrelated strings, and the metadata crosses Worker boundaries as ordinary data.

## 4. Regions and correctness contract

A `Box` is an axis-aligned product of half-open integer intervals. A `Region` is a union of boxes plus approximation metadata:

```ts
type Region = {
  boxes: Box[];
  exact: boolean;
  reasons: string[];
};
```

The central correctness rule is:

> An exact region equals the true dependency set. An inexact region must be a conservative superset of it.

The downstream contribution verdict follows the same one-sided guarantee: **partial may
over-warn, never under-warn**. Approximation can invent missing residue and therefore a partial
warning, but it cannot make a genuinely partial contribution appear complete.

An under-approximation is therefore a correctness bug; an over-approximation is permitted only when marked `exact: false` with a reason.

`src/core/region.ts` owns region algebra and normalization. A region's boxes **may overlap**. `canonicalize` normalizes only in union-preserving ways - it drops empty boxes, drops boxes contained in another, and merges boxes that agree on every axis but one - and runs those to a fixpoint. It never splits a box on overlap. If the box count exceeds the configured cap it coarsens toward the cap by merging neighbours into their hulls, and records the loss of precision.

Normalization uses ordered sweeps rather than pairwise searches. Merging groups boxes by their other axes; containment orders lower corners ascending and upper corners descending, placing containers first and making results independent of arrival order. Reshape and strided mappings can produce thousands of boxes before the cap applies, so these algorithms must scale with that input. Containment makes every test rather than stopping at a work budget: a redundant box left behind could carry a region past the box cap, and the cap is an approximation, so a simplification must not decide whether an answer is exact.

Keeping operand bands intact makes the representation meaningful to users. `matmul(A, A)` contributes a row band and a column band; disjointifying them would produce three storage fragments rather than the two regions the operation reads. `docs/OVERLAPPING_BOXES.md` records this design decision.

Overlap is therefore resolved where quantities are measured, not where they are produced. `count` computes exact union cardinality with a recursive dimensional sweep, choosing the axis with the fewest endpoints at each level (`sweepSlabs`, which `coversAxisFully` and the tally measures share). It never materializes geometric fragments and therefore does not fall back to the box-count cap while measuring the represented set. `weightedCount` is the same sweep over some of the axes, with intervals weighted: causal attention counts each selected row by the keys it sees, so its FLOPs are exact wherever the region is. `disjointify` remains available when a consumer needs an explicit non-overlapping partition. The rule every consumer must know is one sentence:

> **Cardinality is measured on the set.** Boxes describe a region; they do not count it. Summing box volumes double-counts the overlap.

`count` supplies distinct elements, bytes, percentages, overlap totals, and uniform per-element FLOP costs. Operations with nonlocal work use region-aware formulas. Canvas fills and the tests' `points` enumeration disjointify when they need explicit pieces: compositing an overlapping element twice would falsely encode multiplicity as darker paint.

Slice expressions, box counts, propagation, attribution, and canvas perimeter marks use the stored boxes. `drawGrid` builds separate rectangle lists: fills, rulings, and hatches use the disjoint form; outlines and hairline delimiters use the stored bands. Borders may cross, but tracing partition fragments would invent boundaries unrelated to the operands.

`regionOverlap` exposes the difference between the two. It is not a diagnostic: for `matmul(A, A)` the gap is exactly the square both operand bands read, so it is the count of elements genuinely read twice. Inspector rows state it as `N shared` when it is non-zero, so the listed boxes are seen to sum past a total that is nonetheless correct.

`coversAxisFully` tests the union, not whether one box spans an axis. It sweeps the other axes until their active set is constant, then tests coverage of the target intervals, with an early exit. From rank 3 upward a covering cross-section need not contain any box's corner, so corner-anchored probes are insufficient and can miss genuine full-axis pulls.

Repeated analysis is cached at two levels. Propagation resolves operation dispatch, input/output shapes, and attributes into a plan once per `ResolvedGraph`; later upstream, downstream, attribution, contribution, and reuse queries execute that plan. While a selection has at most twelve parts, the store also retains each part's two directional cones by tensor and box geometry, so adding, editing, or deleting one part only propagates the changed geometry before re-merging the results.

Set difference preserves the same contract. When the subtrahend is inexact, subtracting its represented superset could remove true elements, so the result conservatively retains the minuend and records `inexact subtraction`. Proof-oriented consumers such as full-axis detection therefore decline conclusions drawn only from an inexact bound.

Difference and intersection compute their represented sets before applying the approximation cap. Each subtrahend box can cut a fragment into up to `2 * rank` pieces, and intersection can create N² pieces. Neither operation may substitute a bound merely to shorten its own work; the cap coarsens the computed result.

The UI preserves the user's selection as **ordered parts** so individual boxes can be focused, colored, moved, or subtracted. Before execution, those parts are canonicalized into a mathematical set. This distinction prevents presentation identity from leaking into dependency semantics.

Each ordered part carries **its own tensor**, allowing tiles on several tensors to be compared. The store propagates each part from its own root and `mergeProps` unions results per tensor, retaining the shortest hop to any root. This separates presentation identity from the executor's single-root queries while preserving the conservative dependency guarantee.

## 5. DSL and compiler

The compiler boundary is `compileDSL` / `tryCompileDSL` in `src/parse/compiler.ts`.

```text
text
 └─ parseProgram          (parse/parser.ts)   → Program AST + per-line errors
      └─ lowerProgram     (parse/lower.ts)    → Graph, SourceMap, + per-statement errors
           └─ resolveGraphCollecting          → ResolvedGraph + per-node errors
```

Three phases, each collecting rather than throwing. `compileDSL` returns the source, unresolved graph, resolved graph, source map and warnings as one coherent artifact; `tryCompileDSL` is the diagnostic form. Queries against the resolved graph go through `core/executor.ts` (§7).

The store retains structured diagnostics and the source panel displays every reported failure with its span. It uses `tryCompileDSL`; the throwing form would expose only the first message.

**Every phase reports everything it found, and later phases still run.** A document with four unrelated mistakes returns four diagnostics in source order, not one. This is what the AST buys: a line that fails to parse becomes an `error` statement carrying whatever output names were read before the failure, so parsing continues and later statements reading that name are not reported as a second, invented error. Lowering poisons the names of any statement it rejects, for the same reason, and a later statement reading one, in any argument, by name or by position, is skipped in silence. `resolveGraphCollecting` prunes a failed node together with everything downstream of it so a consequence is never reported as a cause. A size parameter or shape definition refused at resolution is pruned the same way: with the definitions written over it, the declared shapes and the operations whose extent attributes (shapes, split sizes, slice bounds) read any of them - a word elsewhere, such as an axis name or the `exp` an `exp(X)` implies, is not read as one - so the rest of the graph is still resolved and its own errors reported.

`resolveGraphCollecting` is implemented by resolving repeatedly and pruning the subject of each error, deliberately rather than by threading an error list through `resolveGraph`. A second, collecting copy of that validation would be free to drift from the throwing one, and the two disagreeing about whether a graph is valid is a worse failure than the extra passes cost.

A `GraphError`'s subject carries the attribute it is about when it is about one, so a diagnostic can underline that attribute rather than recovering its name by parsing the sentence the error already built from it.

Diagnostics carry the narrowest span that is certainly about the error. `SourceMap.nodeArgs` records a span per input and per named attribute, so an unknown tensor underlines that tensor reference, an unknown keyword underlines the keyword, a value its kind refuses underlines the value, and an unknown function underlines the call name. A statement span is the fallback, used when the error is genuinely about the statement - a shape mismatch is about the pairing of two operands, not either one.

The AST describes syntax; binding gives it meaning. `parse/signatures.ts` lists every function the DSL has, each a signature over a registry operation: its parameters in order, which of them are keyword-only, the operation attribute each one sets, and the attributes the name itself implies (`subtract` is `elementwise` with `fn: "subtract"`, `conv2d` is `conv` with `spatialRank: 2`). The values a parameter accepts are its attribute's kind, read from the registry, so the DSL defines no value rules of its own. `parse/bind.ts` binds a call with Python's rules and spells each value for its kind: free text quoted, a dtype or an enum member a bare word, everything else numbers, words and lists. Lowering and `toDSL` read the same table, so whatever the DSL accepts it can write back; the printer leaves out only the attributes a name implies, and refuses a node with an attribute no parameter writes rather than dropping it. It writes each operation after the producers of its inputs, keeping the node list's order wherever that already holds: a graph's node list need not be in dependency order (the resolver orders nodes itself), and the DSL reads a name only after its assignment.

A resolver message about a node is in graph terms: the node id, registry attribute names, "input 1". `parse/wording.ts` restates it at the DSL boundary from the node's signature - the function as called, the keyword for the attribute, each operand as the parameter it was passed for with its tensor, and the DSL's dtype spellings - using `GraphError.detail`, the message without the node prefix and the failed stage (`shape inference failed`). Every resolver error of the form `node "id" (op): ...` carries one, including those reporting an operation's own malformed answer. Where the failed stage is a fault in the operation's implementation rather than in what the author wrote (`axis-name inference failed`, `symbolic shape inference failed`, `symbolic shape check failed`), the detail keeps the stage, so an exception thrown inside the hook is not restated as an author error. A graph built by other tooling keeps the resolver's wording. Another library's name for a function or keyword (`transpose`, `dim`) is never accepted, but `FOREIGN_NAMES` and `FOREIGN_KEYWORDS` let the error name the one to write.

Lexical rules live in `parse/lexical.ts`, shared by the parser and editor highlighter, so syntax colouring follows the grammar.

### DSL surface

The DSL is line-oriented and intentionally small:

- Numeric assignments bind symbolic dimensions, such as `B = 1` and `D = 32`.
- An assignment of a dimension expression defines a derived symbol, such as `E = H*D`. It may
  read only parameters and derived symbols defined above it, which keeps definitions acyclic.
  Lowering stores it in `Graph.derived` rather than `params`: it sizes dimensions and appears
  in symbolic shapes under its own name, the symbolic checks expand it into its definition,
  and reading it counts the parameters it is written over as used. It has no value of its
  own, so the parameter controls do not offer one.
- `Tensor(...)` declares a graph input and `Parameter(...)` declares a learned graph input.
- An axis may be labelled in place: `X = Tensor(batch=B, seq=S, emb=E, dtype=float16)`. A constructor
  names every axis or none, because a half-named declaration is a slip rather than a
  statement; propagated names may legitimately have holes. Lowering passes declared names
  through as written and resolution makes this check, the same one a graph built by
  tooling gets, reported against the declaration.
- Assignments create operation nodes and one or more output tensors.
- A call binds by its function's signature: parameters before `*` by position or by name,
  those after it by name only. Function names and keywords follow the Python Array API
  Standard, and `torch.nn.functional` for the network operations it does not cover, with one
  spelling per concept: `axis`, `keepdims`, `permute_dims`, `conv2d`.
- A dimension is an expression over parameters, not just a name: `X = Tensor(B, S, H*D)`, and
  the same language works in shape-valued arguments: `reshape(X, [B, S, H, E/H])`,
  `broadcast_to(X, [B, KVH, G, S, D])`, `split(X, [H*D, KVH*D, KVH*D])`.
  `Sym` remains `string | number` - the string simply holds the expression, a bare parameter
  being the one-symbol case - so nothing downstream had to learn a new shape type and the
  text the author wrote is what `notes.ts` and `toDSL` see. `toDSL` prints such an attribute
  as the expression it is rather than as a quoted string: expanding a composite writes that
  text into the editor, and `split(X, ["H*D"])` is not what anyone typed. Only shape inference
  resolves these; every later pass reads the extents it produced, so `split` derives its cut
  offsets from its own output shapes rather than re-reading the attribute.
- `Y = X[a:b:c, ...]` slices with NumPy's rules: an omitted part takes its default, a negative
  bound counts from the end and bounds are clipped to the axis, and axes past the last item are
  taken whole. Bounds are dimension expressions. An integer index would drop its axis and is
  refused with the range that keeps it.
- An elementwise function of two or more operands takes a literal number in place of any operand, as long
  as one is a tensor: `divide(X, 4)`, `subtract(1, X)`. Only a literal: a bare word there names a tensor,
  so a size parameter is refused. The node keeps its tensors as `inputs` and the numbers in the
  `numbers` attribute, one entry per operand position with null for a tensor, so a number has no
  region, no bytes and no card. `withNumbers` (`ops/kinds.ts`) puts the two together again wherever a
  call is written out, and `operandPosition` turns an input's slot into the position a reader sees
  (`arg2`). Engine slots index `inputs`.
- Values are lists, numbers, booleans, quoted strings and bare words; which of them a parameter
  accepts is its kind's. Numbers accept decimals and scientific notation, so `toDSL` cannot emit
  a literal the parser then rejects.
- Dtypes use the Array API, NumPy and PyTorch spellings `float32`, `float16`, `bfloat16`,
  `float8`, `int64`, `int32`, `uint8`, `int8` and `bool`; the graph IR retains its compact
  internal dtype names.
- `#` introduces a comment.

Several functions lower to one operation: `relu` and `subtract` are `elementwise` nodes, `sum` and `max` are `reduce` nodes, `layer_norm` and `rms_norm` are `normalize` nodes, `conv1d` to `conv3d` are `conv`, and a subscript is `slice`. Operation names are not callable themselves; a node is written as the function whose implied attributes it carries.

Every statement is an assignment and is closed at the end, so
`X = Tensor(4, 8, dtype=float32) garbage` is a syntax error rather than a tensor whose malformed
suffix is silently discarded.

The source map connects compiler errors back to declarations or operation calls. Parsing errors are reported as DSL diagnostics; graph, shape, dtype, and arity failures become semantic diagnostics with the most specific available source span.

## 6. Operation registry

`listOps()` exposes the registry, and two suite-wide properties are driven off it rather than off a hand-kept list:

- **Coverage.** `tests/corpus/op-fixtures.ts` holds one representative instance of every op, and `tests/corpus/op-oracles.ts` its pointwise ground truth, keyed by registry name; `registry.test.ts` asserts both tables cover `listOps()`, so registering an operation without a fixture or an oracle fails the suite instead of shipping untested. Each fixture is also run against the brute-force oracle, so "registered" implies "oracle-checked".

An operation's oracle lives with the tests, not on its `OpSpec`: production never reads it. It is written from the operation's definition, never from `backward`, `forward` or `coaccess`. `deps` names the input elements one output element reads; `terms`, where an operation states them, names per term the element each input contributes, `null` for a slot the term does not read, and `deps` is then derived from `terms` (per slot, the elements in order, each once) so the two cannot disagree.
- **Expressibility.** Every fixture graph prints as DSL and recompiles to the same canonical attributes and the same cones, so no operation, and no value an operation accepts, is out of the language's reach.
- **Adjointness.** `forward` and `backward` are two implementations of one relation, and for exact regions they must agree about whether it is empty: `forward(inBox) ∩ outBox ≠ ∅` iff `backward(outBox) ∩ inBox ≠ ∅`. This needs no oracle, so it runs on every op at every fixture size, covering the ops the random-graph corpus does not compose.

### Iteration domains

`core/iteration.ts` defines an `IterationDomain`: the loop axes an operation's arithmetic ranges over, each with an extent and a role (`output` or `reduced`), and one access map per operand and for the output naming the loop axis each tensor axis is addressed by. For `einsum("ik,kj->ij", A, B)` the axes are `i`, `j` (output) and `k` (reduced); `A` is addressed by `(i, k)`, `B` by `(k, j)`. One point of the domain is one term, and an iteration box is one interval per loop axis.

An operation declares its domain through `OpSpec.iteration(ctx)`, with `flopsForIteration(iterBox, ctx)` for the work of a box. `einsum`, `matmul` and `linear` declare one, built from the parsed equation and the label extents and cached per equation and shapes array. Their `backward`, `forward`, `coaccess`, `multiplicity` and FLOPs are computed from it:

- `backward(outBox)` projects `iterationBoxOfOutput` - the output box with every reduced axis whole - onto each operand (`projectInput`);
- `forward(inBox)` and `coaccess(inBox)` start from `iterationBoxOfInput` - the operand's intervals on the axes it carries, the rest whole - and project onto the output or another operand;
- `multiplicity` is `fibreOf`: the box's extent over the output axes the operand does not carry;
- `flopsForIteration` is the box's term count times the cost of one term, so disjoint boxes add; over a box spanning the reduced axes it equals `flopsPerElement` times the output projection's volume.

A loop axis an operand names twice is a diagonal, and `projectInput` keeps the enumeration and the blocked-staircase fallback einsum had (§13).

The domain can state a box narrower than a reduced axis, which no other hook can: `backward` always takes a reduction whole. `spansReduced` says whether a box holds every term of the outputs it reaches. Nothing in the plan uses a narrower box yet; `docs/STAGING.md` describes the staged reductions it is for.

`tests/corpus/iteration.test.ts` checks every declaring operation two ways. Against its oracle terms: the terms inside a random iteration box read exactly the elements `projectInput` names (a superset when inexact), reach exactly `projectOutput`, number the box's volume, and give every element read `fibreOf` readers. Against the operation's own hooks: each equals the projection above. The oracles themselves are not derived from the domain.

### Barriers

`opaque` is the registry's escape hatch: an operation whose output shapes are declared and whose semantics are not. It exists because of what the resolver does with an operation it does not know. `resolveGraphCollecting` prunes the failing node and, transitively, everything downstream of it - the right answer for one line of hand-written DSL, where the author gets one error and no invented cascade, and the wrong one for a large graph, where a single unrecognised node silently replaces the graph with a shorter one. A cone that stops early is a **subset** of the truth, which is the one failure this engine treats as critical.

A barrier keeps the node instead. Every output element is assumed to read every input element and every input element to reach every output: the weakest true statement about an operation nobody described, a superset by construction, marked inexact with the original operation's name as its reason. Everything downstream then behaves as it does for any other approximation - hatched paint, `≈` on the rows, `≤` on the figures - and implementing the operation for real later is purely a narrowing, with nothing else to change. Its oracle states that same total dependence, so the corpus checks it like any other op; the adjointness law has nothing to say about an operation that is never exact, and `op-fixtures.ts` marks that claim explicitly (`inexactByDesign`) so the law asserts the op really is inexact everywhere rather than being quietly skipped.

The one quantity a barrier cannot bound is its own arithmetic. `flopsPerElement` returns zero, and the spec declares `unknownWork` so that zero is never summed into a total beside real upper bounds as though it were a measurement. A FLOP total spanning a barrier reports `unknown` rather than a number (§8), and the dependency note says so where the reader will see it.

A barrier declares its outputs one at a time: `shapes` and a parallel `dtypes`, because real operations do not have a single output type - `TopK` returns f32 values beside i64 indices, `MaxPool` an optional index tensor, `LayerNormalization` a mean and an inverse standard deviation. Bytes are measured per tensor from that tensor's own dtype, so one declared type for all outputs would misreport the footprint of whichever it did not fit. The list may be omitted, or an entry left `null`, to take the promotion of the inputs. The two lists are parallel rather than a list of `{ shape, dtype }` records because the DSL has no record literal and adding one to the grammar to serve a single attribute is not a trade this codebase makes; their lengths are checked against the output count instead.

Zero inputs is allowed, and is the one place the registry-wide "every op reads something" rule is exempted by name. A node that reads nothing and produces a value is constant-like and is usually better written as a declared tensor.

### Display names

An operation's registry name is its identity for dispatch and frequently not what the author wrote: `relu` and `gelu` are both `elementwise`, `sum` and `max` are both `reduce`, and a barrier is `opaque` standing in for something with a name of its own. An operation with one function takes that function's name as its registry name (`permute_dims`, `take`), and `conv` and `pool` derive `conv2d` or `max_pool2d` from their canonical spatial rank. `OpSpec.displayName(attrs)` derives the name to show, `opLabel(node)` resolves it once for every surface that names an operation. Graph cards, their layout measurement and the plan panel use `opCallLabel`, which adds the operands written as numbers (`subtract(1, ·)`), because a number has no card or edge, and an explicit `node.label` still wins for a caller that has a better name. Derived rather than stored, on the same principle as resolved shapes: an edit to the attributes cannot leave a stale label behind.

### Dtypes

Operations that *compute* from several tensors promote (`promotingDTypeOutputs`); operations that *move* data require a match (`uniformDTypeOutputs`). The lattice follows PyTorch rather than NumPy's older value-based rule: category dominates width across families, so `f16` with `i32` is `f16` and not a widening to `f64` that no inference kernel performs. Mixed precision is ordinary inference practice and has an obvious result for an add or a matmul; a `concat` of fp16 and fp32 has none, since the output is one buffer, so it stays an error that names the `astype` to insert. `f16` with `bf16` widens to `f32`: same width, neither contains the other, and picking either would silently discard range or precision. A number written as an operand takes no part in promotion, as in the Array API: `multiply(X, 0.5)` keeps an `f16` tensor `f16`. Where the result would be an integer or a bool, a number that dtype cannot hold is an error that suggests the `astype`: a fraction, an integer outside the range, one too large to be read exactly, and any number beside bools.

`i64` and `u8` are in the lattice because index and quantisation tensors need them, not because the DSL wanted more ways to write an integer. An index, axis or shape tensor is int64 wherever it comes from, and holding one as `i32` would halve its byte count in every footprint that counted it; `u8` is the same argument for a quantised model's `zero_point`. A tensor's byte figure is its element count times its dtype's width, exact whenever its region is.

`scaled_dot_product_attention(Q, K, V, is_causal=true)` (`ops/attention.ts`) is one operation because its parts cannot say what it reads. Written as `matmul`, `softmax` and `matmul`, the last product does not know that the weights of later keys are zero, so it would ask for all of V and mark that exact. As one operation, row `i` reads row `i` of Q and rows `0` to `i` of K and V, which is one exact box for any tile. Its scores are then no tensor of the graph: they have no card, no region and no bytes, and `OpSpec.holdsInside` names them for the surfaces that state a task's memory (`heldUncounted` in `core/plan/steps.ts`: per tiled tensor, per task and per step, and once for the graph under the sweep and the kept plans, §9). `is_causal=true` has to be written. Attention without a mask keeps its parts, whose regions are exact and whose scores can be studied. The operation has no iteration domain, so the Plan view cannot divide it into steps, and its co-access is the bound composed from `backward` and `forward`.

The elementwise function table in `ops/elementwise.ts` is the definition of what `fn` may be - the `fn` kind enumerates its keys, and the DSL's signatures are generated from the same table. It also carries each function's own arity, so a node with `fn: "relu"` and two inputs is rejected by the registry even when no signature built it. The input count is the node's own: there is no attribute restating it. An operand written as a number counts towards the function's arity and its FLOPs as a tensor would.


Every operation is described by an `OpSpec` in `src/core/ops/types.ts` and registered in `src/core/ops/index.ts`. An operation owns all semantics specific to that operator:

- attribute kinds: each attribute is one of the closed set in `ops/kinds.ts`, which defines its
  written forms, its canonical form and its default once for every operation;
- static input and output cardinality;
- optional attribute-dependent arity validation;
- output shape inference;
- optional axis-name propagation, defaulting to unnamed;
- optional symbolic-extent propagation, defaulting to literal, with `null` for an extent the
  operation derives without an expression;
- optional symbolic equalities between input extents, checked as expressions during
  resolution;
- output dtype inference;
- backward region mapping from an output box to input regions;
- forward region mapping from an input box to output regions;
- FLOP estimation through exactly one of two hooks: `flopsPerElement`, uniform work per distinct
  output element that metrics multiply by the region's `count`, or `flopsForRegion`, a whole-region
  cost for operations whose outputs share nonlocal work (softmax, normalization, scans);
- an optional plain-language note about the constraint it imposes on a cone (§8a);
- optional read multiplicity, or the `readsOnce` declaration, counting how many outputs read each
  operand element (§8c);
- the `movesData` declaration for an operation that does no arithmetic, which cone rows count
  apart (§7b).

This is the main extensibility seam. The graph resolver and propagation engine do not switch on operation names; they dispatch through the registry.

Operations currently cover LLM-oriented primitives such as matrix multiplication, linear layers, elementwise functions, reductions, normalization, softmax, causal attention, reshape and `permute_dims`, slicing, `take`, concatenation/splitting, broadcasting, scans, and layout operations.

Elementwise operations broadcast under the usual trailing-aligned rule, rank 0 included, and
the region mappings broadcast with them: an axis of extent 1 maps back to `[0, 1)` and forward
to the full output extent, so a bias or a mask shows the fan-out it really has. Both directions
are checked against the brute-force oracle rather than argued for. Convolution and pooling are supported but treated as secondary/experimental surfaces.

Some high-level operations are expandable. `src/core/expand.ts` rewrites `softmax` and supported normalization forms into primitive subgraphs, preserves the externally visible output tensor, then resolves the rewritten graph again. Expansion is a graph transformation, not a special execution mode.

## 7. Symbolic execution

`executeQuery` and `executeBoundedQuery` in `src/core/executor.ts` are the checked public API, and `validateSelection` is the check they share. It validates that the selected tensor exists and that every region interval has the correct rank, integer bounds, and in-bounds coordinates. The queries then delegate to the propagation engine.

`src/core/propagate.ts` implements one generic traversal with two directions:

- **Backward:** visit nodes in reverse topological order and map affected output regions to their input regions.
- **Forward:** visit nodes in topological order and map affected input regions to their output regions.

For each node, the engine calls the registered operation once per relevant source box, accumulates contributions for each destination tensor, and canonicalizes the union. It also carries approximation reasons and records the links the cone passed through: each pair of an operation's output slot and input slot that carried a non-empty region, with whether that region was exact and whether the operation moves data (`Link`, §7b). A tensor's depth is the shortest path of links from the seed, used by the rows' order, the canvas `dN` and the dimming of hover previews.

Queries may request upstream, downstream, or both directions. Low-level propagation functions remain available for operation development and testing, but UI and external callers should normally use the checked queries so malformed selections fail at the boundary.

### Bounded cones

A transitive cone answers "what does this tile ultimately depend on". Planning a stage asks something narrower: what does this tile demand of the stage's own boundary. `propagateWithin(graph, seed, direction, frontier)` - checked as `executeBoundedQuery` - answers it by stopping at a set of frontier tensors.

The definition is one sentence: a bounded cone relates the seed to the elements joined to it by a dependency path whose *interior* avoids the frontier. The endpoints of a path - the seed, and the tensor a region is reported on - may lie on it. A frontier tensor is therefore reached and carries its demand, but nothing is followed through it. A tensor also reachable *around* the frontier keeps exactly the part that route supplies: for `D = add(permute_dims(A, [1, 0]), A)` bounded at the permutation's output, `D[0,1]` demands `A[0,1]` and not `A[1,0]`. The frontier cuts paths, not tensors.

Two consequences fall out of the definition rather than being added to it. The seed is never blocked, even when it is on the frontier, because it is where every path starts. And so one boundary serves both directions: a stage's inputs and outputs together bound a backward walk from one of its outputs and a forward walk from one of its inputs, with no need to say which side the seed is on. `stoppedAt` lists the frontier tensors a cone reached other than its seed - where its demand lands on the boundary.

`crossings` splits that demand by operand slot. It has one entry per node and slot through which the cone reaches a frontier tensor, with the region carried through that slot. A tensor read through two slots, as in `matmul(X, X)`, has two entries, and their union is the tensor's region in `tensors`. The walk computes each slot's contribution before merging it into the tensor's region, and a bounded walk keeps that contribution for tensors on the frontier.

It is the same walk as the transitive cone, with a set of tensors that may be reached but are never read as a source. The blocking is applied in the loop rather than in the memoized propagation plan, which is shared by every query on the graph and must not change with one caller's frontier. An empty frontier gives the transitive regions exactly.

The memoized plan also holds each node's operation and shape context, and `nodeContext(graph, nodeId)` reads it: every analysis that evaluates an operation outside propagation (metrics, multiplicity, entanglement, notes, plan steps, replay, closed forms) takes its `OpCtx` from there, so a node's shape arrays are one object per graph, which is what the operations' own caches key on.

`BoundedCone` is deliberately not a `PropResult`, and the two differ in shape so the compiler keeps them apart. Everything that consumes a `PropResult` - metrics, notes, contribution, input sharing, the canvas - reads a missing tensor as no dependency and a tensor without a producer as a graph input. A cone that stops early breaks both readings: the graph inputs past the frontier are absent, and the frontier tensors standing in for them have producers. Passed to `computeMetrics` it would understate input bytes while presenting them as a bound. A test holds a `@ts-expect-error` on exactly that call, so a change that made the types compatible fails the build.

The checked boundary refuses a frontier naming a tensor that does not exist (`EXEC_FRONTIER`); `propagateWithin` trusts its frontier and does not repeat the check. The refusal matters because an ignored name stops nothing and the cone would run past the boundary it was given. It also refuses a frontier that is not a list: a string is iterable, and `"CW"` must not be read as two tensors. The direction is required and is one of the two, never `both`, since a frontier is usually a stage's whole boundary and a default direction is how a caller gets the other half of it.

## 7a. Entanglement

A third relation alongside upstream and downstream: given a block of one operand, which elements of the *other* operands meet it in the same term of the computation. `entangledWith(graph, tensorId, region)` in `core/entangle.ts` returns one entry per (node, other-slot) pair, for a region that has passed `validateSelection`.

In the UI it is a separate toggle (`e`), not a fourth `Direction`: what a tile reads and what it is multiplied against are independent questions, and folding them into one control would make them alternatives. Its paint is a stipple — solid fill means needs, a ruling means feeds, and a third relation needs a mark that is not a line, so it cannot be read as another cone or as the approximation hatch. Hue still follows the tile's colour slot, and hiding a tile hides its entanglement too. A tensor carrying a visible entangled region returns to full graph opacity even when it is outside the directional cone; that visibility does not heat unrelated connectors or turn entanglement into a graph path. Independently of this view, every incoming link of an operation with more than one input is marked `arg0`, `arg1`, and so on near the operation endpoint, preserving operand order even when the same tensor occupies several slots.

It is not a view over the other two, and the difference is the point. For `C = A @ B` and a block `A[0:4, 0:4]`, the downstream cone is `C[0:4, :]` and what that cone reads of `B` is *all* of `B` - correctly, since every `C[m,n]` in the band reads every row. But that block of `A` is only ever multiplied against `B[0:4, :]`. Composing `forward` with `backward` cannot recover this: the correlation between which input element produced which output element is discarded at the region boundary, where a set of elements becomes a shape.

`einsum` (so `matmul` and `linear`), elementwise, `conv`, `concat` and `take` answer exactly. `concat` answers *empty*, which is information rather than a gap: its operands are placed side by side and never combined, so a kernel may write the pieces independently. `normalize` deliberately does not answer - its output is not a sum of products, so "the same term" has no single reading there, and an honest bound is better than a hook with mushy semantics.

Operations answer through `OpSpec.coaccess`, with the oracle terms in `tests/corpus/op-oracles.ts` as its ground truth - the terms an output element evaluates, each naming what every input contributes. That is strictly finer than the oracle's dependencies, which flatten terms away and say only that a whole row of `A` and a whole column of `B` reach one output. `registry.test.ts` requires an operation with `coaccess` to have oracle terms: without them it would be an analytic claim nothing can check.

An operation without the hooks falls back to composing `forward` and `backward`, marked inexact with the reason. That is a genuine superset - every term combining two elements does land in some output the block reaches - so a missing implementation degrades rather than lies.

Scope is one operation. Tensors meeting several hops apart relate through a chain of these; following the chain would mean carrying the correlation across propagation, which is a materially harder problem.

## 7b. Reach

A cone row says how its tensor is joined to the tile. The shortest path alone misleads where paths reconverge: in `Y = add(matmul(A, B), A)` a tile on `Y` reaches `A` directly and through the product, and "1 operation" hides the second path. `coneReach` in `core/reach.ts` counts over the links a cone carried (§7): the fewest and the most operations on a path, the fewest and the most of them that compute, and how many paths there are. Several paths of one length still count, so `matmul(X, X)` reaches `X` along two. A link is an operand slot pair, not an adjacency: a `concat` whose output is in the cone links only the inputs the tile reads, and a `split` read through both outputs gives two paths.

Computing is the complement of `OpSpec.movesData`, declared by the operations that do no arithmetic - `permute_dims`, `reshape`, `slice`, `concat`, `split`, `pad`, `broadcast_to`, `take` and the identity family including `astype`. It is declared rather than read off a zero FLOP count, since a reduction over an axis of one also costs zero; `registry.test.ts` holds the two together on the fixtures. A barrier does not declare it: its work is unknown, not absent, and counting it as data movement would understate the computing depth.

A path is a chain of links, not the route of one element: a link is made by the whole region on its source tensor, the union over every path reaching it. Links follow the region contract. A link the true cone has is never missing, and a link is `exact` when an exact region carried it. A reach over a path with an inexact link is marked inexact, since a widened region may have added paths or a shorter one; its tensor's region is then inexact too, so the row already carries `≈`. `tests/corpus/reach.test.ts` derives the links from the pointwise oracle on random graphs, enumerates the paths one by one, and requires equality wherever the reach is exact. Merged cones union their links. A root is at zero and links into a root are not followed.

## 8. Metrics

Metrics are derived from the backward dependency result in `src/core/metrics.ts`:

- **FLOPs:** estimated from affected operation outputs: per-element work times the distinct element count, or a whole-region cost where work is nonlocal.
- **Input bytes:** bytes read from leaf tensors.
- **Intermediate bytes:** unique footprint of contributing produced tensors other than the tile's own, not read/write traffic. Views (`layoutsOf` below) are left out: a view shares its input's storage, and the region it reads of that input is counted there, so counting it too would double a transposed weight and count a broadcast bias at its broadcast size. FLOPs skip views for the same reason. A view keeps its cone row; a reshape that has to copy is computed storage and counts. The tile's own tensor is output bytes even when it is a view.
- **Output bytes:** bytes in the selected producer output.

Each tensor's region is counted once at its own dtype's width; FLOPs count arithmetic, a multiply-add as two, whatever the dtype. The cost section's "?" says this on screen. These are what the drawn tiles need, not a claim about how they are executed. Which tensors are
written and which are computed where they are needed is a plan's decision (§8b), and the Plan view
is where it is made and costed.

`OpSpec.layout` identifies views: `permute_dims`, `slice`, and `broadcast_to` always, and reshape when its input is row-major. Layouts track dense axis order, allowing composed permutations to become row-major again; `slice` and `broadcast_to` produce `strided` layouts. A reshape of any other layout is conservatively treated as a copy. `viewLayouts` derives this in topological order. `flopsOver` skips views, but a plan charges a tiled view as a written copy.

`analysisGroup` names the tensor whose drawn tiles the readout describes. A draw, pin, or group-header choice sets it; hover does not. `groupFocus` narrows within that group, while hovering another group's tile only emphasises its canvas mark. Drawing releases the pin, and deleting a group's last tile retires it and falls back to the anchor tensor.

Footprint attribution and entanglement retain global colour indices but exclude other groups. Above the per-tile cap, group analysis still works while per-tile figures are unavailable. Movement and hidden-axis keys use the same target. The header counts the union of enabled group tiles, excluding hidden tiles and duplicate overlap; above the attribution cap it counts all group tiles. Range editing and deletion belong to the tile list, including when it contains only one tile.

Symbolic extents travel that path too, and are a **separate** propagation from axis names -
`inferSymShapes` rather than `inferAxisNames`. A name says what an axis *is* and survives a change
of extent; a symbol says how *wide* it is and does not. A convolution's height axis is still `h`
after striding but is no longer `H` elements, so conv names it while leaving the derived spatial
extent literal. It can still carry unchanged batch and output-channel symbols; pooling similarly
carries batch/channel, and `take` carries the replaced axis's extent from its indices input.
A contraction carries its free axes (`[M, K] × [K, N] → [M, N]`), a transpose permutes symbols with
their axes, a reduction drops the symbol of an axis it collapses, a concatenation states the joined
axis as the sum that met there (`P+T`, which the dimension grammar can read back), and a reshape
takes its split axes from the target shape the author wrote.

Nothing here is taken on trust. `resolveGraph` evaluates every proposed symbol against the bound
parameters and keeps it only if it comes out at the extent inference actually produced; anything
else falls back to the literal. `ResolvedTensor.symShape` is therefore always full length and always
evaluates to `resolved`, so a wrong mapping degrades to a number rather than asserting a shape the
graph does not have. A fallen-back axis reads the same as a literal the source wrote, so a resolved
tensor also carries `symProven`, one flag per axis: true where the extent has an expression free of
unknowns, which holds for every binding, and false where `symShape` shows only the number the extent
is now. It is taken from the formal shapes the equality checks use, where such an axis is an opaque
symbol, and anything that reasons across bindings reads it before trusting `symShape`.

Axis names travel the same path as shapes and dtypes. A declaration names its axes, and each
operation decides what survives it: an einsum label carries a name across a contraction, a
transpose permutes names with their axes, a reduction drops the name of an axis it collapses,
and a reshape names only the axes a group maps one-to-one - splitting an embedding into heads
produces axes the source never named. `inferAxisNames` is optional and defaults to unnamed,
because the inspector and the notes layer present a name as the source's own word for an axis,
so a wrong name misinforms where no name merely omits.

Byte estimates use the dtype inferred during graph resolution, so dtype propagation and metrics share one source of truth. Per-tensor readouts include element count, bytes, boxes, exactness, approximation reasons, slice expressions, and propagation depth with the reach of §7b.


einsum FLOPs count the fused loop: `(operands - 1)` multiplies plus one add per contracted position, each term dropping out where it should. An outer product only multiplies, a reduction only adds, a transpose does neither, and the ordinary two-operand contraction comes out at the conventional `2K` per element.

A reduction costs one combining operation per reduced element. `mean` adds its division, and `logsumexp` is charged as it is computed without overflow: max, subtract, exp and sum per element, then a log and an add per output. Transcendentals cost 4 wherever they appear (`ELEMENTWISE_FNS`). `softmax` and `normalize` cost exactly what their primitive lowerings do, so expanding one does not change a FLOP total.

Causal attention costs what `matmul`, `multiply`, `softmax` and `matmul` do over the pairs of a row and a key that the mask keeps: `2d` for a score of width `d`, 1 for its scale, 8 for the softmax, and 2 per output feature, or 1 with a single key. The score, scale and softmax of a pair are shared by the features of a row, so they count once however many are selected. A kernel that computes all pairs and then masks them does about twice as much.

Every figure in `AggregateReadout` is a `Figure` - `{ value, status, reasons }` - because a number alone cannot say which direction it is wrong in, or whether it is wrong at all:

- `exact` is a count.
- `upper` is "no more than this". A byte figure measured over a widened region is one: a superset contributes bytes that are not really needed, and a region is never a subset of the truth, so the figure is never understated.
- `lower` is “at least this”, used by the conditional time model below and printed as `≥`.
- `approximate` is a number that moved in an unknown direction. Ratios and sums of opposing bounds can have this status. Widening a region raises an intensity's numerator *and* its denominator, so the quotient can land either side of the truth, and `≤` would claim a side it does not have.
- `unknown` has no number at all, and `value` is `null` rather than a partial total. A barrier contributes zero FLOPs while the operations around it contribute upper bounds, so their sum is neither a ceiling nor a floor. It used to be printed with `≤`, which was wrong rather than merely incomplete.

Statuses combine through `addFigures`, `differenceFigure` and `ratioFigure`: exact terms preserve a bound, like bounds add in their direction, opposing bounds add to an approximate figure, and subtraction reverses the subtracted bound. In addition, a sum containing an unknown loses its number, and a ratio of an unknown quantity is not a looser ratio but no ratio. Each figure is qualified only by the regions it actually summed, so a widened weight no longer puts `≤` on an output-byte count that is exact. `exact` and `reasons` remain on the readout, derived from the figures rather than tracked beside them, for callers that want the one-line answer.

The inspector writes what each figure has earned - nothing on a count, `≤`, `~`, or the word `unknown` - and says beside it that only the arithmetic is missing while the byte figures still hold.

### What an edit changed

`coneChange(before, after)` in `core/cone-change.ts` compares two cones of one graph. For each tensor either cone reaches it gives `same`; or `changed`, with the elements only the later cone holds and those only the earlier one did; or `unknown`, with which of the two regions is a superset. A change is stated between exact regions only: two supersets can be equal and stand for different sets, or differ and stand for one. Two exact regions that differ in more pieces than a region keeps are also `unknown`, with neither named. A tensor a cone does not list is one propagation did not reach, which is exact. Figures are compared the same way, through `differenceFigure` and only when both are exact.

The panel compares a readout with the one it gave before the tile's last edit. `lastTileEdit` (`view/tile-change.ts`) finds that edit in the workspace undo history: the latest entry whose selection differs from the present one, when it differs in one tile's range and nothing else. Nothing is stored for it, so links and autosave carry no comparison, and what the rows report is what undoing that edit would take back. A tile drawn, removed or cut in two has no earlier range, and entries that moved no tile are passed over. Above twelve tiles the inspector shows the previous range and explains that the merged trace lacks per-tile comparisons. Within the limit, the earlier cone is traced again and put in place of the present one among the same tiles, under the same focus and exclusions, so a merged readout is compared with the merged readout it replaced. Each row's mark is the share of what the tile needs of the tensor now that it needed before (`regionChangeText`): `unchanged`, `50% reused`, `0% reused`, never rounded to 0 or 100 when partial, and `100% reused` for a tile that shrank. A moved tile gains and loses as many bytes, so a byte delta read `+x −x` on every row it touched; the share says what carries over from one tile to the next. The slices gained and lost, with their bytes, are on hover. A tensor only the earlier readout listed is named under the rows as no longer needed where its earlier region was exact, and as over-approximated before where it was a superset, since what was needed of it is not known.

`tests/core/cone-change.test.ts` compares the elements gained and lost, in both directions on random graphs, with the pointwise oracle (§11); `tests/components/inspector/tile-change-panel.test.ts` requires the earlier side to equal the readout the panel had before the edit.

## 8a. Dependency notes

`src/core/notes.ts` turns a backward result into short statements about what constrains the cone - the contraction that must be staged, the axis a softmax needs whole, the halo a convolution re-reads. These answer the question the numbers do not: not how much, but why the footprint has this shape, and what it implies for tiling or fusing across it.

The text belongs to the operation, not the UI, because only the operation knows the reason. `OpSpec.dependencyNote` receives a `NoteCtx` - shapes, attributes, tensor names, the verified
symbolic dimensions, the propagated axis names, and the regions the current query
actually produced - and returns a draft or null. A note names an axis the way the source does,
preferring the axis's own name over the dimension it was declared with: `emb` says what the axis
*is* where `H*D` only says how wide it is, and the name is the one of the two that survives onto a
produced tensor. Without it a note about an intermediate falls back to a bare position or an
operation-internal einsum label - which is exactly where a reader most needs the word. Three rules govern it:

- **A note may only claim what the cone did.** A contraction note is withheld unless the region demonstrably spans the whole contracted axis, so a degenerate selection can never produce a false statement.
- **Notes carry a `key`.** Drafts sharing a key describe one constraint about different tensors and are merged rather than repeated, which stops a family of look-alike notes from crowding a distinct one past the display cap.
- **A note is never worth failing an analysis over.** A throwing `dependencyNote` is skipped at the presentation boundary; propagation, metrics, and every other finding remain available.

A draft also carries a one-line `summary` of the constraint, read before the full text, and a `severity` and `flags` naming the tensors the constraint is visible on. Both are written where the note is - the operation - rather than derived in the view: only the operation knows how hard its constraint binds and which of its operands shows it. Severity is 3 for an axis consumed in full (a contraction, a reduction), 2 for an axis closed by a normalisation, 1 for ordering, halo re-reads, or strided access. There is no zero, because a constraint not worth stating is `null`.

Severity decides **what survives the display cap**, not what order notes are read in. The cap has to drop something, and dropping by graph order drops whichever the topological walk reached last - which can be the constraint that forces staging or accumulation. Selection is therefore by severity, then by nearness to the tile; the survivors are displayed in graph order, because that is the order the computation happens in. The inspector renders the severity weight and, when capped, the surviving and total counts. Nothing is discarded: `ConeFindings.omitted` holds the notes the cap left out, in graph order, and the inspector shows them behind a "show N more" disclosure, since the one left out can be a different kind of constraint from those kept. Flags are collected over every constraint found rather than the surviving ones, since a flag is true of its tensor whether or not its note had room.

`coneFindings(...).elementwise` separates "every step fused" - a real finding - from "the cone reached no operation at all", so the two empty states can say different things.

`src/core/contribution.ts` answers the downstream half. Being in the forward cone means a tile *influences* a tensor, not that it produces it: a tile spanning part of a contracted axis reaches an output without determining a single element of it. The test runs backwards - what does that downstream region actually read? - and subtracts the tile; anything left is what the tile does not supply. The asymmetry is deliberate and matches the region contract: an over-approximated backward region can make the residue phantom, so the flag may over-warn, but an empty residue proves the true residue is empty, so it can never under-warn. Rows carry `exact` so an over-warning is shown as one, and the probe count is capped up front because each probe is a full propagation.

Shared demand across the drawn tiles is a separate derived analysis, `inputSharing` in `src/core/demand.ts`, rather than part of `computeMetrics`. Over the enabled tiles' backward cones it compares summed graph-input element demand with the distinct union of that demand, recording both how many tiles were selected and how many actually reach each input. It is `sharedDemand` with the tiles as readers, the computation a plan's boundary rows make with tasks, so both report the same figures and `view/demand.ts` words both rows the same way. Their difference is duplicate, potentially shareable demand - not a claim that the hardware reloads it or that a kernel can avoid all of it. This difference remains an upper bound when contributing regions were widened: at every element, widening can only increase how many tile regions contain it, and duplicate membership is `max(membership - 1, 0)`. The duplicate byte count therefore uses `≤` in that case, while its ratio to distinct demand uses `~` because both sides of the ratio moved.

## 8b. Tile plans

`src/core/plan/` divides a computation into tasks and reports what each task reads from the others.

A **tile family** (`tile-family.ts`) covers a tensor with boxes of one extent per axis. On an axis the extent does not divide, the last tile is shorter, and every element lies in exactly one tile. A family is separate from the canvas lattice in `view/tensor/tiling.ts`, which follows the display detail; a family changes only when the plan does. Coordinates are enumerated lazily in row-major order, which is a listing order and not an execution order. The tiles a box meets are a range of coordinates on each axis, so a lookup costs the number of tiles met.

A **plan** (`plan.ts`) maps produced tensors to tile extents and is checked against a resolved graph, which it keeps; every query on the plan runs against that graph. A graph input cannot be planned because no task computes it.

Tiling a tensor is what writes it to memory. A **task** computes one complete tile of one tiled tensor, including its whole reduction. It reads tiled tensors and graph inputs, and computes every untiled tensor between them and its tile itself, so an untiled intermediate is recomputed by each task that needs it. The plan's `frontier` is therefore every tiled tensor and every graph input, and a task's demand is the bounded cone from its tile at that frontier (§7). The cone's `crossings` give what it reads per operation and operand slot; its other produced tensors are what it computes. Leaving a tensor untiled is how a plan fuses it into its consumers, and a plan with every produced tensor tiled has one operation per task.

`taskSupplyOf(plan, task)` in `interfaces.ts` joins each slot's demand with the family of the tensor it reads. A producer task is needed when the demand meets its tile. The intersection is the witness, recorded per slot. A tile met through two slots is listed once with two witnesses, so a repeated operand does not repeat a dependency. Each demand is classified by its supplier:

- `input`: a graph input, read from memory and produced by no task. A graph input read by two operations gives neither a producer.
- `tasks`: a tiled tensor, supplied by its family's tasks.

Since a task stops only at tiled tensors and graph inputs, every read has one of the two, and the producer list is always complete. The supply also lists `computes`, the untiled tensors the task computes with the region of each, and `flops`, the work of its tile and of `computes`. FLOPs come from `flopsOver` in `metrics.ts`, the same count the cone metrics use: it charges each (operation, output) pair over a region, each element once, and reports `unknown` through a barrier.

A producer found through exact demand is `definite`. A producer found only through over-approximated demand is possible, since the true demand may not meet that tile. No true producer is omitted, because an over-approximated region contains the true one. `used` is the number of distinct elements of the tile the consumer reads, as a figure that is `upper` when a witness is over-approximated.

`planReport(plan)` evaluates every task of each family and reports, in `families`, per tensor the family reads, a `SharedDemand` (`core/demand.ts`) with the tasks as readers - the computation the Dependencies view's input sharing makes with the drawn tiles as readers:

- `summed`: bytes each task reads, summed over tasks. A task counts an element once however many slots read it.
- `distinct`: bytes in the union of all tasks' demand.
- `duplication`: `summed / distinct`, the mean number of tasks that read a demanded element. This is demand duplication. It is not a cache hit rate or a count of memory transfers.
- `duplicate`: `summed - distinct`, the bytes more than one task reads.
- `fanOut`, for a planned tensor: over the producer tiles read at all, how many there are and the fewest and most consumer tasks reading one (`tilesRead`, `min`, `max`).

Each task is read through its `TaskSupply`. The dependency count is the sum of the producer groups' sizes, and every dependency of a group is definite when its `definiteCount` equals its `count`. Fan-out needs a count per producer tile, so it walks each group's coordinates, without building producer records, at one step and at most one map entry per dependency. Past `familyDependencies` (2^20 by default) the counts are dropped and `fanOut` is `unmeasured` with the reason; the family's other figures stand, since none depends on it. `familyTasks` bounds the consumer tasks and declines the whole family.

These use the figure statuses of §8, through the same `byteFigure` as the cone rows. `summed` and `distinct` are `upper` when a demand is over-approximated, and `duplication` is then `approximate`. `exact` records whether every demand on the tensor was exact, and `fanOut` counts possible dependencies with definite ones, so when it is not, `tilesRead` and `max` are upper bounds; the panel then shows only the bounds those give (at most `max` tasks per tile, at least the remaining tiles read by none).

Each family's report also carries a `Work`, and `planReport(plan)` gives one per family and one for the whole plan. It is the plan's cost in the figures two plans are compared by, and nothing beyond them:

- `tasks` and `dependencies`: task count, and producer tasks summed over tasks - the edges of the task graph. `upper` when some edge is only possible.
- `flops`: work summed over tasks. `recomputed`: the part of it that is the same work done by more than one task, `flops` less the FLOPs of the union of everything the tasks compute. An untiled intermediate that several tasks compute counts here, and so does a row statistic every tile across a normalised axis computes again, since the region-aware FLOP formulas charge a split tile for the whole row.
- `read`: bytes the tasks read, each task counted separately, so no reuse between tasks is assumed. `readDistinct`: the union, each element once. `written`: every tiled tensor, once.
- `intensity`: `flops / (read + written)`.

These are logical quantities of the declared plan under stated assumptions - one read of each
distinct element per task, no reuse between tasks, each tiled tensor written once - and the panel
says so beside them. They are not measured or predicted memory traffic. `recomputed` is relative to
the operations' own cost formulas (§8), not to a minimum over every algorithm for the same result.

The plan total measures `readDistinct` and `recomputed` over unions across families, so an intermediate that two families both compute is recomputed at the plan level although neither family recomputes it. `differenceFigure` keeps the direction a difference still has: an upper bound less an exact figure is an upper bound, an exact figure less an upper bound is a lower bound, and two bounds of the same direction leave it `approximate`. Recomputed work is never negative, but with over-approximated regions the widened union can cost more than the tasks' sum and the difference comes out below zero; such a figure is reported as `≥ 0` with its reasons, which is all that is known. The report names the graph outputs the plan does not tile as `unwritten`, because a plan that never writes an output leaves that output's work out of its totals.

Each task costs one bounded query, and fan-out one step per dependency. A family with more tasks than `familyTasks`, 4096 by default, is declined with status `over-budget` and no figures, and the plan then has no total. A sum over part of a family or a plan is a lower bound on its total, and the plan's figures are never reported from such a sum. In the browser, the plan evaluation runs in the query Worker, started by the store (`State.planEvaluation`, §9); only the finished report crosses back.

Plan and task errors are `PlanError`s with stable codes: `PLAN_UNKNOWN_TENSOR`, `PLAN_GRAPH_INPUT`, `PLAN_TILE`, `PLAN_SIZE`, `PLAN_UNPLANNED`, `PLAN_TASK`, `PLAN_STEPS`, `PLAN_BUDGET` for an invalid step or accumulator budget, `PLAN_RATES` for invalid time-bound rates, `PLAN_BINDING` for a closed-form binding outside its domain, and `PLAN_LIMIT` for a plan limit that is invalid or that a stepped replay exceeds. `checkTile(graph, tensorId, tile)` returns the `PlanError` a tile would raise on its own, or null; the store and the tile fields check a tile through it, and anything other than a `PlanError` propagates as a fault.

The plan subsystem's work bounds and output caps are one `PlanLimits` (`core/plan/limits.ts`), each field named for what it counts: tasks, dependencies, evaluations, queries, paths, traversal steps, frames, rows, or the sweep's operation-weighted work. Every plan function that has a limit takes `{ limits }` and checks it through `planLimitsOf`; production passes nothing and gets `DEFAULT_PLAN_LIMITS`, and tests lower a field until a small graph reaches the branch it guards, as with the region engine's `Limits`. Display sizes and UI policy (the matrix side, producers per page, `AUTO_PLAN_TASKS`) stay with the components and the store.

### Replay

`familyReplay(plan, task)` in `replay.ts` walks the inspected task's family for the canvas, one
task per frame, in listing order: row-major over the grid, which is how the grid is listed and not
an execution order.

A frame is a run of tasks. Its tiles are a region on the family's tensor, laid out by the same
row-major decomposition reshape uses, and its reach is what the bounded cone of those tiles reaches
on every other tensor (`regionDemand`). A cone relates each element on its own, so a run's reach is
the union of its tasks' reach. Beside the reach, a frame carries the part the inspected task's cone
reaches too. That is the element-level picture of what the family's demand rows count: the
elements two tasks both read are their duplicate demand. Every frame is exact for the plan, or
bounded with its cone's reasons.

A family longer than `replayFrames` (512) is cut into that many contiguous runs of near-equal
length (`replayRuns`), and the transport states how many tasks a run holds. Runs rather than a
sample keep every task in the replay, so the trail on the canvas has no gaps. A run paints the
union of its tasks, a strip several tiles long whose demand bands are that many times wider than
one task's, so grouping waits for a cap rather than holding playback to a fixed number of frames.
The cap bounds the work done up front: every frame's reach is computed before playback and copied
out of the Worker. 512 frames of an attention layer at S = 1024 take about 100 ms and 2 MB, where
2048 took about 370 ms and 8 MB.

**Stepped replay.** Deeper than 1, a replay follows the plan upstream and its step changes. At
depth 1 a step is a family task, and its frame stops at the plan's frontier as a task does. At
depth `d > 1` a step is a path of tasks (`steppedReplay`): a family task, one producer task it
requires, one producer of that, down to `d - 1` levels, enumerated depth first in listing and
operand order (`readOrder`) and stopping early at a task with no producers. Its frame is each task
on the path, the elements of the other operands each is combined with inside the task it feeds,
and what the last task reads one level further.

A task's tile is carried forward through the feeding task's own computation: from the operations
reading it across the frontier, through every fused operation its values pass. In
`D = relu(C); Y = D @ W` a C step shows the part of D it becomes and the W block that part meets,
two operations later. The pairings come from `coaccessWithin` (`core/entangle.ts`): entanglement
restricted to that task's outputs, taken box by box and joined, exact where the operation is
`coaccessSeparable` (contractions and elementwise operations) and marked as a bound elsewhere. The
whole producer tile is drawn on its own tensor; only the part the consumer uses is carried forward.
A frame also records the tiles its steps walk below the family task (`walked`), drawn as the
family's are. At depth 2 of `D2 = add(D, D)` the walk is along D's tiles, so the unit a step moves
is what the card shows moving.

Each step is its own frame up to `stepFrames` (2048), far above the depth-1 cap, because a run of
steps paints their union - a whole row of producer tiles - and loses the granularity the depth
exists for. Past it, steps are cut into runs.

Stepped replay is bounded by its work as well as its frames, and frame grouping does not bypass
these limits. Task cones are memoized, and a depth needing more than `stepQueries` of them is
declined with a message rather than computed. `stepPaths` (16,384 paths) and `stepTraversals`
(65,536 traversal, retained-path-reference and frame-construction steps) bound the traversal even
when many paths share the same cached queries. A step visits only the nodes its tile can pass
through inside the task it feeds - reachable from its tensor through fused tensors, and on the way
to the consumer's - computed once per pair of tensors, so a replay's cost does not grow with parts
of the graph it never touches. The depth-first walk is iterative and producer coordinates are
yielded lazily, so a large frontier is never materialized before its limits can be checked.

A family's steps grow as its task count times the producers met at each level, so a whole family
can pass one of these limits where the inspected task's own walk does not. The replay then steps
that task alone and records it in `scope` (`{ of: "task", reason }`, the reason being the limit
the family passed); the transport names the task and the family's explanation gives the reason.
Its frames are the family replay's frames for that task, which a test checks. The second walk
reuses the cones the first computed but counts its own queries. Only when the task's walk passes a
limit too is the depth declined, with a message naming the task. A thousand steps of one family
cannot be watched in any case, and one task's walk is the question a deeper replay answers: what
that output tile is built from.

**Levels.** The lineage and the overlap use a level walk. Each further level takes the tiled
tensors the last level read and follows the tasks that produce them. Those tasks compute whole
tiles, so the next level is the bounded cone of the tiles the demand meets (`tilesMet`), and a
tensor reached by several levels keeps the nearest. A Y task reading eight rows of C whose tasks
compute sixteen-row tiles therefore reaches sixteen rows of C's inputs: what the plan computes, not
the element-level cone of what was read. Each tiled tensor a frame reads also carries its producer
tiles. The overlap is measured against the inspected task followed to the same depth.

`replayDepthLimit` gives how many levels a family has: one more than the deepest tiled tensor its
tasks read through untiled tensors they compute. The depth is chosen per family
(`State.replayDepth`) and clamped to that limit. All limits come from one iterative pass over the
graph's topological order, with untiled tensors carrying ancestor levels and tiled outputs adding
one, so depth discovery never recurses or re-walks shared untiled prefixes. The index is cached by
plan in a `WeakMap`: first use costs O(nodes + input edges), later family and playback queries cost
O(1), and retiling creates a new index.

### Steps

`steps.ts` divides a task's reduction. The store holds step declarations, links carry them, and the Plan panel declares and shows them (§9). The store holds them as `canonicalSteps` gives them, without what the defaults already say (a chunk of the whole axis, the operation's own order, the default accumulator), so two spellings of one plan are equal to undo, kept plans and links. A restored workspace that kept both spellings gets one plan. The replay does not play steps; plan costs do not depend on them, and a plan built without them behaves as before.

`tilePlan(graph, tiles, steps)` takes an optional `StepSpec` per tiled tensor: a `chunk` extent per reduced loop axis (by the axis's label in the operation's iteration domain, §6), an `order` of the reduced axes outermost first, and an `accumulator` dtype. An axis with no chunk is taken whole, the default order is the domain's, and the default accumulator is `f32` for a floating-point result and the result's own dtype otherwise.

`stagingOf(plan, tensorId)` finds the contraction a tiled tensor's tasks perform. It walks back from the tensor through `pointwise` operations (`OpSpec.pointwise`: elementwise operations, `astype`, the identity family) and through data movement that reads one exact box of its input for any box of its output (`OpSpec.boxToBox`: `permute_dims`, a unit-stride `slice`, `broadcast_to`; and an equation with one operand, distinct indices and no reduced axis, which is a permutation), following the one operand each takes from inside the task, until it reaches an operation whose iteration domain has a reduced axis. The operations passed are the task's **epilogue**: work on the finished result and views of it. Every one of them maps one box to one box, which is why a task's accumulator is one box of the contraction's result. The walk stops with a reason, and the tensor has no steps, at an operation that is none of these nor a contraction (a `reshape`, a strided slice and a `pad` among them: an output box of those reads several boxes or none), at an equation that reduces no axis and is not a permutation (an outer product, a diagonal), at an operation with no operand computed in the task, and at one with two. A declaration the graph does not support - an unknown or output axis, a chunk outside its axis, an order that is not the reduced axes, an accumulator that is not a dtype or is another kind of number than the result, any declaration on a tensor without steps - throws `PLAN_STEPS`; `checkSteps(plan)` checks every declaration.

A **step** is a box of the contraction's iteration domain: the region of the contraction's result that the tile needs on the output axes, and one chunk on each reduced axis. Steps are numbered in loop order, the last reduced axis fastest, and the last chunk of an axis the chunk does not divide is shorter. `taskSteps(plan, task)` gives a task's step count, its **accumulator** - the contraction's result over the tile, in the accumulator dtype - and what the epilogue reads, which is read once per task. `stepOf` gives one step:

- `reads`: what the step's terms read at the plan's frontier, per operation and operand slot. An operand that is a tiled tensor or a graph input is read directly, as `projectInput` of the step's box. An operand computed in the task is followed by the bounded cone of that region (§7), so a prologue, a view and a fused contraction each report what the step needs through them. A computed tensor filling two slots is followed once, from the union of both projections, so a read behind it is one row per operation, slot and tensor, as in the task's demand.
- `needs`: the untiled tensors between those reads and the contraction, with the region of each the step uses.
- `flops`: the work of the step's own terms (`flopsForIteration`). Work on what a step needs is not charged to it: two steps can need the same element, and the task counts it once.

`stepPayload` measures a step's reads per tensor, each element once, in bytes with the figure statuses of §8.
An empty iteration domain reads no operands, including operands that omit the empty axis.
Step declarations whose combined count exceeds the safe integer range raise `PLAN_STEPS`.
Step FLOPs and accumulator bytes outside that range are reported as unknown.

These figures hold for any kernel that runs the step; where a chunk is held, and whether a needed intermediate is kept or recomputed, are not modelled (`docs/STAGING.md`, the scope rule).

`tests/core/plan/steps.test.ts` checks each staged fixture three ways. The steps and the epilogue together read exactly what the task reads; the steps' FLOPs sum to the contraction's over the tile, and with the rest of the task's work to the task's; the union of what steps need of a tensor is what the task computes of it. A plan declaring no steps has one step per task whose reads are the task's demand rows. And a brute-force oracle enumerates the contraction's terms inside each step's box (its oracle terms), follows them pointwise to the frontier (`computeOracle`), and requires the step's reads to equal that set.

### Sweep

`sweep.ts` lists plans under a budget the caller states: `stepBytes`, the bytes a task may hold of its operands at a time, and optionally `accumulatorBytes`. The store states the budget and runs the sweep in the Worker, and the Plan panel shows the rows (§9). Nothing in it models how a kernel holds anything; a step's payload is what its terms read, and the test is a comparison of two numbers.

`sweepPlans(graph, options)` searches sets of tiled tensors, and within each set every power-of-two tile extent per axis (and the full extent) of every tiled tensor; an empty axis takes extent 1 (`wholeTile`), since a tile extent is positive and any extent there gives no tiles. By default a set tiles every graph output and some of the computed intermediates that are not views: every combination for up to four of them, and otherwise none, each alone, and all. `options.tiled` gives the sets instead. The sweep chooses tile extents and chunks and nothing else about a tensor's steps: `options.declared` carries a loop order and accumulator dtype per tensor, the accumulator is measured in that dtype against `accumulatorBytes`, and every row's `steps` keeps the declaration, so installing a row changes only what was searched. A declaration that does not fit a set - the tensor's tasks perform another contraction there, or none - is left out for that set. The store passes the current plan's declarations (`runSweep`).

For one tile extent, plan costs do not depend on chunks, so each takes the chunking with the fewest steps whose payload is within `stepBytes`, and among several with as few, the smallest payload (`searchChunkings` in `chunking.ts`); one with none is over the budget, as is one whose accumulator exceeds `accumulatorBytes`. A tensor without steps is one step per task, its payload the task's whole demand. Chunk extents are the powers of two below each reduced axis and the axis itself, and the steps of a chunking are counted by the rule the plan's steps use (`axisSteps`), so an empty reduced axis is one empty step in a row as in Plan Steps; a family with no tasks measures no step and takes the chunking with the fewest steps. Past 256 chunkings the smallest chunks of each axis are left out, so the whole axis is always tried. A row chosen from such a capped search is marked (`chunkingCapped`) and counted (`chunkingsCapped`, candidates before pruning and the returned-row limit), since a chunking with fewer steps may be among those left out; an extent where nothing tried fits but one element per reduced axis does is counted as unresolved (`cappedUnresolved`), not as over the budget. The payload is the contraction's own reads per step; what an epilogue reads once per task is not part of it.

`fitChunks(plan, tensorId, stepBytes)` applies the same rule to one tensor of a plan at the tile it already has, for the Plan panel to offer beside a step over the budget (§9). It gives the declaration to install, which replaces the chunks and keeps the loop order and accumulator dtype, with its steps and largest step, and whether the 256-chunking cap left out one of fewer steps (`fewerUntried`); or `none`, with the most a step still reads at chunk 1; or `bounded`, where what a step reads there is an upper bound over the limit and so proves neither; or `unchecked`, with what ended the search. Every step of every task is measured, or one where position cannot matter, so what it offers is within the limit. It returns no chunking whose largest step `familyPayload` would then leave unmeasured, stops after three times `payloadEvaluations` in all (more than the chunkings of one axis can take), and does not try more steps than a plan can declare. `none` is claimed only from a step measured at chunk 1 on every axis: every other chunking has a step containing it. A tensor without steps has nothing to chunk, and gives null.

A payload is the largest over every task of the family and every step of each, and an accumulator the largest over every task. No task stands for another in general: a border task of a padded operation reads less than an interior one, a tile over one part of a concatenation reads other tensors than a tile over another, and a step that reaches a fused operand reads more than the step before it. One case is measured on a single step: a contraction whose operands are all read directly, each a different tensor addressed by distinct loop axes. A step then reads one box of each operand whose size is the product of the step's interval lengths wherever it sits, and the first task's first step has the longest interval on every axis. The same holds within one task: `taskLargestStep` measures a task's first step, every chunk whole, and its last, the shortest interval on every axis, which are the largest and the smallest, and otherwise measures every step of the task within `taskStepEvaluations` or declines with the count. A step whose bytes are unknown leaves the task's largest step unmeasured.

The search does not evaluate every combination. With the set of tiled tensors fixed, a family's FLOPs, bytes read and largest task depend only on its own tile extents, because every task stops at the same frontier whatever the other tilings are; a step's payload depends on its own tile and chunks. Each tiled tensor is therefore measured alone, task by task, and combinations are built one tensor at a time from the options that survive a prune, partial combinations being pruned by the same rule: one is dropped when another over the same tensors is no worse on FLOPs, bytes read, largest task and payload and better on one of the two sums. Swapping it out improves a sum and worsens nothing, so no unbeaten combination contains it. Being better on a maximum alone - the largest task or the payload - does not drop an option, since another tensor can set the plan's maximum; that is what keeps plans tied on every figure. Candidates are ranked on recomputed FLOPs, bytes read plus written, the largest task's FLOPs (`Work.largestTask`), step payload, total FLOPs and distinct bytes read plus written, all lower-is-better, and the unbeaten ones are returned in that order, each evaluated whole by `planReport`, whose figures are the ones reported. A row whose report disagrees with the figures it was ranked by throws: the separability the search rests on is checked on every row returned.

Task count is reported but not ranked. Ranked lower-is-better it rewarded gathering work into few tasks, and with no accumulator bound the first row was one task computing a whole output, which says nothing for a machine with many SMs. The largest task stands in for parallelism: no plan finishes before its largest task (§ Conditional time bound), so it grows as work is gathered. The one-task plan still leads the key order, because it moves the fewest bytes, but it is no longer alone: every finer tiling with a smaller largest task stays in the front. The sweep does not read the stated rates; the panel orders the returned rows by the time bound when a rate is stated (`orderSweepRows` in `view/plan-sweep.ts`), and only those rows, since the sweep returns at most `sweepRows`.

The last two keys are there for that ordering. The time bound reads total FLOPs, distinct bytes read plus written, and the largest task. Ranked on summed bytes alone, a plan that fuses an intermediate could be dropped although it is the fastest by the bound: its tasks read their operands again, so it moves more bytes in total, but it neither writes nor reads back the intermediate, so it moves fewer distinct ones. In the two-matmul test graph that happens wherever the rates are near the plans' own 2 to 3 FLOPs per byte. With the time bound's inputs in the key, a beaten plan has a bound at least as large as the plan that beats it under any rates. Both keys are constants of a set of tiled tensors when its figures are exact - the union of the tasks' demand is the cone of the whole tiled tensors, however they are divided, and the work done once is fixed the same way - so they are read from the full-tile plan once per set, separate plans of different sets only, and come last so they order nothing within one. The brute-force test computes them from each plan's own report and checks, over a range of rates, that the smallest bound of every plan within the budget is a row's.

The argument needs exact figures. Where a demand is over-approximated - a strided access past its enumeration limit, a wide diagonal, a barrier - the union of the tasks' regions is not the region of the whole, and the work a set does once stops being one number. A set with any figure that is not exact is not searched and is counted (`setsInexact`), so every row's figures are exact.

Limits are stated in the result (`counts`): sets searched of how many exist, sets skipped for inexact figures or unfinished when `sweepWork` is exhausted, tile extents exceeding the task or byte budgets, chunk searches capped or unresolved, step measurements beyond `sweepStepEvaluations`, partial combinations dropped, and unbeaten candidates of which `sweepRows` (64) are returned. Tile choices are generated lazily. `sweepWork` (200,000) charges each candidate visit, including those rejected by the task limit, as well as task and step evaluations, each as the number of operations in the graph, since a cone visits each; high rank therefore cannot allocate the full Cartesian product before the limit is checked. A sweep given one set of tiled tensors in `tiled` (the current scope) gets `sweepWorkOneSet` (1,000,000) instead: that set is the whole search, so a limit that ends it lists nothing. A default search that happens to have one set keeps `sweepWork`. `sweepPlans` (4096) bounds retained partial combinations per set; when combinations are dropped the rows are unbeaten among those retained, rather than all possible combinations. Counts of tile extents cover the sets that were searched; a set dropped as inexact or unfinished adds none. Measured with a 99 KiB step budget and a 16 KiB accumulator bound at the default limits: the GEMM example in about 0.5 s, the two-matmul experiment in about 3 s, and the attention and KV-cache examples in about 7 s and 4 s, each searching one of its default sets before the work limit and counting the rest as skipped.

Without an accumulator bound the list is led by the one task that computes a whole output: it recomputes nothing, reads the least and is one task, and chunking brings its payload within any budget a single slice fits. Bounding the accumulator is what makes smaller tiles appear.

`tests/core/plan/sweep.test.ts` compares the sweep with a brute force that makes none of the separability argument: it builds every plan of a small graph, evaluates each whole, takes the payload as the largest over every task and every step, and discards beaten plans last. The two must list the same plans with the same figures, tied plans included, on graphs that include a fused intermediate, an epilogue, a tensor without steps, a concatenation whose later tasks and later steps read more, and a tie. The brute force shares the extents tried and the largest-chunk rule with the sweep; the chunking cap, inexact sets, invalid sets and the limits have tests of their own.

### Closed forms

`closedFormsOf(plan, tensorId)` in `core/plan/closed-forms.ts` gives a staged contraction's costs as
formulas over the graph's symbols and the tile and chunk sizes, so the costs of one tiling can be
read at other shapes. Outside the supported class it returns `status: "unavailable"` with the
reason.

**Supported class.** A staged `einsum`, `matmul` or `linear` with distinct frontier operands, no
diagonal access and no fused prologue. A shape-preserving epilogue may follow it:
elementwise operations whose other operands are numbers, unary ones, identity, contiguous and astype, and at most one binary add with a
distinct frontier bias or residual operand. Every chain shape must be provably equal to the
contraction output, and shared chain intermediates are declined. Views, shape expansion, n-ary or
repeated adds and operands the contraction already reads are not supported.

**Proof, not agreement.** A law must hold at every binding, so each check is symbolic. Operand and
output axis aliases must be provably equal through `compareDims` with the graph's derived
definitions; agreement at the current binding is not enough. A side dimension must be provably one
or equal to its aligned output dimension; one that merely equals one today is not classified as a
broadcast. Every operand and output axis must be one the resolver proved (`symProven`). `symShape`
writes an axis it has no expression for - a pooled or convolved one - as its current extent, which
reads as a literal, and a law over it would hold at this binding alone. Two operands pooled from
the same length agree on such an axis, so the alias check does not catch it; the form is
unavailable and names the axis.

**What the forms give.** Per task: FLOPs, bytes read, output bytes and accumulator bytes. Per step:
FLOPs, bytes per operand and the payload. Per family: the task count, steps per task, and totals
over every task of FLOPs, bytes read in all and per operand, bytes written and steps. The totals
need no coordinates, because along an output axis the tile widths add up to the axis: an operand's
bytes are its own extents times the number of tiles along each output axis it does not carry,
since each of those tiles reads it again. For `C = A @ B` the bytes read are
`2·M·K·ceil(N/tile[n]) + 2·K·N·ceil(M/tile[m])`, and the FLOPs do not depend on the tiling.

**Tails.** The forms use the dimension algebra for symbolic extents, with structured minimum,
subtraction and ceiling-division nodes for tails and counts. Tile, chunk and coordinate variables
have namespaces separate from graph symbols. An output width is `min(tile, extent - taskCoord*tile)`
and a reduced width `min(chunk, extent - stepCoord*chunk)`. Every reduced axis has a chunk
variable: an undeclared chunk defaults to the full rebound extent, which an explicit binding can
override without rebuilding the law, and a declared chunk keeps its numeric default. The
arithmetic coefficient follows the operation: one multiply per term for a binary contraction, plus
accumulation only when the full reduction has more than one term, even when one chunk has width
one. These are the declared operation's accounting formulas.

**Interior forms.** `interior.task` and `interior.step` replace clipped widths with tile and chunk
variables and list the conditions under which they apply: a full tile, a full chunk. Their FLOP
coefficient keeps the guard for a full reduction of one term under rebinding, and constant
products and sums are simplified without assuming today's reduction size. `interior.accumulating`
also assumes the full reduction has more than one term and gives compact task and step FLOP forms:
a binary contraction's step is `2 · tile[M] · tile[N] · chunk[K]`. The guarded forms stay valid
when rebinding reduces the full axis to one; the accumulating forms must not be used there.

**Epilogue.** An epilogue adds its registry per-element FLOP cost to task and family work, over the
output tile or full volume. A side read is charged once per task: carried output-axis widths
multiply its storage width, and family totals multiply carried extents and the tile counts of
omitted or broadcast axes. Step forms and the contraction accumulator do not change. Final output
bytes use the final dtype, including a cast.

**Evaluation.** `evaluateClosedForm(forms, expression, bindings)` checks rebound extents, tile and
chunk sizes, coordinate ranges and safe integer arithmetic. An unknown binding key, a binding
outside its domain, or a dimension the bindings leave unbound or past the safe integer range
throws `PLAN_BINDING`, and arithmetic past that range `PLAN_SIZE`. The reduced volume is a product
of the separate extents, since the reduced axes can sit in different operands and no tensor's size
bounds it. The same forms evaluate under other parameter bindings; a change to the graph's
structure or dtypes needs new forms. `formatClosedForm` prints an expression in the DSL's exact
integer-division grammar. Given the forms as context it uses the author's axis names, while
binding keys stay stable internal labels.

The tests compare each family total with its `planReport` family at several bindings, with tiles with and
without tails and a tile wider than its axis; the same forms across bindings with the concrete
task, step and payload APIs; and the task, step and family forms of an epilogue with concrete
reports across tails and bindings, including a symbolic side dimension rebound from one to a larger
value.

### Conditional time bound

`core/plan/time-bound.ts` provides `planTimeBound(work, rates?)`, a lower bound on a plan's time
under rates the engineer states. Each rate gives one term, and an absent rate gives a null term:

- `compute`: `Work.flops` over `flopsPerSecond`.
- `memory`: distinct bytes read plus bytes written (`readDistinct + written`) over
  `bytesPerSecond`. The distinct figure is the one that can bound time from below: an element
  several tasks read may be served from a cache after the first read, so reads summed over tasks
  may exceed what crosses the bandwidth.
- `largestTask`: `Work.largestTask` (the FLOPs of the task that does the most, a maximum over
  tasks and then families through `maxFigures`) over `taskFlopsPerSecond`, the most FLOP/s one
  task can execute at. The plan cannot finish before its largest task does. This is the term a
  plan of few large tasks cannot avoid: the other two are totals, which do not change when the
  same work is done by one task instead of hundreds, so without it the bound prefers a single task
  for its smaller traffic. The Plan panel derives the rate as the compute rate over the stated SM
  count, or the first preset's when none is stated (`timeBoundRates` in `view/plan-time.ts`),
  which assumes a task runs on one SM. A wave term (`ceil(tasks / SMs)` times the smallest task)
  is not used, since several tasks resident on one SM break it.

`seconds` is the largest known term. The bound holds under the model the figures come from: the
counted arithmetic is executed, the counted traffic crosses the stated bandwidth, and the rates
are upper limits. Traffic is logical, intermediates may stay in a cache, and FLOPs follow each
operation's cost formula, so it is not an unconditional bound on a run.

A term is established only from an exact or lower figure; an upper, approximate or unknown figure,
an unsafe sum or a non-finite quotient gives an unknown term, which does not discard the others.
`completeness` is `complete` when the compute and memory terms are known, and the largest-task
term too when its rate is stated. `limiting` names the largest term when complete (`compute`,
`memory`, `largest-task` or `tied`), meaning the largest modelled term, not a proven hardware
bottleneck, and is `undetermined` otherwise. With no rates the function returns null; a rate that
is not finite and positive throws `PlanError("PLAN_RATES")`. Preset rates are unset; the Plan
panel takes the rates (§9).

## 8c. Read multiplicity

A footprint says which elements a tile needs and drops how often each one is used. For `C = A @ B`
and an `m x n` tile of `C`, the footprint of `A` is `m x K` and each of those elements is read by
`n` outputs. That count is the reuse inside the tile, and a region cannot hold it. A union records
whether an element is reached, not how many times.

The multiplicity of an operand element is the number of output elements of the operation that read
it: `|{o in S : a in deps(o)}|`, the dependency relation counted instead of unioned. It
counts outputs, not terms. An output that meets an element in several terms of its own computation
reads it once, as its oracle's dependencies list it once. Counted this way it applies to every operation:
- a contraction reads an `A` element once per output column of the tile, and a `B` element once per
  output row;
- a softmax row is read once per selected output in it;
- a reduction reads each element once;
- a broadcast bias is read once per broadcast position;
- a convolution's halo is read once per window that covers it;
- a barrier is bounded by the box.

`core/tally.ts` holds the representation. A `Tally` is a list of boxes with positive counts, and
the value at an element is the **sum** of the counts of the pieces containing it. Pieces may overlap,
and overlap is how counts add: a convolution's halo is one shifted run per kernel tap, and the
positions two taps reach are the ones read twice. This inverts the rule in §4. There, summing box
volumes double-counts; here, summing `count * volume` gives exactly the total number of reads. It is
a separate type for the same reason `BoundedCone` is not a `PropResult`: `canonicalize` drops
contained boxes and merges neighbours, which preserves a union and would lose a count.
`measureTally` measures the distribution with the dimensional sweep `count` uses, adding up the
active counts where `count` only asks whether any box is active. It never builds the level sets it
measures.

Operations declare their count through `OpSpec.multiplicity(outSlot, outBox, inSlot)`. Most have
one of two forms:
- **The same count on every element `backward` names** (`uniformTally`): einsum and the operations
  built on it (the box's extent over the output labels the operand does not carry), elementwise and
  `broadcast_to` (the broadcast fan-out), softmax, normalize, conv's weights, and `take`'s indices.
- **A product of one count per axis** (`separableTally`): pad, conv and pool activations, `take`'s
  data, `cumulative_sum`, and causal attention, whose keys and values are read by every selected row at
  or after them (`prefixSteps`, shared with the scan). Each axis is a list of steps that add where they overlap.

An operation that reads each input element into at most one output element declares `readsOnce`
instead of writing a hook. These are reduce, `permute_dims`, slice, concat, split, reshape, and the
identity family.

Without either, `operandTally` falls back to the box's element count on `backward`'s region, marked
inexact. No element can be read by more outputs than the box holds. The barrier relies on this.

An inexact tally is an upper bound at every element, so its support contains the true support. This
is the region contract stated per element. It is where a widened `backward` region, a strided
enumeration past `stridedEnum`, a `take` without index values, or a count past
`Limits.tallyPieces` lands. A separable count over that cap merges neighbouring steps at the larger
count. The cap is separate from `maxBoxes` and larger (4096 against 256), because a tally is
measured but never drawn or propagated, and a strided window's count alternates along each axis.
Scans build their triangular count directly as disjoint steps. Past the cap, they group the ramp
at each group's maximum count before allocating, so their work depends on the cap rather than
the number of selected positions.

`operandReads(graph, regions)` takes what is computed of each tensor, the same input `flopsOver`
takes: a backward cone's tensors under Dependencies, or a plan task's `Supply.work` - its tile and the
untiled tensors it computes - under Plan. For each operation computing one of those tensors it takes
that region as the outputs needed. It splits the region into disjoint boxes, since an output in two
boxes is still one reader, and counts every operand. A tensor read through several slots gives
one row whose counts add across them, so `matmul(A, A)` reads its shared corner from both bands.

The count is per operation, and that is deliberate. An operation's output region in a backward cone
is what the tile needs of it, so its operands' counts follow from the operation alone, exactly where
the regions are. Composing counts along a chain is a different question. Multiplying them along paths
counts a residual branch twice, and how often an intermediate is recomputed depends on what an
execution stores. Neither is answered here.

The figures keep the statuses of §8:
- **Exact tally:** figures within the safe integer range are exact. Overflowing measurements
  report `unknown`, as does a mean that depends on them; independently safe counts remain available.
- **Inexact tally:** these move only up, and are upper bounds:
  - reads, the sum of the counts;
  - elements read;
  - elements read more than once;
  - the largest count.
- **Inexact tally:** these move in no fixed direction, and are approximate:
  - elements read exactly once. An element with a true count of 1 can be raised to 2, and one with a
    true count of 0 can be raised to 1.
  - the mean, which is a ratio.

## 9. UI architecture

The React layer is a projection over the headless compiler and the checked queries.

### Application state

`src/state/store.ts` is the single Zustand store. It holds construction only - the initial state and one spread per action slice in `state/actions/`; the pure derivations those actions share live beside it in `state/`. Its state is divided conceptually into:

- **Source:** DSL text, selected example, unresolved/resolved graph, and load errors.
- **Selection:** ordered parts, each naming its own tensor, and the independently enabled **Backward Cone** / **Forward Cone** views. Their controls live on the matching inspector section heads; both may collapse into the explicitly labelled figures-only state without disabling analysis. Direct canvas gestures add by default and Alt subtracts; both compose against the drawn tensor's parts only, so a gesture on one tensor can never edit or discard a part on another. Replacement is reserved for controlled internal transitions. Composition retains object identity for untouched parts, allowing their index-based UI metadata to be remapped safely if another tensor loses parts.
- **Attribution:** which part is focused (emphasised, one at a time) and which parts are enabled in the merged analysis (any number, sticky). Disabled parts retain a faint selection rectangle and an inspector row so they can be included again, but their cached propagation is excluded from directional rows, metrics, notes, contribution verdicts, segmented footprints, and graph dependency highlights. Disabling the focused part clears its focus. Metadata is cleared for edited parts and follows untouched parts by identity when their indices shift. Alongside these sits `analysisGroup`, the tensor whose tiles the readout describes; it is set by a draw, a pin, or a group header and never by hovering (§8).
- **Analysis:** aggregate backward/forward results, bounded per-box results, focus/pin state, and hover previews. **Both directions are always computed.** `direction` is a view filter over the analysis, not a gate on producing it: the inspector answers "what does this tile need" and "what does it feed" from one result, and a view choice must not decide whether a number exists. The filter is applied where highlights and directional rows are drawn, so switching it changes the picture without discarding the underlying analysis. `none` is the named figures-only combination: both section heads remain available to reopen either view while rows and graph highlights are hidden.
- **Plan:** `planTiles` holds the tile extents of each planned tensor and `planTask` the task being inspected. `planLinks` (`PlanLinks` in `state/plan.ts`) records who sets each tile: a tensor mapped to a consumer follows it, taking what one task of that consumer reads of it and moving when it is retiled; one mapped to null is an intermediate fused on purpose, which a consumer's first division leaves fused; a tiled tensor absent from it is fixed. It is a record and not inferred from equal extents, because a tile chosen by hand can equal the one its consumer would give. `checkedPlanLinks` drops a link that does not hold for the tiles - a follower not at its consumer's tile, a fused record on a tiled tensor - so the label never describes a tile it does not; every action that installs a tiling passes through it, and an edit of a tile, or clearing its consumer, makes it fixed (`setPlanTile`, `setPlanFollow`). `plan` and `planSupply` are derived from them against the resolved graph and held in the store beside the cone results, so the cards and the panel read one answer. `planBudget` holds the stated budget of §8b (`setPlanBudget`, checked by `isBudget` in `state/plan.ts` beside `isRates`), starting at the first machine preset's 99 KiB per step with no accumulator bound (`core/plan/presets.ts`, which records where the default came from and computes nothing from it). It describes a machine and not a graph, so a graph replacement, including loading a built-in experiment, keeps it; it is a setting and not an undo step; a link carries it as `budget` (`s`, `a`) when it is not the default, and a link without one restores the default. `planRates` holds the stated rates of the time bound (`StatedRates`, `setPlanRates`: `flopsPerSecond` and `bytesPerSecond`, each optional, finite and positive, and `sms`, an optional positive whole number of SMs the compute rate is spread over, defaulting to the first preset's), empty by default. Like the budget it describes a machine: a graph replacement keeps it, it is not an undo step, a link carries it as `rates` (`f`, `b`, `n`) only when one is stated, and a workspace file restores it. The sweep does not read it, so setting a rate leaves a sweep's rows standing. `sweep` holds the last sweep asked for: `runSweep("current")` sweeps the set of tensors the plan tiles, or every default set when nothing is tiled, and `runSweep("all")` the default sets; both pass the loop order and accumulator dtype declared on the current plan (`options.declared`), so rows differ from it only in tile extents and chunks. It runs in the Worker on a lane of its own - on the query lane every plan evaluation a tile edit starts would cancel it - where the latest sweep wins and a new graph ends it, and synchronously where there is no Worker. A result is installed only if the graph and the budget object are still the ones it was asked under; a graph replacement, a budget change and `clearSweep` reset it to idle. Cancellation of the still-current sweep also resets it to idle. A build the store discards ends no sweep: the lanes are replaced only when a build is installed (below). Cancellation of an older request cannot reset a newer sweep. The sweep is never saved or shared. `planEvaluation` holds the current tiling's report (`planReport`) with the graph and tiling it answers for. A store subscription calls `evaluatePlan` on every change of `plan` - an edit, an undo, a restore, a new graph - so it is idle or about the current tiling, and a plan of more than `AUTO_PLAN_TASKS` (256) tasks is evaluated only on request (`evaluatePlan(true)`); the last tiling asked for is remembered, so an undo back to it evaluates it again. A report depends on the tiling alone, so a steps edit, which rebuilds the plan, keeps it. It runs on the query lane, and synchronously where there is no Worker. An answer is installed only while the graph and tiling are the ones it was asked about; a failure stays until it is asked again, which a steps edit is not; a cancellation of an evaluation still wanted asks again, which ends because neither job on the query lane is asked for while the other runs (`replayJob`, next). Like the sweep, it is never saved or shared. `replayJob` holds the family replay being computed (`computeReplay`) with the plan, task and depth it was asked for, on the query lane. Its answer is kept only while the Plan view still shows that plan, task and depth, and the panel's `usePlanReplay` calls `cancelReplay` on any departure, so coming back to the same task does not revive an earlier request. It is not computed while an evaluation runs, and a requested evaluation of the same plan is refused while it runs (the **evaluate** button is disabled and says why), so the two jobs never cancel each other in turn; a cancellation from elsewhere asks again, as for the evaluation. Its frames become `replayPlayback`, whose walk, fade and Space toggle are timers in `usePlanReplay`, since store actions use no DOM API. `installSweepRow` makes a row's tiling and step declarations the current plan as an ordinary plan edit, undone like one, and leaves the result in place; the current links that still hold for the row's tiles stay, and its other tiles are fixed. `planSteps` holds the step declarations of §8b per tiled tensor, set by `setPlanSteps`. `derivePlan` builds the plan with them and drops any the tiling no longer supports - its tensor untiled, or a fusion change leaving it naming an axis of another contraction - rather than refusing the tile edit that outdated it; a declaration the graph does not support is likewise not installed. The `planSteps` object keeps its identity across edits that leave it unchanged. A plan names tensors and tile coordinates in one graph, so a graph replacement clears it exactly as it clears the selection. A plan edit appends a workspace history entry as a tile edit does, and every snapshot carries the plan - tiling, links, step declarations and task - so one undo stack covers both. `keptPlans` holds up to two plans kept for comparison, each a tiling, its step declarations, its links, the whole-plan `Work` it was evaluated to, and the graph outputs it does not write. The totals are captured when the plan is kept rather than recomputed, which is sound because the graph cannot change under them: `loadResolvedGraph` clears them with the plan. Clearing the current tiling leaves them, so a kept plan can be restored into an empty one. Keeping and dropping are not workspace edits; restoring a kept plan is an ordinary plan edit and undoes like one. A share link carries the tiling, its links (`planLinks`, and `keptLinks` aligned with the kept tilings, each written only when not empty), its step declarations (`steps`: per tensor, `c` chunks, `o` order, `a` accumulator, written only where declared), the inspected task, the kept tilings and whether the Plan view was open (`planToLink`). It carries no figures. The optional `keptSteps` array aligns with the kept tilings and uses the same encoding as `steps`. Absence means default steps for every saved tiling. Duplicate checks compare tiles and step declarations because ownership leaves the figures unchanged. Restoring also compares tile ownership. An ownership-only restore updates the links in one undoable edit and preserves the inspected task and analysis. All columns use the workspace budget and rates remain workspace settings. Restoring checks every tiling, every step declaration (`checkSteps`) and the task against the compiled graph, and any one that does not fit refuses the whole link, as an invalid tile or offset does. Kept plans are then evaluated again (`restoredKeptPlans`) before anything is installed: alongside the inspected task in one compile-Worker restore transaction, or in place without a Worker. The graph is published only after these measurements succeed, so inspector query retries cannot cancel restoration. A build started in the meantime wins by compile epoch, and the restore installs nothing.
- **View:** per-tensor project/slice/unfold settings, the canvas grid tile and its tiles per named size, gesture snapping, the shape reading, the graph's px-per-element scale, metric options, graph focus, panel layout, node offsets, whether operation nodes answer a drag, and the transient family replay. `axisMode` chooses whether a compact card states semantic labels or numeric extents; `ShapeReading`, at the end of the canvas bar, offers both as **names** and **sizes** wherever they differ. `view/tensor/shape-label.ts` owns the label fallback - axis name, then verified symbolic extent, then number - while the tensor details keep all three readings separate (`emb`, `H*D`, and `512`), dropping any that a less symbolic reading below it already states, so the surviving row is named after what it actually is. A new workspace opens on labels; a shared link restores the reading and node offsets it was written against rather than being reinterpreted by a later default. Offsets are keyed by scene node key (`t:<tensor>`, `n:<node>`), so cards and operations move on the same terms and a link written before operations could move reads its bare tensor ids as `t:` keys. Whether operations answer a drag at all is a remembered workspace preference like the theme, not part of a link: what a link reproduces is the arrangement, not the state of someone else's canvas. Cards reserve the widest reading during base layout, so changing the mode cannot create overlap or move the graph. Selection edits, committed node moves, and resetting every node to generated placement share one chronological workspace history. The family replay is deliberately not an edit: it overlays the plan, holds its last run until cleared, then fades to reveal the plan unchanged.

Applying DSL recompiles the entire source into a new resolved graph. In a browser, parsing, lowering, resolution, graph-scale measurement, and immutable Dagre placement are one compile-Worker job. The result is structured-cloneable graph data plus its base layout: a resolved graph is plain data, with lookups such as `shapesOf` and `nodeById` as free functions over it, so the main realm adopts it as it arrives and commits the artifact atomically. Compilation and family/reuse analysis occupy separate latest-wins Worker lanes: a long query cannot queue in front of a build, and starting replacement work terminates the superseded Worker rather than merely ignoring its eventual answer. A build is adopted only when the store installs it (`adoptCompiledGraph`): that retires the layout, query and sweep lanes and registers the graph in a fresh query Worker before subsequent analyses are posted. A build the store discards - the draft was edited while it ran, or a restore no longer matches the workspace - touches no lane, so it cannot cancel work on the graph still shown. Requests carry monotonically increasing identities, and the store also keeps a compile epoch, so an older response cannot replace a newer edit. The synchronous action remains as a headless/test fallback when `Worker` is unavailable. Changing a selection runs one bidirectional query per part, which serves both the per-part attribution and, merged, the aggregate the panels read. Past the per-part cap attribution is dropped and the queries are grouped by tensor instead, bounding the cost by the number of tensors drawn on rather than the number of tiles; the grouped result can only be equal or coarser, never tighter and never an under-approximation.

Actions defined against one tensor's axes - arrow-key moves, hidden-axis sliders, the axis legend - follow the active analysis group. A focused tile narrows the action within that group; when an action requires one concrete tile and none is focused, the most recently drawn enabled tile in the group is the anchor. Those that *edit* the selection - the arrow moves, the removal key, and the include/exclude key - additionally require the inspector to be on Dependencies, the view whose list shows which tile they act on. Removal asks for more than the others: it acts only on a *focused* tile, hovered or pinned, never on the anchor fallback, because Escape drops the focus precisely to say the reader is done pointing at it and a destructive key must not outlive that; view toggles stay global, because the canvas shows what they did. Dependencies and Plan are an ordinary button group, not ARIA tabs: every button is a tab stop, Enter and Space activate them, and none claims the arrow navigation that a tab pattern would require. That choice preserves arrow keys for moving the tile even after the view switch has been clicked. The switch is `ViewModeBar`, on the canvas rather than in the inspector: the two views give one gesture two meanings, so it sits where the gesture is made, stays when the inspector collapses, and carries `canvasHint` (`view/workspace.ts`), one line on what a press does in the current view and tool. `P` switches views. An axis index means different things on tensors of different rank, so there is no single axis such an action could apply everywhere.

Expanding a composite node first resolves shape context, so composites fed by inferred intermediate tensors have their true rank available. The tensors it generates take names free in the DSL's one namespace - apart from every tensor, size parameter and shape definition - since the rewrite is printed and compiled again. The rewrite is serialized back to primitive DSL and compiled through the same Worker boundary, keeping the displayed source, share links, unresolved graph, and resolved graph synchronized. Selection state that could no longer be valid is cleared. Its undo entry retains the previous resolved graph, its base layout, and its Worker graph id, so undo restores them directly instead of recompiling and laying out on the UI thread, and registers that graph with the query Worker again.

### Main components

Replay frames paint over the plan without rerunning any query. Display
subtraction is cached by geometry and limited to 2,048 box pairs and 256
fragments; exceeding either budget keeps the full reach visible with an
approximation mark. The plan's figures are unaffected by this rendering
fallback.

Playback is a sweep of about ten seconds, each frame between 32 and 220 ms, so past some three
hundred frames a family plays longer rather than coarser; one task is studied by pausing and
stepping, not at playback pace. Deeper than 1 a frame is a path whose producer tiles and operand
blocks the eye follows from one step to the next, so its floor is 100 ms (`replayFrameMs`) and a
long walk takes longer instead: 576 steps play in about a minute. The tiles walked before the active frame are drawn as a trail, each once, less
the active frame's (`trailOf`): several steps share one family task, and stacking their fills made
brightness count steps. The active step's tiles are drawn at full strength. Reach the inspected
task does not share is outlined in the hue as well as filled, and an outline too thin to stroke
fills its rectangle in the border's ink, so a level-2 read one row tall stays visible. What the
transport says and how the trail fades are in `UI_CONTRACTS.md` (L11).

A slice card follows the replay: `followedSliders` (`view/tensor/replay-slice.ts`) gives the slice
that shows the active run on the card, and `TensorCard` draws, labels and hit-tests that one. It is
derived from the replay and its position and never written to `viewCfgs`, so autosave, links and
undo do not see it and the reader's slice is back when the replay clears. The run's subject on a
card is the tiles it walks there, else what it reads or computes. The reader's index is kept on
each axis the run covers, the slice comes from one box of the region, and the first such slice is
shown when several qualify; a run spanning several slices therefore shows one of them, as any slice
card does. A card the active run misses stays where the walk last touched it. `setViewCfg` with new
slider positions on a following card takes it over: the replay pauses and the card is listed in
`ReplayPlayback.released` until the replay moves to another run. Projected and unfolded cards
already show every hidden index and are not moved, nor is the card under the reuse lens, which the
replay does not draw over. A deal outlives later repaints of its card, since a replay frame is
shorter than a deal; only the next deal, leaving slice mode or culling cancels it.

**this slice**, beside the replay depth and on the transport (`State.replaySliceOnly`, a transient
setting), keeps a replay to the
slice the family's card shows. `sliceReplay` filters the frames to those whose tiles meet the slice,
and the playback holds the result as `replay` with the full one in `whole`, so the trail and
position count only the runs walked. Steps keep the pace of the full replay, so one slice plays in
its share of that time, spread over at least a second where the 220 ms bound allows. No frame is recomputed, and what a frame reaches or shares is
unchanged. The family's card then leads: it is not turned, and moving its sliders narrows the replay
to the new slice (`usePlanReplay`), while operand cards still follow the run. Turning it on stores
the slice on screen as the family card's own. `sliceChoice` says where it applies: that card is
sliced over a hidden axis longer than 1 and the replay covers the family rather than one task. In
the panel it stays visible but disabled while the card shows every slice, with the reason.

- `App.tsx` composes the identity header, source panel, graph, and tile inspector. URL state crosses one asynchronous transactional store boundary: the DSL is compiled in the compile Worker and every selected part is validated before any source, graph, settings, or selection state is committed. Failure falls back to a built-in example without exposing a half-restored graph.
- `WorkspaceHeader.tsx` contains product identity, description, the shortcut-sheet entry point, and the global theme control.
- `SidePanel.tsx` owns the DSL draft, share action, examples, and operation list. The sample menu sits above the editor it fills and lists every example under its `group` (`exampleGroups`), in full, so no row is cut by the menu's edge; only a panel too short for the list scrolls it, faded at the cut edge. Experiments drop their "Experiment:" prefix under the heading that states it (`listedName`); the trigger shows the full name. An example with an `experiment` is built through the workspace restore path (`experimentWorkspace`): its exact source opens the Plan view with its tiles, task and kept tilings, evaluated as a shared link's are; `tests/state/experiments.test.ts` pins the figures its comments quote. Every other example opens on Dependencies, where its starter tile is drawn, whichever view was showing; the reader's own source keeps the view it was built from. A restored link or file sets the view either way, so a workspace saved on Dependencies never opens on Plan. Draft and last-built source are separate: graph-code edits retain a dimmed, inert snapshot; parameter-only edits keep the last successful graph interactive while resized source builds. `sameParameterizedSource` determines this distinction and caches the latest comparison. Inactive snapshots retain pan, zoom, and fit, but block node movement, selection, inspection, and workspace edits; menus close and live gestures cancel. Reverting the draft restores interaction. The native textarea has a synchronized, pointer-transparent syntax layer and accessible build status and diagnostics. `ParamControls` and editor hints use resolved `shapeParameters`, showing only parameters used by the built graph. Boxes belong to that build: graph-code changes hide them, and typing in the editor does not change their displayed values. Parameter edits rewrite only the named number through `view/params.ts`; stepper granularity is chosen at the start of a stepping run and held until that run ends. A size-only rebuild identified by `sameStructure` clamps card views with `carriedViewCfg` and preserves arrangement through `placementCarry`/`carriedOffsets`: node centres and viewport stay fixed, with collision correction only for nodes that grew. Selection, plan, and undo history reset because their coordinates belong to the old shapes. Rebuilding identical text is a fresh reload.
- `GraphView.tsx` consumes the Worker's base layout and renders the scene and its highlighting. `useGraphViewport.ts` owns the transform, `useGraphGestures.ts` the node gestures, and `usePlacementCarry.ts` what stays in place when a new placement arrives; layout, viewport, and routing arithmetic remains in `view/graph/`. Background surfaces pan, while nodes, the view switch and HUD controls retain their own gestures. Fit and the zoom-out floor keep the scene between the view bar at the top and the HUD at the bottom, measured as laid out, so neither covers a card's title. All gestures require a primary press (`components/pointer.ts`); secondary presses open context menus. The canvas has two tools, chosen in `ViewModeBar`: `tiles`, the default, edits the analysis by drawing on the tensors, and `arrange` edits the graph's organization by selecting, marking and moving its nodes and through their menus. A press that selects or marks a node on the canvas under `tiles`, or opens its menu, therefore chooses `arrange` (`arrangeNodes`), while a Ctrl/Cmd-drag only borrows it; a tensor's menu opens where a press does not draw on it (`opensTensorMenu`): under `arrange`, and in the Plan view, which has no `arrange` and changes no remembered tool. The Operations list selects and marks without choosing a tool. `pressGesture` (`view/canvas-gestures.ts`) is the one table of what a press means, from its target, the tool, the view and the keys held. The keys that edit tiles ask `editsTiles` for the same reason, and an Operations row clicked under `arrange` selects and frames its operation without placing a tile. A press that opens a context menu lets go of nothing (`isChoosingPress`). The gesture hooks and the card read the table at the press only, so a key changed before the release does not turn one gesture into another. Under `arrange`, or Ctrl/Cmd for one gesture, node capture handlers start a drag before children receive the press, suppressing previews and popovers. Node borders change colour by state: accent for inspection, grey for movement, warning for blocked motion. One Escape ends one thing, in the order `escapeLevel` (`view/workspace.ts`) gives: the reuse lens, a resize, the marks, Arrange, the plan task, then the selection, which is a tile or an operation with whatever it lit. Gestures, menus, fields and dropped panels end themselves first. Plan has only Tiles: Arrange, reset, node-arrow movement, and the temporary modifier are disabled. The remembered tool returns in Dependencies. The world permits negative positions; reset layout is undoable and separate from viewport controls. Focused movable nodes own arrows and use the drag collision sweep, with one undo entry per press, and ignore them, Enter and Space while anything is dragged (`dragging`), as the global keys do; global tile movement stands down over `[data-node-move]`. Connector SVGs put dim context behind plates and ordinary/hot links above them, including during dragging.
- The Operations disclosure starts closed so the editor can lead. Its list stays mounted and carries a persistent `selectedOp`, distinct from the one-shot `focusNode` glide request. It is set from either end - a row click, or any selection edit, via `operationForTensor` (a tensor's producer, else its single consumer, else nothing) - and cleared by Escape, a press outside the graph, or a click on empty canvas. Panning, zooming and fit keep it, so a selected operation survives the reader moving the view to look around it. The outside-press listener leaves the canvas background and its controls to `GraphView`, which clears only when a background press is released without travelling further than a click.
- `TensorCard.tsx` renders a tensor's card. `useCardGesture.ts` converts pointer gestures into element-space boxes, and `useCardPaint.ts` paints the canvas. Pure helpers build the paint: `buildLayers` for cones, `buildPlanPaint` for tasks, and `buildReplayPaint` for family replay (§8b). Replay leaves a faint trail only on the family's tensor; elsewhere it shows only the active run's reads/computations, emphasising overlap with the inspected task and outlining needed producer tiles. Upstream levels fade progressively. The plan recedes during playback and returns as the overlay fades; no lattice is added and neither selection nor plan is replaced. A finished replay holds its last run, paused; play/pause (also Space, which `useKeyboard` sends to `usePlanReplay` as `TOGGLE_REPLAY_EVENT`, and which a focused control other than the replay's own keeps), previous/next and a scrubber stop on any run, and **clear** or a change of view, task, or plan retires the trail together over 240 ms. Reduced motion shows the full trail at once, held for stepping by hand. Hover probes compute both directions under `MAX_PREVIEW_NODES`; changing the view filter does not re-query. Per-tensor subscriptions avoid unrelated repainting, movement within one logical cell is ignored, and `useFrameThrottle` coalesces probes to one per frame. Clears use the same throttle so a pending move cannot resurrect a retired preview.
- `Inspector.tsx` leads with the selection and its Backward and Forward Cones (What it needs and What it feeds). A section of up to three tensors shows all rows. A longer one shows two rows up front so a disclosure always reveals at least two more. The remaining rows expand in place so a large graph leaves the axes, cost, dependency notes, sharing and reuse within reach. Totals and canvas paint always cover the entire enabled cone. Each section is one list ordered from the nearest tensor to the farthest (`nearestFirst` in `view/reach.ts`: shortest path, then longest, then name), so what the tile reads or writes directly leads and a tensor reached along paths of 1 and 2 operations follows those reached only in 1; a graph input is told by its badge, not by a sub-heading. The summary is kept short: each dependency note is one line (`DependencyNoteDraft.summary`, written by the operation beside its full text) with the full account behind a disclosure, and operand reuse with more than four reused operands opens on one line - how many operands of how many operations, since one tensor read by three operations is three rows, and the largest count of uses per element - unless a reuse lens is lit from it. A collapsed section always offers to open (`reuseDisclosure`). Each tensor appears once per direction, led by a head line (name, a `graph input` badge when no operation produces it, the `≈` mark, the change mark and a copy action), then segmented attribution, then labelled lines: `slice` or `slices` (one box per line, up to four, then a count of the rest), `size` (bytes, share, and the box count and shared elements when there is more than one box) and `reach` (`1 op`, `3 ops · 1 computing`, `1–2 ops · 2 paths`, worded by `view/reach.ts` with the shortest and longest path spelled out on hover). A section shows only where it can say something: a tile on a graph input gets one line in place of cost, operand reuse and notes, and sharing appears once two tiles can be compared or the cap prevents it. The cost figure summing inputs, intermediates and outputs is a footprint, not a working set. Standing explanations of what a section's figures mean sit behind a "?" in its heading (`useExplanation`), closed by default; what is true only now - a bound, a missing total, a failure - stays in the section. A replay's transport renders on the canvas bar through a portal (`OnCanvas`), so it shows beside the cards while its timers stay with the inspector. Directional headings are also view toggles and paint legends; Forward Cone summarises completed/partial contributions. Operand reuse lists operations by their output tensors, avoiding ambiguous repeated names, and reports reused bytes, largest count of uses per element, and bytes used once. Uniformly single-use operands share one line. A reused row's figures switch the reuse lens (`reuseLens`, `view/reuse-lens.ts`): the operand's card replaces its cone paint with that row's count per element. The shade is scaled to the lens's own largest count, so it shows variation within one result and is not a scale shared between results: a uniform GEMM band grown from 8 uses to 64 keeps its shade. The card's badge and the legend state the counts, and say that results compare by them. The card derives the paint itself (`useLensPaint`) from the same scope rules as the row (`lensRegions`), and draws it from `tallyLevels` - the tally split into disjoint pieces with summed counts - in a dedicated opaque pass, lowest count first, so a projected cell shows the largest count among its hidden indices. It bypasses the layer fills, which composite by alpha and coarsen past a box budget. Past 16,384 pieces nothing is drawn and the legend says so. Inexact counts are hatched. Nothing composites over the counts (`composeCardLayers`): the card's tiles and the gesture in progress keep only outlines and corner marks, and a replay is not drawn on that card. The shaded row stays in the list, with its switch and legend, even when its count falls to one. The lens is cleared by Escape, by leaving its view, and by a graph replacement; a scope change redraws it. Its heading states the active group/focus scope; empty states distinguish graph inputs from operations that read nothing for the selected tile. The panel keeps canvas settings on the HUD and editing in the tile list. With no selection it explains the three relations and offers a starter tile.

- **Dependencies** reports quantities derived from the graph and drawn region: cones, co-access, footprints, FLOPs/bytes, duplicate input demand, operand reuse, and notes. **Plan** reports quantities derived from a declared tiling. Neither assumes an unstated execution: written tensors and recomputed intermediates are explicit plan choices. Drawn-tile sharing belongs to Dependencies; whole-family sharing belongs to Plan, reached through "plan with this tile". The inspector view is store-owned and survives redraws; the switch that sets it is on the canvas (`ViewModeBar`).
- `shortcuts.ts` is the single manifest for key matching and help copy. `useKeyboard.ts` dispatches global bindings, local owners such as the source editor match against the same manifest, and `ShortcutsDialog.tsx` renders its grouped inventory. The shortcut sheet traps focus, makes the workspace inert, restores the control that opened it, and suspends every global binding except Escape while open.
- `useFocusPolicy.ts` preserves keyboard ownership after gestures that prevent the browser's normal focus change. Pressing outside the focused element releases it; pointer-used buttons, sliders, and separators release focus at the end of the press, while Tab-reached controls retain focus and a visible ring. Text fields, menus, list boxes, and dialogs retain their own focus behaviour. Programmatic restoration follows the same policy: menus and the example picker refocus triggers for keyboard use, and panel collapse moves focus only if it was inside that panel.
- `inspector-analysis.ts` derives the inspector's scoped metrics, notes, rows, selection seeds, and contribution report with independent memoization. It re-merges the cached per-tile propagation using only enabled tiles, so a visibility toggle synchronizes every readout without rerunning the executor. After an edit of a tile the readout covers (`readoutCovers`), it derives the earlier readout too, for the changes the rows, the cost and operand reuse show (§8, What an edit changed). Contribution classification can launch many checked backward probes, so it runs only while downstream rows are visible; note findings are collected once and shared by the row flags and notes section.
- The Plan panel (`PlanPanel.tsx`, composing the section files listed in §2) presents tiled tensors and family work, whole-plan `Work`, the inspected task's FLOPs, reads/producers, computed intermediates, operand reuse, and family demand (§8b–8c). It is available without a drawn tile. **fuse** beside a tiled intermediate fuses it into consumers, and reads **stop writing** on a graph output; **materialize** beside a computed intermediate writes it back to memory. **keep** adds comparison columns, oldest first and current last; up to two kept plans can be restored or dropped. Under each kept plan, `describePlanChange` states tiling and step-setting changes (`describeStepChange`) and exact logical read, write and recomputed FLOP differences when output coverage agrees. A single added or removed materialization accounts for the entire write delta because every tiled tensor is written once. Plan totals retain recomputed FLOPs by family and by intermediate within each family. During evaluation, `flopsOver` can return the cost of each tensor alongside the aggregate. For each intermediate the evaluator subtracts its cost over the canonical union from the sum over tasks. This preserves region-dependent costs and avoids tracing every task again in the inspector. These figures exclude repetition across families, so their sum can fall short of the plan total. In the plan with more recomputation, `core/plan/repetition.ts` considers only families whose own recomputation increased by an exact amount. It compares each such family's first task with its neighbour along every axis. A candidate intermediate must itself have an exact increase within that family. This prevents a large unchanged overlap from obscuring a smaller increase in another intermediate feeding the same output. Among qualifying overlaps it selects the one worth the most FLOPs and shows its largest box. The same overlaps are found in the other plan, and one that both plans have is left out however large it is: a slice qualifies when nothing in the other plan's overlaps repeats that tensor, or when the same family did and is now cut finer along the pair's axis and no coarser along the others it repeated on. With no such slice the change is stated without an example. Which axis repeats work depends on the operand the intermediate is read as, so the neighbour in listing order is not enough. When the current plan is the one repeating, the sentence also gives the tile extent that puts both tasks in one, on the axis as the tile fields name it (`planAxisNames`). This is an example only. Absence proves nothing, and the example does not assign the whole difference to one operation. The largest step and accumulator of every compared plan (`planPayload`, the maximum of `familyPayload` over its tensors, or unmeasured when any of them is, which the cell says in words; a dash is a plan with no steps) are rows of the comparison with their budget verdicts, and `describePayloadChange` says how they move between exact figures, since a plan that stops recomputing by widening its tiles pays for it there. Budget edits repeat neither measurement nor search. The panel reads task, reads, tiling and budget, comparison; what follows (steps, computed, upstream, reuse, family, sweep) is closed under headings that carry a short answer (`Fold.tsx`). A closed sweep's heading is `sweepHeading`, which tells nothing measured from nothing fitting and marks a search a limit cut short; a closed reuse section keeps the lit row, which is the lens's legend and switch. Closed contents stay mounted, since the step painter and the replay transport live in them, and the replay button, depth and slices stay visible above the family's closed figures. Hardware rates sit in a disclosure that survives reevaluation. Percentage differences use `ratioFigure` and are approximate when either value is bounded. A "not written" row exposes omitted graph outputs across every compared plan. Reads are grouped by tensor in operand order (`readOrder`: the task's own slots, then fused reads nearest first), graph inputs badged, with computing-output labels distinguishing repeated operation kinds. Following a producer (`followPlanTask`) keeps `planTrail`, read through `activePlanTrail` only while its `to` is the inspected task object itself - identity, not equal coordinates - so any other way of reaching a task, even the same one, retires it for good, while an undo restores the object and the trail with it; the trail renders as crumbs and Alt+← steps back. **Upstream, to the inputs** is `taskLineage` (`core/plan/replay.ts`): the replay's level walk for one task at the plan's full depth, giving per upstream tensor the nearest level and its producer tasks, input region, or fused region; pointing at a row sets `lineageFocus`, which outlines those tiles on the card, solid where reached through exact demand and dashed where only possible. The walk keeps the exact part of each reach apart from its widened union, so a row merging an exact path with a widened one still names its definite tasks. Producer sets are exact unions of tile-coordinate boxes with separate definite subsets for widened demands; detail rows use arithmetic paging and report the full count. Small sets get individual outlines, large sets tile-aligned range outlines. Interactive inspection uses `TaskSupply`, with producer records materialised a page at a time by `producerPage`. Escape releases the task without removing tilings, and undoing a plan edit brings Plan forward. Plans of at most 256 tasks evaluate automatically; larger ones evaluate on request. Both read `State.planEvaluation` through `usePlanRun`. The dependency matrix appears only when both families have at most 64 tiles. Each row pages only the shown producer's group (`producerReads` in `view/plan-work.ts`), so the task's other producers, however many tiles they have, add nothing to its cost.
- `PlanTileControls.tsx` gives each planned tensor independent tile extents, labeled by author axis names, then unique proven symbolic extents, then positions (`distinctAxisNames` in `view/tensor/shape-label.ts`). Each field applies through `setPlanTile`, preserving plan undo and replay invalidation. `AddPlanTensor` offers only untiled produced tensors, seeds drafts from `proposedPlanTile`, validates the whole declaration and applies it in one edit through `createPlanTile`, which tiles the untiled produced operands as followers, as a first division on the canvas does. Under **Tiled tensors** each row says whether its tile `follows` a consumer or is `fixed`, with **fix** on a follower and **follow** for each tiled tensor it could follow (`followOptions`); untiled intermediates a tiled tensor reads are listed as `fused` with the same **follow** actions. Pressing Enter in a follower's field fixes it at that tile. Untouched fields follow the proposal. Each typed draft overrides one axis until Escape or a change of tensor or graph. Scalar tensors require no axis fields. `StudiedTile` puts the same fields on the canvas in place of `GridControls`, for the inspected task's tensor or, before one is inspected, the graph's result.
- `PlanBudgetRates.tsx` holds what the engineer states for the Plan view: the budget and the rates (§8b). `PlanBudget` is the budget line above the tiled tensors: two byte counts typed through `DraftField` (`parseBytes` in `view/plan-steps.ts` reads `99 KB`, `1.5 MB` or a count, in the binary units `formatBytes` prints). Editable counts use compact units only when they round-trip exactly; otherwise they show the full byte count, so Enter and blur cannot change a stated limit through display rounding. `PlanSteps.tsx` holds what the panel shows of steps. `TensorSteps` sits under each tiled tensor's row: one chunk field per reduced axis, named as the source named it (`reducedAxisNames`: an operand's axis name, then the symbol sizing it, then the loop label; a single unnamed axis shows no name), the steps per task, and the family's largest step and accumulator (`familyPayload`) each with a `within` or `over` mark against the budget. The mark is a word with a border, so it reads without colour, and is given only where the figure can establish it (`budgetVerdict`): an upper bound under the limit is within, and over the limit says nothing. Under a step marked `over` a line gives the chunk that brings it within, with a `use` button that declares it as one undoable plan edit (`fitChunks`, §8b, worded by `chunkFitText`), or why none is offered. **Explore alternatives** opens the existing budget search and moves focus to its heading. The user chooses when to start a search. The line states what was measured and nothing else: materializing an intermediate can raise what a step reads, and a smaller tile can leave it unchanged, so neither is suggested. A tensor without steps has no line. The search measures many chunkings where the row's own figure is one, over 100 ms on some examples, so it runs in the task after the row's frame has painted. After the chunk fields a staged tensor has an accumulator dtype select (`accumulatorChoices`: the dtypes of the result's kind of number, in the DSL's spelling; choosing the default removes the declaration) and, with more than one reduced axis, a loop-order field read by shown name or loop label (`parseOrder`; the operation's own order is no declaration). If a preferred axis name collides with another axis's fallback label, all reduced axes use their unique loop labels so the displayed order remains editable. A tensor without steps reads "one step per task" with the reason on hover, an empty family has exact zero payload, and a family too large to measure says how much there is to measure. `TaskStepsSection` follows Reads for the inspected task: step count, accumulator region, dtype and bytes, a step navigator, what the shown step reads per tensor as slices and bytes, the untiled tensors it needs, its FLOPs and payload against the budget, the task's largest step (`taskLargestStep`) with a jump to it, or why it was not measured, and what the epilogue reads once. For multi-step tasks, the following whole-task computed regions and materialize actions are collapsed under “Computed over the whole task”, retaining their disclosure state when the inspected step changes. The step shown is the store's `planStep`, set by `setPlanStep`, which also holds what the step reaches on each tensor; it names the plan and task it was computed for and is ignored once either changes. A staged task with more than one step shows its first step on arrival, and leaving the panel clears it.
- `PlanLaws.tsx` is the "closed forms" disclosure under a staged tensor's steps, closed by default. `planLaws` (`view/plan-laws.ts`) turns `closedFormsOf` into rows of label, expression and the figure at the current plan. The laws of a full tile and chunk are listed with the conditions they hold under, and take the compact FLOP form where it gives the same number here, adding its condition; a tiling with a tile extent past its axis has no full tile, so those rows keep their expressions and show no figure. The tensor's sums over all its tasks need no condition and always have one. Figures are rounded for reading with the exact integer on hover. A tensor the closed forms do not cover states the engine's reason.
- `PlanRates` (in `PlanBudgetRates.tsx`) sits under the whole-plan work: two rate fields typed with decimal prefixes (`parseRate`, `formatRate` in `view/plan-time.ts`: `36 TFLOP/s`, `1.8 TB/s`, `36e12`) and, once one is stated, `planTimeBound` of the current plan's total in words (`timeBoundText`): the bound marked `≥`, each stated term (with a compute rate, also the largest-task term at that rate over the SM count, which a third field states and which defaults to the first preset's, and a sentence naming that assumption and whether the count was stated), times rounded down to three digits since each is a lower bound, a partial bound naming the terms not established and the rates not stated, which term is the larger or that the bound is partial, and a standing sentence that it is a bound under stated assumptions and not a run time. A term whose work figure is an upper bound or unknown reads "not established", and with no established term the line reads "no bound". Kept plans' columns get none.
- `PlanSweep.tsx` is "Plans within the budget", under the plan's totals: two actions (`these tensors`, `every fusion choice`), then for a finished sweep one row per plan - the tiling and chunks in words, with task count, the largest task's FLOPs, recomputed FLOPs, bytes moved, the time bound when a rate is stated, and largest step in aligned columns - and `use`, which installs the row (`installSweepRow`); the row matching the current tiling and effective steps (including accumulator dtype and reduction order, with defaults normalized) says `current`. When none matches, the explanation includes search limits. Rows selected by a capped chunk search are marked because untried chunkings may improve their step count or payload. Under the rows a line says how they are ordered (`sweepOrderNote`): by the time bound under the stated rates, or, with none, by the key, which it says is not an order by speed. Then `sweepSummary` states what was measured and `sweepCaveats` (`view/plan-sweep.ts`) one sentence per limit that left something out, the ones that weaken the rows first.
- In Plan, `buildPlanPaint` draws the inspected tile, its reads, and its computations in solid needs paint, hatched when widened. Only tiled tensors have a lattice. Needed producer tiles use neutral outlines, dashed for possible dependencies; their unfilled portions show what the consumer does not read. The graph highlights every tensor the task reads or computes. `planGesture` divides an untiled produced tensor on its first gesture. Both division and inspection use the element at pointer-down to locate the task, since a reversed drag can start outside the task containing the snapped box's lower corner. The Plan tooltip and outline on produced tensors share `planPointer` so a change of tiling updates both even under a stationary pointer. The reuse lens keeps its element counts. Retiling requires explicit extents or clearing the tiling. Preview and release use `dragSpansTiles` to treat movement within one snapped cell as a click. This preserves the proposed tile size when the final cell is short. A drag that does cross cells is decided per axis: an axis on which it stays in one cell keeps the proposed extent. Plan drags always snap; on unfolded cards they include the hidden-axis spans previewed across panels. A first click uses the proposed tile (`proposedPlanTile`): the tensor's own, else what the tiled tensors downstream read of it, else the display tile on visible axes and one element on the others. It also tiles the produced operands at what one task reads (`inputTiles` in `core/plan/input-tiles.ts`), initially giving one operation per task, and records them as following it (`divided` in `state/plan.ts`; the panel's **tile tensor** form and its **tile** under Reads go through `createPlanTile`, which does the same, so the control used does not change the plan). Retiling a tensor moves its followers along, back through the plan (`retiled`); a follower its new tile gives no plannable tile becomes fixed where it is. Clearing an operand's tiling fuses it. Untiled cards show that proposed cover faintly. The canvas grid seeds a plan but never changes it afterward; arrows step by plan tiles.
- `PanelFrame.tsx` owns side-panel width, the mouse- and keyboard-adjustable drag strip, and collapse-to-rail for both panels. Collapsing unmounts transient panel UI while store-owned drafts and analysis state survive; when focus was inside the panel it moves to the replacement rail or collapse control instead of falling onto the document, and when it was elsewhere - typing in the other panel when `Alt + 1` collapses this one, or nowhere after a click - it is left where it was. At widths up to 1000 px, CSS stacks the source above the canvas alongside the full-height inspector; this keeps editor focus and stored widths/collapse preferences intact. The inspector is capped to leave canvas space, and its separator reads and steps from the rendered width. The source width separator is hidden while stacked. The family replay is the one piece of store state that does not survive it: the timers that advance and retire the overlay live in the inspector, so leaving it behind would freeze the frames on every card with nothing able to clear them.
- `reuse-lens.ts` owns the lens's violet ramp, validated as an ordinal ramp against the card surfaces, and a scale from zero to the largest count. Violet is the one hue with no other meaning on a card.
- `palette.ts` owns the six categorical hues, their recorded CVD/contrast validation, and the canvas surfaces they were validated against. A tile takes a colour slot when it is created (`SelPart.hue`, the lowest slot no tile holds, else the least used) and keeps it while it lives, so removing a tile does not repaint the others; slots travel in share links and workspace files. Two rules live there: identity is never carried by colour alone, and chrome must sit outside the data hues, because hue on a card means *which selection box* and a hot graph edge must not be mistakable for a cone.
- `share.ts` owns link encoding and decoding. Decoding rejects unknown settings, malformed parts, offsets, and plan fields as one transaction; absent legacy fields receive documented defaults. Links without plan fields retain pre-plan behaviour. The store then validates graph-dependent bounds, tensor identities, and tilings before installation.
- Graph rendering has two stages, `base-layout.ts` and `graph-scene.ts`. In the first, the compile Worker combines a resolved graph with the pure card-measurement policy and produces the immutable Dagre base layout. The main realm combines that base with persistent node offsets to produce the cheap live scene and routed connectors. Dagre is a large part of what the page would otherwise load, so nothing the main realm imports statically reaches `base-layout.ts`; a page without `Worker` loads `worker/layout-jobs.ts` when it first needs a placement (`useGraphLayout`). Query results, highlighting, and viewport state cannot invalidate structural placement. `buildBaseGraphLayout` keeps a graph left to right when that fits a fixed reference canvas (810x781, the room at 1440x900) at 75% or more, and otherwise takes top to bottom when it fits at least 15% larger; the real window does not enter, so a graph has one layout. A graph that fits below 50% is laid out folded: `foldTargets` (`folds.ts`) names the tensors that can be left out - a computed tensor read only by a view, a product before a bias and the bias, a swap of the last two axes read only by a contraction - and the operation each is drawn inside, whose node then stands for several calls (`PlacedGraphNode.calls`). Folding belongs to the picture: nothing in `core`, the plan or the inspector reads it. Direction and folded tensors form one `Arrangement`, chosen once per build and held in the store: a later placement of the same graph is given it, and so is a size-only rebuild. The canvas subtracts what has to be seen (`hiddenTensors`: a tensor with a tile, one the plan tiles, and in the Plan view what the task or replay reaches), so the reader's choice returns when that ends. Folding or showing tensors keeps the generated placement and leaves the offsets of moved cards as they are, so folding again restores the picture; the part of the offsets that holds nodes where one layout had them (`placementOffsets`: after a size, card or group change, or **tidy**) is dropped, since it means nothing on another. **Reset** clears both and is offered when either has an entry (`layoutDisplaced`), since a card moved back over a placement has none in `nodeOffsets`. The two parts are kept apart as a difference, so a drag needs to know of neither, and what the reader moved outlives every placement; tidying takes back only what it closes of a move (`keptMoves`), and picks the side of a band that stays (`tidiedOffsets`) so that it takes back as much as it can: a card moved out to the left comes back, rather than every other node following it, and two sides moved apart both come back; a move of a node that is not beside the band does not decide it (`placesBetween`). Links and files carry the split as `held` beside `pos`; one written without it opens with every displacement as the reader's. `heldOffset` keeps a view the reader has set around the node nearest its middle. Offsets are measured from one arrangement, so links and workspace files carry it as `flow` and `fold`; one with moved cards and no `flow` opens left to right and unfolded, as every graph was when it was written. Links are rebuilt from ordered operation operands rather than Dagre's endpoint-keyed edge set, so repeated operands such as `matmul(X, X)` remain distinct.
- `graph-geometry.ts` contains the lower-level pure geometry for collision-safe motion and connector curves; large pointer jumps cannot tunnel through another node, but there is no artificial world wall. A neighbour a node already overlaps neither stops nor vetoes its motion, so a move can end an overlap but never start one. A relayout of the same graph - a card's footprint changing - carries the drawn placement across with `carriedOffsets`, as a size-only run does, so a grown card is nudged clear instead of laid over its neighbour. Where groups are framed, `carriedAroundFrames` does it: a grown card is cleared of frames too, and a frame whose members grew moves with all of them. Connectors sharing a pair fan their anchors and stagger their flow marks to remain readable. A connector ends on a card's grid, not its box (`anchorRect`): `cardSize` returns the grid's rect inside the card (`port`), centred under the header on the bottom edge, and it travels with the node through layout and resized-card sizes. The box is as wide as the header label and as tall as the header rows, so ending there left a vector's connectors short of its grid. In a top-to-bottom layout a node wholly below another is entered from above, however far to the side it is. `.tensor-card` is a column filling its slot with the grid at the bottom, so the drawn card matches that rect. Collision and placement still use the whole box.
- `useDragGuard.ts` suppresses text selection for the duration of any drag. It is a hook rather than part of `setDragging` so that store actions stay free of DOM access and remain testable headlessly.

Fit may go below the manual legibility floor to show the whole scene. It centres both axes with at least 20 screen pixels of margin. `lowZoomBound` uses the lower of the legibility floor and fitted scale, independent of the current gesture, so manual zoom can return to the fitted overview but cannot go farther out.

The left panel's width defines the canvas origin. A `useLayoutEffect` compensates its delta in the same commit, before paint, keeping the world stationary when that panel changes. `ResizeObserver` handles window-driven refits of an untouched overview; panel changes do not refit. Measuring the origin correction there would happen after paint and visibly shift the graph for a frame.

Selecting an operation row frames the operator with the cards it reads and writes (`operandFrame`, fitted by `fittedTransform`), not the tensor it writes alone: the row names the operation, while the starter tile it also sets, except under `arrange`, still lands on the first output because that is where a cone begins. A graph fitted whole is an overview, too small to read at layer size, so the HUD's `focus` button and `O` frame the selected operation the same way, or, with none selected, the one computing what the inspector describes (`focusOperation`): the inspected task under Plan, the active tile group under Dependencies; `fit` keeps the whole graph. `focusNode` therefore carries a node kind, and an operation request may ask for that frame (`frame: "operands"`) rather than a centre at the current scale. It is a one-shot request the viewport clears once it has acted, so asking twice acts twice. The viewport slides (and, for a frame, zooms) to the target over `GLIDE_MS` with an ease-out rather than jumping, because a view that changes without showing the movement leaves the reader to work out what moved and which way. Any deliberate gesture - wheel, zoom button, pan, or fit - cancels an animation still in flight, and a reduced-motion preference skips it. Hover coordinate tooltips counter-scale to their normal screen size.

The Operations sidebar uses modifier-click (Ctrl/Cmd to toggle a row, Shift to mark every operation on a path between the anchor and the clicked one (`operationsBetween`, one search from each whole unit); the first Ctrl/Cmd-click after a plain click also takes in the plain-clicked row, as in file managers) to mark operations and a context menu to group them. The marks live in the store (`operationMarks`, `view/operation-marks.ts`) so the canvas shows the same ones; they are transient, not an undo step and not saved. A group header's name takes the same modifier-clicks for all its members and shows whether all or some of them are marked. Escape clears the marks before the probe or the selected group, and a press outside the list and the canvas leaves them. Marks made elsewhere scroll the panel to the newest one's row, or its folded group's header. The menu is shared with the canvas (`useOperationGroupMenu`), where the card of a tensor drawn with the marks checks them only while its own menu is open; **Group** and **Rename group** open the name for editing on the surface the menu was chosen from (`renamingGroup`). A new group needs two or more ungrouped operations connected through tensors among themselves, with no other operation on a path between two of them, and that the canvas does not draw as one node: the folds it draws (`drawnFolds`, recorded with each layout) can join a whole selection into one fold node, which a group would only frame; the menu keeps **Group** disabled and its refusal popup states which requirement failed, naming any operations that lie between. The rule depends on the graph and not on list position, because the topological order interleaves independent branches (the Q, K and V projections of attention), so a stage is rarely a run of consecutive rows. The list is therefore ordered by `operationListOrder`: topological over units, each group one unit placed by its earliest member, which keeps every group in one block; a new group that would make two groups feed each other has no such order and is refused. Groups have one level and disjoint members, so each operation has exactly one row. **Group** creates the group at once as "Group N" with its name in place for editing. A group holds its member operation IDs, name and disclosure as workspace metadata. Creating, renaming, ungrouping and disclosure share workspace undo and restore only the groups, preserving the active probe and plan; disclosure is an undo step because it changes the canvas. A group edit changes only the group there (canvas_grouping.md, "Folding and unfolding in place"): the action records it (`groupPlacement`), and when its layout arrives `usePlacementCarry` places it from what was drawn before (`placeGroupEdit` in `view/graph/disclosure-placement.ts`) - grouping frames the members where they are, folding centres the group's node on its frame, unfolding and ungrouping a folded group open the members centred on the node with the nodes in the way pushed along the layout direction, ungrouping an unfolded group moves nothing - and the view is kept. Folding so leaves the frame's room free; **tidy** (`tidiedOffsets` in `view/graph/tidy.ts`, `tidyNodeLayout`; `closedBands` alone says whether it is offered, as the offsets take much longer to work out) closes every band along the layout direction that no node or frame reaches into and that is wider than a generated layout leaves (one and a half rank gaps, beside a frame), down to the gap between ranks (`RANK_GAP`), by moving all that lies past the band back together, so order, alignment and clearance are kept. The change is shown over 250 ms, ease-out, and at once under reduced motion (`useArrangeTween`, `view/graph/arrange-tween.ts`): the store holds the final offsets and the scene is built from interpolated ones meanwhile, so connectors and frames follow; appearing members come out of the node's centre and fade in, and a folding frame shrinks onto the node, which scales down from the frame's size. Gestures, the viewport and placement read the placed scene, and a press on the canvas ends the animation. Undo restores the offsets from before the edit with the groups, so the earlier picture returns exactly. Folding or unfolding from the canvas menu hands focus to the group's other handle once it is drawn (`canvasGroupFocus`): the folded node after folding, the frame's label after unfolding; ungrouping hands it to the node whose `data-unit` holds the group's first operation. Share links, and so autosave and workspace files, carry the groups; on restore, a group that no longer fits the compiled graph is left out with the same notice rather than refusing the workspace. An edit of the source, and substituting an operation with its primitive subgraph, keep every group that still fits, because the other operations keep their IDs; a workspace notice names any group removed. Running an example's own source starts without groups unless the graph has the same structure as before, since node IDs such as `einsum_Kp` recur across unrelated examples. One disclosure state serves the list and the canvas. A collapsed group is drawn as one node (`collapse.ts`, `layoutAlong`), named for the group with its operation count, and its id `group:<key>` never equals an operation's, so offsets and focus requests for it and its first member stay apart. It hides the tensors produced inside and read only inside, and a single-use bias whose product is inside, under the fold rule; graph inputs and parameters, tensors read outside and graph outputs stay drawn, with one link each into or out of the node and none back into it. The node stands for a stage, not an operation, so an outside tensor that its members read several times, or as several operands, still has one link; operand multiplicity is shown once the group is expanded. Folds that a group's boundary cuts, or that lie inside a collapsed group, are left out of the fold control's counts; the fold preference keeps them, and they return when the group is expanded or removed. Folds stop at group boundaries (`foldsWithinGroups`), collapsed or not, since a fold across one would draw an operation inside a group it is not a member of. A collapsed group is the reader's choice and a black box: unlike a fold, it is never expanded because a tile, a cone or the plan needs a tensor inside it. Its node says what it hides instead: it is lit like a card the answer passes through, it counts the hidden tensors that hold a tile, lie in a cone, carry an entangled region, or that the plan task reads, computes or writes, and its tooltip names each with its role and also lists hidden tensors the plan tiles, which are configured rather than active and so are not counted; backward and forward apart, and `≈` with a dashed border marks a hidden over-approximated region, in the Plan view too since the group does not reveal what the plan reaches. The layout records each group node's hidden tensors (`PlacedGraphNode.hidden`), so the canvas reads them rather than recomputing them per render. Renaming a collapsed group changes its node's width only, so the placement is carried as for any change of size and no other card moves. A moved group node keeps its offset under its own key; restoring drops one whose group is gone. Every figure, list and tile is the same collapsed and expanded. A group is a selection of its own (`selectedGroup`), never set together with `selectedOp`: its last operation in list order is not what it stands for. Clicking the node or the header's name selects it; the header's arrow and the group menu's **Fold on canvas** / **Unfold on canvas** expand or collapse it (the interface says fold and unfold, the verb of the canvas's own folds, which Milestone 2 makes groups too; `collapsed` is the field's name), and no double-click does, since a hidden gesture is no way to find an action; a node or header holding the selected operation says so apart from being selected; `O` and the focus button frame a selected group, collapsed as its node and expanded as its members and their tensors (a `group` focus request); zoomed out, the label keeps `≈`, then the active count, then the name, then the operation count; a group created at the first operation of an ungrouped one does not take over that one's moved position; Escape, a press elsewhere and a click on empty canvas clear it. A collapsed node is an operation node with a stacked outline: `operationNodeProps` in `GraphView.tsx` gives both kinds their placement, state, names and handlers, and `view/graph/node-state.ts` names the states for them and for the frames, which the stylesheet draws on the border alone (`--node-ring`, with the stack in `--node-stack`). A focus request for an operation or a hidden tensor inside a collapsed group frames the group's node. When the selected operation or group changes, the list scrolls the side panel, not the page, to its row, or to the header of the collapsed group holding it, which stays collapsed.

On the canvas a node marks what it stands for (`nodeUnit` in `view/graph/marking.ts`): an operation, a fold node's calls or a folded group's members. A plain click seeds the next Ctrl/Cmd-click with that whole unit, so a fold node seeds all of its calls, as a Ctrl/Cmd-click on it would mark them; the seed (`OperationMarks.seed`) holds only while the probe is one of its operations (`liveSeed`), and the anchor that click set goes with it, so a dismissed probe starts no Shift range. The anchor is a unit too, so successive Shift-clicks after a fold node's click all range from the whole fold. An anchor that marking set survives Escape, which drops only the marks; and a click on empty canvas drops the marks with their anchor and seed (`clearOperationMarks(true)`), while Escape drops the marks alone. A range from the canvas takes whole drawn nodes (`drawnUnits`): a fold node can hold an operation that is on no path between the two, such as a transpose drawn inside its matmul, and leaving it out would keep the marks from forming a group. The list, which has a row for each of those operations, takes only the ones between. Right-click opens the group menu on the marks when the node is fully marked, or is a fold node marked in part from the list, else on the node's own unit, and never marks: one operation cannot form a group, so marking it would show a selection nothing acts on. A move is a set of scene keys moved rigidly (`useGraphGestures`): the node alone; the marked set when the pressed operation node is fully marked or the pressed tensor is one the marks' preview would fold (`markedSetKeys`: every fully marked node and those tensors), whose menu offers the marks' actions above its card's own (`withMarksMenu`); or, from a frame's label, everything the frame holds (key `frame:<group key>`). Pointer drags and arrow nudges both go through `constrainSetMotion` with the layout's frames, one axis after the other so a diagonal move slides along a frame, and a move that would put a node inside a frame it does not belong to, or grow a frame over one, stops at the edge. Frames are checked along the way, at a spacing under half the thinnest node, so how far one pointer event asks to go cannot carry a node across a frame. A frame's empty area takes no pointer, so it is background under either tool. A gesture is chosen at the press: movement, release and cancel go to the drag, which takes only its own pointer, so a modifier changed mid-drag cannot keep it from ending. `keepFramesClean` still draws back nodes whose offsets were carried from another arrangement, with the members of the frame involved; a move starts from where each node is drawn and stores that offset for every such node too, in the same undo step, so the stored offsets become the drawn ones and a stale offset cannot draw the moved nodes back. A layout that arrives during a drag cancels it, since the move was checked against the previous one. One release, or one nudge, is one undo step (`commitNodeMoves`), written each frame in one store update (`setNodeOffsets`). The caller of a nudge says what it selects, since only it knows whether the node is an operation, a fold or a group. Shift-drag from empty canvas draws a rectangle in world px (`useMarkingRectangle`) and on release marks the operations of the nodes it touches (`operationsTouched`), replacing the marks or adding with Ctrl/Cmd; Escape cancels it before any other Escape handler runs, and a new layout or graph arriving while it is drawn cancels it, as it does a drag. The drawn arrangement leaves out the folds a folded group hides (`drawnFoldsOf`), which change nothing drawn, so a hidden tensor becoming needed does not make an identical picture a new layout (`sameDrawing`); the stored fold preference keeps them for unfolding. The canvas and the Operations list read one lit-tensor set (`useLitTensors`): the cones asked for, or in the Plan view the inspected task's tensors and what a replay reaches.

Below 75% zoom, compact headers hide role and enlarge the name, with the shape on a second line where both fit. `overviewLabels` tries the two lines first, measured with the longer reading of the shape so that switching readings moves nothing. They may be wider than the card, and take the place of the line naming the hidden axes once that is under 5 screen pixels. `≈` follows the name, and a reuse lens's count replaces the shape. Failing that, it checks a 10px name against neighboring node footprints and previously placed names before allowing it to borrow space above its own header. Width is bounded by the projected card and 180 screen pixels, except that a name whose shape found no room takes its full width up to 180 pixels where that is free, so that suffixes such as `_1` and `_2` stay readable; long names ellipsize, with the full name and shape details still available on the name. If that space is occupied, the ordinary smaller name remains. This pass changes presentation only: zoom never reruns Dagre or changes the canvas position.

Operation labels use the same placement pass, trying the node, the gap above, then below; no label is drawn if all three are occupied. Tensor names take priority. The solver is memoized on `paintScale(tf.k)`, avoiding work on every wheel event. Counter-scaling stops at `LABEL_FLOOR_SCALE` (20%), below which labels shrink with the graph; text below `MIN_LEGIBLE_PX` is omitted. Operand labels (`arg0`, `arg1`) remain in world coordinates and follow the same legibility floor. Hover readouts and name popovers use the floored counter-scale too.

### Tensor rendering and tiling

Tensor cards use a row-major projection by default:

- the last tensor axis is horizontal;
- the second-last axis is vertical;
- higher axes can be projected, sliced, or unfolded;
- rank-zero and rank-one tensors use corresponding reduced layouts.

`ViewCfg.axes` chooses the drawn plane through `cardViewMenu`: right-click the card, or use Menu/Shift+F10 on its focused name. Rows and columns must be distinct; assigning an axis already in the other role swaps them (`axesWith`). The default pair is stored as absent, and a remapped card labels its pair. This changes presentation only: stored element-space selections and graph semantics remain unchanged. `setViewAxes` derives the tensor's anchor tile (`viewAnchorIndex`: its focused tile, else its last drawn tile) and reveals its newly hidden positions.

The menu also selects how hidden axes are read:

- **Project:** each cell represents the union over hidden axes. Their coverage is accumulated before layer compositing, since disjoint N-D regions can overlap in the plane.
- **Slice:** sliders choose one index per hidden axis. Up to five blank deck sheets indicate slices still to come in row-major order. `deal.ts` animates the previous canvas snapshot forward or backward, respects reduced motion, and releases temporary rasters on completion, cancellation, or culling.
- **Unfold:** every hidden index gets a panel. `fold.ts` nests panels in stride order with wider gaps between outer groups: all axes across (`→`), all down (`↓`), or the fastest across and the rest down (`▦`, for at least two hidden axes). Painting and hit-testing share this geometry. Validation rejects more than 256 panels and directions whose minimum panels/gaps exceed the size budget. An unfold that no longer fits after a shape or plane change falls back to slice.

`cardShapeView` extracts footprint-affecting settings for the layout Worker: plane, hidden mode, and presence of projected tile-position controls. Only these rerun placement; position edits and tile extents that retain the same controls do not. The previous layout stays usable while the latest request runs. `cardScaleFor` shrinks remapped or unfolded planes to fit actual rounded panels and gaps. A card's header is its name and its shape, symbolic or numeric, and its footprint is as wide as the longest reading of the shape. Its right-click menu states the rest: the grid it draws (`grid 4×8`, or the plan tile and task count in the Plan view) and its ratio to the graph's scale (`display scale ÷4`, `×1.5`), since a card off that scale has lengths that do not compare with other cards.

**Resize card** in that menu selects Arrange and exposes top-right and bottom-right handles for one tensor. Dragging or using arrows on a focused handle changes `ViewCfg.scale`, preserving canvas proportions, tensor dimensions, gesture tile extents, and analysis. Manual size overrides feed `buildGraphScene` directly, so connectors reroute without Dagre; the opposite corner stays anchored. A resize makes its own room: each frame places every other node again from where the gesture began (`roomForNode`), moving the ones the card covers aside, so neighbours follow the card's size both ways and return as it shrinks back. A card is always drawn at its stored scale. Placement never reserves room for a stored scale, so a later layout can leave a resized card overlapping a neighbour; the card's menu then offers **make room for this size**. Scales are stored to three decimals. Each completed gesture is one undo step covering size and every node it moved. Escape cancels an active resize drag, putting every node back, and the next Escape exits the mode; clicking elsewhere also exits, leaving Arrange selected. Mode is transient, while size travels in autosave, files, and share links. The Plan view retains its fixed-layout policy.

Fixed canvases cannot enter resize mode; a scale stored before a view became fixed is kept for when it can apply again, but the menu does not state it. Live geometry updates size and positions atomically through `setCardGeometry`, and cancellation through `restoreCardGeometry`. The menu's **set display size** opens a validated percentage editor (100% is the automatic fit), committing once on Apply. **Make room for this size**, offered while the card overlaps another node, keeps the chosen card anchored and clears overlapping nodes as one undoable arrangement; its viewport fits the result. Both actions respect the Plan view's fixed-layout policy.

One canvas cell represents one **tile**, not necessarily one element. `src/view/tensor/tiling.ts` gives each axis its display tile (`axisTile`): the canvas grid setting (`gridTile`), an extent in elements, or under auto (`null`, the default) a power of two near a twentieth of the axis. Either is capped at half the axis. It depends on the axis's extent and the setting only. An axis of one length is therefore gridded alike on every card - `seq = 128` takes one tile on Q and on the scores, so a snapped click selects the same rows on both - and no edit elsewhere in the graph re-grids a tensor. Tiles are rectangular where the drawn axes differ in length. Card dimensions remain stable while the grid changes.

The tile is chosen without regard to pixels. An earlier rule coarsened tiles until a cell filled 5 canvas px, which tied every tile to `graphPx` and so to the largest tensor: editing `K` re-gridded tensors without a `K`. Density is now the renderer's concern alone (`latticeStride`), and the card outlines the box a click would take under the pointer, so snapping stays legible when drawn lines thin out.

The grid control reads as the tile it draws: `auto · 16–32`, `1×1`, `64×64` (`gridTileLabel`). A bare count of elements would read as the tile's total, which is what the tile list counts. Auto names the extents it settled on, from the shortest drawn axis to the longest, so the size a click takes is on screen in every setting. An earlier control read as tiles per axis (`≈20 per axis`), which no power-of-two axis matched: they all land on 16. `gridTileStops` offers auto, then the powers of two up to half the longest axis drawn, since a larger one is capped on every axis. A setting past the last stop, chosen on a graph with longer axes, shows as that stop, which tiles the graph identically. One element holds for snapping, hover, starter tiles and keyboard movement even when a large card cannot display every boundary.

A tile can also be chosen for one named size, in the **axes** list beside the slider (`SizeTiles`, `axisTiles` in the store). It holds on every axis whose extent the resolver proved to be that size (`canvasTile` in `view/tensor/axis-grid.ts`), so tiling `M` cuts the rows of `A` and of `A @ B` in the same places. Axes that are only the same length are not joined, and an axis with no proven symbol follows the slider. `namedSizes` groups spellings that `compareDims` proves equal - `H*D`, `D*H`, and an `E` defined as either - under the shortest. The precedence is the tensor's own tile, the size's tile, the slider. A size's tile is taken as typed up to the whole axis; the half-axis cap belongs to the slider. The button counts the chosen sizes, because the slider does not move those axes, and the auto label leaves them out. These tiles name one graph's sizes, so they are kept and dropped with its card views: carried through a change of sizes and an operation's expansion, and dropped when another graph is built.

Links and workspace files write the setting as `grid`, in elements, and omit it for auto; tiles per size are `gridAxes`. A size the graph lacks is left out on restore, since no axis would show it and nothing could clear it. Older ones carry `tile`, a power-of-two shift of the auto tile; `parseWorkspaceLink` reads its lowest value as one element and the rest as auto, because a shift of each axis's own tile has no single extent. Selections, plans and per-tensor tiles are stored as extents and are unaffected.

A tensor's own tile (`ViewCfg.tile`, the axis table's "grid") replaces the display tile on every axis. An extent shorter than a tile clips it rather than pretending the tensor has elements it does not.

`ViewCfg.tile` stores a tensor's own per-axis tile and travels in share links (`view/tensor/tile-spec.ts`). The inspector's `AxisEditor` accepts extents or takes them from a drawn selection through "use as card grid"; the card's menu sets the same extents without a drawn tile (`CardGridDialog`, whose fields step as every tile extent does and are committed together by apply), and both reset it. The dialog fixes empty axes at one, the only valid tile extent for them. The UI calls these extents the card grid, keeping "tile" for the selection and "task" for the plan. These extents replace the visible lattice, snapped gesture spans, arrow steps, starter tile, and first plan division. In slice/project modes a hidden axis takes the tile containing its stored position; projected axes narrower than the tensor get independent numeric tile-position controls, while sliders remain exclusive to slice. `[`/`]` step the first positioned hidden axis. Unfolded gestures snap to tile extents using their panel coordinates.

Setting a tile is a gesture setting, not an undo step or stored-box edit; the axis editor may explicitly refit the inspected selection as one edit. Rows show axis extent, grid extent, selected range, and shortened tails, followed by the full selection. They shade hidden axes without choosing the plane and omit coordinates that would be meaningless off-lattice. `axisTableMenu` holds "use as card grid" and "reset card grid". "plan with this tile" is a button beside the Axes heading (`planWithTile`): it divides the tensor and inspects the task containing the selection in the Plan view.

Menu builders in `view` return actions, choices, and separators (`view/menu.ts`). Actions execute and close; choices apply immediately and stay open for multi-part settings. Inapplicable entries remain disabled and say why in a popup beside the menu, shown when the reader points at, presses or walks to one. `OptionsMenu.tsx` binds handlers by entry id and opens at the pointer, or below the focused owner for Menu/Shift+F10; owners with room also expose a ⋯ button. Body portals use fixed coordinates to avoid panel clipping and graph scaling. The menu owns arrows and contains pointer, key, and context-menu events, preventing React portal bubbling from starting graph gestures. The canvas takes the wheel through a native non-passive listener, since React's is passive and could not stop Ctrl+wheel from zooming the page; body portals are outside it in the DOM.

Shared links preserve per-tensor project/slice/unfold settings, chosen axes, tile extents, and positions; legacy links default to projection. Restoration validates identity, rank, bounds, and unfold limits transactionally, and `restoreWorkspaceAsync` reports a `RestoreOutcome`: restored, cancelled by something newer, or failed with a reason and any compiler diagnostics. At startup a failed link falls back to the saved workspace or an example with a notice; if the link could be decoded, its source and diagnostics go in the editor and the previous save moves to the recovery slot. View changes clear the hover label/preview and discard queued probes for the previous view.

**open** takes a workspace file (`.json`) or a source file (`.tc`), such as one the Python exporter saved, up to 4 MB of UTF-8. A source file holds DSL alone, so `sourceWorkspace` (`state/workspace-document.ts`) turns it into a restore with no parts and `startOnOutput`. The restore transaction selects the output's starting tile after the Worker has compiled and laid out the graph, since the tile depends on the layout; a saved selection, including an empty one, is never replaced. It is the same transactional restore as a link, so a file that fails changes nothing and an edit made while it is read cancels it.

`startingTiles` (`view/tensor/seeds.ts`) offers the output and the tensor computed one step before it, each one tile of the canvas lattice. On a graph that is folded or fits the reference canvas below 75%, the output's tile instead covers at least a quarter of each drawn axis, unless the tensor has its own tile: one lattice tile of a large output is too small to see at the fitted scale, and so is the demand it causes.

`selectionBoxFromDrag` defines selection and hover consistently. Without an owned tile, projection selects the full hidden-axis extents and slicing selects the slider indices. An unfolded drag names hidden coordinates through its endpoint panels and selects the N-D box between its corners; snapped gestures expand every axis to tile boundaries. Hover readouts and cone previews use the same single-cell gesture, ensuring the following click selects what they describe.

**Snapping (`snapToGrid`) is a property of future gestures and movement, not stored selection geometry or analysis.** A drag is tracked in elements throughout and expanded to whole current-grid tiles only when it commits. The inspector's text range is an explicit element-space edit and is never rounded, whether snap is on or off. Toggling snap or changing the grid leaves every existing box and the workspace undo depth untouched. A keyboard nudge uses the current tile while snapping and one element when not. If the box starts off the current lattice - after a typed edit or grid change - its first snapped nudge aligns its leading edge in the requested direction without changing its extent; later nudges advance by whole tiles. A boundary clamp may use a shorter final delta so the whole box lands flush without shrinking. Changing the grid changes the next snapped gesture and nudge, never the current box.

Along a row-major stride-one axis, `nudgeSelection` carries through valid tile origins: columns finish before rows, and rows before hidden panels. Alt+← and Alt+→ are claimed throughout the workspace, as they are Back and Forward in some browsers; in the Plan view Alt+← steps back along the followed producers. The arrows move one tile, the keyboard's tile (`keyboardTile`): a tile hovered in the list, else `editBox`, the tile just drawn or clicked in the list, which a press outside its card and the inspector releases (`useEditTileRelease`, and a background click in `GraphView`). With none, nothing moves; no group moves as a whole. `editBox` is separate from the pin, so selecting a tile to move it leaves the analysis merged; the card outlines it at the emphasis weight. `movement.ts` moves through valid origins as a rigid frame, includes flush-edge and off-grid alignment stops, and preserves extents. Other axes retain clamped translation. `core/coordinates.ts` shares mixed-radix stepping with Plan task movement; BigInt ordinals prevent lost steps on huge tensors. Both directions stop at the outer domain ends. Slice positions follow a carried tile or task, including on undo; unfolded cards need no position update.

The states every kind of control shares - hover, held, on, disabled, focus, and the look of fields, sliders and disclosures - are set once at the top of `styles.css`, so a component adds only what is particular to it (UI_CONTRACTS.md I1a). Every typed value in the inspector - a tile's range, a tensor's tile extents, a plan's extents - is a `DraftField`: typing changes a draft, Enter or leaving the field applies it, and Escape abandons it and leaves the field. A draft that does not parse is marked and kept for correction. Only Enter and Escape stop at the field, so the panel shortcuts reach the app from inside it, as they do from the source editor; a field given `step` also takes the keys that step it. Every tile extent - the axes panel, the axis table, the card grid dialog, the Plan fields and the **tile tensor** form - is a spin button over 1 to its axis length, shown beside it as `of N` (`TileExtentField`, built on `DraftField`; the form and the dialog keep their own drafts and use its `TileStepper` and keys). ▴/▾, ↑/↓ and Home/End move through `tileStops` (`view/tensor/tile-stops.ts`): the powers of two below the axis, its divisors, and the whole axis, with divisors left out past 2^40, where trial division would be slow. A step is applied at once as an explicit act, so on an inherited extent it makes the tile the owner's own, as Enter does. Plan fields skip stops that fail `checkTile`, and typing still accepts any extent up to the axis. The parameter steppers share the ▴/▾ look (`.stepper`) but keep their own rule, since a size has no upper bound. Every edit records its undo entry through `recordWorkspace`, which snapshots the selection, the node offsets and the plan together, so no edit can record a snapshot that leaves part of the workspace out.

Text edits are normal selection transactions: they repropagate immediately and add one workspace undo entry. An edited pinned tile retains its pin. An edited disabled tile retains its disabled state and its new cached propagation remains excluded from merged analysis until the tile is enabled again. Any other edit renumbers the tiles, and `carryHidden` keeps the disabled state on those it left untouched: drawing on, cutting, or removing one tile does not bring a disabled one back. Snap and detail are view/gesture settings rather than workspace geometry, so undoing a later movement restores the box without reverting those settings.

Card *size* is set by a px-per-element figure that every card shares, small weights apart. `graphScale` derives it from every tensor's drawn plane - the largest tensor sets the budget, the smallest non-degenerate side raises the scale if that budget would make it invisible - and the store holds the result for the whole graph as `graphPx`, computed once per resolved graph in `loadResolvedGraph`. This is what makes a shared dimension render at one length everywhere it appears, so a matmul's contraction axis is visually comparable across its operands. `graphPx` is deliberately not recomputed for view state: a card's planes, tiles and hand-made size do not change it. Degenerate axes (extent 1) are excluded from the scale and drawn at a fixed width, because they have no length to preserve and would otherwise pin the whole graph at the per-element cap.

Folds do change the scale (`drawingScale`, `view/tensor/drawing-scale.ts`). With tensors folded away, `graphScale` reads only the cards that are drawn, and the result is capped at `graphPx`: a hidden axis of 8 heads would otherwise enlarge every weight until the block fits at 9%. A weight that only folded groups read is drawn with a longer side of at most 90 px in its default view, because the tensor it multiplies is hidden, so there is no length to compare, while at full size it sets the height of its row. The scale follows from the graph, the folds and the folded groups, so it is not saved. A tensor shown for as long as a selection or a plan needs it does not count, so exploring resizes nothing. The base layout carries the scale it was measured with (`BaseGraphLayout.scale`), and whatever draws, resizes or hit-tests a card reads it there (`cardPxIn`), so a card and its place change together. A group edit keeps nodes about their centres, and `clearOfGrown` moves a card that grew over a neighbour clear of it, and a frame that grew with its cards as one.

`src/view/tensor/grid.ts` is the pure geometry and `src/components/card/draw-grid.ts` the canvas drawing that consumes it. Regions are painted at **element** precision: `regionRects` maps each box straight to canvas pixels, so a region that ends mid-tile draws a crisp edge rather than a partially shaded cell. The tile lattice is drawn over the top as a reading aid and does not quantise the marks. A thin region is widened to a one-screen-pixel minimum (limited by the whole canvas), expanding inward at the far edge to retain the floor, which over-states extent rather than letting it disappear - the same conservative direction the region algebra takes. Perimeter emphasis is suppressed when its stroke would be wider than the mark, so a one-element point or line never grows false area. Stroke widths are measured in screen pixels, and so is the lattice threshold: `grid.MIN_LATTICE_PX` is a screen-space stride threshold and the only density control, since the tile itself ignores pixels. `latticeStride` draws every 2^m-th boundary, with `m` the smallest power of two clearing the threshold, so every drawn line is a snapping boundary and the lattice coarsens instead of disappearing. The converse does not hold: a snapped edge can land between two drawn lines. The snap unit stays independent of the viewport, so the same drag selects the same range at any zoom, and the hover outline shows the box a click takes. Canvas backing resolution follows DPR and coarse zoom buckets, and unchanged backing stores are reused; CSS uses ordinary interpolation rather than re-pixelating that supersampled result.

`src/view/tensor/raster.ts` bounds raster storage independently of element-space geometry. A card receives at most 4 × 1024² pixels (16 MiB of RGBA storage), and cards near the viewport share a 16 × 1024² pixel budget (64 MiB), with an 8192-pixel side ceiling. Allocation also respects requested DPR and zoom resolution. Cards beyond a small screen-space prepaint margin release their backing stores and skip painting; their DOM and CSS footprints remain available for keyboard navigation, gestures, and placement. These limits cover backing-store pixels after effects settle, not browser or GPU overhead. Oversized cards trade raster sharpness for bounded memory without changing selections or counts.

Committed selection parts additionally carry short corner marks outside their filled rectangles, drawn after cone paint and the lattice. Their gap, length and stroke weight use screen pixels; a surface-coloured under-stroke keeps them distinct from nearby ink. These marks identify the seed without enlarging its fill, retain the part’s hue and focus/hidden alpha, and are clipped at the canvas boundary. A seed occupying the whole canvas therefore relies on the existing selected-card outline where external corners cannot fit.

The canvas assigns one perceptual channel to each fact. Hue identifies the selected tile. Uniform fill means **Backward Cone**; a `\` ruling at a CSS-pixel pitch means **Forward Cone**; a dot stipple means **What it is combined with**; the opposite dashed `/` hatch means a conservative over-approximation.

Entanglement uses a stipple to remain distinct from cone rulings and approximation hatches. `buildLayers` splits it against the tile's painted needs fill; covered portions use card-surface dots (`knockout`) so same-hue overlap remains visible. `patternFloorFor` and `patternFitsRect` share each pattern's visibility floor with the renderer. Below that floor stipples become dotted hairline delimiters, never the solid fill that already means needs.

Rulings are diagonal to avoid beating against the axis-aligned lattice. The downstream slope rotates through twelve slots matching the attribution cap, avoiding the hatch's 45° and near-horizontal/vertical angles. Different slopes expose overlapping cones even when tiles past the sixth share a hue. Approximation uses a broken opposite-slope stroke: surface-coloured over solid upstream paint and layer-coloured over downstream rulings. The header's `≈` covers marks too small to hatch.

Rulings are stroked directly at full raster resolution, with phase anchored to the canvas origin so adjacent rectangles share a continuous pattern. This permits arbitrary angles without bitmap-tile seams. Spacing carries density at constant line weight; current ruling density stays fixed pending an honest supplied-share measure.

Persistent cone alpha represents hidden-axis coverage, never graph depth or recency. Exact depth is shown by `dN`. Two transient overlays may modulate alpha: hover probes by depth, because they have no inspector row, and family replay by recency as the active run sits above its trail and then retires. Neither changes committed analysis.

`paintScale` counteracts the CSS transform in 32 logarithmic steps per octave, rounding down to preserve minimum mark size. Below a pattern's visibility floor, or beyond the renderer's safety cap, rulings and hatches use a quieter solid; stipples use their dotted delimiter. Density degrades before direction. Ruled rectangles also receive a hairline delimiter, restoring the precise region edge where the last stroke stops short; solid fills need none.

When supplied-share density is supported, named perceptual steps will encode it and inspector rows will carry the exact value or conservative bound beside the contribution verdict. Density remains reserved for that quantity rather than reused for focus or depth.

## 10. End-to-end interaction flow

For a typical edit-and-select interaction:

1. The user edits DSL in the side panel and runs it.
2. The compile Worker parses the text, creates source mappings, resolves the graph, and runs Dagre without waiting behind family or reuse work.
3. The store accepts the response only if it is still current, then atomically replaces the graph and base layout or retains compilation diagnostics for display.
4. Tensor cards derive their grids from resolved shapes while `GraphView` projects the returned base layout through the current per-node offsets.
5. A pointer gesture creates or composes an ordered selection box.
6. The store submits the canonical selection to `executeQuery`.
7. Operation specifications map the region through the graph in the requested direction(s).
8. The active inspector view derives its analyses: Dependencies needs merged cost, operand reads, sharing, notes, and contribution probes; Plan uses its own model. Hidden views skip these derivations.
9. Tensor canvases and the inspector render aggregate and per-box results, filtered by the current direction.

The core jobs remain deterministic and usable synchronously in headless code. Browser compilation includes the default structural layout in its Worker lane; shared-workspace restoration also evaluates the current task and kept plans there before installation; card footprint changes use an independent layout lane; whole-family and reuse analysis share a separately cancellable query lane. Layout and queries cannot cancel one another or block a build behind stale work. Each lane owns its graph cache, which is cleared on worker replacement and successful compilation. Selection propagation and visible inspector measurements still run synchronously. React components do not implement operation semantics; they only create queries and render results.

## 11. Testing strategy

The suite verifies both local contracts and the relations they form across the system:

- **Region algebra:** canonicalization preserves the point set and operand bands; disjointification partitions the same set; counts measure unions once; conservative caps never omit true elements. Shared-operand cases such as `matmul(A, A)` check reporting and costs end to end.
- **Compiler and registry:** shapes, dtypes, attributes, ranks, arity, and executor boundaries reject malformed input. Diagnostics collect independent failures in source order without downstream cascades and use the narrowest reliable span. Dtype promotion obeys the join laws. Every kind reads each of its written forms to the documented canonical value and refuses the rest with one message naming the attribute; binding follows Python's rules; every signature round-trips through printing to a fixpoint, and every operation fixture prints as DSL and recompiles to the same attributes and cones. Resolver messages are checked in the source's terms. Every registered op must have a fixture and an oracle, checked against each other and against the forward/backward adjointness law.
- **Dependency semantics:** the pointwise oracle dependencies independently check exact propagation for equality and inexact propagation for containment. Lowered limits force fallback branches on small tensors, with assertions proving those branches ran. Random graphs exercise transitive cones and frontiers that actually shorten walks. The oracle terms check co-access separately from the broader forward/backward fallback.
- **Figures and findings:** sums retain the weakest status, unknown work loses its number, and ratios of bounds stay approximate. Barriers retain all declared dependencies and output dtypes. Notes claim only proven constraints, merge by key, retain severe findings under the cap, and use source axis names. Contribution may over-warn but never under-warn.
- **Plans and multiplicity:** independent task oracles walk through untiled tensors and stop at tiled tensors/inputs, checking slot demand, computed regions, complete producer sets, and family/plan totals. Widened demand may add possible producers but never omit true ones or call uncertain ones definite. Tile families cover each element once, including tails. Read tallies match pointwise output-reader counts, with capped tallies never below truth; hook-free fallback paths are checked too. Fixed two-matmul chains exercise fusion, sharing, misaligned tilings, and recomputation.
- **State and interaction:** selection composition, active groups, focus/enablement, plan edits, undo, transactional links, and invalid payload rejection. UI tests cover pointer-task mapping, plan retile/fuse behaviour, view-dependent footprints, projection/slice/unfold controls, cross-panel commits, and slice-raster cleanup. Frame coalescing keeps the latest call and trailing clears.
- **Rendering and replay:** element-precise marks, distinct needs/feeds/co-access textures, approximation hatching, and focus fading. Replay runs cover every task once; each run's reach equals the union of its tasks' bounded cones. Trails remain on the tensors the walk passed through - the family's, and deeper the producers' it stepped - whichever path the active step is on, and retire together. Geometry, raster limits, layout workers, and layering rules are checked independently of a DOM rasterizer.

- **Browser journeys:** `e2e/` runs Playwright against the dev server in the `e2e` mode, which exposes the store on `window` (`main.tsx`) so a journey can set up state and assert on it; `MODE` is replaced at build time, so no other build carries it. `viewer.e2e.ts` builds the Python package's page instead and runs it in a sandboxed frame under VS Code's notebook policy. Journeys drive the real UI for what a server render cannot: a card resize with pointer capture, its live room-making, Escape cancellation and Ctrl+Z undo; a diagnostic selecting its span in the editor, including after an edit below it; a depth-2 replay retired by inspecting another task from the card; a shared link copied through the clipboard and restored in a fresh browser context, colour slots included; a link that fails to restore, with its notice; and the wheel zooming the graph without the page. Every journey fails on a page error or console error. CI runs every journey in Chromium beside the unit suite and the build (`.github/workflows/ci.yml`, job `journeys`), keeping the traces of a failed run.

`tests/corpus/` owns the oracle, fixtures, randomized graph checks, and layering laws. `docs/UI_CONTRACTS.md` supplies the manual scenarios for behaviour that depends on pixels, timing, and gestures.

Pure implementation seams such as reshape decomposition, diagonal mapping, layer construction, and grid rectangles carry `@internal` markers when direct invariant tests are stronger than a large graph or React test. These are not embedding APIs; helpers that merely duplicate production behaviour are not retained.

Normal verification:

```bash
npm run lint
npm test
npm run test:e2e
npm run build
```

`npm run build` includes `tsc --noEmit`; that command can also be run separately for a typecheck.
`npm run lint` runs ESLint (`eslint.config.js`): the React hooks rules over `src/`, and a short list of
correctness rules everywhere. An effect that deliberately leaves out a dependency disables the rule on
that line and says why; a disable that no longer suppresses anything is itself an error.

## 12. How to extend the system

### Add an operation

1. Implement an `OpSpec` under `src/core/ops/`.
2. Declare each attribute as a kind from `ops/kinds.ts`, with its default, and define static or
   dependent arity. A value form no kind has is added to a kind, where every operation using it
   gains it, not handled inside one operation.
3. Implement shape and dtype inference.
3a. Map axis names where an output axis is genuinely the input's own axis, and leave it
    unnamed otherwise. A borrowed name is worse than none: the inspector prints it as the
    source's own word for that axis.
4. Implement conservative backward and forward region mappings.
5. Add the operation's pointwise oracle to `tests/corpus/op-oracles.ts` (terms too where it
   implements `coaccess`) and define FLOP semantics.
5a. State how many outputs read each operand element (`multiplicity`), or declare `readsOnce` when
    each input element reaches at most one output element. Without either, the operation's reads
    are bounded by its box and marked inexact. The multiplicity corpus checks whichever applies
    against the oracle.
6. Register the spec in `src/core/ops/index.ts`, and give it a function in `parse/signatures.ts`:
   the expressibility check fails for an operation the DSL cannot write.
7. Add an entry to `tests/corpus/op-fixtures.ts`. This is not optional: `registry.test.ts` checks the
   fixture and oracle tables against `listOps()`, so a registered operation without either fails the suite. The
   fixture is then run against the oracle and against the adjointness law automatically.
8. Add exact cases, edge cases, and malformed-input cases of its own beyond the fixture.

No executor or UI dispatch changes should be necessary unless the operation requires a genuinely new visualization concept.

### Add DSL syntax

A new function is a signature in `parse/signatures.ts` over an operation the registry has: its parameters in order, the attribute each sets, and the attributes its name implies. Its name and keywords follow the Array API and `torch.nn.functional`, one spelling per concept; another library's spelling goes in `FOREIGN_NAMES` or `FOREIGN_KEYWORDS` so an error can name the right one, and is never accepted. Grammar belongs in `parser.ts` and the tree it builds - the subscript is the one form beyond assignments and calls - which keeps the parser ignorant of the registry. If syntax introduces new semantics, first add those semantics to the registry, then the signature; lowering, printing and diagnostic wording follow from the table.

A new lexical rule - a character an identifier may contain, a new escape - goes in `parse/lexical.ts`, never in the parser or the highlighter alone. Both derive from it so that colours cannot drift from the grammar.

### Add a visualization feature

Keep shape/index logic in the core or pure UI geometry helpers. The store should orchestrate queries, while React components should remain consumers of resolved graphs and propagation results.

## 13. Current boundaries and deliberate limitations

- TileCone models dependencies and costs, not tensor values, numeric stability, or runtime scheduling.
- Regions are unions of axis-aligned boxes that may overlap; highly fragmented mappings may conservatively collapse at the box cap. Because normalization no longer splits, the cap is reached later than it used to be, but a box count is no longer an upper bound on how many disjoint pieces a region has.
- Parsed operation outputs use an empty shape as an unresolved placeholder before graph resolution. Consumers should not execute or render that intermediate form.
- Family replay shows one task per frame up to 512 tasks, and contiguous runs past that, in listing order. These frames do not affect plan cost or demand figures, which are evaluated separately.
- Past a cap, a region is coarsened by merging neighbours into their hulls rather than collapsed to one bounding box, so the shape of the set survives. What remains abrupt is only the transition to `exact: false`.
- Coarsening recovers an asymptotic loss, not a constant one. A diagonal's fallback was quadratic in the selection and is now linear; a strided access is already linear and stays within its stride factor, which no box decomposition improves without one box per element.
- `disjointify` degrades the same way, after a work budget rather than only a fragment cap: splitting is exponential in the rank, so a crossing family could spend seconds approaching the cap. A rank-4 crossing family still reaches the bounding box, marked.
- einsum FLOPs are the cost of the equation as written, as one fused contraction. A pairwise decomposition of a three-operand contraction costs less, and writing it as separate einsums is what reports that.
- The partial-contribution flag can over-warn on an over-approximated region and never under-warns; past its probe cap, downstream rows are simply unflagged.
- Per-part attribution is intentionally capped to keep interaction responsive; aggregate propagation remains complete.
- Expanding a composite can expose intermediate traffic, so dependency and FLOP semantics may remain equivalent while displayed intermediate-byte estimates change.
- A barrier contributes zero FLOPs, so a FLOP total spanning one reports `unknown` rather than a number. What is lost is the arithmetic only: byte figures through a barrier remain upper bounds, because its output shapes are declared.
- A bounded cone has no metrics, notes, or contribution report; those are defined over transitive cones. A plan counts FLOPs over each task's own regions with `flopsOver`, and otherwise reports demand, duplication, fan-out and the `Work` figures. Staged reads, partial work, working sets and live storage are not modelled.
- A task computes its whole reduction. An untiled tensor is recomputed by every task that reads it, and a tiled tensor is always read from its own tasks: a plan cannot have one family recompute a tensor another family writes. A task's reduction can be divided into steps (§8b); plan costs do not depend on them. A reduction split across tasks, worker placement and execution order do not exist. A tiled view (a transpose, say) is charged as a written copy.
- A plan is not part of the DSL. A share link carries it (§9). A workspace too long for a URL copies nothing: Share says so and offers the workspace file, which `open` restores.
- Kept comparisons cover whole-plan work and family step settings and payloads. They do not apportion a FLOP difference across operations or rank the plans.
- Read multiplicity is counted per operation, over the outputs the cone needs of it. Counts are not composed along a chain, and the number of times an intermediate would be recomputed is not modelled. Term counts, which would charge an output once per term that meets an element, are not reported.
- The DSL is the only graph frontend; there is no JSON or model importer. The Python package in `python/` writes DSL text, which enters like any other source, pasted, opened as a `.tc` file, or carried by a page of the app that the package writes.

These boundaries are useful when deciding where new work belongs: semantic truth should live in the graph, region, operation, and executor layers; orchestration belongs in the store; presentation belongs in React and the canvas helpers.
