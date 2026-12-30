import { beforeEach, describe, expect, it } from "vitest";
import { canonicalize, count, fromBox, box } from "../../src/core/region";
import { computeMetrics } from "../../src/core/metrics";
import { EXAMPLES } from "../../src/examples";
import { useStore } from "../../src/state/store";
import { planToLink } from "../../src/state/share";
import { planReport } from "../../src/core/plan/interfaces";
import {
  cardPx,
  graphScale,
  MAX_ELEM_PX,
  planeExtents,
  displayTile,
} from "../../src/view/tensor/tiling";
import { nudgeDelta, snapSpan } from "../../src/view/tensor/grid";
import { viewAxes } from "../../src/view/tensor/tensor-view";
import { operationForTensor, enabledPropResult, involvedTensorIds, Direction, MAX_PER_BOX_PROPS, PANEL_COLLAPSE_AT, PANEL_MAX, PANEL_MIN } from "../../src/view/workspace";
import { planesOf, startingTiles } from "../../src/view/tensor/seeds";

const S = () => useStore.getState();
const sel = () => S().selection;
/** The drawn boxes, in order. Parts carry their own tensor now; these helpers
 * keep the single-tensor assertions reading the way they always did. */
const selBoxes = () => sel()!.parts.map((p) => p.box);
const selTensors = () => sel()!.parts.map((p) => p.tensorId);
/** Distinct elements across the parts -- overlapping parts counted once. */
const selCount = () =>
  count(canonicalize({ boxes: selBoxes(), exact: true, reasons: [] }));
const regionOf = (tensorId: string) => S().backwardRes?.tensors.get(tensorId)?.region;
const loadExampleNamed = (name: string) => {
  const index = EXAMPLES.findIndex((example) => example.name === name);
  if (index < 0) throw new Error(`missing built-in example "${name}"`);
  S().loadExample(index);
};

describe("independent cone toggles", () => {
  beforeEach(() => {
    S().setDirection("both");
    S().loadExample(0);
  });

  it("toggles both directions independently, including figures-only", () => {
    expect(S().direction).toBe("both");
    S().toggleDirection("backward");
    expect(S().direction).toBe("forward");
    S().toggleDirection("forward");
    expect(S().direction).toBe("none");
    S().toggleDirection("backward");
    expect(S().direction).toBe("backward");
    S().toggleDirection("forward");
    expect(S().direction).toBe("both");
  });

  it("keeps figures-only when set directly", () => {
    S().setDirection("none");
    expect(S().direction).toBe("none");
  });

  /* The canvas and the operations list both ask "what does this reach", and the
     answer has to be the cone the reader asked for rather than the union of the
     two that were computed. */
  it("lights only the tensors of the cone that is shown", () => {
    loadExampleNamed("Multi-head attention");
    const resolved = S().resolved!;
    const mid = Object.values(resolved.tensors).find(
      (t) => t.producer && resolved.consumers[t.id]?.length
    )!;
    S().setSelection(mid.id, fromBox(mid.resolved!.map(() => ({ lo: 0, hi: 1 }))), "replace");

    const lit = (direction: Direction) =>
      involvedTensorIds(S().selection, S().backwardRes, S().forwardRes, S().perBox, S().hiddenBoxes, direction);
    const upstream = [...S().backwardRes!.tensors.keys()].find((id) => id !== mid.id)!;
    const downstream = [...S().forwardRes!.tensors.keys()].find((id) => id !== mid.id)!;

    expect([lit("both").has(upstream), lit("both").has(downstream)]).toEqual([true, true]);
    expect([lit("backward").has(upstream), lit("backward").has(downstream)]).toEqual([true, false]);
    expect([lit("forward").has(upstream), lit("forward").has(downstream)]).toEqual([false, true]);
    // With both cones hidden, what stays lit is what the reader drew.
    expect([...lit("none")]).toEqual([mid.id]);
  });

  it("filters what is shown without gating what is analysed", () => {
    // A mode is a question, not a budget: switching to downstream must not
    // discard the upstream numbers the inspector still reports.
    for (const direction of ["both", "backward", "forward", "none"] as const) {
      S().setDirection(direction);
      expect(S().backwardRes, direction).not.toBeNull();
      expect(S().forwardRes, direction).not.toBeNull();
      expect(S().perBox![0].backward, direction).not.toBeNull();
      expect(S().perBox![0].forward, direction).not.toBeNull();
    }
  });
});

describe("staging an example", () => {
  beforeEach(() => S().loadExample(0));

  it("fills the editor while preserving the built workspace", () => {
    const target = EXAMPLES.findIndex((ex) => ex.name === "Multi-head attention");
    const before = {
      graph: S().graph,
      resolved: S().resolved,
      selection: S().selection,
      backwardRes: S().backwardRes,
      perBox: S().perBox,
    };
    S().stageExample(target);

    expect(S().draftText).toBe(EXAMPLES[target].dsl);
    expect(S().dslText).toBe(EXAMPLES[0].dsl);
    expect(S().graph).toBe(before.graph);
    expect(S().resolved).toBe(before.resolved);
    expect(S().selection).toBe(before.selection);
    expect(S().backwardRes).toBe(before.backwardRes);
    expect(S().perBox).toBe(before.perBox);
    // The accent still identifies the graph that remains on the canvas.
    expect(S().exampleIndex).toBe(0);
  });

  it("builds and claims the example only once the source is run", () => {
    const target = EXAMPLES.findIndex((ex) => ex.name === "Plain GEMM");
    S().loadExample(EXAMPLES.findIndex((ex) => ex.name === "Reshape trap"));
    S().stageExample(target);
    expect(S().exampleIndex).not.toBe(target);

    S().applyDSL(S().draftText);
    expect(S().exampleIndex).toBe(target);
    expect(S().resolved).not.toBeNull();
    // Running an example's exact source still seeds its canonical selection.
    expect(selTensors()).toEqual([EXAMPLES[target].defaultSelection!.tensor]);
  });

  it("recognises an example typed or restored rather than picked", () => {
    const target = EXAMPLES.findIndex((ex) => ex.name === "Reshape trap");
    S().applyDSL("X = Tensor(2, 3, dtype=float32)\nY = relu(X)\n");
    expect(S().exampleIndex).toBe(-1);

    S().applyDSL(EXAMPLES[target].dsl);
    expect(S().exampleIndex).toBe(target);
  });

  it("keeps direct editor drafts separate from the built source", () => {
    const built = S().dslText;
    const resolved = S().resolved;
    S().setDraftText("X = Tensor(2, 3, dtype=float32)\nY = relu(X)\n");
    expect(S().draftText).not.toBe(built);
    expect(S().dslText).toBe(built);
    expect(S().resolved).toBe(resolved);
  });

  it("reselecting the running example is idempotent", () => {
    const resolved = S().resolved;
    const selection = S().selection;
    S().stageExample(S().exampleIndex);
    expect(S().resolved).toBe(resolved);
    expect(S().selection).toBe(selection);
    expect(S().draftText).toBe(S().dslText);
  });
});

describe("DSL compiler integration", () => {
  beforeEach(() => S().loadExample(0));

  it("loads a compiled program through the UI boundary", () => {
    S().applyDSL(`X = Tensor(2, 3, dtype=float32)
Y = softmax(X, axis=-1)
`);
    expect(S().loadError).toBeNull();
    expect(S().graph?.tensors.Y).not.toHaveProperty("resolved");
    expect(S().resolved?.tensors.Y.resolved).toEqual([2, 3]);
  });

  it("expands an intermediate composite and keeps the displayed DSL executable", () => {
    S().applyDSL(`A = Tensor(2, 3, dtype=float32)
B = Tensor(3, 4, dtype=float32)
S = matmul(A, B)
P = softmax(S, axis=-1)
`);

    S().expandNodeInPlace("softmax_P");
    expect(S().loadError).toBeNull();
    expect(S().resolved?.tensors.P.resolved).toEqual([2, 4]);
    expect(S().resolved?.nodes.some((node) => node.op === "softmax")).toBe(false);
    expect(S().dslText).not.toContain("softmax(");
    expect(S().dslText).toContain("softmax_P$max");

    const expandedSource = S().dslText;
    const expandedOps = S().resolved?.nodes.map((node) => node.op);
    S().applyDSL(expandedSource);
    expect(S().loadError).toBeNull();
    expect(S().resolved?.nodes.map((node) => node.op)).toEqual(expandedOps);
  });

  it("surfaces semantic failures with the originating DSL line", () => {
    const builtSource = S().dslText;
    const resolved = S().resolved;
    const selection = S().selection;
    const invalid = `A = Tensor(2, 3, dtype=float32)
B = Tensor(4, 5, dtype=float32)
C = matmul(A, B)
`;
    S().applyDSL(invalid);
    expect(S().loadError).toBe("line 3: matmul: the contracted axis differs: axis 1 of x1 (A) is 3, axis 0 of x2 (B) is 4");
    expect(S().draftText).toBe(invalid);
    expect(S().dslText).toBe(builtSource);
    expect(S().resolved).toBe(resolved);
    expect(S().selection).toBe(selection);
  });

  it("starts a fresh undo history when the graph is replaced", () => {
    S().moveSelection(0, 8);
    expect(S().workspaceHistory.length).toBeGreaterThan(0);

    loadExampleNamed("Multi-head attention"); // different tensor IDs from Plain GEMM
    expect(S().workspaceHistory).toEqual([]);
    expect(() => S().undoWorkspace()).not.toThrow();
    expect((sel() ? selTensors()[0] : undefined)).toBe("Out");

    // Out's batch axis has extent one, so establish a real edit rather than
    // relying on a clamped movement to add a redundant undo snapshot.
    S().setSelection("Out", fromBox(S().resolved!.tensors.Out.resolved!.map(() => ({ lo: 0, hi: 1 }))), "replace");
    expect(S().workspaceHistory.length).toBeGreaterThan(0);
    S().applyDSL("X = Tensor(2, 3, dtype=float32)\nY = identity(X)\n");
    expect(S().workspaceHistory).toEqual([]);
    expect(S().selection).toBeNull();
    expect(() => S().undoWorkspace()).not.toThrow();
  });

  it("drops graph-specific node positions when the graph is replaced", () => {
    S().setNodeOffset("t:A", { dx: 80, dy: 25 });
    S().commitNodeMove("t:A", { dx: 0, dy: 0 });
    expect(S().nodeOffsets["t:A"]).toEqual({ dx: 80, dy: 25 });

    S().applyDSL("X = Tensor(2, 3, dtype=float32)\nY = identity(X)\n");
    expect(S().nodeOffsets).toEqual({});
    expect(S().workspaceHistory).toEqual([]);
  });
});

describe("transactional workspace restore", () => {
  beforeEach(() => S().loadExample(0));

  it("installs source, settings, and an ordered selection together", () => {
    const restored = S().restoreWorkspace({
      dsl: "X = Tensor(4, 4, dtype=float32)\nY = relu(X)\n",
      direction: "both",
      showEntangled: true,
      gridTile: 32,
      snapToGrid: false,
      axisMode: "symbolic",
      nodeOffsets: { "t:X": { dx: -30, dy: 25 } },
      parts: [
        { tensorId: "Y", box: box([0, 2], [1, 3]) },
        { tensorId: "X", box: box([2, 4], [0, 1]) },
      ],
    });

    expect(restored).toBe(true);
    expect(S().dslText).toContain("Y = relu(X)");
    expect(S().direction).toBe("both");
    expect(S().showEntangled).toBe(true);
    expect(S().gridTile).toBe(32);
    expect(S().snapToGrid).toBe(false);
    expect(S().nodeOffsets).toEqual({ "t:X": { dx: -30, dy: 25 } });
    expect(selTensors()).toEqual(["Y", "X"]);
    expect(S().workspaceHistory).toEqual([]);
    expect(S().exampleIndex).toBe(-1);
  });

  it("leaves the current workspace untouched when compilation fails", () => {
    const before = S();
    const restored = S().restoreWorkspace({
      dsl: "this is not TileCone DSL",
      direction: "none",
      gridTile: 2,
      snapToGrid: false,
      axisMode: "symbolic",
      parts: null,
    });

    expect(restored).toBe(false);
    expect(S()).toBe(before);
  });

  it("restores a shared figures-only view", () => {
    const restored = S().restoreWorkspace({
      dsl: "X = Tensor(4, 4, dtype=float32)\nY = relu(X)\n",
      direction: "none",
      gridTile: null,
      snapToGrid: true,
      axisMode: "symbolic",
      parts: null,
    });

    expect(restored).toBe(true);
    expect(S().direction).toBe("none");
  });

  it("validates every part in a legacy none workspace", () => {
    const before = S();
    for (const parts of [
      [{ tensorId: "missing", box: box([0, 1]) }],
      [{ tensorId: "A", box: box([0, 999], [0, 1]) }],
    ]) {
      const restored = S().restoreWorkspace({
        dsl: "A = Tensor(4, 4, dtype=float32)\nB = relu(A)\n",
        direction: "none",
        gridTile: null,
        snapToGrid: true,
        axisMode: "symbolic",
        parts,
      });
      expect(restored).toBe(false);
      expect(S()).toBe(before);
    }
  });

  it("rejects layout offsets for nodes outside the shared graph", () => {
    // A bare id is rejected here too: `decodeWorkspace` is what reads a legacy
    // link's tensor ids as `t:` keys, so anything arriving unprefixed is a
    // caller that never spoke this map's key language.
    for (const key of ["t:missing", "n:missing", "X"]) {
      const before = S();
      const restored = S().restoreWorkspace({
        dsl: "X = Tensor(4, 4, dtype=float32)\nY = relu(X)\n",
        direction: "both",
        gridTile: null,
        snapToGrid: true,
        axisMode: "symbolic",
        nodeOffsets: { [key]: { dx: 20, dy: 10 } },
        parts: null,
      });
      expect(restored, key).toBe(false);
      expect(S()).toBe(before);
    }
  });

  it("restores an operation node's own position", () => {
    const restored = S().restoreWorkspace({
      dsl: "X = Tensor(4, 4, dtype=float32)\nY = relu(X)\n",
      direction: "both",
      gridTile: null,
      snapToGrid: true,
      axisMode: "symbolic",
      nodeOffsets: { "n:elementwise_Y": { dx: 15, dy: -40 } },
      parts: null,
    });
    expect(restored).toBe(true);
    expect(S().nodeOffsets).toEqual({ "n:elementwise_Y": { dx: 15, dy: -40 } });
  });
});

/* A plan names tensors and tile coordinates in one graph, so it travels in a
   link as tilings and is checked against the graph the link compiles to. Kept
   plans travel as tilings too, and their figures are measured again. */
describe("restoring a shared tile plan", () => {
  const CHAIN = "A = Tensor(16, 16, dtype=float16)\nB = Tensor(16, 16, dtype=float16)\n" +
    "W = Tensor(16, 8, dtype=float16)\nC = matmul(A, B)\nY = matmul(C, W)\n";
  const restore = (patch: Partial<Parameters<ReturnType<typeof S>["restoreWorkspace"]>[0]>) =>
    S().restoreWorkspace({
      dsl: CHAIN,
      direction: "backward",
      gridTile: null,
      snapToGrid: true,
      axisMode: "symbolic",
      parts: null,
      ...patch,
    });

  beforeEach(() => S().loadExample(0));

  it("restores the plan, its task, its kept comparisons and the Plan view from a link", () => {
    S().applyDSL(CHAIN);
    S().setPlanTileAt("Y", [4, 4], [0, 0]);
    S().keepPlan(planReport(S().plan!));
    S().setPlanTile("C", [8, 8]);
    S().selectPlanTask({ tensorId: "Y", coord: [2, 1] });
    S().setInspectorTab("plan");
    const shared = { planTiles: { ...S().planTiles }, task: S().planTask, kept: S().keptPlans };
    const link = planToLink(S());
    expect(shared.kept).toHaveLength(1);
    expect(shared.planTiles).toEqual({ C: [8, 8], Y: [4, 4] });

    S().loadExample(0);
    S().setInspectorTab("dependencies");
    expect(restore({
      planTiles: link.plan,
      planTask: link.task ? { tensorId: link.task.t, coord: link.task.at } : null,
      keptTilings: link.kept,
      planView: link.tab === "plan",
    })).toBe(true);

    expect({ ...S().planTiles }).toEqual(shared.planTiles);
    expect(S().planTask).toEqual(shared.task);
    expect(S().planSupply).not.toBeNull();
    expect(S().keptPlans.map((k) => ({ ...k.tiles }))).toEqual(shared.kept.map((k) => ({ ...k.tiles })));
    // Measured again on the restored graph, and the same as when they were kept.
    expect(S().keptPlans.map((k) => k.total)).toEqual(shared.kept.map((k) => k.total));
    expect(S().inspectorTab).toBe("plan");
    expect(S().selectedOp).toBe(operationForTensor(S().resolved!, "Y"));
    expect(S().workspaceHistory).toEqual([]);
  });

  it("opens with nothing tiled when the link has no plan", () => {
    expect(restore({})).toBe(true);
    expect(S().plan).toBeNull();
    expect(S().keptPlans).toEqual([]);
  });

  it.each([
    ["a graph input", { planTiles: { A: [4, 4] } }],
    ["extents of the wrong rank", { planTiles: { Y: [4] } }],
    ["a tensor the graph does not have", { planTiles: { Z: [4, 4] } }],
    ["a task outside the grid", { planTiles: { Y: [4, 4] }, planTask: { tensorId: "Y", coord: [4, 0] } }],
    ["a task on an untiled tensor", { planTiles: { Y: [4, 4] }, planTask: { tensorId: "C", coord: [0, 0] } }],
    ["an invalid kept tiling", { keptTilings: [{ C: [0, 4] }] }],
    ["a kept tiling listed twice", { keptTilings: [{ Y: [4, 4] }, { Y: [4, 4] }] }],
  ])("refuses %s and leaves the workspace as it was", (_name, patch) => {
    const before = S();
    expect(restore(patch)).toBe(false);
    expect(S()).toBe(before);
  });
});

describe("node layout transactions", () => {
  beforeEach(() => S().loadExample(0));

  it("records a complete drag as one undo step", () => {
    const depth = S().workspaceHistory.length;
    S().setNodeOffset("t:A", { dx: 25, dy: 10 });
    S().setNodeOffset("t:A", { dx: 60, dy: 30 });
    expect(S().workspaceHistory).toHaveLength(depth); // live drag previews are unrecorded

    S().commitNodeMove("t:A", { dx: 0, dy: 0 });
    expect(S().workspaceHistory).toHaveLength(depth + 1);
    S().undoWorkspace();
    expect(S().nodeOffsets["t:A"]).toBeUndefined();
  });

  it("does not record a pointer gesture that produced no displacement", () => {
    const depth = S().workspaceHistory.length;
    S().commitNodeMove("t:A", { dx: 0, dy: 0 });
    expect(S().workspaceHistory).toHaveLength(depth);
  });

  it("resets every node to generated placement as one undoable action", () => {
    S().setNodeOffset("t:A", { dx: 80, dy: -30 });
    S().commitNodeMove("t:A", { dx: 0, dy: 0 });
    S().setNodeOffset("t:B", { dx: -45, dy: 60 });
    S().commitNodeMove("t:B", { dx: 0, dy: 0 });
    const before = S().nodeOffsets;
    const depth = S().workspaceHistory.length;

    S().resetNodeLayout();
    expect(S().nodeOffsets).toEqual({});
    expect(S().workspaceHistory).toHaveLength(depth + 1);

    S().undoWorkspace();
    expect(S().nodeOffsets).toEqual(before);
  });

  it("installs a tidied arrangement as one undoable action, held as one layout's placement", () => {
    S().setNodeOffset("t:B", { dx: 0, dy: 900 });
    const before = S().nodeOffsets, depth = S().workspaceHistory.length;
    S().tidyNodeLayout({ "t:B": { dx: 0, dy: 40 } });
    expect(S().nodeOffsets).toEqual({ "t:B": { dx: 0, dy: 40 } });
    // The move is the reader's, less what tidying took back of it.
    expect(S().placementOffsets).toEqual({});
    expect(S().workspaceHistory).toHaveLength(depth + 1);
    S().tidyNodeLayout({ "t:B": { dx: 0, dy: 40 } });
    expect(S().workspaceHistory).toHaveLength(depth + 1);

    S().undoWorkspace();
    expect(S().nodeOffsets).toEqual(before);
  });

  it("does not record resetting an untouched layout", () => {
    const depth = S().workspaceHistory.length;
    S().resetNodeLayout();
    expect(S().workspaceHistory).toHaveLength(depth);
  });

  it("undoes layout and selection changes in chronological order", () => {
    const initial = selBoxes();
    S().moveSelection(0, 64);
    const afterSelectionMove = selBoxes();

    S().setNodeOffset("t:A", { dx: 90, dy: 35 });
    S().commitNodeMove("t:A", { dx: 0, dy: 0 });
    S().moveSelection(1, 64);

    S().undoWorkspace(); // selection edit after the tensor drag
    expect(selBoxes()).toEqual(afterSelectionMove);
    expect(S().nodeOffsets["t:A"]).toEqual({ dx: 90, dy: 35 });

    S().undoWorkspace(); // tensor drag itself
    expect(selBoxes()).toEqual(afterSelectionMove);
    expect(S().nodeOffsets["t:A"]).toBeUndefined();

    S().undoWorkspace(); // selection edit before the tensor drag
    expect(selBoxes()).toEqual(initial);
  });

  /* An operation is a node like any other once the unlock is on: the same live
     preview, the same single undo step. The unlock itself gates the gesture in
     the view, not the store, so moving one is never silently unrecordable. */
  it("moves an operation node on the same terms as a card", () => {
    S().applyDSL("X = Tensor(8, 8, dtype=float32)\nY = relu(X)\n");
    const depth = S().workspaceHistory.length;
    S().setNodeOffset("n:elementwise_Y", { dx: 40, dy: -15 });
    S().setNodeOffset("n:elementwise_Y", { dx: 55, dy: -20 });
    expect(S().workspaceHistory).toHaveLength(depth);

    S().commitNodeMove("n:elementwise_Y", { dx: 0, dy: 0 });
    expect(S().nodeOffsets["n:elementwise_Y"]).toEqual({ dx: 55, dy: -20 });
    expect(S().workspaceHistory).toHaveLength(depth + 1);

    S().undoWorkspace();
    expect(S().nodeOffsets["n:elementwise_Y"]).toBeUndefined();
  });

  it("resets cards and operations together", () => {
    S().applyDSL("X = Tensor(8, 8, dtype=float32)\nY = relu(X)\n");
    S().setNodeOffset("t:X", { dx: 20, dy: 5 });
    S().commitNodeMove("t:X", { dx: 0, dy: 0 });
    S().setNodeOffset("n:elementwise_Y", { dx: -10, dy: 30 });
    S().commitNodeMove("n:elementwise_Y", { dx: 0, dy: 0 });
    const before = S().nodeOffsets;

    S().resetNodeLayout();
    expect(S().nodeOffsets).toEqual({});
    S().undoWorkspace();
    expect(S().nodeOffsets).toEqual(before);
  });

  it("can undo the first selection without disturbing node placement", () => {
    S().applyDSL("X = Tensor(8, 8, dtype=float32)\nY = identity(X)\n");
    S().setNodeOffset("t:X", { dx: 45, dy: 20 });
    S().commitNodeMove("t:X", { dx: 0, dy: 0 });
    S().setSelection("Y", fromBox(box([0, 2], [0, 2])), "replace");

    S().undoWorkspace();
    expect(S().selection).toBeNull();
    expect(S().nodeOffsets["t:X"]).toEqual({ dx: 45, dy: 20 });
  });
});

/** Drives the store exactly as the UI does, to cover the selection-editing actions. */
describe("the canvas tool", () => {
  beforeEach(() => S().loadExample(0));

  it("starts on select and switches without touching the layout or an undo step", () => {
    expect(S().canvasTool).toBe("tiles");
    const depth = S().workspaceHistory.length;

    S().setCanvasTool("arrange");
    expect(S().canvasTool).toBe("arrange");
    expect(S().nodeOffsets).toEqual({});
    expect(S().workspaceHistory).toHaveLength(depth);

    S().setCanvasTool("tiles");
    expect(S().canvasTool).toBe("tiles");
  });

  it("chooses arrange for a picked node, except in the Plan view, which keeps the remembered tool", () => {
    S().setInspectorTab("plan");
    S().arrangeNodes();
    expect(S().canvasTool).toBe("tiles");
    S().setInspectorTab("dependencies");
    S().arrangeNodes();
    expect(S().canvasTool).toBe("arrange");
    S().setCanvasTool("tiles");
  });

  /* Switching back is about the gesture, not the graph: positions already moved
     stay where the author put them, and `reset` remains the way back. */
  it("keeps positions already moved when it is switched back to select", () => {
    S().setCanvasTool("arrange");
    S().setNodeOffset("n:matmul_C", { dx: 25, dy: 10 });
    S().commitNodeMove("n:matmul_C", { dx: 0, dy: 0 });
    S().setCanvasTool("tiles");
    expect(S().nodeOffsets["n:matmul_C"]).toEqual({ dx: 25, dy: 10 });
  });
});

describe("snapping is a gesture setting, not an analysis one", () => {
  beforeEach(() => {
    S().loadExample(0);
    useStore.setState({ snapToGrid: true });
  });

  it("defaults to on", () => {
    expect(S().snapToGrid).toBe(true);
  });

  it("aligns an off-grid nudge in its requested direction before using full strides", () => {
    const interval = { lo: 65, hi: 129 };
    expect(nudgeDelta(interval, -1, 64, true)).toBe(-1);
    expect(nudgeDelta(interval, 1, 64, true)).toBe(63);
    expect(nudgeDelta({ lo: 64, hi: 128 }, 1, 64, true, 8)).toBe(512);
    expect(nudgeDelta(interval, 1, 1, false, 8)).toBe(8);
  });

  it("toggles without disturbing the selection or its cone", () => {
    S().setSelection("C", fromBox(box([0, 64], [0, 64])), "replace");
    const before = regionOf("A")!.boxes;
    S().setSnapToGrid(false);
    expect(selBoxes()).toEqual([box([0, 64], [0, 64])]);
    expect(regionOf("A")!.boxes).toEqual(before);
  });

  it("a nudge steps by one element when snapping is off, one tile when on", () => {
    // The keyboard must not reach offsets the mouse cannot: with snapping off a
    // drag cuts an exact range, so a nudge has to step by one element too.
    const shape = S().resolved!.tensors.C.resolved!;
    const tile = displayTile(shape, S().gridTile)[0];
    expect(tile).toBeGreaterThan(1); // otherwise the two cases are the same
    S().setSnapToGrid(false);
    S().setSelection("C", fromBox(box([0, 64], [0, 64])), "replace");
    S().nudgeSelection(0, 1);
    expect(selBoxes()[0][0]).toEqual({ lo: 1, hi: 65 });
    S().setSnapToGrid(true);
    S().setSelection("C", fromBox(box([0, 64], [0, 64])), "replace");
    S().nudgeSelection(0, 1);
    expect(selBoxes()[0][0]).toEqual({ lo: tile, hi: tile + 64 });
  });

  it("applies that step verbatim, so an odd offset survives", () => {
    S().setSnapToGrid(false);
    S().setSelection("C", fromBox(box([64, 128], [0, 64])), "replace");
    S().moveSelection(0, 1);
    expect(selBoxes()[0][0]).toEqual({ lo: 65, hi: 129 });
  });

  it("an unsnapped range propagates exactly like any other", () => {
    // Regions were always element-precise; only the drag gesture rounded, so an
    // odd range must be as ordinary to the engine as an aligned one.
    S().setSnapToGrid(false);
    S().setSelection("C", fromBox(box([3, 7], [1, 2])), "replace");
    expect(selBoxes()).toEqual([box([3, 7], [1, 2])]);
    expect(regionOf("A")!.boxes).toEqual([box([3, 7], [0, 512])]);
    expect(regionOf("B")!.boxes).toEqual([box([0, 512], [1, 2])]);
  });

  it("a text edit remains exact with snap on, before and after grid changes", () => {
    S().setSelection("C", fromBox(box([64, 128], [0, 64])), "replace");
    const typed = box([65, 129], [3, 67]);
    S().setSnapToGrid(true);
    S().replaceBox(0, typed);
    expect(selBoxes()).toEqual([typed]);

    S().setGridTile(32);
    expect(selBoxes()).toEqual([typed]);
    S().setSnapToGrid(false);
    S().setGridTile(1);
    S().setSnapToGrid(true);
    expect(selBoxes()).toEqual([typed]);
  });

  it("changing snap or grid never creates an undo entry", () => {
    S().setSelection("C", fromBox(box([65, 129], [3, 67])), "replace");
    const depth = S().workspaceHistory.length;
    S().setSnapToGrid(false);
    S().setGridTile(64);
    S().setSnapToGrid(true);
    S().setGridTile(1);
    expect(S().workspaceHistory).toHaveLength(depth);
    expect(selBoxes()).toEqual([box([65, 129], [3, 67])]);
  });

  it("the first snapped nudge aligns an off-grid box without changing its extent", () => {
    const typed = box([65, 129], [3, 67]);
    S().setSelection("C", fromBox(typed), "replace");
    S().setGridTile(64);
    S().setSnapToGrid(true);
    const shape = S().resolved!.tensors.C.resolved!;
    const step = displayTile(shape, S().gridTile)[0];
    expect(step).toBeGreaterThan(1);

    const delta = nudgeDelta(typed[0], 1, step, true);
    expect(delta).toBeLessThan(step);
    S().moveSelection(0, delta);
    const moved = selBoxes()[0];
    expect(moved[0].hi - moved[0].lo).toBe(64);
    expect(moved[0].lo % step).toBe(0);
    expect(moved[1]).toEqual(typed[1]);

    S().moveSelection(0, nudgeDelta(moved[0], 1, step, true));
    expect(selBoxes()[0][0].lo).toBe(moved[0].lo + step);
  });

  it("changing the grid changes only the next snapped stride", () => {
    const typed = box([65, 129], [3, 67]);
    S().setSelection("C", fromBox(typed), "replace");
    S().setSnapToGrid(true);
    const shape = S().resolved!.tensors.C.resolved!;

    S().setGridTile(1);
    expect(displayTile(shape, S().gridTile)[0]).toBe(1);
    expect(selBoxes()).toEqual([typed]);

    S().setGridTile(32);
    const coarse = displayTile(shape, S().gridTile)[0];
    expect(coarse).toBeGreaterThan(1);
    expect(selBoxes()).toEqual([typed]);
    const delta = nudgeDelta(typed[0], 1, coarse, true);
    S().moveSelection(0, delta);
    expect(selBoxes()[0][0].lo % coarse).toBe(0);
  });

  it("a coarse nudge clamps a typed range flush to an edge without resizing it", () => {
    const typed = box([189, 253], [3, 67]);
    S().setSelection("C", fromBox(typed), "replace");
    S().setGridTile(128);
    S().setSnapToGrid(true);
    const shape = S().resolved!.tensors.C.resolved!;
    const coarse = displayTile(shape, S().gridTile)[0];
    S().moveSelection(0, coarse);
    expect(selBoxes()[0][0]).toEqual({ lo: 192, hi: 256 });
  });

  it("snap off always nudges by one even after changing the grid", () => {
    S().setSnapToGrid(false);
    S().setSelection("C", fromBox(box([0, 64], [0, 64])), "replace");
    for (const [i, tile] of [128, 1, null].entries()) {
      S().setGridTile(tile);
      S().nudgeSelection(0, 1);
      expect(selBoxes()[0][0].lo).toBe(i + 1);
    }
  });

  it("a grid of one makes snapped gestures and nudges element-sized", () => {
    const shape = S().resolved!.tensors.C.resolved!;
    S().setGridTile(1);
    S().setSnapToGrid(true);
    const tile = displayTile(shape, S().gridTile)[0];
    expect(tile).toBe(1);
    expect(snapSpan(7, 7, tile, shape[0])).toEqual([7, 8]);
  });

  it("undo reverts movement without reverting snap or grid settings", () => {
    const typed = box([65, 129], [3, 67]);
    S().setSelection("C", fromBox(typed), "replace");
    S().setGridTile(1);
    S().setSnapToGrid(true);
    S().moveSelection(0, 1);
    expect(selBoxes()[0][0]).toEqual({ lo: 66, hi: 130 });

    S().undoWorkspace();
    expect(selBoxes()).toEqual([typed]);
    expect(S().gridTile).toBe(1);
    expect(S().snapToGrid).toBe(true);
  });
});

describe("side panel geometry", () => {
  beforeEach(() => {
    useStore.setState({
      panelW: { left: 330, right: 300 },
      panelCollapsed: { left: false, right: false },
    });
  });

  it("clamps a drag to the allowed range", () => {
    S().setPanelWidth("left", 999);
    expect(S().panelW.left).toBe(PANEL_MAX);
    S().setPanelWidth("left", PANEL_COLLAPSE_AT + 1);
    expect(S().panelW.left).toBe(PANEL_MIN);
    expect(S().panelCollapsed.left).toBe(false);
  });

  it("keeps a sub-threshold resize preview open until release", () => {
    S().setPanelWidth("right", PANEL_COLLAPSE_AT - 1);
    expect(S().panelW.right).toBe(PANEL_MIN);
    expect(S().panelCollapsed.right).toBe(false);
  });

  it("collapses when a sub-threshold resize is committed", () => {
    S().setPanelWidth("right", PANEL_COLLAPSE_AT - 1);
    S().finishPanelResize("right", PANEL_COLLAPSE_AT - 1);
    expect(S().panelCollapsed.right).toBe(true);
  });

  it("remembers the open width across a collapse", () => {
    S().setPanelWidth("left", 420);
    S().togglePanel("left");
    expect(S().panelCollapsed.left).toBe(true);
    expect(S().panelW.left).toBe(420); // width survives being hidden
    S().togglePanel("left");
    expect(S().panelCollapsed.left).toBe(false);
    expect(S().panelW.left).toBe(420);
  });

  it("reopens at a usable width even if it was collapsed from a drag", () => {
    S().finishPanelResize("right", PANEL_COLLAPSE_AT - 1); // collapse by drag release
    S().togglePanel("right");
    expect(S().panelW.right).toBeGreaterThanOrEqual(PANEL_MIN);
  });

  it("the two panels are independent", () => {
    S().togglePanel("left");
    expect(S().panelCollapsed.left).toBe(true);
    expect(S().panelCollapsed.right).toBe(false);
    S().setPanelWidth("right", 400);
    expect(S().panelW.left).toBe(330);
    expect(S().panelCollapsed.left).toBe(true);
  });
});

describe("the graph's render scale", () => {
  /** Card width/height for a tensor at the store's current scale. */
  const cardOf = (name: string) => {
    const shape = S().resolved!.tensors[name].resolved!;
    const { rowAxis, colAxis } = viewAxes(shape);
    const { rows, cols } = planeExtents(shape, rowAxis, colAxis);
    return cardPx(rows, cols, S().graphPx);
  };

  it("is derived from the resolved graph at load", () => {
    S().loadExample(0);
    expect(S().graphPx).toBe(graphScale(planesOf(S().resolved!)));
  });

  it("draws a shared dimension at the same length in both tensors", () => {
    // Plain GEMM: A[256,512] @ B[512,256]. K=512 runs along A's columns and down
    // B's rows; if those differ, the contraction stops reading as one axis.
    S().loadExample(0);
    expect(cardOf("A").w).toBe(cardOf("B").h);
    expect(cardOf("A").h).toBe(cardOf("C").h);
    expect(cardOf("B").w).toBe(cardOf("C").w);
  });

  it("survives view settings: the grid must not resize the graph", () => {
    S().loadExample(0);
    const before = S().graphPx;
    S().setGridTile(128);
    expect(S().graphPx).toBe(before);
    S().setGridTile(null);
  });

  it("is recomputed for a different graph", () => {
    S().applyDSL("X = Tensor(4, 4, dtype=float32)\nY = reshape(X, [16])\n");
    const small = S().graphPx;
    S().applyDSL("X = Tensor(1024, 1024, dtype=float16)\nW = Tensor(1024, 1024, dtype=float16)\nZ = matmul(X, W)\n");
    expect(S().graphPx).toBeLessThan(small);
  });

  it("a rank-1 tensor does not peg the whole graph at the cap", () => {
    // W and Bb are [E]: their row extent is 1. Letting a degenerate axis count as
    // "the smallest side" would demand 14px for it and blow every card up.
    loadExampleNamed("Layernorm + residual");
    expect(S().resolved!.tensors.W.resolved).toEqual([64]);
    expect(S().graphPx).toBeLessThan(MAX_ELEM_PX);
    expect(cardOf("X").w).toBe(cardOf("W").w); // both span E = 64
  });
});

describe("selection editing through the store", () => {
  beforeEach(() => {
    // the store is a module singleton, so reset every axis the tests vary
    S().loadExample(0); // Plain GEMM: A[256,512] @ B[512,256] -> C[256,256]
    S().setDirection("backward");
    S().setSelection("C", fromBox(box([64, 128], [0, 64])), "replace");
  });

  it("loads with a propagated selection", () => {
    expect(selTensors()[0]).toBe("C");
    expect(regionOf("A")!.boxes).toEqual([box([64, 128], [0, 512])]);
    expect(regionOf("B")!.boxes).toEqual([box([0, 512], [0, 64])]);
  });

  it("moveSelection shifts the selection and repropagates", () => {
    S().moveSelection(0, 64); // down one tile on the row axis
    expect(selBoxes()).toEqual([box([128, 192], [0, 64])]);
    expect(regionOf("A")!.boxes).toEqual([box([128, 192], [0, 512])]);
    // B is unaffected by a pure row move
    expect(regionOf("B")!.boxes).toEqual([box([0, 512], [0, 64])]);
  });

  it("replaceBox edits one stable part and repropagates", () => {
    const depth = S().workspaceHistory.length;
    S().replaceBox(0, box([16, 48], [32, 96]));
    expect(selBoxes()).toEqual([box([16, 48], [32, 96])]);
    expect(regionOf("A")!.boxes).toEqual([box([16, 48], [0, 512])]);
    expect(regionOf("B")!.boxes).toEqual([box([0, 512], [32, 96])]);
    expect(S().workspaceHistory.length).toBe(depth + 1);
  });

  it("replaceBox preserves the edited part's pin", () => {
    S().setSelection("C", fromBox(box([160, 192], [96, 128])));
    S().togglePinBox(1);
    S().replaceBox(1, box([161, 193], [97, 129]));
    expect(S().pinnedBox).toBe(1);
    expect(S().focusedBox).toBe(1);
    expect(selBoxes()[1]).toEqual(box([161, 193], [97, 129]));
  });

  it("moveSelection clamps at the tensor edge without shrinking", () => {
    const before = selCount();
    for (let i = 0; i < 10; i++) S().moveSelection(0, 64);
    expect(selCount()).toBe(before);
    expect(selBoxes()).toEqual([box([192, 256], [0, 64])]);
  });

  it("direct drawing adds a multi-box selection by default", () => {
    S().setSelection("C", fromBox(box([0, 32], [200, 232])));
    expect(selBoxes()).toHaveLength(2);
    expect(selCount()).toBe(64 * 64 + 32 * 32);
    // both output tiles' row bands appear upstream in A
    expect(regionOf("A")!.boxes).toEqual([box([0, 32], [0, 512]), box([64, 128], [0, 512])]);
  });

  it("an explicit subtract gesture cuts a hole", () => {
    S().setSelection("C", fromBox(box([80, 96], [0, 64])), "subtract");
    expect(selCount()).toBe(64 * 64 - 16 * 64);
    expect(selBoxes()).toHaveLength(2);
  });

  it("a cut that meets no tile changes nothing and records nothing", () => {
    const { selection, workspaceHistory } = S();
    S().setSelection("C", fromBox(box([0, 32], [100, 132])), "subtract");
    S().setSelection("A", fromBox(box([0, 32], [0, 32])), "subtract");
    expect(S().selection).toBe(selection);
    expect(S().workspaceHistory).toBe(workspaceHistory);
    S().clearSelection();
    const cleared = S().workspaceHistory;
    S().setSelection("C", fromBox(box([0, 32], [0, 32])), "subtract");
    expect(sel()).toBeNull();
    expect(S().workspaceHistory).toBe(cleared);
  });

  it("an explicit union gesture adds a part", () => {
    S().setSelection("C", fromBox(box([0, 32], [0, 32])), "union");
    expect(selBoxes()).toHaveLength(2);
  });

  it("deleteBox removes exactly one box", () => {
    S().setSelection("C", fromBox(box([0, 32], [200, 232])));
    expect(selBoxes()).toHaveLength(2);
    S().deleteBox(0);
    expect(selBoxes()).toHaveLength(1);
  });

  it("workspace undo walks back through selection edits", () => {
    S().moveSelection(0, 64);
    S().moveSelection(0, 64);
    expect(selBoxes()).toEqual([box([192, 256], [0, 64])]);
    S().undoWorkspace();
    expect(selBoxes()).toEqual([box([128, 192], [0, 64])]);
    S().undoWorkspace();
    expect(selBoxes()).toEqual([box([64, 128], [0, 64])]);
    expect(regionOf("A")!.boxes).toEqual([box([64, 128], [0, 512])]);
  });

  it("clearing then undoing restores the selection", () => {
    S().clearSelection();
    expect(sel()).toBeNull();
    S().undoWorkspace();
    expect(selBoxes()).toEqual([box([64, 128], [0, 64])]);
  });

  it("editing actions are no-ops without a selection", () => {
    S().clearSelection();
    expect(() => {
      S().moveSelection(0, 1);
      S().deleteBox(0);
      S().hoverBox(1);
    }).not.toThrow();
    expect(sel()).toBeNull();
  });

  it("emptying the selection by subtraction clears it", () => {
    S().setSelection("C", fromBox(box([64, 128], [0, 64])), "subtract");
    expect(sel()).toBeNull();
    expect(S().backwardRes).toBeNull();
  });
});

/**
 * Per-box attribution: each selection box carries its own propagation, so a
 * highlighted upstream region can be traced to the box that caused it.
 */
describe("per-box dependency attribution", () => {
  beforeEach(() => {
    S().loadExample(0);
    S().setDirection("backward");
    S().clearSelection(); // loadExample seeds a default selection
  });

  it("a single box reuses the aggregate result rather than propagating twice", () => {
    S().setSelection("C", fromBox(box([0, 64], [0, 64])), "replace");
    const pb = S().perBox!;
    expect(pb).toHaveLength(1);
    expect(pb[0].backward).toBe(S().backwardRes); // same object, not a recomputation
  });

  it("each box gets its own cone, and they union to the aggregate", () => {
    S().setSelection("C", fromBox(box([0, 64], [0, 64])), "replace");
    S().setSelection("C", fromBox(box([192, 256], [128, 192])), "union");
    const pb = S().perBox!;
    expect(pb).toHaveLength(2);

    const boxes = selBoxes();
    // part order matches selection.parts, so row bands line up per part
    boxes.forEach((b, i) => {
      const aRegion = pb[i].backward!.tensors.get("A")!.region;
      expect(aRegion.boxes).toEqual([box([b[0].lo, b[0].hi], [0, 512])]);
      const bRegion = pb[i].backward!.tensors.get("B")!.region;
      expect(bRegion.boxes).toEqual([box([0, 512], [b[1].lo, b[1].hi])]);
    });

    // the per-box cones together cover exactly the aggregate cone
    const aggA = count(regionOf("A")!);
    const perA = pb.reduce((acc, p) => acc + count(p.backward!.tensors.get("A")!.region), 0);
    expect(perA).toBe(aggA); // the two row bands are disjoint here
  });

  it("reuses unchanged per-box cones when another part is added or edited", () => {
    S().setSelection("C", fromBox(box([0, 64], [0, 64])), "replace");
    const first = S().perBox![0];
    S().setSelection("C", fromBox(box([192, 256], [128, 192])), "union");
    expect(S().perBox![0]).toBe(first);
    const second = S().perBox![1];
    S().replaceBox(1, box([160, 224], [128, 192]));
    expect(S().perBox![0]).toBe(first);
    expect(S().perBox![1]).not.toBe(second);
  });

  it("reuses unchanged entanglement when another part is added or edited", () => {
    S().setSelection("A", fromBox(box([0, 4], [0, 4])), "replace");
    const first = S().entangled![0];
    expect(first.length).toBeGreaterThan(0);
    S().setSelection("A", fromBox(box([8, 12], [8, 12])), "union");
    expect(S().entangled![0]).toBe(first);
    const second = S().entangled![1];
    S().replaceBox(1, box([12, 16], [8, 12]));
    expect(S().entangled![0]).toBe(first);
    expect(S().entangled![1]).not.toBe(second);
  });

  it("forward attribution is computed per box in downstream mode", () => {
    S().setDirection("forward");
    S().setSelection("A", fromBox(box([0, 8], [0, 512])), "replace");
    S().setSelection("A", fromBox(box([100, 108], [0, 512])), "union");
    const pb = S().perBox!;
    expect(pb).toHaveLength(2);
    expect(pb[0].forward!.tensors.get("C")!.region.boxes).toEqual([box([0, 8], [0, 256])]);
    expect(pb[1].forward!.tensors.get("C")!.region.boxes).toEqual([box([100, 108], [0, 256])]);
    // the upstream half is attributed too: downstream mode hides it, and the
    // per-tile footprint numbers are read from it either way
    expect(pb[0].backward!.tensors.get("A")!.region.boxes).toEqual([box([0, 8], [0, 512])]);
  });

  it("focusing a box scopes the readout to that box alone", () => {
    S().setSelection("C", fromBox(box([0, 64], [0, 64])), "replace");
    S().setSelection("C", fromBox(box([192, 256], [128, 192])), "union");
    S().togglePinBox(1);
    const focused = S().perBox![S().focusedBox!].backward!;
    expect(focused.tensors.get("A")!.region.boxes).toEqual([box([192, 256], [0, 512])]);
    // the aggregate still holds both bands
    expect(regionOf("A")!.boxes).toHaveLength(2);
  });

  it("focus survives a move, so a part can be nudged repeatedly", () => {
    S().setSelection("C", fromBox(box([0, 64], [0, 64])), "replace");
    S().setSelection("C", fromBox(box([192, 256], [128, 192])), "union");
    S().togglePinBox(1);
    S().moveSelection(0, -8);
    expect(S().focusedBox).toBe(1);
    S().moveSelection(0, -8);
    expect(S().focusedBox).toBe(1);
    expect(selBoxes()[1]).toEqual(box([176, 240], [128, 192]));
  });

  it("focus resets when parts are added or removed", () => {
    S().setSelection("C", fromBox(box([0, 64], [0, 64])), "replace");
    S().setSelection("C", fromBox(box([192, 256], [128, 192])), "union");
    S().togglePinBox(1);
    S().deleteBox(0); // indices shift, so a stale focus must not survive
    expect(S().focusedBox).toBeNull();
  });

  it("beyond the propagation cap, per-box attribution is skipped", () => {
    for (let i = 0; i < MAX_PER_BOX_PROPS + 2; i++)
      S().setSelection("C", fromBox(box([i * 8, i * 8 + 4], [0, 4])), "union");
    expect(selBoxes().length).toBeGreaterThan(MAX_PER_BOX_PROPS);
    expect(S().perBox).toBeNull();
    expect(S().entangled).toBeNull();
    // the aggregate cone is still available
    expect(regionOf("A")).toBeDefined();
  });
});


/**
 * Moving one part of a multi-part selection. The other parts must be untouched,
 * and the propagation must follow the moved part immediately - including when
 * the move puts two parts on top of each other.
 */
describe("moving a single selected part", () => {
  const twoParts = () => {
    S().loadExample(0); // A[256,512] @ B[512,256] -> C[256,256]
    S().setDirection("backward");
    S().setSelection("C", fromBox(box([0, 64], [0, 64])), "replace");
    S().setSelection("C", fromBox(box([128, 192], [128, 192])), "union");
  };
  beforeEach(twoParts);

  it("moves only the focused part", () => {
    const before = selBoxes()[0];
    S().togglePinBox(1);
    S().moveSelection(0, 32);
    const after = selBoxes();
    expect(after).toHaveLength(2);
    expect(after[0]).toEqual(before); // untouched
    expect(after[1]).toEqual(box([160, 224], [128, 192]));
  });

  it("moves only the tile just drawn when nothing is focused", () => {
    expect(S().editBox).toBe(1);
    S().moveSelection(0, 32);
    expect(selBoxes()).toEqual([
      box([0, 64], [0, 64]),
      box([160, 224], [128, 192]),
    ]);
  });

  it("moves nothing once the keyboard's tile is released", () => {
    S().releaseEditBox();
    const before = S().selection;
    S().moveSelection(0, 32);
    S().nudgeSelection(0, 1);
    expect(S().selection).toBe(before);
  });

  it("selects an existing tile when the same box is drawn again", () => {
    S().setSelection("C", fromBox(box([0, 64], [0, 64])), "union");
    expect(selBoxes()).toHaveLength(2);
    expect(S().editBox).toBe(0);
  });

  it("takes the clicked row as the keyboard's tile, and Escape lets it go", () => {
    S().togglePinBox(0);
    expect(S().editBox).toBe(0);
    S().clearFocus();
    expect(S().editBox).toBeNull();
  });

  it("repropagates the moved part's cone and leaves the other's alone", () => {
    const before0 = S().perBox![0].backward!.tensors.get("A")!.region.boxes;
    S().togglePinBox(1);
    S().moveSelection(0, 32);
    const pb = S().perBox!;
    expect(pb[0].backward!.tensors.get("A")!.region.boxes).toEqual(before0);
    // the moved part's upstream rows follow it
    expect(pb[1].backward!.tensors.get("A")!.region.boxes).toEqual([box([160, 224], [0, 512])]);
  });

  it("parts may be moved to overlap, and are not merged away", () => {
    S().togglePinBox(1);
    S().moveSelection(0, -128); // slide part 1 onto part 0's rows
    S().moveSelection(1, -128);
    const boxes = selBoxes();
    expect(boxes).toHaveLength(2);
    expect(boxes[0]).toEqual(box([0, 64], [0, 64]));
    expect(boxes[1]).toEqual(box([0, 64], [0, 64])); // exactly coincident
  });

  it("overlapping parts are counted once, never doubled", () => {
    S().togglePinBox(1);
    S().moveSelection(0, -128);
    S().moveSelection(1, -128);
    // two coincident 64x64 parts denote 4096 elements, not 8192
    expect(selCount()).toBe(64 * 64);
    // and the upstream footprint is the single row band, not two
    expect(regionOf("A")!.boxes).toEqual([box([0, 64], [0, 512])]);
    expect(count(regionOf("A")!)).toBe(64 * 512);
  });

  it("partial overlap yields the union upstream, in real time", () => {
    S().togglePinBox(1);
    S().moveSelection(0, -96); // rows 32:96 -> overlaps part 0's rows 0:64
    S().moveSelection(1, -128); // cols 0:64, same as part 0
    expect(selBoxes()[1]).toEqual(box([32, 96], [0, 64]));
    // union of rows 0:64 and 32:96 is 0:96, merged into one band upstream
    expect(regionOf("A")!.boxes).toEqual([box([0, 96], [0, 512])]);
    expect(count(regionOf("A")!)).toBe(96 * 512);
  });

  it("a moved part is clamped to the tensor without shrinking", () => {
    S().togglePinBox(1);
    const vol = count(fromBox(selBoxes()[1]));
    for (let i = 0; i < 20; i++) S().moveSelection(0, 64);
    const b = selBoxes()[1];
    expect(b).toEqual(box([192, 256], [128, 192]));
    expect(count(fromBox(b))).toBe(vol);
  });

  it("a stale focus index is ignored rather than throwing", () => {
    S().togglePinBox(5);
    expect(() => S().moveSelection(0, 8)).not.toThrow();
    // falls back to moving everything
    expect(selBoxes()).toHaveLength(2);
  });
});

/**
 * Escape backs out of the innermost active mode. It must never destroy the
 * selection - clearing tiles is the right panel's explicit "clear all" button.
 */
describe("cone visibility is independent of focus", () => {
  beforeEach(() => {
    S().loadExample(0);
    S().setDirection("backward");
    S().setSelection("C", fromBox(box([0, 64], [0, 64])), "replace");
    S().setSelection("C", fromBox(box([128, 192], [128, 192])), "union");
    S().setSelection("C", fromBox(box([192, 256], [0, 64])), "union");
  });

  it("excludes a hidden box from merged analysis without rerunning its cached propagation", () => {
    const before = S().perBox![1].backward!.tensors.get("A")!.region;
    S().toggleBoxHidden(1);
    expect(S().hiddenBoxes.has(1)).toBe(true);
    expect(S().perBox![1].backward!.tensors.get("A")!.region).toEqual(before);
    const enabled = enabledPropResult(
      S().backwardRes,
      S().perBox,
      S().hiddenBoxes,
      null,
      "backward"
    )!;
    const enabledCount = [0, 2].reduce(
      (total, index) => total + count(S().perBox![index].backward!.tensors.get("A")!.region),
      0
    );
    expect(count(enabled.tensors.get("A")!.region)).toBe(enabledCount);
    expect(count(S().backwardRes!.tensors.get("A")!.region)).toBeGreaterThan(enabledCount);
    expect(selBoxes().length).toBe(3);
  });

  it("clears focus when the focused tile is hidden", () => {
    S().togglePinBox(1);
    expect(S().focusedBox).toBe(1);
    S().toggleBoxHidden(1);
    expect(S().focusedBox).toBeNull();
    expect(S().pinnedBox).toBeNull();
    S().hoverBox(1);
    expect(S().focusedBox).toBeNull();
  });

  it("keeps a text-edited hidden tile excluded until it is re-enabled", () => {
    S().toggleBoxHidden(1);
    const before = enabledPropResult(
      S().backwardRes,
      S().perBox,
      S().hiddenBoxes,
      null,
      "backward"
    )!;
    const beforeA = before.tensors.get("A")!.region;

    const edited = box([96, 160], [80, 144]);
    S().replaceBox(1, edited);
    expect(S().hiddenBoxes).toEqual(new Set([1]));
    expect(selBoxes()[1]).toEqual(edited);
    const whileHidden = enabledPropResult(
      S().backwardRes,
      S().perBox,
      S().hiddenBoxes,
      null,
      "backward"
    )!;
    expect(whileHidden.tensors.get("A")!.region).toEqual(beforeA);

    S().toggleBoxHidden(1);
    const enabled = enabledPropResult(
      S().backwardRes,
      S().perBox,
      S().hiddenBoxes,
      null,
      "backward"
    )!;
    expect(enabled.tensors.get("A")!.region).not.toEqual(beforeA);
  });

  it("toggles independently of focus, in both directions", () => {
    S().toggleBoxHidden(0);
    S().hoverBox(2);
    expect(S().focusedBox).toBe(2);
    expect(S().hiddenBoxes.has(0)).toBe(true); // focusing did not unhide
    S().toggleBoxHidden(0);
    expect(S().hiddenBoxes.has(0)).toBe(false);
    expect(S().focusedBox).toBe(2); // unhiding did not steal focus
  });

  it("more than one box can be hidden at once", () => {
    S().toggleBoxHidden(0);
    S().toggleBoxHidden(2);
    expect([...S().hiddenBoxes].sort()).toEqual([0, 2]);
  });

  it("survives a move, which preserves part order", () => {
    S().toggleBoxHidden(1);
    S().hoverBox(1);
    S().moveSelection(0, 8);
    expect(S().hiddenBoxes.has(1)).toBe(true);
  });

  it("follows its tile when a removal renumbers the parts", () => {
    S().toggleBoxHidden(2);
    const hidden = selBoxes()[2];
    S().deleteBox(0);
    expect(S().hiddenBoxes).toEqual(new Set([1]));
    expect(selBoxes()[1]).toEqual(hidden);
    S().deleteBox(1);
    expect(S().hiddenBoxes.size).toBe(0);
  });

  it("survives a tile drawn beside it on the same tensor, and undoing that", () => {
    S().toggleBoxHidden(1);
    S().setSelection("C", fromBox(box([0, 8], [0, 8])), "union");
    expect(S().hiddenBoxes).toEqual(new Set([1]));
    S().undoWorkspace();
    expect(S().hiddenBoxes).toEqual(new Set([1]));
  });

  it("is dropped with its tile: cut, replaced or cleared", () => {
    S().toggleBoxHidden(0);
    // Cutting into tile 0 leaves pieces, which are new tiles.
    S().setSelection("C", fromBox(box([0, 16], [0, 64])), "subtract");
    expect(S().hiddenBoxes.size).toBe(0);

    S().toggleBoxHidden(0);
    S().setSelection("C", fromBox(selBoxes()[0]), "replace");
    expect(S().hiddenBoxes.size).toBe(0);

    S().toggleBoxHidden(0);
    S().clearSelection();
    expect(S().hiddenBoxes.size).toBe(0);
  });
});

describe("an arrow-key burst is one undo step", () => {
  beforeEach(() => {
    S().loadExample(0);
    S().setSelection("C", fromBox(box([64, 128], [0, 64])), "replace");
    // Loading the graph starts a fresh history, but replacing its seeded default
    // selection records that replacement. Reset it to isolate this key burst.
    useStore.setState({ workspaceHistory: [] });
  });

  it("repeats append no history, so the cap is not evicted", () => {
    const depth = S().workspaceHistory.length;
    S().moveSelection(0, 8); // first key of the burst
    expect(S().workspaceHistory.length).toBe(depth + 1);
    for (let i = 0; i < 30; i++) S().moveSelection(0, 8, false); // auto-repeat
    expect(S().workspaceHistory.length).toBe(depth + 1);
  });

  it("undo returns to where the burst began, not one tile back", () => {
    const start = selBoxes()[0][0].lo;
    S().moveSelection(0, 8);
    for (let i = 0; i < 5; i++) S().moveSelection(0, 8, false);
    expect(selBoxes()[0][0].lo).toBe(start + 48);
    S().undoWorkspace();
    expect(selBoxes()[0][0].lo).toBe(start);
  });

  it("the nudge buttons still record every press", () => {
    const depth = S().workspaceHistory.length;
    S().moveSelection(0, 8);
    S().moveSelection(0, 8);
    expect(S().workspaceHistory.length).toBe(depth + 2);
  });
});

describe("escape cancels the current mode, never the selection", () => {
  beforeEach(() => {
    S().loadExample(0);
    S().setDirection("backward");
    S().setSelection("C", fromBox(box([0, 64], [0, 64])), "replace");
    S().setSelection("C", fromBox(box([128, 192], [128, 192])), "union");
  });

  it("clearFocus unpins without touching the selection", () => {
    S().togglePinBox(1);
    expect(S().pinnedBox).toBe(1);
    expect(S().focusedBox).toBe(1);

    S().clearFocus();
    expect(S().pinnedBox).toBeNull();
    expect(S().focusedBox).toBeNull();
    // the tiles survive, untouched
    expect(selBoxes()).toEqual([
      box([0, 64], [0, 64]),
      box([128, 192], [128, 192]),
    ]);
    expect(selCount()).toBe(2 * 64 * 64);
    expect(regionOf("A")).toBeDefined();
  });

  it("a pinned part outranks hovering, and survives the pointer leaving", () => {
    S().togglePinBox(0);
    S().hoverBox(1); // hovering a different row must not steal focus
    expect(S().focusedBox).toBe(0);
    S().hoverBox(null); // pointer leaves the list
    expect(S().focusedBox).toBe(0);
  });

  it("hovering works normally when nothing is pinned", () => {
    S().hoverBox(1);
    expect(S().focusedBox).toBe(1);
    S().hoverBox(null);
    expect(S().focusedBox).toBeNull();
    expect(S().pinnedBox).toBeNull();
  });

  it("clicking the pinned part again unpins it", () => {
    S().togglePinBox(1);
    S().togglePinBox(1);
    expect(S().pinnedBox).toBeNull();
    expect(S().focusedBox).toBeNull();
  });

  it("the pin survives a move, so a pinned part can be nudged repeatedly", () => {
    S().togglePinBox(1);
    S().moveSelection(0, -16);
    expect(S().pinnedBox).toBe(1);
    S().moveSelection(0, -16);
    expect(S().pinnedBox).toBe(1);
    expect(selBoxes()[1]).toEqual(box([96, 160], [128, 192]));
  });

  it("the pin is dropped when parts are removed", () => {
    S().togglePinBox(1);
    S().deleteBox(0);
    expect(S().pinnedBox).toBeNull();
    expect(S().focusedBox).toBeNull();
  });

  it("clear still exists as the explicit way to drop the selection", () => {
    S().clearSelection();
    expect(sel()).toBeNull();
    expect(S().pinnedBox).toBeNull();
  });
});

describe("tiles on different tensors coexist", () => {
  beforeEach(() => {
    // Plain GEMM: A[256,512] @ B[512,256] -> C[256,256]
    S().loadExample(0);
    S().setDirection("backward");
    S().setSelection("C", fromBox(box([0, 64], [0, 64])), "replace");
  });

  it("keeps the tile on C when a second is drawn on A", () => {
    S().setSelection("A", fromBox(box([0, 64], [0, 64])));
    expect(selTensors()).toEqual(["C", "A"]);
    expect(selBoxes()).toHaveLength(2);
  });

  it("unions both cones into the aggregate", () => {
    // C[0:64, 0:64] alone pulls A[0:64, :]
    expect(regionOf("A")!.boxes).toEqual([box([0, 64], [0, 512])]);
    // adding a tile on A itself contributes A[128:192, 0:64] as its own seed
    S().setSelection("A", fromBox(box([128, 192], [0, 64])));
    expect(regionOf("A")!.boxes).toEqual([
      box([0, 64], [0, 512]),
      box([128, 192], [0, 64]),
    ]);
  });

  it("names every seeded tensor in the merged result's roots", () => {
    S().setSelection("A", fromBox(box([0, 64], [0, 64])));
    expect(S().backwardRes!.roots.sort()).toEqual(["A", "C"]);
  });

  it("attributes one cone per part, across tensors", () => {
    S().setSelection("A", fromBox(box([128, 192], [0, 64])));
    const perBox = S().perBox!;
    expect(perBox).toHaveLength(2);
    // part 0 is the C tile: it reaches A one hop back
    expect(perBox[0].backward!.tensors.get("A")!.depth).toBe(1);
    // part 1 is the A tile: A is its own seed, and it reaches no further back
    expect(perBox[1].backward!.tensors.get("A")!.depth).toBe(0);
    expect(perBox[1].backward!.tensors.get("C")).toBeUndefined();
  });

  it("composes only within the tensor drawn on", () => {
    S().setSelection("A", fromBox(box([0, 64], [0, 64])));
    // a subtract gesture on A must not reach the part on C
    S().setSelection("A", fromBox(box([0, 64], [0, 64])), "subtract");
    expect(selTensors()).toEqual(["C"]);
  });

  it("keeps untouched parts at their index, so hues do not shuffle", () => {
    S().setSelection("A", fromBox(box([0, 64], [0, 64])));
    S().setSelection("B", fromBox(box([0, 64], [0, 64])));
    const before = selBoxes()[0];
    // redrawing on B leaves C at index 0 and A at index 1
    S().setSelection("B", fromBox(box([64, 128], [0, 64])));
    expect(selTensors()).toEqual(["C", "A", "B", "B"]);
    expect(selBoxes()[0]).toEqual(before);
  });

  it("preserves hidden state on untouched tensors", () => {
    S().toggleBoxHidden(0);
    S().setSelection("A", fromBox(box([0, 64], [0, 64])));

    expect(S().hiddenBoxes).toEqual(new Set([0]));
    expect(S().pinnedBox).toBeNull();
    expect(S().focusedBox).toBeNull();
  });

  it("remaps untouched UI state when edits on another tensor shift indices", () => {
    S().setSelection("A", fromBox(box([0, 64], [0, 64])));
    S().setSelection("B", fromBox(box([0, 64], [0, 64])));
    S().toggleBoxHidden(2); // B

    S().setSelection("A", fromBox(box([0, 64], [0, 64])), "subtract");
    expect(selTensors()).toEqual(["C", "B"]);
    expect(S().hiddenBoxes).toEqual(new Set([1]));
    expect(S().pinnedBox).toBeNull();
    expect(S().focusedBox).toBeNull();
  });

  it("moves only the anchor tensor's parts, leaving the others put", () => {
    S().setSelection("A", fromBox(box([0, 64], [0, 64])));
    const cBefore = selBoxes()[0];
    S().moveSelection(0, 64); // anchor is A: the last tensor drawn on
    expect(selBoxes()[0]).toEqual(cBefore);
    expect(selBoxes()[1]).toEqual(box([64, 128], [0, 64]));
  });

  it("moves the focused part alone, whichever tensor it is on", () => {
    S().setSelection("A", fromBox(box([0, 64], [0, 64])));
    S().togglePinBox(0); // focus the tile on C
    S().moveSelection(0, 64);
    expect(selBoxes()[0]).toEqual(box([64, 128], [0, 64]));
    expect(selBoxes()[1]).toEqual(box([0, 64], [0, 64]));
  });

  it("counts a selected tensor's own bytes as output, not intermediate", () => {
    S().setSelection("A", fromBox(box([0, 64], [0, 64])));
    const m = computeMetrics(S().resolved!, S().backwardRes!);
    // A is an input tensor, so its bytes land in inputBytes either way; C is
    // the producer output. What matters is that nothing seeded is counted as
    // an intermediate.
    expect(m.intermediateBytes.value!).toBe(0);
    expect(m.outputBytes.value!).toBeGreaterThan(0);
  });

  it("drops per-part attribution past the cap but still merges every tensor", () => {
    S().setSelection("C", fromBox(box([0, 8], [0, 8])), "replace");
    for (let i = 1; i <= MAX_PER_BOX_PROPS; i++)
      S().setSelection(i % 2 ? "A" : "C", fromBox(box([i * 8, i * 8 + 8], [0, 8])));
    expect(sel()!.parts.length).toBeGreaterThan(MAX_PER_BOX_PROPS);
    expect(S().perBox).toBeNull();
    expect(S().backwardRes!.roots.sort()).toEqual(["A", "C"]);
  });
});

describe("offered starting tiles", () => {
  beforeEach(() => {
    S().setDirection("both");
    loadExampleNamed("Plain GEMM");
  });

  it("offers the graph's result and the step before it", () => {
    const starts = startingTiles(S().resolved!, S());
    expect(starts.map((s) => s.tensorId)).toEqual(["C"]); // GEMM has no intermediate
    loadExampleNamed("Multi-head attention");
    const attention = startingTiles(S().resolved!, S());
    expect(attention).toHaveLength(2);
    const [output, previous] = attention;
    expect(S().resolved!.consumers[output.tensorId]).toHaveLength(0);
    expect(S().resolved!.tensors[previous.tensorId].producer).toBeDefined();
  });

  it("offers a tile the canvas would have snapped to, in bounds", () => {
    const [start] = startingTiles(S().resolved!, S());
    const shape = S().resolved!.tensors[start.tensorId].resolved!;
    const { rowAxis, colAxis } = viewAxes(shape);
    const tile = displayTile(shape, S().gridTile);
    start.box.forEach((interval, axis) => {
      expect(interval.lo).toBe(0);
      expect(interval.hi).toBeLessThanOrEqual(shape[axis]);
      expect(interval.hi).toBe(
        axis === rowAxis || axis === colAxis ? Math.min(tile[axis], shape[axis]) : 1
      );
    });
  });

  it("offers a single element on a grid of one", () => {
    S().setGridTile(1);
    const [start] = startingTiles(S().resolved!, S());
    start.box.forEach((interval) => {
      expect(interval.lo).toBe(0);
      expect(interval.hi).toBe(1);
    });
  });

  it("produces a selection the executor accepts", () => {
    const [start] = startingTiles(S().resolved!, S());
    S().setSelection(start.tensorId, fromBox(start.box), "replace");
    expect(selTensors()).toEqual([start.tensorId]);
    expect(S().backwardRes).not.toBeNull();
  });
});


describe("bidirectional hover probes", () => {
  it("retains both answers across view changes and clears on exit or invalid input", () => {
    S().applyDSL("A = Tensor(8, 8, dtype=float32)\nB = relu(A)\nC = relu(B)");
    S().setDirection("forward");
    S().setPreviewBox("B", box([0, 2], [0, 2]));
    const preview = S().preview;
    expect(preview?.backward?.tensors.has("A")).toBe(true);
    expect(preview?.forward?.tensors.has("C")).toBe(true);
    S().setDirection("backward");
    expect(S().preview).toBe(preview);
    S().setPreviewBox(null);
    expect(S().preview).toBeNull();
    S().setPreviewBox("B", box([0, 99], [0, 2]));
    expect(S().preview).toBeNull();
  });
});

/**
 * The compiler reports every independent error in one pass. That is only worth
 * anything if the list survives to the editor: routing through the throwing
 * `compileDSL` flattened it to the first diagnostic's message, which put the
 * author back on the fix-one-recompile loop the collecting phases exist to end.
 */
describe("source diagnostics reach the store intact", () => {
  it("keeps every diagnostic, in source order", () => {
    S().applyDSL(`A = Tensor(4, 5)
B = Tensor(9, 7)
C = matmul(A, B)
D = relu(Q)
E = softmax(C)
`);
    expect(S().diagnostics.map((d) => d.span.start.line)).toEqual([3, 4, 5]);
    expect(S().diagnostics[1].message).toMatch(/unknown tensor "Q"/);
  });

  it("carries the line structurally rather than only in the message", () => {
    S().applyDSL("A = Tensor(4)\nY = matmul(A, Nope)\n");
    const [d] = S().diagnostics;
    expect(d.span.start.line).toBe(2);
    // And the span is the narrow one, so the editor can underline the operand.
    expect(d.span.end.column - d.span.start.column).toBe("Nope".length);
  });

  it("summarises the first as loadError for callers wanting one line", () => {
    S().applyDSL("A = Tensor(4)\nY = matmul(A, Nope)\n");
    expect(S().loadError).toMatch(/^line 2: /);
  });

  it("clears both on a compile that succeeds", () => {
    S().applyDSL("A = Tensor(4)\nY = relu(A)\n");
    expect(S().diagnostics).toEqual([]);
    expect(S().loadError).toBeNull();
  });

  it("leaves the built workspace alone when the new source fails", () => {
    S().applyDSL("A = Tensor(4, 8)\nB = Tensor(8, 2)\nC = matmul(A, B)\n");
    const built = S().resolved;
    S().applyDSL("A = Tensor(4)\nY = matmul(A, Nope)\n");
    // A failed run reports, it does not tear down what is on screen.
    expect(S().resolved).toBe(built);
    expect(S().diagnostics.length).toBeGreaterThan(0);
  });
});

/**
 * Expanding a composite is the largest action in the app and sits behind its
 * smallest affordance. It replaces the written source with generated DSL, and
 * used to empty the undo stack on the way — so the shortcut sheet's promise to
 * undo was false exactly where it mattered most.
 */
describe("composite expansion is undoable", () => {
  const source = `X = Tensor(2, 4)
# a comment the author wrote
Y = softmax(X, axis=-1)
`;

  const expandFirstSoftmax = () => {
    const node = S().graph!.nodes.find((n) => n.op === "softmax")!;
    S().expandNodeInPlace(node.id);
  };

  it("replaces the composite with its primitive subgraph", () => {
    S().applyDSL(source);
    expect(S().graph!.nodes.some((n) => n.op === "softmax")).toBe(true);
    expandFirstSoftmax();
    expect(S().graph!.nodes.some((n) => n.op === "softmax")).toBe(false);
    expect(S().graph!.nodes.some((n) => n.op === "reduce")).toBe(true);
  });

  it("restores the graph, the source, and the author's own text", () => {
    S().applyDSL(source);
    expandFirstSoftmax();
    expect(S().dslText).not.toBe(source);

    S().undoWorkspace();
    expect(S().graph!.nodes.some((n) => n.op === "softmax")).toBe(true);
    // Not merely an equivalent graph: the text as written, comment included.
    expect(S().dslText).toBe(source);
    expect(S().draftText).toBe(source);
    expect(S().resolved!.tensors.Y.resolved).toEqual([2, 4]);
  });

  it("restores warnings and their source spans with the pre-expansion graph", () => {
    const warned = "M = 4\nN = 4\nA = Tensor(2, M)\nB = Tensor(N, 3)\nC = matmul(A, B)\nY = softmax(C, axis=-1)\n";
    S().applyDSL(warned);
    const diagnostics = S().diagnostics;
    expect(diagnostics).toHaveLength(1);
    expect(diagnostics[0].severity).toBe("warning");
    expandFirstSoftmax();
    S().undoWorkspace();
    expect(S().dslText).toBe(warned);
    expect(S().diagnostics).toEqual(diagnostics);
    expect(S().loadError).toBeNull();
    expect(S().resolved!.warnings).toHaveLength(1);
  });

  it("restores failed draft diagnostics without attributing them to the built source", () => {
    S().applyDSL(source);
    const draft = source + "Z = relu(Missing)\n";
    S().applyDSL(draft);
    const diagnostics = S().diagnostics;
    const loadError = S().loadError;
    expect(diagnostics[0].severity).toBe("error");
    expandFirstSoftmax();
    S().undoWorkspace();
    expect(S().dslText).toBe(source);
    expect(S().draftText).toBe(draft);
    expect(S().diagnostics).toEqual(diagnostics);
    expect(S().loadError).toBe(loadError);
  });

  it("leaves an undo entry where there was none", () => {
    S().applyDSL(source);
    expect(S().workspaceHistory).toHaveLength(0);
    expandFirstSoftmax();
    expect(S().workspaceHistory).toHaveLength(1);
    S().undoWorkspace();
    expect(S().workspaceHistory).toHaveLength(0);
  });

  it("does not keep entries that name tensors the expansion removed", () => {
    // Entries recorded before the rewrite refer to a graph that no longer
    // exists; only the one that restores it survives.
    S().applyDSL(source);
    S().setSelection("X", fromBox(box([0, 1], [0, 2])), "replace");
    expect(S().workspaceHistory.length).toBeGreaterThan(0);
    expandFirstSoftmax();
    expect(S().workspaceHistory).toHaveLength(1);
    expect(S().workspaceHistory[0].source).toBeDefined();
  });
});

/**
 * The operations list and the canvas are two views of one place in the graph,
 * and the link runs both ways: clicking a row puts a starter tile on its
 * output, and putting a tile anywhere lights the row that produced what it
 * sits on. The highlight persists — it is where the reader is working, not a
 * flash of feedback — until something supersedes it or they look elsewhere.
 */
describe("the operations list tracks where the reader is working", () => {
  const chain = "A = Tensor(8, 8)\nB = Tensor(8, 8)\nC = matmul(A, B)\nD = relu(C)\n";

  describe("which operation a tensor belongs to", () => {
    it("is its producer", () => {
      S().applyDSL(chain);
      expect(operationForTensor(S().resolved, "C")).toBe("matmul_C");
      expect(operationForTensor(S().resolved, "D")).toBe("elementwise_D");
    });

    it("is the single consumer when a graph input has one", () => {
      S().applyDSL(chain);
      // `A` is produced by nothing, but only `matmul` reads it, so there is no
      // ambiguity about which row the reader is at.
      expect(operationForTensor(S().resolved, "A")).toBe("matmul_C");
    });

    it("is nothing when several operations read the input", () => {
      S().applyDSL("X = Tensor(4, 4)\nY = relu(X)\nZ = negative(X)\n");
      // Lighting one of two would be a guess shown as a fact. No highlight is a
      // true statement; an arbitrary one is not.
      expect(operationForTensor(S().resolved, "X")).toBeNull();
    });

    it("is nothing without a graph", () => {
      expect(operationForTensor(null, "C")).toBeNull();
    });
  });

  it("lights the row for the tensor a tile is drawn on", () => {
    S().applyDSL(chain);
    S().setSelection("C", fromBox(box([0, 2], [0, 2])), "replace");
    expect(S().selectedOp).toBe("matmul_C");
  });

  it("moves to the new row when a tile is drawn elsewhere", () => {
    S().applyDSL(chain);
    S().setSelection("C", fromBox(box([0, 2], [0, 2])), "replace");
    S().setSelection("D", fromBox(box([0, 2], [0, 2])), "replace");
    expect(S().selectedOp).toBe("elementwise_D");
  });

  it("follows a tile that is moved", () => {
    S().applyDSL(chain);
    S().setSelection("A", fromBox(box([0, 2], [0, 2])), "replace");
    S().moveSelection(0, 1);
    expect(S().selectedOp).toBe("matmul_C");
  });

  it("survives view toggles, which change nothing about where you are", () => {
    S().applyDSL(chain);
    S().setSelection("C", fromBox(box([0, 2], [0, 2])), "replace");
    S().setDirection("forward");
    S().toggleEntangled();
    S().toggleBoxHidden(0);
    expect(S().selectedOp).toBe("matmul_C");
  });

  it("can be set directly, which is what clicking a row does", () => {
    S().applyDSL(chain);
    S().setSelectedOp("elementwise_D");
    expect(S().selectedOp).toBe("elementwise_D");
    S().setSelectedOp(null);
    expect(S().selectedOp).toBeNull();
  });

  it("clears with the selection", () => {
    S().applyDSL(chain);
    S().setSelection("C", fromBox(box([0, 2], [0, 2])), "replace");
    S().clearSelection();
    expect(S().selectedOp).toBeNull();
  });

  it("starts clear on a freshly loaded graph", () => {
    S().applyDSL(chain);
    expect(S().selectedOp).toBeNull();
  });
});

/* A run that changes only sizes keeps the workspace the reader arranged: card
   views here, and node placement, which the canvas carries once it has the new
   layout. The selection is reset either way - its coordinates were the old sizes'. */
describe("size-only runs", () => {
  const program = (b: number, extra = "") =>
    `B = ${b}\nN = 8\nX = Tensor(B, N, N, dtype=float32)\nY = relu(X)\n${extra}`;

  it("carries card views and flags the placement for the canvas", () => {
    S().applyDSL(program(4));
    S().setViewCfg("X", { projection: false, sliders: [3, 0, 0] });
    S().applyDSL(program(2));
    expect(S().placementCarry).toBe(true);
    // The slice index is clamped into the smaller batch axis rather than lost.
    expect(S().viewCfgs.X.projection).toBe(false);
    expect(S().viewCfgs.X.sliders).toEqual([1, 0, 0]);
    expect(S().selection).toBeNull();
  });

  it("keeps the reader's own moves apart from the placement it carries", () => {
    S().applyDSL(program(4));
    S().setNodeOffset("t:Y", { dx: 60, dy: 20 });
    S().applyDSL(program(2));
    // The canvas holds Y where it was drawn, 10 off the new layout's place for it.
    S().carryPlacement({ "t:Y": { dx: 70, dy: 20 } });
    expect(S().nodeOffsets["t:Y"]).toEqual({ dx: 70, dy: 20 });
    expect(S().placementOffsets["t:Y"]).toEqual({ dx: 10, dy: 0 });
  });

  it("starts fresh when the graph itself changed", () => {
    S().applyDSL(program(4));
    S().setViewCfg("X", { projection: false, sliders: [3, 0, 0] });
    S().applyDSL(program(4, "Z = relu(Y)\n"));
    expect(S().placementCarry).toBe(false);
    expect(S().viewCfgs.X.projection).toBe(true);
  });

  it("clears the flag once the canvas has placed the nodes", () => {
    S().applyDSL(program(4));
    S().applyDSL(program(2));
    S().carryPlacement({ "t:X": { dx: 5, dy: 0 } });
    expect(S().placementCarry).toBe(false);
    expect(S().nodeOffsets["t:X"]).toEqual({ dx: 5, dy: 0 });
  });

  it.each([
    "X = Tensor(4, 8, dtype=float32)\nY = softmax(X, axis=0)\n",
    "X = Tensor(4, 8, dtype=float16)\nY = softmax(X, axis=-1)\n",
    "X = Tensor(2, 4, 8, dtype=float32)\nY = softmax(X, axis=-1)\n",
  ])("starts fresh for semantic changes despite identical wiring: %s", (next) => {
    S().applyDSL("X = Tensor(4, 8, dtype=float32)\nY = softmax(X, axis=-1)\n");
    S().setViewCfg("X", { projection: false, sliders: [0, 0] });
    S().applyDSL(next);
    expect(S().loadError).toBeNull();
    expect(S().placementCarry).toBe(false);
    expect(S().viewCfgs.X.projection).toBe(true);
  });
});

describe("the text diagnostics belong to", () => {
  const S = () => useStore.getState();

  it("is the text that was run, for errors and for warnings", () => {
    S().applyDSL("X = Tensor(4)\nY = relu(Q)\n");
    expect(S().diagnosticsSource).toBe("X = Tensor(4)\nY = relu(Q)\n");
    const warned = "M = 4\nN = 4\nA = Tensor(3, M)\nB = Tensor(N, 5)\nC = matmul(A, B)\n";
    S().applyDSL(warned);
    expect(S().diagnostics.map((d) => d.severity)).toEqual(["warning"]);
    expect(S().diagnosticsSource).toBe(warned);
  });

  it("does not follow the draft as it is edited", () => {
    S().applyDSL("X = Tensor(4)\nY = relu(Q)\n");
    S().setDraftText("# above\nX = Tensor(4)\nY = relu(Q)\n");
    expect(S().diagnosticsSource).toBe("X = Tensor(4)\nY = relu(Q)\n");
  });

  it("is the built source when a workspace restores with an unrun draft", () => {
    const built = "M = 4\nN = 4\nA = Tensor(3, M)\nB = Tensor(N, 5)\nC = matmul(A, B)\n";
    expect(S().restoreWorkspace({
      dsl: built, draftText: built + "# unrun\n",
      direction: "both", gridTile: null, snapToGrid: true, axisMode: "numeric", parts: null,
    })).toBe(true);
    expect(S().diagnosticsSource).toBe(built);
    expect(S().draftText).not.toBe(S().diagnosticsSource);
  });
});
