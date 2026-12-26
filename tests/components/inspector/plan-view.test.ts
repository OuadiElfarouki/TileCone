import { displayTile } from "../../../src/view/tensor/tiling";
import { producerPage, planReport } from "../../../src/core/plan/interfaces";
import { beforeEach, describe, expect, it } from "vitest";
import { DEFAULT_PLAN_LIMITS } from "../../../src/core/plan/limits";
import { tileFamily } from "../../../src/core/plan/tile-family";
import { box, fromBox } from "../../../src/core/region";
import { useStore } from "../../../src/state/store";
import { parseTileExtent } from "../../../src/components/inspector/PlanTileControls";
import { distinctAxisNames } from "../../../src/view/tensor/shape-label";
import { gridGeometry } from "../../../src/view/tensor/grid";
import { defaultViewCfg } from "../../../src/view/tensor/tensor-view";
import { defaultPlanTile } from "../../../src/view/tensor/seeds";
import { buildPlanPaint } from "../../../src/view/tensor/layers";
import { planElementFromCell, planGesture } from "../../../src/view/tensor/gesture";

const S = () => useStore.getState();

/* The chain of NEXT_FEATS §8, small enough to keep the tile arithmetic obvious. */
const CHAIN = `A = Tensor(16, 16)
B = Tensor(16, 16)
W = Tensor(16, 8)
C = matmul(A, B)
Y = matmul(C, W)
`;

describe("planning from the canvas", () => {
  beforeEach(() => {
    S().applyDSL(CHAIN);
  });

  it("tiles a produced tensor on first click, at the size the canvas is drawing", () => {
    const expected = defaultPlanTile(S().resolved!, "Y", S());
    S().planTaskAt("Y", [9, 2]);
    expect(S().planTiles.Y).toEqual(expected);
    expect(S().planTask).toEqual({
      tensorId: "Y",
      coord: [Math.floor(9 / expected[0]), Math.floor(2 / expected[1])],
    });
  });

  it("tiles the produced tensors a task reads, so its producers are named at once", () => {
    S().setPlanTileAt("Y", [4, 4], [9, 2]);
    // C is produced and read by Y's operation, so it is tiled with it. W is a
    // graph input and stays one.
    expect(Object.keys(S().planTiles).sort()).toEqual(["C", "Y"]);
    expect(S().planSupply!.demand.map((d) => [d.tensorId, d.supplier])).toEqual([
      ["C", "tasks"],
      ["W", "input"],
    ]);
    expect(S().planSupply!.computes).toEqual([]);
    expect(S().planSupply!.producerGroups.length).toBeGreaterThan(0);
  });

  it("tiles what a tensor reads from its own tile, and keeps that in step when it changes", () => {
    S().setPlanTileAt("Y", [4, 4], [9, 2]);
    // A task of Y reads four rows of C and the whole contracted axis.
    const k = S().resolved!.tensors.C.resolved[1];
    expect(S().planTiles.C).toEqual([4, k]);
    S().setPlanTile("Y", [5, 3]);
    expect(S().planTiles).toEqual({ Y: [5, 3], C: [5, k] });
    // One edit, one undo step.
    S().undoWorkspace();
    expect(S().planTiles).toEqual({ Y: [4, 4], C: [4, k] });
    // Extents chosen for C are C's own from then on.
    S().setPlanTile("C", [2, 2]);
    S().setPlanTile("Y", [8, 4]);
    expect(S().planTiles).toEqual({ Y: [8, 4], C: [2, 2] });
  });

  it("keeps a fused operand fused while other tasks are inspected", () => {
    S().setPlanTileAt("Y", [4, 4], [9, 2]);
    S().setPlanTile("C", null);
    S().planTaskAt("Y", [0, 0]);
    expect(Object.keys(S().planTiles)).toEqual(["Y"]);
    expect(S().planTask!.coord).toEqual([0, 0]);
  });

  it("fuses an operand whose tiling is cleared into the tasks that read it", () => {
    S().setPlanTileAt("Y", [4, 4], [9, 2]);
    S().setPlanTile("C", null);
    const supply = S().planSupply!;
    // Y's task now computes its band of C itself, reading A and B for it.
    expect(supply.demand.map((d) => [d.tensorId, d.supplier])).toEqual([
      ["A", "input"],
      ["B", "input"],
      ["W", "input"],
    ]);
    expect(supply.producerGroups).toEqual([]);
    expect(supply.computes.map((c) => [c.tensorId, c.region.boxes])).toEqual([
      ["C", [box([8, 12], [0, 16])]],
    ]);
    // Its own tile (4x4, K=16) and the band of C (4x16, K=16), two FLOPs per term.
    expect(supply.flops).toEqual({ value: 2 * 16 * (4 * 4 + 4 * 16), status: "exact", reasons: [] });

    // Tiling C again is what writes it back to memory.
    S().tilePlanTensor("C");
    expect(S().planSupply!.computes).toEqual([]);
    expect(S().planSupply!.producerGroups.length).toBeGreaterThan(0);
  });

  it("sets the tile a drag draws, and inspects the task it started in", () => {
    S().setPlanTileAt("Y", [4, 4], [9, 2]);
    expect(S().planTiles.Y).toEqual([4, 4]);
    expect(S().planTask).toEqual({ tensorId: "Y", coord: [2, 0] });
    expect(S().plan!.families.get("Y")!.count).toBe(8);
  });

  it("divides a tensor once: a later drag inspects instead of redividing", () => {
    S().setPlanTileAt("Y", [4, 4], [0, 0]);
    const tiles = { ...S().planTiles };

    // The same drag that divided an untiled tensor now only names a task.
    S().planTaskAt("Y", [9, 6]);
    expect(S().planTiles).toEqual(tiles);
    expect(S().planTask).toEqual({ tensorId: "Y", coord: [2, 1] });

    // Clearing the tiling is what allows a different one.
    S().setPlanTile("Y", null);
    S().setPlanTileAt("Y", [8, 8], [0, 0]);
    expect(S().planTiles.Y).toEqual([8, 8]);
  });

  it("keeps the plan when the canvas grid changes", () => {
    S().setPlanTileAt("Y", [4, 4], [0, 0]);
    const before = S().planSupply!.demand.map((d) => d.region.boxes);
    for (const tile of [1, null, 8, 2]) {
      S().setGridTile(tile);
      expect(S().planTiles.Y).toEqual([4, 4]);
      expect(S().planTask).toEqual({ tensorId: "Y", coord: [0, 0] });
      expect(S().planSupply!.demand.map((d) => d.region.boxes)).toEqual(before);
    }
  });

  it("ignores a graph input, which no task produces", () => {
    S().planTaskAt("A", [0, 0]);
    expect(S().planTiles).toEqual({});
    expect(S().planTask).toBeNull();
  });

  it("leaves the selection and the plan as they were around a replay", () => {
    S().setSelection("Y", fromBox(box([4, 8], [0, 4])), "replace");
    S().setPlanTileAt("Y", [4, 4], [4, 0]);
    const selection = S().selection;
    const tiles = { ...S().planTiles };
    const task = S().planTask;
    S().setInspectorTab("plan");
    S().setReplayPlayback({
      replay: { task: task!, depth: 1, frames: [], tasks: 1, steps: 1, stepTensors: [task!.tensorId], scope: { of: "family" } },
      plan: S().plan!,
      visited: 0,
      paused: false,
      exiting: false,
      opacity: 1,
    });
    S().setInspectorTab("dependencies");
    S().setInspectorTab("plan");
    expect(S().selection).toBe(selection);
    expect({ ...S().planTiles }).toEqual(tiles);
    expect(S().planTask).toEqual(task);
    S().setReplayPlayback(null);
  });

  it("names producer tasks once both sides are tiled", () => {
    S().setPlanTileAt("Y", [4, 4], [4, 0]);
    S().setPlanTile("C", [4, 4]);
    const supply = S().planSupply!;
    expect(supply.computes).toEqual([]);
    expect(producerPage(S().plan!, supply, "C", 0, 100).map((p) => p.task.coord.join(","))).toEqual(["1,0", "1,1", "1,2", "1,3"]);
    expect(producerPage(S().plan!, supply, "C", 0, 100).every((p) => p.definite)).toBe(true);
  });

  it("keeps the task on the same elements when its tensor is retiled", () => {
    S().setPlanTileAt("Y", [4, 4], [9, 2]); // tile (2, 0) covers rows 8-12
    S().setPlanTile("Y", [8, 8]);
    // Rows 8-12 now lie in tile (1, 0), which covers rows 8-16.
    expect(S().planTask).toEqual({ tensorId: "Y", coord: [1, 0] });
  });

  it("drops the task when its tensor stops being tiled", () => {
    S().setPlanTileAt("Y", [4, 4], [0, 0]);
    S().setPlanTile("Y", null);
    expect(S().planTiles.Y).toBeUndefined();
    expect(S().planTask).toBeNull();
    expect(S().planSupply).toBeNull();
  });

  it("steps the task by tiles and stops at the edge of the grid", () => {
    S().setPlanTileAt("Y", [4, 4], [0, 0]);
    S().movePlanTask(0, 1);
    expect(S().planTask!.coord).toEqual([1, 0]);
    S().movePlanTask(0, 8);
    expect(S().planTask!.coord).toEqual([3, 0]); // Y has four row tiles
    S().movePlanTask(0, -8);
    expect(S().planTask!.coord).toEqual([0, 0]);
  });

  /**
   * The Plan panel memoizes on the plan object: the family report, the
   * producer/consumer matrix and a report requested by hand are all keyed by
   * it. A new object for a tiling nobody changed threw those away and re-ran a
   * family-wide analysis on every arrow press, so identity is a contract here
   * rather than an implementation detail.
   */
  it("keeps one plan object while the tiling does not change", () => {
    S().setPlanTileAt("Y", [4, 4], [0, 0]);
    const plan = S().plan;
    expect(plan).not.toBeNull();

    S().movePlanTask(0, 1);
    expect(S().plan).toBe(plan);
    expect(S().planTask!.coord).toEqual([1, 0]); // and the task did move

    S().selectPlanTask({ tensorId: "Y", coord: [2, 0] });
    expect(S().plan).toBe(plan);

    // A step that lands on the same tile changes nothing at all.
    S().movePlanTask(0, 0);
    expect(S().plan).toBe(plan);
  });

  it("builds a new plan when the tiling does change", () => {
    S().setPlanTileAt("Y", [4, 4], [0, 0]);
    const plan = S().plan;
    S().setPlanTile("Y", [8, 8]);
    expect(S().plan).not.toBe(plan);
    // And the reused-plan path cannot outlive the graph it was checked against.
    const retiled = S().plan;
    S().applyDSL(CHAIN);
    expect(S().plan).not.toBe(retiled);
  });

  it("refuses a task the plan does not contain", () => {
    S().setPlanTileAt("Y", [4, 4], [0, 0]);
    S().setPlanTile("C", null); // C is tiled with Y; remove it to leave no tasks there
    S().selectPlanTask({ tensorId: "C", coord: [0, 0] });
    expect(S().planTask).toEqual({ tensorId: "Y", coord: [0, 0] });
    S().selectPlanTask({ tensorId: "Y", coord: [9, 9] }); // outside the grid
    expect(S().planTask).toEqual({ tensorId: "Y", coord: [0, 0] });
  });

  it("recomputes what a task reads when the tiling changes", () => {
    S().setPlanTileAt("Y", [4, 4], [0, 0]);
    const before = S().planSupply!.demand.find((d) => d.tensorId === "C")!.region.boxes[0];
    expect(before).toEqual(box([0, 4], [0, 16]));
    S().setPlanTile("Y", [8, 8]);
    expect(S().planSupply!.demand.find((d) => d.tensorId === "C")!.region.boxes[0]).toEqual(
      box([0, 8], [0, 16])
    );
  });

  it("does not let display-lattice snapping change the plan task under the pointer", () => {
    const shape = [16, 16];
    const cfg = defaultViewCfg(shape);
    const geom = gridGeometry(shape, cfg, displayTile(shape, 8), 8);
    expect(geom.rowTile).toBeGreaterThan(1);

    // The exact element is required here: a finer plan may put it in a
    // different task than the display tile's snapped lower edge.
    expect(planElementFromCell(shape, cfg, geom, { row: 6, col: 3 })).toEqual([6, 3]);
  });
});

describe("plan edits and the workspace", () => {
  beforeEach(() => {
    S().applyDSL(CHAIN);
  });

  it("undoes a plan edit like any other workspace edit", () => {
    S().setPlanTileAt("Y", [4, 4], [0, 0]); // tiles Y, and C with it
    const seeded = { ...S().planTiles };
    S().setPlanTile("C", [8, 8]);
    expect(S().planTiles.C).toEqual([8, 8]);
    S().undoWorkspace();
    expect(S().planTiles).toEqual(seeded);
    S().undoWorkspace();
    expect(S().planTiles).toEqual({});
    expect(S().planTask).toBeNull();
  });

  it("brings the Plan view forward when an undo restores a plan edit", () => {
    S().setPlanTileAt("Y", [4, 4], [0, 0]);
    S().setInspectorTab("dependencies");
    S().undoWorkspace();
    // The step back emptied the plan, which the Dependencies view cannot show.
    expect(S().inspectorTab).toBe("plan");
    expect(S().planTiles).toEqual({});
  });

  it("leaves the view alone when an undo restores only a tile edit", () => {
    S().setSelection("C", fromBox(box([0, 2], [0, 2])));
    S().setSelection("C", fromBox(box([4, 6], [0, 2])));
    S().setInspectorTab("dependencies");
    S().undoWorkspace();
    expect(S().inspectorTab).toBe("dependencies");
  });

  it("backs out of the inspected task without clearing the tilings", () => {
    S().setPlanTileAt("Y", [4, 4], [0, 0]);
    const tiles = { ...S().planTiles };
    S().selectPlanTask(null);
    expect(S().planTask).toBeNull();
    expect(S().planTiles).toEqual(tiles);
  });

  it("clears the plan when the graph is replaced, as it clears the selection", () => {
    S().planTaskAt("Y", [0, 0]);
    S().applyDSL(CHAIN.replace("W = Tensor(16, 8)", "W = Tensor(16, 4)"));
    expect(S().planTiles).toEqual({});
    expect(S().planTask).toBeNull();
    expect(S().plan).toBeNull();
  });

  it("lights the operation that computes the inspected task", () => {
    S().planTaskAt("Y", [0, 0]);
    expect(S().selectedOp).toBe(S().resolved!.tensors.Y.producer!.nodeId);
  });

  it("does not record a no-op when the current task is inspected again", () => {
    S().setPlanTileAt("Y", [4, 4], [0, 0]);
    const task = S().planTask!;
    const history = S().workspaceHistory.length;

    S().selectPlanTask({ tensorId: task.tensorId, coord: [...task.coord] });
    S().planTaskAt("Y", [1, 1]);

    expect(S().workspaceHistory).toHaveLength(history);
    expect(S().planTask).toEqual(task);
  });

  it("restores the task's operation highlight without recording an edit", () => {
    S().setPlanTileAt("Y", [4, 4], [0, 0]);
    const history = S().workspaceHistory.length;
    S().setSelectedOp(null);

    S().planTaskAt("Y", [1, 1]);

    expect(S().workspaceHistory).toHaveLength(history);
    expect(S().selectedOp).toBe(S().resolved!.tensors.Y.producer!.nodeId);
  });
});

describe("kept plans", () => {
  beforeEach(() => {
    S().applyDSL(CHAIN);
    S().setPlanTileAt("Y", [4, 4], [4, 0]); // tiles Y, and C with it
  });

  const reportOf = () => planReport(S().plan!);

  it("keeps the current tiling with its totals, once", () => {
    const report = reportOf();
    S().keepPlan(report);
    expect(S().keptPlans).toEqual([{ id: 1, tiles: S().planTiles, steps: {}, links: { C: "Y" }, total: report.total, unwritten: [] }]);
    S().keepPlan(report); // the same tiling again
    expect(S().keptPlans).toHaveLength(1);
  });

  it("keeps the outputs a plan does not write beside its totals", () => {
    S().setPlanTile("Y", null); // C alone: Y is never written
    S().keepPlan(reportOf());
    expect(S().keptPlans[0].unwritten).toEqual(["Y"]);
  });

  it("does not keep a plan with no total", () => {
    S().keepPlan(planReport(S().plan!, { limits: { ...DEFAULT_PLAN_LIMITS, familyTasks: 1 } }));
    expect(S().keptPlans).toEqual([]);
  });

  it("keeps at most two plans", () => {
    S().keepPlan(reportOf());
    S().setPlanTile("C", null);
    S().keepPlan(reportOf());
    S().setPlanTile("Y", [4, 8]);
    S().keepPlan(reportOf());
    expect(S().keptPlans.map((k) => k.id)).toEqual([1, 2]);
    S().dropKeptPlan(1);
    S().keepPlan(reportOf());
    expect(S().keptPlans.map((k) => k.id)).toEqual([2, 3]);
  });

  it("restores a kept tiling as one undoable plan edit, keeping the task on its elements", () => {
    const tiles = { ...S().planTiles };
    S().keepPlan(reportOf());
    S().setPlanTile("C", null);
    S().setPlanTile("Y", [8, 8]);
    expect(S().planTask).toEqual({ tensorId: "Y", coord: [0, 0] });

    const history = S().workspaceHistory.length;
    S().restoreKeptPlan(1);
    expect(S().planTiles).toEqual(tiles);
    expect(S().planTask).toEqual({ tensorId: "Y", coord: [0, 0] });
    expect(S().workspaceHistory).toHaveLength(history + 1);

    S().undoWorkspace();
    expect(S().planTiles).toEqual({ Y: [8, 8] });
    expect(S().keptPlans).toHaveLength(1); // keeping is not a workspace edit
  });

  it("keeps plans while the current one is cleared, and drops them with the graph", () => {
    S().keepPlan(reportOf());
    S().setPlanTile("C", null);
    S().setPlanTile("Y", null);
    expect(S().plan).toBeNull();
    expect(S().keptPlans).toHaveLength(1);

    S().applyDSL(CHAIN.replace("W = Tensor(16, 8)", "W = Tensor(16, 4)"));
    expect(S().keptPlans).toEqual([]);
  });
});

describe("the plan view's paint", () => {
  beforeEach(() => {
    S().applyDSL(CHAIN);
    S().setPlanTileAt("Y", [4, 4], [4, 0]);
    S().setPlanTile("C", [4, 4]);
  });

  const paintOf = (tensorId: string) =>
    buildPlanPaint({
      tensorId,
      rowAxis: 0,
      colAxis: 1,
      dark: false,
      plan: S().plan,
      supply: S().planSupply,
    });

  it("draws the inspected task like a placed tile", () => {
    const { layers } = paintOf("Y");
    expect(layers).toHaveLength(1);
    expect(layers[0]).toMatchObject({ outline: true, seed: true, hatch: false });
    expect(layers[0].region.boxes).toEqual([box([4, 8], [0, 4])]);
  });

  /* Under a replay the inspected task is the reference, not the subject: its
     demand recedes and its producer outlines make way for the run's, and
     both come back as the replay fades. */
  it("recedes under a replay, and returns as it fades", () => {
    const at = (recede: number) =>
      buildPlanPaint({ tensorId: "C", rowAxis: 0, colAxis: 1, dark: false, plan: S().plan, supply: S().planSupply, recede });
    const full = at(0);
    const receded = at(1);
    const fading = at(0.5);
    expect(receded.layers[0].alpha).toBeLessThan(full.layers[0].alpha / 4);
    expect(fading.layers[0].alpha).toBeGreaterThan(receded.layers[0].alpha);
    expect(fading.layers[0].alpha).toBeLessThan(full.layers[0].alpha);
    expect(receded.paint.tiles).toEqual([]);
    expect(fading.paint.tiles).toEqual(full.paint.tiles);
  });

  it("fills what the task reads and outlines the producer tiles it needs", () => {
    const { layers, paint } = paintOf("C");
    expect(layers).toHaveLength(1); // the demand, filled as needs
    expect(layers[0].region.boxes).toEqual([box([4, 8], [0, 16])]);
    expect(layers[0].outline).toBeUndefined();
    expect(paint.tiles.map((t) => t.box)).toEqual([
      box([4, 8], [0, 4]),
      box([4, 8], [4, 8]),
      box([4, 8], [8, 12]),
      box([4, 8], [12, 16]),
    ]);
    expect(paint.tiles.every((t) => t.definite)).toBe(true);
    expect(paint.lattice).toEqual({ rows: 4, cols: 4 });
  });

  it("fills an untiled tensor the task computes, with no lattice and no producers", () => {
    S().setPlanTile("C", null);
    const { layers, paint } = paintOf("C");
    expect(layers).toHaveLength(1);
    expect(layers[0].region.boxes).toEqual([box([4, 8], [0, 16])]);
    expect(paint.lattice).toBeNull();
    expect(paint.tiles).toEqual([]);
    // What it reads to compute that band is painted where it lands.
    expect(paintOf("A").layers[0].region.boxes).toEqual([box([4, 8], [0, 16])]);
  });

  it("gives a tensor the plan does not tile no lattice", () => {
    const { paint } = paintOf("W"); // a graph input: read, never tiled
    expect(paint.lattice).toBeNull();
    expect(paint.tiles).toEqual([]);
  });

  it("paints one fill for a tensor two slots read, so the overlap is not doubled", () => {
    S().applyDSL(`A = Tensor(8, 8)
X = relu(A)
C = matmul(X, X)
`);
    S().setPlanTileAt("C", [4, 4], [0, 0]);
    S().setPlanTile("X", [4, 4]);
    expect(S().planSupply!.demand).toHaveLength(2); // one per slot
    const { layers } = buildPlanPaint({
      tensorId: "X",
      rowAxis: 0,
      colAxis: 1,
      dark: false,
      plan: S().plan,
      supply: S().planSupply,
    });
    expect(layers).toHaveLength(1);
    expect(layers[0].region.boxes).toEqual([box([0, 4], [0, 8]), box([0, 8], [0, 4])]);
  });
});

describe("what a gesture in the plan view does", () => {
  const setup = (shape: number[]) => {
    const cfg = defaultViewCfg(shape);
    return { cfg, geom: gridGeometry(shape, cfg, displayTile(shape, null), 6) };
  };

  it("divides an untiled tensor at the extents drawn, snapped to the lattice", () => {
    const shape = [64, 64];
    const { cfg, geom } = setup(shape);
    const drag = { r0: 1, c0: 1, r1: 20, c1: 40 };
    const gesture = planGesture(shape, cfg, geom, drag, false);
    if (gesture.kind !== "divide") throw new Error(gesture.kind);
    // Whole cells of the drawn lattice, never the raw pointer extents.
    expect(gesture.tile.every((extent) => extent % geom.rowTile === 0)).toBe(true);
    expect(gesture.element).toEqual([1, 1]);
  });

  it("ignores the snap toggle: a tile is a quantity", () => {
    const shape = [64, 64];
    const { cfg, geom } = setup(shape);
    const drag = { r0: 0, c0: 0, r1: 3, c1: 3 };
    const snapped = planGesture(shape, cfg, geom, drag, false);
    // Same result whatever the workspace toggle says, because it is not read.
    S().setSnapToGrid(false);
    expect(planGesture(shape, cfg, geom, drag, false)).toEqual(snapped);
    S().setSnapToGrid(true);
  });

  it("inspects rather than divides once the tensor has a tiling", () => {
    const shape = [64, 64];
    const { cfg, geom } = setup(shape);
    const drag = { r0: 1, c0: 1, r1: 20, c1: 40 };
    expect(planGesture(shape, cfg, geom, drag, true)).toEqual({
      kind: "inspect",
      element: planElementFromCell(shape, cfg, geom, { row: 1, col: 1 }),
    });
  });

  it("keeps the proposed tile inside a short edge cell and divides across a boundary", () => {
    const shape = [256, 256];
    const cfg = defaultViewCfg(shape);
    const geom = gridGeometry(shape, cfg, [24, 16], 1);
    const drag = { r0: 245, c0: 70, r1: 249, c1: 73 };
    expect(planGesture(shape, cfg, geom, drag, false)).toEqual({ kind: "inspect", element: [245, 70] });
    expect(planGesture(shape, cfg, geom, { ...drag, r1: 239 }, false)).toEqual({
      kind: "divide", tile: [40, 16], element: [245, 70],
    });
  });

  it("decides each axis alone, so a drag along a short edge row keeps the full row tile", () => {
    const shape = [256, 250];
    const cfg = defaultViewCfg(shape);
    const geom = gridGeometry(shape, cfg, [24, 16], 1);
    expect(planGesture(shape, cfg, geom, { r0: 246, c0: 20, r1: 250, c1: 60 }, false)).toEqual({
      kind: "divide", tile: [24, 48], element: [246, 20],
    });
    expect(planGesture(shape, cfg, geom, { r0: 20, c0: 244, r1: 60, c1: 248 }, false)).toEqual({
      kind: "divide", tile: [72, 16], element: [20, 244],
    });
  });

  it("treats a press that did not move as inspecting the tile under it", () => {
    const shape = [64, 64];
    const { cfg, geom } = setup(shape);
    expect(planGesture(shape, cfg, geom, { r0: 5, c0: 7, r1: 5, c1: 7 }, false).kind).toBe("inspect");
  });
});

describe("per-axis plan tile controls", () => {
  it("accepts arbitrary positive safe integers on each axis", () => {
    expect(parseTileExtent(" 27 ")).toBe(27);
    expect(parseTileExtent("1")).toBe(1);
    for (const bad of ["", "0", "-4", "3.5", "1e3", "9007199254740992", "24 x 40"]) {
      expect(parseTileExtent(bad)).toBeNull();
    }
  });

  it("names axes by source names or distinct symbolic extents", () => {
    S().applyDSL(`M = 96\nK = 80\nN = 72\nA = Tensor(M, K)\nB = Tensor(K, N)\nY = matmul(A, B)`);
    expect(distinctAxisNames(S().resolved!.tensors.Y)).toEqual(["M", "N"]);
    S().applyDSL(`N = 32\nA = Tensor(N, N)\nY = relu(A)`);
    expect(distinctAxisNames(S().resolved!.tensors.Y)).toEqual(["ax0", "ax1"]);
    S().applyDSL(`A = Tensor(batch=8, seq=12)\nY = relu(A)`);
    expect(distinctAxisNames(S().resolved!.tensors.Y)).toEqual(["batch", "seq"]);
    const ambiguous = { ...S().resolved!.tensors.Y, resolved: [2, 3, 4],
      axisNames: ["ax1", "foo", "foo"], symShape: [2, 3, 4], symProven: [true, true, true] };
    expect(distinctAxisNames(ambiguous)).toEqual(["ax0", "ax1", "ax2"]);
  });

  it("defaults a tile to the displayed size on the visible axes and one elsewhere", () => {
    S().applyDSL(CHAIN);
    const resolved = S().resolved!;
    const tile = defaultPlanTile(resolved, "Y", S());
    // Y is 16x8, so the displayed tile clips to the axis rather than exceeding it.
    expect(tile).toEqual([Math.min(16, tile[0]), Math.min(8, tile[1])]);
    expect(tileFamily("Y", resolved.tensors.Y.resolved!, tile).count).toBeGreaterThan(0);

    S().applyDSL(`Q = Tensor(2, 4, 8, 8)
R = relu(Q)
`);
    // Hidden axes get one element each: one task per batch and head index.
    expect(defaultPlanTile(S().resolved!, "R", S()).slice(0, 2)).toEqual([1, 1]);
  });
});

it("draws large producer sets as exact tile-aligned ranges", () => {
  S().applyDSL("X = Tensor(100000000)\nP = relu(X)\nY = sum(P, axis=0)\n");
  S().setPlanTile("P", [1]);
  S().setPlanTileAt("Y", [], []);
  const { paint } = buildPlanPaint({ tensorId: "P", rowAxis: -1, colAxis: 0,
    dark: false, plan: S().plan, supply: S().planSupply });
  expect(paint.tiles).toEqual([{ box: [{ lo: 0, hi: 100000000 }], definite: true }]);
  expect(paint.lattice).toMatchObject({ rows: 1, cols: 1 });
});

describe("a step on the cards", () => {
  beforeEach(() => {
    S().applyDSL(CHAIN);
    S().setPlanTile("C", [8, 8]);
    S().setPlanTile("Y", [8, 4]);
    S().setPlanSteps("Y", { chunk: { k: 4 } });
    S().selectPlanTask({ tensorId: "Y", coord: [1, 0] });
  });

  const paint = (tensorId: string, withStep: boolean) =>
    buildPlanPaint({
      tensorId, rowAxis: 0, colAxis: 1, dark: false, plan: S().plan, supply: S().planSupply,
      step: withStep ? S().planStep?.reach.get(tensorId) ?? null : null,
      stepping: withStep,
    }).layers;

  it("is drawn at needs strength, outlined, over a demand that steps back", () => {
    S().setPlanStep(1);
    const plain = paint("C", false);
    const stepped = paint("C", true);
    // The whole demand is the first layer either way, and fainter while stepping.
    expect(stepped[0].region).toEqual(plain[0].region);
    expect(stepped[0].alpha).toBeLessThan(plain[0].alpha);
    expect(stepped[0].alpha).toBeGreaterThan(0);
    const step = stepped.find((layer) => layer.outline && layer.region.boxes[0][1].lo === 4)!;
    expect(step.region.boxes).toEqual([[{ lo: 8, hi: 16 }, { lo: 4, hi: 8 }]]);
    expect(step.alpha).toBe(plain[0].alpha);
    expect(step.color).toEqual(plain[0].color);
    expect(stepped.length).toBe(plain.length + 1);
  });

  it("steps the demand back on a card the step does not reach, and adds nothing to it", () => {
    S().setPlanStep(1);
    // Y holds the task's own tile; the step reads nothing there.
    const plain = paint("Y", false);
    const stepped = paint("Y", true);
    expect(stepped.length).toBe(plain.length);
  });

  it("waits while a family replay has the cards", () => {
    S().setPlanStep(1);
    const replaying = buildPlanPaint({
      tensorId: "C", rowAxis: 0, colAxis: 1, dark: false, plan: S().plan, supply: S().planSupply,
      step: S().planStep!.reach.get("C"), stepping: true, recede: 1,
    }).layers;
    expect(replaying.length).toBe(paint("C", false).length);
  });
});
