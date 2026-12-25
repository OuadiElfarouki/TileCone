import { describe, expect, it } from "vitest";
import { compileDSL } from "../../src/parse/compiler";
import { sweepPlans, type Sweep, type SweepRow } from "../../src/core/plan/sweep";
import { DEFAULT_PLAN_LIMITS } from "../../src/core/plan/limits";
import { tilePlan } from "../../src/core/plan/plan";
import { figure, type Figure } from "../../src/core/metrics";
import type { Work } from "../../src/core/plan/interfaces";
import { orderSweepRows, rowIsCurrent, sweepCaveats, sweepHeading, sweepOrderNote, sweepSummary } from "../../src/view/plan-sweep";

const counts = (over: Partial<Sweep["counts"]> = {}): Sweep["counts"] => ({
  fusionSets: 1, fusionSetsTotal: 1, setsInexact: 0, setsSkipped: 0, measured: 10, overTasks: 0, overBudget: 0,
  overSteps: 0, chunkingsCapped: 0, cappedUnresolved: 0, combinationsDropped: 0, unbeaten: 3, ...over,
});

describe("what a sweep left out", () => {
  it("is nothing when no limit bit", () => {
    expect(sweepCaveats(counts())).toEqual([]);
  });

  it("names each limit that bit, the ones that weaken the rows first", () => {
    const caveats = sweepCaveats(counts({
      fusionSets: 1, fusionSetsTotal: 128, setsSkipped: 8, setsInexact: 2, overTasks: 36, overSteps: 1,
      cappedUnresolved: 1, combinationsDropped: 5, chunkingsCapped: 3,
    }));
    expect(caveats.map((c) => c.split(":")[0].split(".")[0])).toEqual([
      "5 partial combinations dropped at the plan limit",
      "3 candidate tile extents from a capped chunk search",
      "8 fusion choices not reached within the work limit",
      "2 fusion choices not searched",
      "117 fusion choices not considered",
      "36 tile extents not measured",
      "1 tile extent left out",
      "1 tile extent left out",
    ]);
    expect(caveats[0]).toContain("not among all");
  });

  it("counts sets against the total without going negative", () => {
    expect(sweepCaveats(counts({ fusionSets: 2, fusionSetsTotal: 2 }))).toEqual([]);
  });

  it("warns about capped searches even when all accepted extents were resolved", () => {
    expect(sweepCaveats(counts({ chunkingsCapped: 1, cappedUnresolved: 0 }))).toEqual([
      "1 candidate tile extent from a capped chunk search: fewer steps or a smaller step payload may exist among untried chunkings.",
    ]);
  });

  it("describes capped candidates even when pruning or the row limit removes them", () => {
    const graph = compileDSL(`A = Tensor(4, 16, 16, 16, 16)\nB = Tensor(16, 16, 16, 16, 4)\nY = einsum("iabcd,abcdj->ij", A, B)`).resolved;
    const result = sweepPlans(graph, { budget: { stepBytes: 1e9 }, tiled: [["Y"]], limits: { ...DEFAULT_PLAN_LIMITS, sweepRows: 1 } });
    expect(result.rows).toHaveLength(1);
    expect(result.counts.chunkingsCapped).toBeGreaterThan(result.rows.length);
    const caveat = sweepCaveats(result.counts).find((text) => text.includes("capped chunk search"))!;
    expect(caveat).toContain(`${result.counts.chunkingsCapped} candidate tile extents`);
    expect(caveat).not.toContain("listed");
  });
});

describe("a closed sweep's heading", () => {
  const heading = (rows: number, over: Partial<Sweep["counts"]>) =>
    sweepHeading({ rows: Array(rows).fill({}) as Sweep["rows"], counts: counts(over) });

  it("tells nothing measured from nothing fitting", () => {
    expect(heading(0, { measured: 0, unbeaten: 0, overTasks: 12 })).toBe("nothing measured");
    expect(heading(0, { unbeaten: 0, overBudget: 10 })).toBe("none fit");
  });

  it("counts the plans, and says when a limit cut the search or the list short", () => {
    expect(heading(1, { unbeaten: 1 })).toBe("1 plan");
    expect(heading(8, { unbeaten: 8 })).toBe("8 plans");
    expect(heading(8, { unbeaten: 8, overTasks: 3 })).toBe("8 plans · partial search");
    expect(heading(8, { unbeaten: 20 })).toBe("8 of 20 plans");
    expect(heading(0, { unbeaten: 0, setsSkipped: 2 })).toBe("none fit · partial search");
  });

  it("does not report a budget finding for a program the sweep cannot measure", () => {
    const strided = compileDSL("X = Tensor(2048, dtype=float16)\nH = relu(X)\nS = H[::2]\nY = relu(S)").resolved;
    const result = sweepPlans(strided, { budget: { stepBytes: 1e9 }, tiled: [["Y"]] });
    expect(result.counts.measured).toBe(0);
    expect(sweepHeading(result)).toBe("nothing measured");
  });
});

describe("a sweep's summary and rows", () => {
  const graph = compileDSL(`A = Tensor(8, 8, dtype=float16)\nB = Tensor(8, 4, dtype=float16)\nC = matmul(A, B)\n`).resolved;
  const sweep = sweepPlans(graph, { budget: { stepBytes: 64, accumulatorBytes: 64 }, limits: { ...DEFAULT_PLAN_LIMITS, sweepRows: 2 } });

  it("says how many rows are shown of how many unbeaten", () => {
    expect(sweep.counts.unbeaten).toBeGreaterThan(2);
    expect(sweepSummary(sweep)).toContain(`the first 2 of ${sweep.counts.unbeaten} unbeaten`);
    const all = sweepPlans(graph, { budget: { stepBytes: 64, accumulatorBytes: 64 } });
    expect(sweepSummary(all)).toContain(`${all.rows.length} plans unbeaten`);
  });

  it("recognises effective tiling and steps including accumulator defaults", () => {
    const row = sweep.rows[0];
    const rowPlan = tilePlan(graph, row.tiles, row.steps);
    const current = (tiles = row.tiles, steps = row.steps) => rowIsCurrent(row, tilePlan(graph, tiles, steps), rowPlan);
    expect(current()).toBe(true);
    expect(current({}, {})).toBe(false);
    expect(current(row.tiles, { C: { ...row.steps.C, accumulator: "f16" } })).toBe(false);
    expect(current(row.tiles, { C: { ...row.steps.C, accumulator: "f32", order: ["k"] } })).toBe(true);
  });

  it("normalizes whole chunks and distinguishes reduced-axis order", () => {
    const g = compileDSL('A = Tensor(2, 3, 4, dtype=float16)\nB = Tensor(3, 4, 5, dtype=float16)\nC = einsum("ijk,jkl->il", A, B)').resolved;
    const row = { tiles: { C: [1, 2] }, steps: {} };
    const plan = tilePlan(g, row.tiles, row.steps);
    expect(rowIsCurrent(row, tilePlan(g, row.tiles, { C: { chunk: { j: 3, k: 4 }, order: ["j", "k"], accumulator: "f32" } }), plan)).toBe(true);
    expect(rowIsCurrent(row, tilePlan(g, row.tiles, { C: { order: ["k", "j"] } }), plan)).toBe(false);
    expect(rowIsCurrent(row, tilePlan(g, row.tiles, { C: { chunk: { j: 1 } } }), plan)).toBe(false);
  });

  it("handles unstaged tensors and invalid declarations without crashing", () => {
    const g = compileDSL('A = Tensor(4, 4)\nB = relu(A)').resolved;
    const row = { tiles: { B: [2, 2] }, steps: {} };
    const plan = tilePlan(g, row.tiles);
    expect(rowIsCurrent(row, tilePlan(g, row.tiles, { B: {} }), plan)).toBe(true);
    expect(rowIsCurrent(row, tilePlan(g, row.tiles, { B: { accumulator: "f32" } }), plan)).toBe(false);
  });

  it("passes on an error that is not about step declarations", () => {
    const g = compileDSL('A = Tensor(4, 4)\nB = relu(A)').resolved;
    const row = { tiles: { B: [2, 2] }, steps: {} };
    const plan = tilePlan(g, row.tiles);
    // The current plan tiles B with the row's extents, but the row's plan does
    // not tile it: staging it is not a declaration error, and is not hidden.
    expect(() => rowIsCurrent(row, plan, tilePlan(g, {}))).toThrow(/does not tile/);
  });
});

describe("the order a sweep's rows are shown in", () => {
  const exact = (value: number): Figure => figure(value, "exact");
  // A row with only the figures the time bound reads; the rest are not looked at.
  const row = (flops: Figure, bytes: number, largestTask: Figure = flops): SweepRow => {
    const total: Work = {
      tasks: 1, dependencies: exact(0), flops, largestTask, recomputed: exact(0),
      read: exact(bytes), readDistinct: exact(bytes), written: exact(0), intensity: exact(0),
    };
    return { tiles: {}, steps: {}, total, unwritten: [], stepBytes: 0, accumulatorBytes: null, perTensor: {} };
  };
  // Key order: one large task first, then two plans that spread the work.
  const rows = [row(exact(1000), 10), row(exact(1000), 20, exact(100)), row(exact(1000), 30, exact(100))];

  it("keeps the key order when no rate is stated", () => {
    expect(orderSweepRows(rows, {})).toEqual({ order: [0, 1, 2], bounds: [null, null, null], basis: "key" });
  });

  it("orders by the time bound when a rate is stated", () => {
    const ordered = orderSweepRows(rows, { flopsPerSecond: 1000, bytesPerSecond: 1, taskFlopsPerSecond: 10 });
    // Bounds: max(1, 10, 100) = 100, max(1, 20, 10) = 20, max(1, 30, 10) = 30.
    expect(ordered.basis).toBe("time-bound");
    expect(ordered.bounds).toEqual([100, 20, 30]);
    expect(ordered.order).toEqual([1, 2, 0]);
  });

  it("puts rows without a bound last, keeping their key order and ties stable", () => {
    const upper = figure(1000, "upper");
    const mixed = [row(upper, 10), row(exact(500), 10), row(upper, 10), row(exact(500), 10), row(exact(100), 10)];
    const ordered = orderSweepRows(mixed, { flopsPerSecond: 100 });
    expect(ordered.bounds).toEqual([null, 5, null, 5, 1]);
    expect(ordered.order).toEqual([4, 1, 3, 0, 2]);
  });

  it("says what the order is by", () => {
    expect(sweepOrderNote("key", 3, 3)).toBe(
      "Ordered by recomputed FLOPs, then bytes moved, then the largest task; not by speed. State a rate under the plan's totals to order by the time bound."
    );
    expect(sweepOrderNote("time-bound", 3, 3)).toBe(
      "Ordered by the time bound under the stated rates (a lower bound, not a run time), then by recomputed FLOPs and bytes moved."
    );
    expect(sweepOrderNote("time-bound", 20, 1500)).toContain(
      "moved. Only the 20 rows listed are ordered; the sweep found 1,500 unbeaten plans."
    );
    expect(sweepOrderNote("key", 20, 1500)).not.toContain("Only");
  });
});
