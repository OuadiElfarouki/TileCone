import { describe, expect, it } from "vitest";
import { planReport, supplyOf } from "../../../src/core/plan/interfaces";
import { frontierOf, tilePlan } from "../../../src/core/plan/plan";
import { PlanError } from "../../../src/core/plan/tile-family";
import { count } from "../../../src/core/region";
import { compileDSL } from "../../../src/parse/compiler";

const diamond = () => compileDSL(`X = Tensor()
H = relu(X)
Y = relu(H)
Z = add(H, Y)
`).resolved;

const errorCode = (fn: () => unknown) => {
  try { fn(); } catch (error) { return (error as PlanError).code; }
  return null;
};

describe("per-consumer recomputation", () => {
  it("keeps default plans equivalent and shares their read boundary", () => {
    const graph = diamond();
    const tiles = { H: [], Y: [], Z: [] };
    const implicit = tilePlan(graph, tiles);
    const empty = tilePlan(graph, tiles, {}, { Z: [] });
    expect(empty.recompute.size).toBe(0);
    expect(frontierOf(implicit, "H")).toBe(frontierOf(implicit, "Z"));
    expect(planReport(empty)).toEqual(planReport(implicit));
    expect(supplyOf(empty, { tensorId: "Z", coord: [] })).toEqual(supplyOf(implicit, { tensorId: "Z", coord: [] }));
    expect(errorCode(() => frontierOf(implicit, "X"))).toBe("PLAN_UNPLANNED");
  });

  it("lets one consumer recompute H while another reads H's materialized tasks", () => {
    const plan = tilePlan(diamond(), { H: [], Y: [], Z: [] }, {}, { Z: ["H"] });
    const z = supplyOf(plan, { tensorId: "Z", coord: [] });
    expect(z.producers.map((p) => p.task.tensorId)).toEqual(["Y"]);
    expect(z.computes.map((c) => c.tensorId)).toEqual(["H"]);
    expect(z.demand.map((d) => [d.tensorId, d.supplier])).toEqual([["X", "input"], ["Y", "tasks"]]);
    const y = supplyOf(plan, { tensorId: "Y", coord: [] });
    expect(y.producers.map((p) => p.task.tensorId)).toEqual(["H"]);
    expect(y.computes).toEqual([]);
    // H still materializes; Z computes H again. Every value is f32.
    expect(planReport(plan).total).toMatchObject({
      tasks: 3,
      dependencies: { value: 2, status: "exact" },
      flops: { value: 4, status: "exact" },
      recomputed: { value: 1, status: "exact" },
      read: { value: 16, status: "exact" },
      readDistinct: { value: 12, status: "exact" },
      written: { value: 12, status: "exact" },
    });
  });

  it("computes a shared operand once per task, preserving both operand slots", () => {
    const graph = compileDSL("X = Tensor(5)\nH = relu(X)\nY = add(H, H)").resolved;
    const plan = tilePlan(graph, { H: [2], Y: [2] }, {}, { Y: ["H"] });
    const supply = supplyOf(plan, { tensorId: "Y", coord: [0] });
    expect(supply.producers).toEqual([]);
    expect(supply.computes).toHaveLength(1);
    expect(count(supply.computes[0].region)).toBe(2);
    expect(supply.demand).toHaveLength(1); // H's read of X, computed once.
    expect(supply.flops).toMatchObject({ value: 4, status: "exact" });
    expect(planReport(plan).total).toMatchObject({
      flops: { value: 15, status: "exact" },
      recomputed: { value: 5, status: "exact" },
      written: { value: 40, status: "exact" },
    });
  });

  it("preserves tail tiles and counts every declared producer even when all readers bypass it", () => {
    const graph = compileDSL("X = Tensor(5, 3)\nH = relu(X)\nY = relu(H)").resolved;
    const plan = tilePlan(graph, { H: [2, 2], Y: [2, 2] }, {}, { Y: ["H"] });
    const tail = supplyOf(plan, { tensorId: "Y", coord: [2, 1] });
    expect(tail.producers).toEqual([]);
    expect(count(tail.computes[0].region)).toBe(1);
    expect(tail.flops).toMatchObject({ value: 2, status: "exact" });
    expect(planReport(plan).total).toMatchObject({
      tasks: 12,
      flops: { value: 45, status: "exact" },
      recomputed: { value: 15, status: "exact" },
      written: { value: 120, status: "exact" },
    });
  });

  it("validates structurally even when a consumer has no output elements", () => {
    const graph = compileDSL("X = Tensor(3)\nH = relu(X)\nY = H[0:0]").resolved;
    const plan = tilePlan(graph, { H: [2], Y: [1] }, {}, { Y: ["H"] });
    expect(plan.families.get("Y")!.count).toBe(0);
    expect(planReport(plan).total).toMatchObject({
      tasks: 2,
      flops: { value: 3, status: "exact" },
      recomputed: { value: 0, status: "exact" },
      written: { value: 12, status: "exact" },
    });
  });
});

describe("checked recomputation policies", () => {
  const graph = compileDSL(`X = Tensor(3)
H = relu(X)
Y = relu(H)
Z = relu(Y)
U = relu(X)
`).resolved;
  const tiles = { H: [2], Y: [2], Z: [2], U: [2] };

  it("rejects unknown, graph-input, self, duplicate, unrelated and untiled targets", () => {
    for (const targets of [["missing"], ["X"], ["Z"], ["Y", "Y"], ["U"]])
      expect(errorCode(() => tilePlan(graph, tiles, {}, { Z: targets }))).toBe("PLAN_POLICY");
    expect(errorCode(() => tilePlan(graph, { Z: [2] }, {}, { Z: ["Y"] }))).toBe("PLAN_POLICY");
    expect(errorCode(() => tilePlan(graph, tiles, {}, { X: [] }))).toBe("PLAN_UNPLANNED");
  });

  it("rejects a target hidden behind a retained materialization and applies all bypasses together", () => {
    expect(errorCode(() => tilePlan(graph, tiles, {}, { Z: ["H"] }))).toBe("PLAN_POLICY");
    const targets = ["Y", "H"];
    const plan = tilePlan(graph, tiles, {}, { Z: targets });
    targets.length = 0;
    expect([...plan.recompute.get("Z")!]).toEqual(["H", "Y"]);
    expect(frontierOf(plan, "Z")).toEqual(["U", "X", "Z"]);
    expect(supplyOf(plan, { tensorId: "Z", coord: [1] }).computes.map((c) => c.tensorId)).toEqual(["H", "Y"]);
    expect(frontierOf(plan, "Y")).toContain("H");
  });

  it("accepts a target reachable along an unblocked path even if another path stops at a materialization", () => {
    const plan = tilePlan(diamond(), { H: [], Y: [], Z: [] }, {}, { Z: ["H"] });
    expect(plan.recompute.get("Z")!.has("H")).toBe(true);
  });
});
