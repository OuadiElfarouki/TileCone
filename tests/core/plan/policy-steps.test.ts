import { describe, expect, it } from "vitest";
import { closedFormsOf } from "../../../src/core/plan/closed-forms";
import { supplyOf } from "../../../src/core/plan/interfaces";
import { tilePlan, type TaskRef, type TilePlan } from "../../../src/core/plan/plan";
import { checkSteps, stagingOf, stepsOf, stepsPositionFree, taskSteps } from "../../../src/core/plan/steps";
import { box, points, unionOf, type Region } from "../../../src/core/region";
import { compileDSL } from "../../../src/parse/compiler";

const elements = (region: Region) => new Set([...points(region)].map((point) => point.join(",")));

/** The steps and epilogue must jointly read exactly the task's frontier demand. */
function checkCoverage(plan: TilePlan, task: TaskRef) {
  checkSteps(plan);
  const steps = taskSteps(plan, task);
  if (!("staging" in steps)) throw new Error(`unstaged: ${steps.reason}`);
  const all = [...stepsOf(plan, steps)];
  const supply = supplyOf(plan, task);
  const grouped = (reads: readonly { tensorId: string; region: Region }[]) => {
    const byTensor = new Map<string, Region[]>();
    for (const read of reads)
      byTensor.set(read.tensorId, [...(byTensor.get(read.tensorId) ?? []), read.region]);
    return byTensor;
  };
  const stepReads = grouped([...all.flatMap((step) => step.reads), ...steps.epilogue]);
  const taskReads = grouped(supply.demand);
  expect([...stepReads.keys()].sort()).toEqual([...taskReads.keys()].sort());
  for (const [tensorId, regions] of taskReads)
    expect(elements(unionOf(stepReads.get(tensorId)!)), `reads of ${tensorId}`).toEqual(elements(unionOf(regions)));
  return { steps, all, supply };
}

describe("staging with per-consumer recomputation", () => {
  it("stages through a tiled contraction only for the consumer recomputing it", () => {
    const graph = compileDSL(`A = Tensor(5, 7, dtype=float16)
B = Tensor(7, 5, dtype=float16)
H = matmul(A, B)
Y = relu(H)
`).resolved;
    const tiles = { H: [3, 3], Y: [3, 3] };
    const usual = tilePlan(graph, tiles);
    expect(stagingOf(usual, "Y").staged).toBe(false);
    const usualSupply = supplyOf(usual, { tensorId: "Y", coord: [1, 1] });
    expect(usualSupply.producers.map((p) => p.task.tensorId)).toEqual(["H"]);

    const plan = tilePlan(graph, tiles, { Y: { chunk: { k: 3 } } }, { Y: ["H"] });
    const { steps, all, supply } = checkCoverage(plan, { tensorId: "Y", coord: [1, 1] });
    expect(steps.staging.output).toBe("H");
    expect(steps.staging.steps).toBe(3); // the last reduction chunk has one element
    expect(supply.producers).toEqual([]);
    expect(supply.computes.map((c) => c.tensorId)).toEqual(["H"]);
    expect(supply.demand.map((d) => d.tensorId)).toEqual(["A", "B"]);
    expect(all.flatMap((s) => s.reads).some((r) => r.tensorId === "H")).toBe(false);
    expect(all.reduce((sum, step) => sum + step.flops.value!, 0)).toBe(2 * 2 * 2 * 7);
    // H is still independently materialized by its own family.
    expect(stagingOf(plan, "H").staged).toBe(true);
  });

  it("follows a tiled prologue through each chunk and declines a direct closed form", () => {
    const graph = compileDSL(`A = Tensor(5, 7, dtype=float16)
B = Tensor(7, 5, dtype=float16)
H = relu(A)
C = matmul(H, B)
`).resolved;
    const tiles = { H: [3, 4], C: [3, 3] };
    const usual = tilePlan(graph, tiles, { C: { chunk: { k: 3 } } });
    expect(closedFormsOf(usual, "C").status).toBe("available");

    const plan = tilePlan(graph, tiles, { C: { chunk: { k: 3 } } }, { C: ["H"] });
    const { steps, all, supply } = checkCoverage(plan, { tensorId: "C", coord: [1, 1] });
    expect(stepsPositionFree(plan, steps.staging)).toBe(false);
    expect(supply.producers).toEqual([]);
    expect(supply.computes.map((c) => c.tensorId)).toEqual(["H"]);
    expect(all.map((step) => step.needs.map((need) => need.tensorId))).toEqual([["H"], ["H"], ["H"]]);
    expect(all.flatMap((step) => step.reads).map((read) => read.tensorId)).toEqual(["A", "B", "A", "B", "A", "B"]);
    for (const [index, [lo, hi]] of [[0, [0, 3]], [1, [3, 6]], [2, [6, 7]]] as const) {
      expect(all[index].reads.map((read) => [read.tensorId, read.region.boxes])).toEqual([
        ["A", [box([3, 5], [lo, hi])]],
        ["B", [box([lo, hi], [3, 5])]],
      ]);
      expect(all[index].needs[0].region.boxes).toEqual([box([3, 5], [lo, hi])]);
    }
    expect(closedFormsOf(plan, "C")).toEqual({ status: "unavailable", reason: "fused prologue is not supported" });
  });

  it("preserves separate operand reads when a direct input also feeds a recomputed operand", () => {
    const graph = compileDSL(`A = Tensor(5, 5, dtype=float16)
H = relu(A)
C = matmul(A, H)
`).resolved;
    const plan = tilePlan(graph, { H: [3, 3], C: [3, 3] }, { C: { chunk: { k: 2 } } }, { C: ["H"] });
    const { all, supply } = checkCoverage(plan, { tensorId: "C", coord: [0, 1] });
    expect(supply.producers).toEqual([]);
    expect(supply.demand.map((d) => d.tensorId)).toEqual(["A", "A"]);
    for (const step of all) {
      expect(step.reads.map((read) => read.tensorId)).toEqual(["A", "A"]);
      expect(new Set(step.reads.map((read) => `${read.node}/${read.slot}`)).size).toBe(2);
    }
  });
});
