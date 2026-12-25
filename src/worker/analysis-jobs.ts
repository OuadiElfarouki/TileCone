import type { ResolvedGraph } from "../core/graph";
import { planReport, taskSupplyOf, type PlanReport } from "../core/plan/interfaces";
import { familyOf, tilePlan, type TaskRef } from "../core/plan/plan";
import { checkSteps } from "../core/plan/steps";
import { familyReplay, type FamilyReplay } from "../core/plan/replay";
import { type Sweep, type SweepOptions, sweepPlans } from "../core/plan/sweep";
import type { PlanRestoreArtifact, PlanRestoreRequest } from "./analysis-protocol";

export function planArtifact(
  graph: ResolvedGraph,
  tiles: Record<string, number[]>
): PlanReport {
  return planReport(tilePlan(graph, tiles));
}

/** Evaluate the complete restore before publishing its graph. The task uses
 * coordinate sets rather than an unbounded array of producer witnesses. */
export function planRestoreArtifact(graph: ResolvedGraph, request: PlanRestoreRequest): PlanRestoreArtifact {
  const plan = tilePlan(graph, request.tiles, request.steps);
  checkSteps(plan);
  if (request.task) familyOf(plan, request.task);
  return {
    supply: request.task ? taskSupplyOf(plan, request.task) : null,
    reports: request.kept.map((tiles, i) => {
      const kept = tilePlan(graph, tiles, request.keptSteps?.[i]);
      checkSteps(kept);
      return planReport(kept);
    }),
  };
}

/** The replay of the family `task` belongs to, under the plan `tiles` declares. */
export function replayArtifact(
  graph: ResolvedGraph,
  tiles: Record<string, number[]>,
  task: TaskRef,
  depth = 1
): FamilyReplay {
  return familyReplay(tilePlan(graph, tiles), task, { depth });
}

/** The plans within a budget that no other beats (`core/plan/sweep.ts`). */
export function sweepArtifact(graph: ResolvedGraph, options: SweepOptions): Sweep {
  return sweepPlans(graph, options);
}
