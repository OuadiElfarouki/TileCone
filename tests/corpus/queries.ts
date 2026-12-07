/* Short forms of the checked queries for tests. Each goes through the
   production entry point (`executeQuery`, `executeBoundedQuery`,
   `validateSelection`), so a test written with them exercises the same
   validation the app does. */
import { entangledWith, Entanglement } from "../../src/core/entangle";
import { executeBoundedQuery, executeQuery, validateSelection } from "../../src/core/executor";
import { ResolvedGraph } from "../../src/core/graph";
import { AggregateReadout, computeMetrics } from "../../src/core/metrics";
import { BoundedCone, PropResult } from "../../src/core/propagate";
import { PlanLimits } from "../../src/core/plan/limits";
import {
  InterfaceReport,
  planReport,
  ProducerNeed,
  producerPage,
  TaskSupply,
  taskSupplyFrom,
  taskSupplyOf,
} from "../../src/core/plan/interfaces";
import { TaskRef, TilePlan } from "../../src/core/plan/plan";
import { Region } from "../../src/core/region";

export const upstreamCone = (graph: ResolvedGraph, tensorId: string, region: Region): PropResult =>
  executeQuery(graph, { tensorId, region, direction: "backward" }).backward!;

export const downstreamCone = (graph: ResolvedGraph, tensorId: string, region: Region): PropResult =>
  executeQuery(graph, { tensorId, region, direction: "forward" }).forward!;

export const boundedUp = (
  graph: ResolvedGraph,
  tensorId: string,
  region: Region,
  frontier: readonly string[]
): BoundedCone => executeBoundedQuery(graph, { tensorId, region, direction: "backward", frontier });

export const boundedDown = (
  graph: ResolvedGraph,
  tensorId: string,
  region: Region,
  frontier: readonly string[]
): BoundedCone => executeBoundedQuery(graph, { tensorId, region, direction: "forward", frontier });

export const entangledAt = (graph: ResolvedGraph, tensorId: string, region: Region): Entanglement[] =>
  entangledWith(graph, tensorId, validateSelection(graph, { tensorId, region }).region);

/** Metrics of the backward cone of a region, as the inspector computes them. */
export const coneMetrics = (graph: ResolvedGraph, tensorId: string, region: Region): AggregateReadout =>
  computeMetrics(graph, upstreamCone(graph, tensorId, region));

/** A task's supply with every producer record materialised, one page per group. */
export type Supply = TaskSupply & { producers: ProducerNeed[] };

const withProducers = (plan: TilePlan, supply: TaskSupply): Supply => ({
  ...supply,
  producers: supply.producerGroups.flatMap((group) => producerPage(plan, supply, group.tensorId, 0, group.count)),
});

export const supplyOf = (plan: TilePlan, task: TaskRef): Supply => withProducers(plan, taskSupplyOf(plan, task));

/** `supplyOf` over a cone the caller computed, for instance under lowered limits. */
export const supplyFrom = (plan: TilePlan, task: TaskRef, cone: BoundedCone): Supply =>
  withProducers(plan, taskSupplyFrom(plan, task, cone));

/** One family's report, as `planReport` gives it. */
export function familyReport(plan: TilePlan, tensorId: string, options: { limits?: PlanLimits } = {}): InterfaceReport {
  const report = planReport(plan, options).families.find((f) => f.tensorId === tensorId);
  if (!report) throw new Error(`the plan does not tile "${tensorId}"`);
  return report;
}
