/**
 * Producer/consumer interfaces between tile families, and what a plan costs.
 *
 * A consumer task depends on a producer task when what the consumer reads of
 * the producer's tensor meets the producer's tile. The intersection is the
 * witness: the elements of that tile the consumer reads, recorded per operand
 * slot that reads them. A task reads only tiled tensors and graph inputs
 * (`plan.ts`), so every read has a supplier, and a graph input read by two
 * operations gives neither of them a producer.
 *
 * A demand region can over-approximate. A dependency found through an exact
 * demand is definite. A dependency found only through over-approximated demand
 * is possible, because the true demand may not meet that tile. No true
 * dependency is omitted, since an over-approximated region contains the true
 * one.
 */

import { sharedDemand, type SharedDemand } from "../demand";
import { graphOutputs } from "../graph";
import {
  addFigures,
  byteFigure,
  differenceFigure,
  figure,
  Figure,
  flopsOver,
  maxFigures,
  ratioFigure,
  sumFigures,
} from "../metrics";
import type { BoundedCone } from "../propagate";
import { canonicalize, count, fromBox, intersect, Region, unionOf } from "../region";
import { elementCount } from "../shapes";
import { planLimitsOf, type PlanLimits } from "./limits";
import { TaskRef, taskDemand, TilePlan } from "./plan";
import {
  PlanError,
  coordinatePage,
  tileBox,
  tileOrdinal,
  tiles,
  tileRange,
  tileVolume,
} from "./tile-family";

/**
 * What supplies a demand:
 * - `input`: a graph input, read from memory and produced by no task;
 * - `tasks`: a tiled tensor, supplied by the tasks of its family.
 */
export type Supplier = "input" | "tasks";

/** What one operand slot of one operation in the task reads of one tensor. */
export type Demand = {
  node: string;
  slot: number;
  tensorId: string;
  region: Region;
  supplier: Supplier;
};

/** A producer task that a consumer task reads from. */
export type ProducerNeed = {
  task: TaskRef;
  /** For each operand slot whose demand meets this tile, that demand intersected with the tile. */
  witnesses: { node: string; slot: number; region: Region }[];
  /** Distinct elements of the tile the consumer reads; `upper` when a witness is over-approximated. */
  used: Figure;
  /** Elements in the tile. */
  volume: number;
  /** True when some witness comes from an exact demand; false when the dependency is only possible. */
  definite: boolean;
};

/** An untiled tensor a task computes on the way to its tile, and how much of it. */
export type Computed = { tensorId: string; region: Region };

/**
 * The producer tasks a task needs on one tiled tensor, as tile coordinates.
 * Compact however many tiles it names; `producerPage` builds the per-tile
 * records for the coordinates on one page.
 */
export type ProducerGroup = {
  tensorId: string;
  /** Exact cover of the represented producer coordinates; no tile records. */
  coordinates: Region;
  /** Coordinates reached by at least one exact demand. */
  definiteCoordinates: Region;
  /** Producer tasks in `coordinates`, each counted once. */
  count: number;
  /** Producer tasks in `definiteCoordinates`. Below `count`, some producers are only possible. */
  definiteCount: number;
};

export type TaskSupply = {
  task: TaskRef;
  /** One entry per operand slot and tensor, sorted by tensor, then node, then slot. */
  demand: Demand[];
  /** Producer sets in tensor order, compact even for millions of tiles. */
  producerGroups: ProducerGroup[];
  /**
   * The untiled tensors the task computes itself, sorted by tensor. Empty when
   * its operation reads only tiled tensors and graph inputs.
   */
  computes: Computed[];
  /** FLOPs to compute the tile and everything in `computes`. */
  flops: Figure;
  /**
   * What the task computes of each tensor: its own tile, and each region in
   * `computes`. The input `flops` is measured over, and the one operand reuse
   * inside the task is counted over (`operandReads`).
   */
  work: ReadonlyMap<string, { region: Region }>;
};

/** Explicit producer records for headless callers that request the full join.
 * Interactive inspection uses TaskSupply and producerPage instead. */
export type Supply = TaskSupply & { producers: ProducerNeed[] };

export function taskSupplyOf(plan: TilePlan, task: TaskRef): TaskSupply {
  return summarizeDemand(plan, task, taskDemand(plan, task));
}

/** What one task reads, which producer tasks supply it, and what it computes. */
/** `taskSupplyOf` for a caller that already holds the task's demand cone. */
export function taskSupplyFrom(plan: TilePlan, task: TaskRef, cone: BoundedCone): TaskSupply {
  return summarizeDemand(plan, task, cone);
}

export function supplyOf(plan: TilePlan, task: TaskRef): Supply {
  return joinDemand(plan, task, taskDemand(plan, task));
}

/**
 * The join behind `supplyOf`, over any bounded cone from the task's tile to
 * the plan's frontier.
 *
 * @internal Exported so tests can join a cone computed under lowered fallback
 * thresholds, which the checked executor does not accept.
 */
export function joinDemand(
  plan: TilePlan,
  task: TaskRef,
  cone: Pick<BoundedCone, "crossings" | "tensors">
): Supply {
  const summary = summarizeDemand(plan, task, cone);
  return {
    ...summary,
    producers: summary.producerGroups.flatMap((group) => producerPage(plan, summary, group.tensorId, 0, group.count)),
  };
}

function summarizeDemand(
  plan: TilePlan,
  task: TaskRef,
  cone: Pick<BoundedCone, "crossings" | "tensors">
): TaskSupply {
  const demand: Demand[] = cone.crossings.map((c) => ({
    node: c.node,
    slot: c.slot,
    tensorId: c.tensorId,
    region: c.region,
    supplier: plan.families.has(c.tensorId) ? "tasks" : "input",
  }));

  const byTensor = new Map<string, Demand[]>();
  for (const d of demand) {
    if (d.supplier !== "tasks") continue;
    const group = byTensor.get(d.tensorId) ?? [];
    group.push(d);
    byTensor.set(d.tensorId, group);
  }
  const producerGroups = [...byTensor.keys()].sort().map((tensorId): ProducerGroup => {
    const family = plan.families.get(tensorId)!;
    const demands = byTensor.get(tensorId)!;
    const cover = (rows: Demand[]): Region => ({
      boxes: rows.flatMap((d) => d.region.boxes.map((b) => tileRange(family, b))),
      exact: true, reasons: [],
    });
    // Preserve these boxes without coarsening: this is an exact set of tile
    // coordinates for the represented demand, even when that demand is a bound.
    const coordinates = cover(demands);
    const definiteCoordinates = cover(demands.filter((d) => d.region.exact));
    return { tensorId, coordinates, definiteCoordinates, count: count(coordinates), definiteCount: count(definiteCoordinates) };
  });

  // The cone's produced tensors that are not on the frontier are the ones the
  // task computes itself. Its own tile is computed too, and is not listed.
  const computes: Computed[] = [...cone.tensors]
    .filter(([id]) =>
      id !== task.tensorId && plan.graph.tensors[id].producer && !plan.families.has(id))
    .map(([tensorId, { region }]) => ({ tensorId, region }))
    .sort((a, b) => a.tensorId.localeCompare(b.tensorId));
  const work = new Map<string, { region: Region }>(computes.map((c) => [c.tensorId, c]));
  const own = cone.tensors.get(task.tensorId);
  if (own) work.set(task.tensorId, own);

  return {
    task: { tensorId: task.tensorId, coord: [...task.coord] },
    demand,
    producerGroups,
    computes,
    flops: flopsOver(plan.graph, work).flops,
    work,
  };
}

/** Materialize witnesses only for the requested page of one producer set. */
export function producerPage(plan: TilePlan, supply: TaskSupply, tensorId: string, offset: number, limit: number): ProducerNeed[] {
  const group = supply.producerGroups.find((g) => g.tensorId === tensorId);
  if (!group) return [];
  const family = plan.families.get(tensorId)!;
  const demands = supply.demand.filter((d) => d.tensorId === tensorId);
  return [...coordinatePage(group.coordinates, offset, limit)].map((coord) => {
    const tile = fromBox(tileBox(family, coord));
    const witnesses = demands.flatMap((d) => {
      const region = intersect(d.region, tile);
      return region.boxes.length ? [{ node: d.node, slot: d.slot, region }] : [];
    });
    const used = unionOf(witnesses.map((w) => w.region));
    return {
      task: { tensorId, coord }, witnesses,
      used: figure(count(used), used.exact ? "exact" : "upper", used.reasons),
      volume: tileVolume(family, coord), definite: witnesses.some((w) => w.region.exact),
    };
  });
}

/**
 * How many consumer tasks read each tile of a planned tensor, over the tiles
 * read at all. Possible dependencies are counted with definite ones, so when
 * the row is not `exact` the tiles read and the largest count are upper
 * bounds and the smallest count is not bounded either way.
 */
export type FanOut =
  | Readonly<{ status: "measured"; tilesRead: number; min: number; max: number }>
  | Readonly<{ status: "unmeasured"; reason: string }>;

/**
 * One tensor's demand across every task of a consumer family (`SharedDemand`,
 * with the tasks as readers), and who supplies it.
 */
export type BoundaryDemand = SharedDemand & {
  supplier: Supplier;
  /** For a planned tensor, how many consumer tasks read its tiles. Null for any other supplier. */
  fanOut: FanOut | null;
};

/**
 * What a set of tasks costs, in the figures a plan is compared by. The same
 * record describes one family and the whole plan.
 */
export type Work = {
  tasks: number;
  /**
   * Producer tasks each task reads from, summed over tasks: the edges of the
   * task graph. An upper bound when some edge is only possible.
   */
  dependencies: Figure;
  /** FLOPs summed over tasks. */
  flops: Figure;
  /**
   * The FLOPs of the task that does the most work. No task can finish before
   * its own work is done, so a plan cannot finish before this task does; the
   * time bound uses it (`time-bound.ts`).
   */
  largestTask: Figure;
  /**
   * The part of `flops` that is the same work done by more than one task: an
   * untiled intermediate that several tasks compute, or a row statistic that
   * every tile across a normalised axis computes again. `flops` less the work
   * of computing everything the tasks compute once.
   */
  recomputed: Figure;
  /**
   * Bytes the tasks read, each task counted separately: no reuse between
   * tasks. A task counts an element once however many slots read it.
   */
  read: Figure;
  /** Bytes in the union of what the tasks read, tensor by tensor: each element once. */
  readDistinct: Figure;
  /** Bytes of the tiled tensors, each written once. */
  written: Figure;
  /** `flops / (read + written)`. */
  intensity: Figure;
};

export type InterfaceReport =
  | {
      status: "evaluated";
      tensorId: string;
      tasks: number;
      boundary: BoundaryDemand[];
      work: Work;
    }
  /**
   * The family has more tasks than the budget. No figures are given: a sum over
   * part of the family is a lower bound on the total, while every other figure
   * here is exact or an upper bound.
   */
  | { status: "over-budget"; tensorId: string; tasks: number; budget: number };

/**
 * One family's report, with the per-tensor unions it was built from, so a
 * plan-wide total can measure each element once across families as well.
 */
type FamilyEvaluation = {
  report: InterfaceReport;
  /** Per tensor read, the union of every task's reads. */
  reads: Map<string, Region>;
  /** Per tensor computed, including the family's own, the union of what the tasks compute. */
  computed: Map<string, Region>;
};

/** The fan-out of the tiles counted in `counts`, without spreading them into arguments. */
function fanOutOf(counts: ReadonlyMap<number, number>): FanOut {
  let min = Infinity;
  let max = 0;
  for (const n of counts.values()) {
    if (n < min) min = n;
    if (n > max) max = n;
  }
  return { status: "measured", tilesRead: counts.size, min: counts.size ? min : 0, max };
}

function evaluateFamily(plan: TilePlan, tensorId: string, limits: PlanLimits): FamilyEvaluation {
  const family = plan.families.get(tensorId);
  if (!family) throw new PlanError("PLAN_UNPLANNED", `the plan does not tile "${tensorId}"`);
  if (family.count > limits.familyTasks)
    return {
      report: { status: "over-budget", tensorId, tasks: family.count, budget: limits.familyTasks },
      reads: new Map(),
      computed: new Map(),
    };

  // Per tensor read: one region per task that reads it, each the union of
  // that task's slots, so a task counts an element once.
  type Acc = { supplier: Supplier; regions: Region[]; fanOut: Map<number, number> | null };
  const acc = new Map<string, Acc>();
  const computed = new Map<string, Region[]>();
  let flops = figure(0, "exact");
  let largestTask = figure(0, "exact");
  let edges = 0;
  let edgesExact = true;
  let fanOutCounted = true;

  for (const coord of tiles(family)) {
    const supply = taskSupplyOf(plan, { tensorId, coord });

    const perTensor = new Map<string, { supplier: Supplier; regions: Region[] }>();
    for (const d of supply.demand) {
      const entry = perTensor.get(d.tensorId) ?? { supplier: d.supplier, regions: [] };
      entry.regions.push(d.region);
      perTensor.set(d.tensorId, entry);
    }
    for (const [id, { supplier, regions }] of perTensor) {
      const a = acc.get(id) ?? {
        supplier,
        regions: [],
        fanOut: supplier === "tasks" ? new Map<number, number>() : null,
      };
      acc.set(id, a);
      a.regions.push(unionOf(regions));
    }

    // The dependency count comes from each group's size. A tile is in
    // `definiteCoordinates` exactly when an exact demand meets it, so every
    // dependency is definite when the two counts agree. Fan-out needs each
    // tile's count, so it walks the group's coordinates, without building the
    // per-tile witness records of `producerPage`, until the family passes its
    // `familyDependencies` limit; then the counts are dropped and fan-out is unmeasured.
    for (const group of supply.producerGroups) {
      edges += group.count;
      edgesExact &&= group.definiteCount === group.count;
      if (fanOutCounted && edges > limits.familyDependencies) {
        fanOutCounted = false;
        for (const a of acc.values()) a.fanOut?.clear();
      }
      if (!fanOutCounted) continue;
      const producer = plan.families.get(group.tensorId)!;
      const fanOut = acc.get(group.tensorId)!.fanOut!;
      for (const coord of coordinatePage(group.coordinates, 0, group.count)) {
        const ordinal = tileOrdinal(producer, coord);
        fanOut.set(ordinal, (fanOut.get(ordinal) ?? 0) + 1);
      }
    }

    flops = addFigures(flops, supply.flops);
    largestTask = maxFigures([largestTask, supply.flops]);
    const own = fromBox(tileBox(family, coord));
    for (const { tensorId: id, region } of [...supply.computes, { tensorId, region: own }]) {
      const regions = computed.get(id) ?? [];
      regions.push(region);
      computed.set(id, regions);
    }
  }

  const reads = new Map<string, Region>();
  // Possible dependencies are counted too, so the family is only known to
  // have more than the limit when every dependency is definite.
  const dependencyExcess = edgesExact
    ? `the family has more than ${limits.familyDependencies} dependencies`
    : `the family has more than ${limits.familyDependencies} definite or possible dependencies`;
  const boundary = [...acc.keys()].sort().map((id): BoundaryDemand => {
    const a = acc.get(id)!;
    reads.set(id, unionOf(a.regions));
    return {
      ...sharedDemand(plan.graph.tensors[id], a.regions),
      supplier: a.supplier,
      fanOut: !a.fanOut ? null
        : fanOutCounted ? fanOutOf(a.fanOut)
        : { status: "unmeasured", reason: dependencyExcess },
    };
  });

  const unions = new Map([...computed].map(([id, regions]) => [id, unionOf(regions)]));
  const tensor = plan.graph.tensors[tensorId];
  const work = workOf(plan, {
    tasks: family.count,
    dependencies: figure(edges, edgesExact ? "exact" : "upper"),
    flops,
    largestTask,
    read: sumFigures(boundary.map((b) => b.summed)),
    readDistinct: sumFigures(boundary.map((b) => b.distinct)),
    written: byteFigure(tensor, elementCount(tensor.resolved), {
      exact: true,
      reasons: [],
    }),
    computed: unions,
  });
  return {
    report: { status: "evaluated", tensorId, tasks: family.count, boundary, work },
    reads,
    computed: unions,
  };
}

/** The derived figures of a `Work`, from what was summed over its tasks. */
function workOf(
  plan: TilePlan,
  sums: Omit<Work, "recomputed" | "intensity"> & { computed: Map<string, Region> }
): Work {
  // Measured on canonical unions: tiles of one tensor merge back into few
  // boxes, which keeps a per-box cost off an exponential partition.
  const once = flopsOver(
    plan.graph,
    new Map([...sums.computed].map(([id, region]) => [id, { region: canonicalize(region) }]))
  ).flops;
  // Work done more than once is never negative. With over-approximated regions
  // both sides are upper bounds and their difference can come out below zero,
  // which states nothing: the union of widened regions can exceed their sum's
  // true share. What is then known is only that the figure is at least zero.
  const difference = differenceFigure(sums.flops, once);
  const recomputed =
    difference.value !== null && difference.value < 0 && difference.status !== "exact"
      ? figure(0, "lower", difference.reasons)
      : difference;
  return {
    tasks: sums.tasks,
    dependencies: sums.dependencies,
    flops: sums.flops,
    largestTask: sums.largestTask,
    recomputed,
    read: sums.read,
    readDistinct: sums.readDistinct,
    written: sums.written,
    intensity: ratioFigure(sums.flops, addFigures(sums.read, sums.written)),
  };
}

/**
 * Demand across every task of the family planned for `tensorId`: per boundary
 * tensor, the summed and distinct bytes read, their ratio, and the fan-out of
 * each producer tile, and the family's `Work`. Each task costs one bounded
 * query, so families with more than `limits.familyTasks` tasks are declined.
 * Fan-out costs one step per dependency and is left unmeasured past
 * `limits.familyDependencies`.
 */
export function interfaceOf(
  plan: TilePlan,
  tensorId: string,
  options: { limits?: PlanLimits } = {}
): InterfaceReport {
  return evaluateFamily(plan, tensorId, planLimitsOf(options)).report;
}

export type PlanReport = {
  /** One report per tiled tensor, in tensor-id order. */
  families: InterfaceReport[];
  /**
   * The whole plan's work, or null when some family is over budget: a total
   * over part of the plan would understate it.
   */
  total: Work | null;
  /** Graph outputs the plan does not tile, and so never writes. */
  unwritten: string[];
};

/**
 * Every family of the plan, and their total. Reads and work shared between
 * families are measured once in the distinct figures, so an intermediate two
 * families both compute counts as recomputed.
 */
export function planReport(
  plan: TilePlan,
  options: { limits?: PlanLimits } = {}
): PlanReport {
  const limits = planLimitsOf(options);
  const evaluations = [...plan.families.keys()].map((id) => evaluateFamily(plan, id, limits));
  const unwritten = graphOutputs(plan.graph)
    .map((t) => t.id)
    .filter((id) => !plan.families.has(id))
    .sort();
  const families = evaluations.map((e) => e.report);

  const works: Work[] = [];
  for (const r of families) if (r.status === "evaluated") works.push(r.work);
  if (works.length < families.length) return { families, total: null, unwritten };

  const reads = new Map<string, Region[]>();
  const computed = new Map<string, Region[]>();
  for (const e of evaluations) {
    for (const [id, region] of e.reads) reads.set(id, [...(reads.get(id) ?? []), region]);
    for (const [id, region] of e.computed) computed.set(id, [...(computed.get(id) ?? []), region]);
  }
  const total = workOf(plan, {
    tasks: works.reduce((n, w) => n + w.tasks, 0),
    dependencies: sumFigures(works.map((w) => w.dependencies)),
    flops: sumFigures(works.map((w) => w.flops)),
    largestTask: maxFigures(works.map((w) => w.largestTask)),
    read: sumFigures(works.map((w) => w.read)),
    readDistinct: sumFigures(
      [...reads].map(([id, regions]) => {
        const union = unionOf(regions);
        return byteFigure(plan.graph.tensors[id], count(union), union);
      })
    ),
    written: sumFigures(works.map((w) => w.written)),
    computed: new Map([...computed].map(([id, regions]) => [id, unionOf(regions)])),
  });
  return { families, total, unwritten };
}

/**
 * The tensors a task reads, in operand order: the task's own operation's slots
 * first, `arg0` before `arg1`, then what fused operations further upstream read,
 * nearest first. A tensor read through several slots takes its earliest.
 * Ordering by name instead put `A` (arg1) above `Y` (arg0).
 */
export function readOrder(
  demand: readonly { tensorId: string; node: string; slot: number }[],
  ownNode: string,
  topo: readonly { id: string }[]
): string[] {
  const position = new Map(topo.map((node, i) => [node.id, i]));
  const rank = (d: { node: string; slot: number }): [number, number, number] =>
    d.node === ownNode ? [0, 0, d.slot] : [1, -(position.get(d.node) ?? 0), d.slot];
  const best = new Map<string, [number, number, number]>();
  for (const d of demand) {
    const r = rank(d);
    const prior = best.get(d.tensorId);
    if (!prior || r[0] < prior[0] || (r[0] === prior[0] && (r[1] < prior[1] || (r[1] === prior[1] && r[2] < prior[2]))))
      best.set(d.tensorId, r);
  }
  return [...best].sort(([, a], [, b]) => a[0] - b[0] || a[1] - b[1] || a[2] - b[2]).map(([id]) => id);
}
