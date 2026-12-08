/**
 * A sweep of plans under a stated budget (SYSTEM.md §Sweep): enumerate tiled sets, tile
 * extents and chunks, keep the plans within `stepBytes` (and `accumulatorBytes` when given),
 * and return the ones no other candidate beats on the ranking key.
 *
 * The search rests on separability: with the set of tiled tensors fixed, each tensor's
 * figures depend only on its own tile and chunks, so tensors are measured alone and
 * combined under a prune. That argument needs exact figures, so a set with any inexact
 * figure is not searched (`setsInexact`). Every row is re-evaluated whole by `planReport`,
 * and a disagreement with the figures it was ranked by throws.
 */

import { graphOutputs, type ResolvedGraph } from "../graph";
import { type Figure, layoutsOf } from "../metrics";
import type { BoundedCone } from "../propagate";
import { planReport, taskSupplyOf, type Work } from "./interfaces";
import { planLimitsOf, type PlanLimits } from "./limits";
import { type StepSpec, type TaskRef, taskDemand, tilePlan } from "./plan";
import { axisSteps, payloadOf, type Staged, stagingOf, stepOf, stepPayload, stepsPositionFree, taskSteps } from "./steps";
import { PlanError, range, tiles as tilesOf, wholeTile } from "./tile-family";

export type Budget = Readonly<{
  /** Bytes a task may hold of its operands at a time: the limit on what one
   * step of its contraction reads. Epilogue reads are not counted. */
  stepBytes: number;
  /** Bytes an accumulator may take, when the caller bounds it. */
  accumulatorBytes?: number;
}>;

export type SweepOptions = Readonly<{
  budget: Budget;
  /**
   * The sets of tiled tensors to consider; an empty set is ignored. Left out:
   * every graph output tiled, and each computed intermediate that is not a
   * view either tiled or fused - all combinations for up to
   * `limits.sweepAllFusionsUpTo` such intermediates, and otherwise none of
   * them, each alone, and all of them. A single set given here is searched
   * under `limits.sweepWorkOneSet` rather than `limits.sweepWork`.
   */
  tiled?: readonly (readonly string[])[];
  /**
   * The reduction order and accumulator dtype declared per tensor. The sweep
   * chooses chunks and nothing else about a tensor's steps, so a declaration
   * is kept as given: the accumulator is measured in the declared dtype and
   * every row carries the declaration. One that does not fit a set - the
   * tensor's tasks perform another contraction there, or none - is left out
   * for that set, and the tensor takes the defaults.
   */
  declared?: Readonly<Record<string, Pick<StepSpec, "order" | "accumulator">>>;
  /** The sweep's bounds; the `sweep*` fields apply here. */
  limits?: PlanLimits;
}>;

export type SweepRow = Readonly<{
  tiles: Record<string, number[]>;
  /** Chunks per staged tensor; a tensor taken in one step has no entry. */
  steps: Record<string, StepSpec>;
  /** `planReport` of this plan, evaluated on its own. */
  total: Work;
  unwritten: string[];
  /** The largest step payload among the plan's tiled tensors. */
  stepBytes: number;
  /** The largest accumulator, or null where no tiled tensor has one. */
  accumulatorBytes: number | null;
  perTensor: Record<
    string,
    {
      stepsPerTask: number;
      stepBytes: number;
      accumulatorBytes: number | null;
      /** The chunking was chosen from a capped search: one with fewer steps
       * may exist among the chunkings left out. */
      chunkingCapped: boolean;
    }
  >;
}>;

export type Sweep = Readonly<{
  budget: Budget;
  /** Not beaten on recomputed FLOPs, bytes read and written, the largest
   * task's FLOPs, step payload, total FLOPs and distinct bytes read and
   * written; ordered by those, in that order. */
  rows: readonly SweepRow[];
  /** Counts of tile extents are over the sets that were searched. */
  counts: Readonly<{
    /** Sets of tiled tensors searched, and how many there are in all. */
    fusionSets: number;
    fusionSetsTotal: number;
    /** Sets not searched because a figure in them is not exact. */
    setsInexact: number;
    /** Sets not searched because the work limit was reached. */
    setsSkipped: number;
    /** Tile extents measured, over all tensors and sets. */
    measured: number;
    /** Tile extents left unmeasured: more tasks than `limits.sweepFamilyTasks`. */
    overTasks: number;
    /** Tile extents with no chunking within the budget. */
    overBudget: number;
    /** Tile extents whose fitting chunkings all need more step evaluations
     * than `limits.sweepStepEvaluations`: within the budget or not is not known. */
    overSteps: number;
    /** Tile extents that are candidates by a chunking chosen from a search
     * capped at `limits.sweepChunkings`, the smallest chunks of each axis left out: a
     * left-out chunking may have fewer steps or a smaller payload. */
    chunkingsCapped: number;
    /** Extents of a capped search where only a left-out chunking fits. They
     * are not candidates, and are not over the budget either. */
    cappedUnresolved: number;
    /** Partial combinations dropped past `limits.sweepPlans` while building candidates. */
    combinationsDropped: number;
    /** Unbeaten candidates, of which `rows` holds the first `limits.sweepRows`. */
    unbeaten: number;
  }>;
}>;

/** Powers of two below an extent, and the extent itself. */
export function extentOptions(extent: number): number[] {
  const out: number[] = [];
  for (let e = 1; e < extent; e *= 2) out.push(e);
  out.push(extent);
  return out;
}

/** One item from each list, every combination, in row-major order. Lazy:
 * tile choices grow exponentially with rank, so a work limit can stop the
 * search without allocating the whole space. */
function* choices<T>(lists: readonly (readonly T[])[]): Generator<T[]> {
  for (const index of range(lists.map(() => 0), lists.map((list) => list.length)))
    yield index.map((i, axis) => lists[axis][i]);
}

/** The two sums come first: a prune needs an option better on one of them. */
type Key = readonly [flops: number, read: number, largestTask: number, stepBytes: number];

/** `a` beats `b`: no worse on any key, and better on one of the first
 * `strict` keys. */
function beats(a: readonly number[], b: readonly number[], strict: number): boolean {
  let better = false;
  for (let i = 0; i < a.length; i++) {
    if (a[i] > b[i]) return false;
    if (a[i] < b[i] && i < strict) better = true;
  }
  return better;
}

function unbeaten<T>(items: readonly T[], keys: (item: T) => readonly number[], strict = Infinity): T[] {
  const keyed = items.map((item) => ({ item, key: keys(item) }));
  return keyed.filter((a) => !keyed.some((b) => b !== a && beats(b.key, a.key, strict))).map((a) => a.item);
}

const byKey = (a: readonly number[], b: readonly number[]): number => {
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return a[i] - b[i];
  return 0;
};

type Option = {
  tile: number[];
  spec: StepSpec | null;
  stepsPerTask: number;
  stepBytes: number;
  accumulatorBytes: number | null;
  chunkingCapped: boolean;
  tasks: number;
  flops: number;
  read: number;
  /** FLOPs of the family's largest task. */
  largestTask: number;
};

type ExtentCounts = {
  measured: number;
  overTasks: number;
  overBudget: number;
  overSteps: number;
  chunkingsCapped: number;
  cappedUnresolved: number;
};
const noCounts = (): ExtentCounts => ({
  measured: 0,
  overTasks: 0,
  overBudget: 0,
  overSteps: 0,
  chunkingsCapped: 0,
  cappedUnresolved: 0,
});

/** Thrown out of a measurement when a figure is not exact; the set is then
 * not searched. */
class Inexact extends Error {}
/** Thrown when the sweep's work limit is reached. */
class OutOfWork extends Error {}

const exactly = (f: Figure): number => {
  if (f.status !== "exact") throw new Inexact();
  return f.value;
};

/** Every chunking of the reduced axes, fewest steps first. Past the cap the
 * smallest chunks of every axis are left out, so the whole axis always stays. */
function chunkingsOf(reduced: Staged["reduced"], cap: number): { list: { chunks: number[]; steps: number }[]; capped: boolean } {
  const perAxis = reduced.map((axis) => extentOptions(axis.extent).reverse());
  let capped = false;
  while (perAxis.reduce((n, list) => n * list.length, 1) > cap) {
    const longest = perAxis.reduce((best, list, i) => (list.length > perAxis[best].length ? i : best), 0);
    perAxis[longest].pop();
    capped = true;
  }
  const list = [...choices(perAxis)]
    .map((chunks) => ({
      chunks,
      steps: chunks.reduce((n, c, i) => n * axisSteps(reduced[i].extent, c), 1),
    }))
    .sort((a, b) => a.steps - b.steps);
  return { list, capped };
}

type Declared = Pick<StepSpec, "order" | "accumulator">;

/** A tensor's declaration where it fits the set's tiling, else none. */
function declaredFor(
  graph: ResolvedGraph,
  tiles: Record<string, number[]>,
  tensorId: string,
  declared: SweepOptions["declared"]
): Declared | undefined {
  const given = declared?.[tensorId];
  if (!given || (given.order === undefined && given.accumulator === undefined)) return undefined;
  const spec: Declared = {
    ...(given.order === undefined ? {} : { order: given.order }),
    ...(given.accumulator === undefined ? {} : { accumulator: given.accumulator }),
  };
  try {
    stagingOf(tilePlan(graph, tiles, { [tensorId]: spec }), tensorId);
    return spec;
  } catch (e) {
    if (e instanceof PlanError && e.code === "PLAN_STEPS") return undefined;
    throw e;
  }
}

/** The sweep limits `measure` reads, and the work left, shared across calls. `weight` is what
 * one task or step evaluation costs in work units: the number of operations in the graph,
 * since a cone visits each. */
type MeasureLimits = { familyTasks: number; stepEvaluations: number; chunkings: number; weight: number; work: { left: number } };

/**
 * One tile extent of one tensor, with the other tiled tensors at their full
 * extent - which they do not affect. Null when it is not a candidate, with the
 * reason counted. Throws `Inexact` on a figure that is not exact, and
 * `OutOfWork` at the work limit.
 */
function measure(
  graph: ResolvedGraph,
  others: Record<string, number[]>,
  tensorId: string,
  tile: number[],
  declared: Declared | undefined,
  budget: Budget,
  limits: MeasureLimits,
  counts: ExtentCounts
): Option | null {
  const spend = (n: number) => {
    limits.work.left -= n * limits.weight;
    if (limits.work.left < 0) throw new OutOfWork();
  };
  // Even a candidate rejected before measurement costs a visit. Otherwise a
  // high-rank family can walk millions of rejected tiles without spending work.
  spend(1);
  const tiles = { ...others, [tensorId]: tile };
  const plan = tilePlan(graph, tiles, declared ? { [tensorId]: declared } : {});
  const family = plan.families.get(tensorId)!;
  if (family.count > limits.familyTasks) {
    counts.overTasks++;
    return null;
  }
  spend(family.count);
  counts.measured++;
  const staging = stagingOf(plan, tensorId);
  const tasks: TaskRef[] = [...tilesOf(family)].map((coord) => ({ tensorId, coord }));

  // One pass over the tasks: the family's sums, and what is the largest over
  // tasks - the whole demand of a task without steps, the accumulator of one
  // with them. Each task's cone is computed once and kept for the chunk search.
  const cones: BoundedCone[] = [];
  let flops = 0;
  let largestTask = 0;
  let read = 0;
  let wholeBytes = 0;
  let accumulatorBytes = 0;
  for (const task of tasks) {
    const cone = taskDemand(plan, task);
    cones.push(cone);
    const supply = taskSupplyOf(plan, task, cone);
    const taskFlops = exactly(supply.flops);
    flops += taskFlops;
    largestTask = Math.max(largestTask, taskFlops);
    const bytes = exactly(payloadOf(plan, supply.demand).bytes);
    read += bytes;
    wholeBytes = Math.max(wholeBytes, bytes);
    if (staging.staged) {
      const steps = taskSteps(plan, task, cone);
      if ("staging" in steps) accumulatorBytes = Math.max(accumulatorBytes, exactly(steps.accumulator.bytes));
    }
  }

  type Chosen = Pick<Option, "spec" | "stepsPerTask" | "stepBytes" | "accumulatorBytes" | "chunkingCapped">;
  let chosen: Chosen | null = null;
  if (!staging.staged) {
    if (wholeBytes <= budget.stepBytes)
      chosen = { spec: null, stepsPerTask: 1, stepBytes: wholeBytes, accumulatorBytes: null, chunkingCapped: false };
    else counts.overBudget++;
  } else if (budget.accumulatorBytes !== undefined && accumulatorBytes > budget.accumulatorBytes) {
    counts.overBudget++;
  } else {
    const { reduced } = staging;
    // Position-free steps (`stepsPositionFree`): the first task's first step is the largest,
    // and it alone is measured. A family of no tasks (an empty output axis) probes none:
    // every chunking reads nothing, and the fewest steps wins, as `familyPayload` reports it.
    const positionFree = stepsPositionFree(plan, staging);
    const probed = positionFree ? (tasks.length ? [0] : []) : tasks.map((_, i) => i);

    const specOf = (chunks: number[]): StepSpec | null =>
      chunks.every((c, i) => c === reduced[i].extent)
        ? declared ?? null
        : {
            ...declared,
            chunk: Object.fromEntries(reduced.flatMap((axis, i) => (chunks[i] === axis.extent ? [] : [[axis.label, chunks[i]]]))),
          };
    /** The largest payload of a chunking over every probed task and step, or
     * null as soon as one is over the budget. */
    const payloadWithin = (spec: StepSpec | null, steps: number): number | null => {
      const stagedPlan = spec && spec !== declared ? tilePlan(graph, tiles, { [tensorId]: spec }) : plan;
      let largest = 0;
      for (const i of probed) {
        const taskOf = taskSteps(stagedPlan, tasks[i], cones[i]);
        if (!("staging" in taskOf)) throw new Error(`"${tensorId}" lost its steps under a chunking`);
        for (let index = 0; index < (positionFree ? 1 : steps); index++) {
          spend(1);
          largest = Math.max(largest, exactly(stepPayload(stagedPlan, stepOf(stagedPlan, taskOf, index)).bytes));
          if (largest > budget.stepBytes) return null;
        }
      }
      return largest;
    };

    const { list, capped } = chunkingsOf(reduced, limits.chunkings);
    // Fewest steps first; among the chunkings with as few steps as the first
    // that fits, the smallest payload, then the order tried.
    let tooMuchWork = false;
    let best: { spec: StepSpec | null; steps: number; stepBytes: number } | null = null;
    for (const { chunks, steps } of list) {
      if (best && steps > best.steps) break;
      if (!positionFree && tasks.length * steps > limits.stepEvaluations) {
        // Later chunkings have at least as many steps, so none can be tried.
        tooMuchWork = true;
        break;
      }
      const spec = specOf(chunks);
      const stepBytes = payloadWithin(spec, steps);
      if (stepBytes !== null && (!best || stepBytes < best.stepBytes)) best = { spec, steps, stepBytes };
    }
    if (best) {
      if (capped) counts.chunkingsCapped++;
      chosen = { spec: best.spec, stepsPerTask: best.steps, stepBytes: best.stepBytes, accumulatorBytes, chunkingCapped: capped };
    } else if (tooMuchWork) {
      counts.overSteps++;
    } else if (capped) {
      // Nothing tried fits. The smallest payload of all is one element per
      // reduced axis, which the cap may have left out: if that fits, the
      // extent is within the budget by a chunking this search did not reach.
      // An empty axis has no element to take one of; it stays whole.
      const ones = reduced.map((axis) => Math.min(1, axis.extent));
      const steps = reduced.reduce((n, axis, i) => n * axisSteps(axis.extent, ones[i]), 1);
      if (!positionFree && tasks.length * steps > limits.stepEvaluations) counts.overSteps++;
      else if (payloadWithin(specOf(ones), steps) !== null) counts.cappedUnresolved++;
      else counts.overBudget++;
    } else counts.overBudget++;
  }
  if (!chosen) return null;
  return { tile, ...chosen, tasks: family.count, flops, read, largestTask };
}

/** The sets of tiled tensors searched by default, and how many exist. */
function fusionSets(graph: ResolvedGraph, allFusionsUpTo: number): { sets: string[][]; total: number } {
  const outputs = graphOutputs(graph).map((t) => t.id).sort();
  const { views } = layoutsOf(graph);
  const candidates = Object.values(graph.tensors)
    .filter((t) => t.producer && !outputs.includes(t.id) && !views.has(t.producer.nodeId))
    .map((t) => t.id)
    .sort();
  const total = 2 ** candidates.length;
  const subsets: string[][] =
    candidates.length <= allFusionsUpTo
      ? [...choices(candidates.map((id) => [[], [id]]))].map((parts) => parts.flat())
      : [[], ...candidates.map((id) => [id]), candidates];
  return { sets: subsets.map((subset) => [...outputs, ...subset].sort()), total };
}

type Partial = { options: Option[]; key: Key };

/**
 * The last two keys are constants of a fusion set: they separate plans of
 * different sets only, and come last so they order nothing within one. They
 * are what the time bound reads besides the largest task, so a plan beaten on
 * this key has a bound at least as large under any rates.
 */
type Candidate = {
  tiles: Record<string, number[]>;
  steps: Record<string, StepSpec>;
  options: Record<string, Option>;
  key: [recomputed: number, moved: number, largestTask: number, stepBytes: number, flops: number, movedDistinct: number];
};

export function sweepPlans(graph: ResolvedGraph, options: SweepOptions): Sweep {
  const { budget } = options;
  const limits = planLimitsOf(options);
  // The internal reports measure a family under the sweep's own task limit.
  // Rows keep a report's total and unwritten outputs, never its fan-out, so
  // the reports skip counting it.
  const reportLimits: PlanLimits = { ...limits, familyTasks: limits.sweepFamilyTasks, familyDependencies: 1 };
  for (const [name, n] of [["step budget", budget.stepBytes], ["accumulator budget", budget.accumulatorBytes ?? 1]] as const)
    if (!(n >= 1) || !Number.isFinite(n)) throw new PlanError("PLAN_BUDGET", `the ${name} must be a positive number`);

  // A given set is checked as a tiling, each tensor once, and a set given
  // twice is searched once.
  let searched: { sets: string[][]; total: number };
  if (options.tiled) {
    const seen = new Set<string>();
    const sets: string[][] = [];
    for (const given of options.tiled) {
      const set = [...new Set(given)].sort();
      for (const id of set)
        if (!graph.tensors[id]) throw new PlanError("PLAN_UNKNOWN_TENSOR", `unknown tensor "${id}"`);
      tilePlan(graph, Object.fromEntries(set.map((id) => [id, wholeTile(graph.tensors[id].resolved)])));
      const key = set.join("\u0000");
      if (set.length && !seen.has(key)) {
        seen.add(key);
        sets.push(set);
      }
    }
    searched = { sets, total: sets.length };
  } else {
    const all = fusionSets(graph, limits.sweepAllFusionsUpTo);
    searched = { sets: all.sets.filter((set) => set.length), total: all.total };
  }

  const counts = noCounts();
  // One given set is the whole search, so it gets the larger work bound (see
  // `PlanLimits.sweepWorkOneSet`).
  const workBound = options.tiled && searched.sets.length === 1 ? limits.sweepWorkOneSet : limits.sweepWork;
  const measureLimits: MeasureLimits = {
    familyTasks: limits.sweepFamilyTasks,
    stepEvaluations: limits.sweepStepEvaluations,
    chunkings: limits.sweepChunkings,
    weight: Math.max(1, graph.topo.length),
    work: { left: workBound },
  };
  const candidates: Candidate[] = [];
  let combinationsDropped = 0;
  let setsSearched = 0;
  let setsInexact = 0;
  let setsSkipped = 0;

  for (let s = 0; s < searched.sets.length; s++) {
    const set = searched.sets[s];
    const full = Object.fromEntries(set.map((id) => [id, wholeTile(graph.tensors[id].resolved)]));
    // Counted for this set only once it has been searched: a set dropped as
    // inexact or unfinished leaves no extents in the totals.
    const local = noCounts();
    const fronts: Option[][] = [];
    let once: number;
    let written: number;
    let movedDistinct: number;
    try {
      // What the set fixes whatever the tile extents: the work done once over
      // everything computed, the bytes written, and the distinct bytes read.
      // With exact demand the union of the tasks' reads is the cone of the
      // whole tiled tensors, however they are divided.
      const base = planReport(tilePlan(graph, full), { limits: reportLimits }).total;
      if (!base) throw new Inexact();
      once = exactly(base.flops) - exactly(base.recomputed);
      written = exactly(base.written);
      movedDistinct = exactly(base.readDistinct) + written;
      for (const tensorId of set) {
        const measured: Option[] = [];
        // Which contraction a tensor's tasks perform depends on the set, not
        // on the tile extents, so the declaration is checked once per set.
        const declared = declaredFor(graph, full, tensorId, options.declared);
        for (const tile of choices(wholeTile(graph.tensors[tensorId].resolved).map(extentOptions))) {
          const option = measure(graph, full, tensorId, tile, declared, budget, measureLimits, local);
          if (option) measured.push(option);
        }
        fronts.push(unbeaten(measured, (o): Key => [o.flops, o.read, o.largestTask, o.stepBytes], 2));
      }
    } catch (e) {
      if (e instanceof Inexact) {
        setsInexact++;
        continue;
      }
      if (e instanceof OutOfWork) {
        // This set and every one after it.
        setsSkipped += searched.sets.length - s;
        break;
      }
      throw e;
    }
    setsSearched++;
    for (const name of Object.keys(local) as (keyof ExtentCounts)[]) counts[name] += local[name];

    // Build combinations one tensor at a time, pruning partial ones by the
    // same rule as options. Past `limits.sweepPlans` the best by key are kept.
    let partials: Partial[] = [{ options: [], key: [0, 0, 0, 0] }];
    for (const front of fronts) {
      const grown: Partial[] = [];
      for (const partial of partials)
        for (const option of front)
          grown.push({
            options: [...partial.options, option],
            key: [
              partial.key[0] + option.flops,
              partial.key[1] + option.read,
              Math.max(partial.key[2], option.largestTask),
              Math.max(partial.key[3], option.stepBytes),
            ],
          });
      // Sorted first so the quadratic prune runs on a bounded number.
      grown.sort((a, b) => byKey(a.key, b.key));
      const bounded = grown.slice(0, 4 * limits.sweepPlans);
      const kept = unbeaten(bounded, (p) => p.key, 2);
      partials = kept.slice(0, limits.sweepPlans);
      combinationsDropped += grown.length - bounded.length + (kept.length - partials.length);
    }

    for (const { options: combo } of partials) {
      if (combo.length !== set.length) continue; // a tensor with no option: no plan
      const flops = combo.reduce((n, o) => n + o.flops, 0);
      candidates.push({
        tiles: Object.fromEntries(set.map((id, i) => [id, combo[i].tile])),
        steps: Object.fromEntries(set.flatMap((id, i) => (combo[i].spec ? [[id, combo[i].spec!]] : []))),
        options: Object.fromEntries(set.map((id, i) => [id, combo[i]])),
        key: [
          flops - once,
          combo.reduce((n, o) => n + o.read, 0) + written,
          Math.max(...combo.map((o) => o.largestTask)),
          Math.max(...combo.map((o) => o.stepBytes)),
          flops,
          movedDistinct,
        ],
      });
    }
  }

  const front = unbeaten(candidates, (c) => c.key).sort(
    (a, b) => byKey(a.key, b.key) || (JSON.stringify(a.tiles) < JSON.stringify(b.tiles) ? -1 : 1)
  );

  const rows: SweepRow[] = [];
  for (const candidate of front.slice(0, limits.sweepRows)) {
    const report = planReport(tilePlan(graph, candidate.tiles, candidate.steps), { limits: reportLimits });
    const total = report.total;
    // The figures a row is ranked by were added up per tensor; the plan's own
    // report is the check on that. A disagreement is a fault in the sweep.
    if (
      !total ||
      total.recomputed.status !== "exact" ||
      total.recomputed.value !== candidate.key[0] ||
      exactly(total.read) + exactly(total.written) !== candidate.key[1] ||
      total.largestTask.status !== "exact" ||
      total.largestTask.value !== candidate.key[2] ||
      exactly(total.flops) !== candidate.key[4] ||
      exactly(total.readDistinct) + exactly(total.written) !== candidate.key[5]
    )
      throw new Error(`the sweep ranked plan ${JSON.stringify(candidate.tiles)} by figures its report does not have`);
    const accumulators = Object.values(candidate.options).flatMap((o) => (o.accumulatorBytes === null ? [] : [o.accumulatorBytes]));
    rows.push({
      tiles: candidate.tiles,
      steps: candidate.steps,
      total,
      unwritten: report.unwritten,
      stepBytes: candidate.key[3],
      accumulatorBytes: accumulators.length ? Math.max(...accumulators) : null,
      perTensor: Object.fromEntries(
        Object.entries(candidate.options).map(([id, o]) => [
          id,
          {
            stepsPerTask: o.stepsPerTask,
            stepBytes: o.stepBytes,
            accumulatorBytes: o.accumulatorBytes,
            chunkingCapped: o.chunkingCapped,
          },
        ])
      ),
    });
  }

  return {
    budget,
    rows,
    counts: {
      fusionSets: setsSearched,
      fusionSetsTotal: searched.total,
      setsInexact,
      setsSkipped,
      ...counts,
      combinationsDropped,
      unbeaten: front.length,
    },
  };
}
