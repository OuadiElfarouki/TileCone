/**
 * A family's tasks, run by run: where their demand lands, how far upstream it
 * reaches through the plan's own tasks, and the part of it the inspected task
 * demands too.
 *
 * The family is walked in listing order - row-major over its grid, which is a
 * listing and not an execution order - one task per frame. A family longer
 * than `REPLAY_FRAMES` is cut into that many contiguous runs, so no task is
 * skipped; a run paints the union of its tasks, which is not a task's shape,
 * and the transport says how many tasks each run holds.
 *
 * At depth 1 a run's demand is the bounded cone of its tiles at the plan's
 * frontier: what its tasks read from tiled tensors and graph inputs, and the
 * untiled tensors they compute. A cone relates each element on its own, so it
 * is the union of those tasks' demand. Each further level follows the plan:
 * the tiled tensors read at one level are produced by the tasks whose tiles
 * meet that demand, and those tasks compute whole tiles, so the next level is
 * the bounded cone of those tiles. Deeper levels are therefore tile-aligned,
 * which is what the plan computes, rather than the element-level cone of what
 * was read. Every region is exact for the plan, or widened with its reasons.
 *
 * The overlap with the inspected task, expanded to the same depth, is the
 * element-level picture of what the family's demand rows count: the elements
 * two tasks both read are the duplicate demand between them.
 */

import { linearRangeToBoxes } from "../ops/reshape";
import { coaccessWithin } from "../entangle";
import { nodeById, producerNode, type Node } from "../graph";
import type { BoundedCone } from "../propagate";
import { getOp } from "../ops/index";
import { canonicalize, count, fromBox, intersect, isEmpty, markInexact, Region } from "../region";
import { readOrder } from "./interfaces";
import { familyOf, frontierOf, regionDemand, TaskRef, TilePlan } from "./plan";
import { coordinatePage, PlanError, tileBox, tileCoord, tileRange, tilesBox, type TileFamily } from "./tile-family";

/** What a run reaches on one tensor, and the part the inspected task reaches too. */
export type ReplayReach = {
  region: Region;
  shared: Region | null;
  /** The nearest level the run reaches this tensor at: 1 for its own tasks' demand. */
  level: number;
  /**
   * The producer tasks the run actually reads, as whole tiles. A tiled tensor
   * computed within this task does not by itself have producer tasks here.
   */
  producers?: Region;
};

export type ReplayFrame = {
  /** The run's first and last task in listing order; the same task for a run of one. */
  first: TaskRef;
  last: TaskRef;
  /** Family tasks in the run. */
  tasks: number;
  /**
   * The run's first and last step as task paths, family task first: one task
   * at depth 1, then each upstream task it was reached through (`familyReplay`).
   */
  firstPath: TaskRef[];
  lastPath: TaskRef[];
  /** Steps in the run. */
  steps: number;
  /** The run's tiles on the family's tensor. */
  region: Region;
  /**
   * Deeper than 1, the tiles the run's steps walk below the family task, per
   * tensor: the producer tasks on each path, which are what a step moves.
   * Empty at depth 1, where the family task is the step.
   */
  walked: ReadonlyMap<string, Region>;
  /** What the run reads or computes, per tensor other than its own. */
  reach: ReadonlyMap<string, ReplayReach>;
};

export type FamilyReplay = {
  /** The task the replay is about, whose demand the overlaps are measured against. */
  task: TaskRef;
  /** Levels of the plan's tasks the frames reach through; 1 is the run's own tasks. */
  depth: number;
  frames: ReplayFrame[];
  /** Tasks in the family; more than `frames.length` when runs hold several. */
  tasks: number;
  /** Steps in the replay: the family's tasks at depth 1, task paths deeper. */
  steps: number;
  /** The tensors whose tasks are the step at the deepest level reached. */
  stepTensors: string[];
};

/** Bounded queries a stepped replay may run before declining the depth. */
export const STEP_QUERY_BUDGET = 4096;
/** Independent limits: shared task queries do not bound paths through a DAG. */
export const STEP_PATH_BUDGET = 16_384;
export const STEP_WORK_BUDGET = 65_536;

/**
 * Frames a depth-1 replay shows one task each before it cuts tasks into runs.
 * A task is the granularity a replay exists to show: a run paints the union of
 * several tasks, a strip several tiles long, and its demand bands are that
 * many times wider than one task's. Every frame's reach is computed up front
 * and copied out of the Worker, so the cap bounds that work: 512 frames of an
 * attention layer at S = 1024 take about 100 ms and 2 MB, where 2048 took
 * about 370 ms and 8 MB.
 */
export const REPLAY_FRAMES = 512;

/**
 * Frames a stepped replay shows one step each before it cuts steps into runs.
 * A step deeper than 1 is one producer tile and the block it meets, smaller
 * than a family task, and runs of steps paint a whole row of producer tiles -
 * the picture depth 1 already gives - so steps are kept single for longer.
 */
export const STEP_FRAMES = 2048;

/**
 * Listing positions cut into at most `cap` contiguous runs of near-equal
 * length, as `[first, end)` pairs that together cover every position once.
 */
export function replayRuns(total: number, cap: number): [number, number][] {
  const n = Math.max(1, Math.min(total, Math.floor(cap)));
  return Array.from({ length: n }, (_, i): [number, number] => [
    Math.floor((i * total) / n),
    Math.floor(((i + 1) * total) / n),
  ]);
}

/** The tiles of a family that a region meets, as one region of whole tiles. */
function tilesMet(family: TileFamily, region: Region): Region {
  return {
    boxes: region.boxes.map((b) => tilesBox(family, tileRange(family, b))),
    exact: region.exact,
    reasons: [...region.reasons],
  };
}

/** Two regions of one tensor as one, each box kept and canonicalized together. */
const merged = (a: Region, b: Region): Region => canonicalize({
  boxes: [...a.boxes, ...b.boxes],
  exact: a.exact && b.exact,
  reasons: [...new Set([...a.reasons, ...b.reasons])],
});

// Definite coverage must not be coarsened: the hull of two exact regions can
// include elements no exact path reached. Keep their boxes as an exact union.
const mergeDefinite = (a: Region, b: Region): Region => ({
  boxes: [...a.boxes, ...b.boxes], exact: true, reasons: [],
});

const depthLimits = new WeakMap<TilePlan, ReadonlyMap<string, number>>();

/**
 * How many levels of the plan's tasks a replay of this family can reach: 1
 * when its tasks read no tiled tensor, and one more than the deepest tiled
 * tensor they read otherwise.
 *
 * One topological pass counts tiled tensors along each upstream path. Untiled
 * tensors carry that count without adding a level, so shared fused prefixes
 * are visited once for default families. For a family with recomputation
 * declarations, its own structural walk bypasses those tensors and stops at
 * its remaining materialized inputs. Each such input's depth is already known
 * in topological order. Cache every limit by the immutable plan.
 */
export function replayDepthLimit(plan: TilePlan, tensorId: string): number {
  let limits = depthLimits.get(plan);
  if (!limits) {
    const carried = new Map<string, number>();
    const computed = new Map<string, number>();
    for (const node of plan.graph.topo) {
      let upstream = 0;
      const inputs = node.inputs;
      for (const input of inputs) upstream = Math.max(upstream, carried.get(input) ?? 0);
      for (const output of node.outputs) {
        const bypass = plan.recompute.get(output);
        let limit = upstream + 1;
        if (bypass) {
          let maximum = 0;
          const seen = new Set<string>();
          const pending = [...inputs];
          while (pending.length) {
            const id = pending.pop()!;
            if (seen.has(id)) continue;
            seen.add(id);
            if (plan.families.has(id) && !bypass.has(id)) {
              maximum = Math.max(maximum, computed.get(id) ?? 0);
              continue;
            }
            const producer = producerNode(plan.graph, id);
            if (producer) pending.push(...producer.inputs);
          }
          limit = maximum + 1;
        }
        computed.set(output, limit);
        carried.set(output, plan.families.has(output) ? limit : upstream);
      }
    }
    limits = computed;
    depthLimits.set(plan, limits);
  }
  return limits.get(tensorId) ?? 1;
}

/** Each role keeps its own region and provenance. A tensor may be computed by
 * one task and read from producer tasks along a different path. */
type ReachPart = { region: Region; level: number; definite: Region | null };
type Reached = { region: Region; level: number; roles: Partial<Record<"tasks" | "computed" | "input", ReachPart>> };

/**
 * Everything the tasks computing `region` of `tensorId` reach, `depth` levels
 * of the plan deep, with the nearest level each tensor is reached at. A tiled
 * tensor reached before the last level is expanded through the tasks producing
 * the tiles it is read from.
 */
function reachOf(plan: TilePlan, tensorId: string, region: Region, depth: number): Map<string, Reached> {
  const reached = new Map<string, Reached>();
  const add = (id: string, part: Region, level: number, role: "tasks" | "computed" | "input", definite: Region | null) => {
    const prior = reached.get(id);
    const previousRole = prior?.roles[role];
    const rolePart: ReachPart = previousRole
      ? {
          region: merged(previousRole.region, part),
          level: Math.min(previousRole.level, level),
          definite: previousRole.definite && definite ? mergeDefinite(previousRole.definite, definite) : previousRole.definite ?? definite,
        }
      : { region: part, level, definite };
    reached.set(id, prior
      ? {
          region: merged(prior.region, part),
          level: Math.min(prior.level, level),
          roles: { ...prior.roles, [role]: rolePart },
        }
      : { region: part, level, roles: { [role]: rolePart } });
  };
  let wave = new Map<string, Region>([[tensorId, region]]);
  for (let level = 1; level <= depth && wave.size; level++) {
    const next = new Map<string, Region>();
    for (const [id, computed] of wave) {
      const cone = regionDemand(plan, id, computed);
      const crossings = new Map<string, Region[]>();
      for (const crossing of cone.crossings) {
        const parts = crossings.get(crossing.tensorId) ?? [];
        parts.push(crossing.region);
        crossings.set(crossing.tensorId, parts);
      }
      for (const [read, { region: part }] of cone.tensors) {
        if (read === id) continue;
        const parts = crossings.get(read);
        const family = plan.families.get(read);
        const role = parts && family ? "tasks" : plan.graph.tensors[read].producer ? "computed" : "input";
        const exactParts = parts?.filter((r) => r.exact) ?? (part.exact ? [part] : []);
        const definite = exactParts.length ? exactParts.reduce(mergeDefinite) : null;
        add(read, part, level, role, definite);
        if (role !== "tasks" || !family || level === depth) continue;
        // The producers of what was read compute whole tiles, and their own
        // demand is the next level.
        const tiles = tilesMet(family, part);
        const prior = next.get(read);
        next.set(read, prior ? merged(prior, tiles) : tiles);
      }
    }
    wave = next;
  }
  return reached;
}

/**
 * The family's replay at `depth`.
 *
 * At depth 1 a step is one of the family's tasks, and its frame is everything
 * it reads and computes. Deeper, the family's tasks are no longer the unit: a
 * task needs the tasks producing its tiles first, and those are what move. A
 * step is then a path - a family task, one producer task it requires, one
 * producer of that, down to `depth - 1` levels of producers - and its frame is
 * each task on the path, the elements of the other operands each one is
 * combined with in the task it feeds (`coaccessWithin`), and what the last
 * task reads. For `Z = Y @ A` at depth 2 the step is one Y task, and it moves
 * with the one block of A it meets within the Z task, rather than with all of
 * the Z task's row of Y and column of A at once. A path stops early at a task
 * with no producers. Steps run in listing order, family task first, then its
 * producers in operand order.
 */
export function familyReplay(
  plan: TilePlan,
  task: TaskRef,
  { sampleCap = REPLAY_FRAMES, stepCap = STEP_FRAMES, depth = 1, budget = STEP_QUERY_BUDGET,
    pathBudget = STEP_PATH_BUDGET, workBudget = STEP_WORK_BUDGET }:
    { sampleCap?: number; stepCap?: number; depth?: number; budget?: number; pathBudget?: number; workBudget?: number } = {}
): FamilyReplay {
  const family = familyOf(plan, task);
  const levels = Math.max(1, Math.min(Math.floor(depth), replayDepthLimit(plan, task.tensorId)));
  if (levels > 1) return steppedReplay(plan, task, family, levels, stepCap, budget, pathBudget, workBudget);
  const inspected = reachOf(plan, task.tensorId, fromBox(tileBox(family, task.coord)), levels);
  const frames = replayRuns(family.count, sampleCap).map(([first, end]): ReplayFrame => {
    const region: Region = {
      boxes: linearRangeToBoxes(first, end, [...family.grid]).map((coords) => tilesBox(family, coords)),
      exact: true,
      reasons: [],
    };
    const reach = new Map<string, ReplayReach>();
    for (const [tensorId, { region: reached, level, roles }] of reachOf(plan, task.tensorId, region, levels)) {
      const mine = inspected.get(tensorId)?.region;
      const shared = mine ? intersect(reached, mine) : null;
      const producerFamily = plan.families.get(tensorId);
      reach.set(tensorId, {
        region: reached,
        shared: shared && !isEmpty(shared) ? shared : null,
        level,
        ...(producerFamily && roles.tasks ? { producers: tilesMet(producerFamily, roles.tasks.region) } : {}),
      });
    }
    const firstTask = { tensorId: task.tensorId, coord: tileCoord(family, first) };
    const lastTask = { tensorId: task.tensorId, coord: tileCoord(family, end - 1) };
    return {
      first: firstTask,
      last: lastTask,
      tasks: end - first,
      firstPath: [firstTask],
      lastPath: [lastTask],
      steps: end - first,
      region,
      walked: new Map(),
      reach,
    };
  });
  return {
    task: { tensorId: task.tensorId, coord: [...task.coord] },
    depth: levels,
    frames,
    tasks: family.count,
    steps: family.count,
    stepTensors: [task.tensorId],
  };
}

/** What one step reaches on one tensor, before runs are merged. */
type StepReach = { region: Region; level: number; producers?: Region };

function steppedReplay(
  plan: TilePlan,
  task: TaskRef,
  family: TileFamily,
  levels: number,
  stepCap: number,
  budget: number,
  pathBudget: number,
  workBudget: number
): FamilyReplay {
  const graph = plan.graph;
  for (const limit of [budget, pathBudget, workBudget])
    if (!Number.isSafeInteger(limit) || limit < 1)
      throw new PlanError("PLAN_BUDGET", "replay budgets must be positive safe integers");
  let work = 0;
  const spend = () => {
    if (++work > workBudget)
      throw new PlanError("PLAN_BUDGET", `stepping ${graph.tensors[task.tensorId].name} exceeds ${workBudget} traversal work steps; choose a smaller depth`);
  };
  const cones = new Map<string, BoundedCone>();
  // Families using the default policy share their frontier array. Key by that
  // array so a deep replay keeps one set for the shared boundary, not one per
  // visited family.
  const frontierSets = new Map<readonly string[], Set<string>>();
  const frontierFor = (tensorId: string): Set<string> => {
    const boundary = frontierOf(plan, tensorId);
    let frontier = frontierSets.get(boundary);
    if (!frontier) {
      frontier = new Set(boundary);
      frontierSets.set(boundary, frontier);
    }
    return frontier;
  };
  const tileOf = (t: TaskRef): Region => fromBox(tileBox(plan.families.get(t.tensorId)!, t.coord));
  const coneOf = (t: TaskRef): BoundedCone => {
    const key = `${t.tensorId}|${t.coord.join(",")}`;
    let cone = cones.get(key);
    if (!cone) {
      if (cones.size >= budget)
        throw new PlanError(
          "PLAN_BUDGET",
          `stepping ${graph.tensors[task.tensorId].name} at depth ${levels} needs more than ${budget} task queries; choose a smaller depth`
        );
      cone = regionDemand(plan, t.tensorId, tileOf(t));
      cones.set(key, cone);
    }
    return cone;
  };
  /** A task's producer tasks: per tiled tensor it reads, in operand order, each in listing order. */
  const producersOf = function* (t: TaskRef): Generator<TaskRef> {
    const cone = coneOf(t);
    const tiled = cone.crossings.filter((c) => plan.families.has(c.tensorId));
    const own = producerNode(graph, t.tensorId)?.id ?? "";
    for (const tensorId of readOrder(tiled, own, graph.topo)) {
      const producer = plan.families.get(tensorId)!;
      const coordinates: Region = {
        boxes: tiled.filter((c) => c.tensorId === tensorId).flatMap((c) => c.region.boxes.map((b) => tileRange(producer, b))),
        exact: true,
        reasons: [],
      };
      // Page lazily: a huge frontier must not allocate all its tasks before
      // the traversal has a chance to enforce its limits.
      for (const coord of coordinatePage(coordinates, 0, count(coordinates)))
        yield { tensorId, coord };
    }
  };

  // Iterative depth-first traversal bounds stack and path storage, while
  // retaining the same family/operand/listing order as the recursive walk.
  const paths: TaskRef[][] = [];
  const roots = function* (): Generator<TaskRef> {
    for (let i = 0; i < family.count; i++)
      yield { tensorId: task.tensorId, coord: tileCoord(family, i) };
  };
  const stack: Iterator<TaskRef>[] = [roots()];
  const path: TaskRef[] = [];
  while (stack.length) {
    const next = stack[stack.length - 1].next();
    if (next.done) {
      stack.pop();
      path.pop();
      continue;
    }
    spend();
    path.push(next.value);
    const producers = path.length < levels ? producersOf(next.value) : [][Symbol.iterator]();
    const first = producers.next();
    if (first.done) {
      if (paths.length >= pathBudget)
        throw new PlanError("PLAN_BUDGET", `stepping ${graph.tensors[task.tensorId].name} exceeds ${pathBudget} task paths; choose a smaller depth`);
      // Count the references retained as well as the nodes visited.
      for (let i = 0; i < path.length; i++) spend();
      paths.push(path.slice());
      path.pop();
    } else {
      stack.push((function* () { yield first.value; yield* producers; })());
    }
  }

  /**
   * The nodes a tile of `from` can pass through inside a task computing `to`,
   * in topological order: reachable from `from` through fused tensors, and
   * computing `to` or a fused tensor `to` is computed from. The walk below
   * does nothing at any other node, so visiting only these gives the same
   * frames; scanning the whole graph per step made a replay's cost grow with
   * parts of the graph it never touches, and its budget decline replays an
   * unrelated chain elsewhere had made no harder. Each pair's closure is
   * computed once and charged once.
   */
  const topoIndex = new Map(graph.topo.map((node, index) => [node.id, index]));
  const passages = new Map<string, Node[]>();
  const passageOf = (from: string, to: string): Node[] => {
    const key = JSON.stringify([from, to]);
    const cached = passages.get(key);
    if (cached) return cached;
    const frontier = frontierFor(to);
    const fused = (tensorId: string) => !frontier.has(tensorId);
    const ahead = new Set<string>();
    const reached = new Set([from]);
    for (const queue = [from]; queue.length; ) {
      for (const { nodeId } of graph.consumers[queue.pop()!] ?? []) {
        spend();
        if (ahead.has(nodeId)) continue;
        ahead.add(nodeId);
        for (const out of nodeById(graph, nodeId)!.outputs)
          if (fused(out) && !reached.has(out)) {
            reached.add(out);
            queue.push(out);
          }
      }
    }
    const behind = new Set<string>();
    const sources = new Set([to]);
    for (const queue = [to]; queue.length; ) {
      const producer = graph.tensors[queue.pop()!].producer;
      if (!producer || behind.has(producer.nodeId)) continue;
      spend();
      behind.add(producer.nodeId);
      for (const input of nodeById(graph, producer.nodeId)!.inputs)
        if (fused(input) && !sources.has(input)) {
          sources.add(input);
          queue.push(input);
        }
    }
    const nodes = [...ahead]
      .filter((id) => behind.has(id))
      .sort((a, b) => topoIndex.get(a)! - topoIndex.get(b)!)
      .map((id) => nodeById(graph, id)!);
    passages.set(key, nodes);
    return nodes;
  };

  /** One step's frame content, per tensor other than the family's own. */
  const stepReach = (path: TaskRef[]): Map<string, StepReach> => {
    const reach = new Map<string, StepReach>();
    const add = (id: string, region: Region, level: number, producers?: Region) => {
      const prior = reach.get(id);
      reach.set(id, prior
        ? {
            region: merged(prior.region, region),
            level: Math.min(prior.level, level),
            producers: prior.producers && producers ? merged(prior.producers, producers) : prior.producers ?? producers,
          }
        : { region, level, ...(producers ? { producers } : {}) });
    };
    for (let i = 1; i < path.length; i++) {
      const consumer = path[i - 1];
      const step = path[i];
      const tile = tileOf(step);
      add(step.tensorId, tile, i, tile);
      // Follow the step's tile through the task it feeds: from the operations
      // reading it across the frontier, through every fused operation its
      // values pass on the way to that task's tile, pairing it at each one
      // with the other operands it meets there and drawing the fused part it
      // becomes. A tile read through `D = relu(C); Y = D @ W` meets W at the
      // matmul, two operations after it is read.
      const cone = coneOf(consumer);
      const carried = new Map<string, Region>();
      for (const node of passageOf(step.tensorId, consumer.tensorId)) {
        spend();
        const blocks = node.inputs.map((input, slot): Region | null => {
          if (input === step.tensorId) {
            const crossing = cone.crossings.find((c) => c.node === node.id && c.slot === slot);
            const block = crossing ? intersect(crossing.region, tile) : null;
            return block && !isEmpty(block) ? block : null;
          }
          return carried.get(input) ?? null;
        });
        if (blocks.every((b) => !b)) continue;
        const spec = getOp(node.op)!;
        const ctx = { inShapes: graph.shapesOf(node.inputs), outShapes: graph.shapesOf(node.outputs), attrs: node.attrs };
        for (const [outSlot, out] of node.outputs.entries()) {
          const outputs = cone.tensors.get(out)?.region;
          // Each output can independently be fused, tiled, or outside this task.
          if (!outputs || (out !== consumer.tensorId && frontierFor(consumer.tensorId).has(out))) continue;
          let reachedOut: Region | null = null;
          blocks.forEach((block, slot) => {
            if (!block) return;
            node.inputs.forEach((other, otherSlot) => {
              if (otherSlot === slot) return;
              const met = coaccessWithin(graph, node.id, slot, block, otherSlot, outputs, outSlot);
              if (met) add(other, met, i);
            });
            for (const b of block.boxes) {
              const part = intersect(spec.forward(slot, b, ctx)[outSlot], outputs);
              const marked = block.exact ? part : markInexact(part, ...block.reasons);
              reachedOut = reachedOut ? merged(reachedOut, marked) : marked;
            }
          });
          if (!reachedOut || isEmpty(reachedOut) || out === consumer.tensorId) continue;
          carried.set(out, reachedOut);
          add(out, reachedOut, i);
        }
      }
    }
    // What the last task on the path reads and computes, one level further.
    const last = path[path.length - 1];
    const lastCone = coneOf(last);
    const crossed = new Set(lastCone.crossings.map((c) => c.tensorId));
    for (const [id, { region }] of lastCone.tensors) {
      if (id === last.tensorId) continue;
      const producer = plan.families.get(id);
      add(id, region, path.length, producer && crossed.has(id) ? tilesMet(producer, region) : undefined);
    }
    reach.delete(task.tensorId);
    return reach;
  };

  const inspected = reachOf(plan, task.tensorId, tileOf(task), levels);
  const frames = replayRuns(paths.length, stepCap).map(([first, end]): ReplayFrame => {
    const run = paths.slice(first, end);
    const merges = new Map<string, StepReach>();
    for (const path of run)
      for (const [id, part] of stepReach(path)) {
        const prior = merges.get(id);
        merges.set(id, prior
          ? {
              region: merged(prior.region, part.region),
              level: Math.min(prior.level, part.level),
              producers: prior.producers && part.producers ? merged(prior.producers, part.producers) : prior.producers ?? part.producers,
            }
          : part);
      }
    const reach = new Map<string, ReplayReach>();
    for (const [id, part] of merges) {
      const mine = inspected.get(id)?.region;
      const shared = mine ? intersect(part.region, mine) : null;
      reach.set(id, { ...part, shared: shared && !isEmpty(shared) ? shared : null });
    }
    const owners = [...new Map(run.map((path) => [path[0].coord.join(","), path[0]])).values()];
    const walked = new Map<string, Region>();
    for (const path of run)
      for (const step of path.slice(1)) {
        const prior = walked.get(step.tensorId);
        walked.set(step.tensorId, prior ? merged(prior, tileOf(step)) : tileOf(step));
      }
    return {
      first: run[0][0],
      last: run[run.length - 1][0],
      tasks: owners.length,
      firstPath: run[0],
      lastPath: run[run.length - 1],
      steps: run.length,
      region: canonicalize({ boxes: owners.flatMap((t) => tileOf(t).boxes), exact: true, reasons: [] }),
      walked,
      reach,
    };
  });
  const deepest = paths.reduce((max, path) => Math.max(max, path.length), 0);
  return {
    task: { tensorId: task.tensorId, coord: [...task.coord] },
    depth: levels,
    frames,
    tasks: family.count,
    steps: paths.length,
    stepTensors: [...new Set(paths.filter((path) => path.length === deepest).map((path) => path[path.length - 1].tensorId))],
  };
}

/** One tensor upstream of a task, as the plan supplies it. */
export type LineageRow = {
  tensorId: string;
  /**
   * The nearest level the task reaches this tensor at: 1 for what the task
   * itself reads or computes, 2 for what the tasks producing those tiles do,
   * and so on.
   */
  level: number;
  /** What is read or computed, exact for the plan or widened with reasons. */
  region: Region;
} & ({
  kind: "tasks";
  /** Exact covers of all possible and definite producer task coordinates. */
  coordinates: Region;
  definiteCoordinates: Region;
  tasks: number;
  definiteTasks: number;
  of: number;
} | {
  kind: "input" | "computed";
});

/**
 * Everything one task depends on through the plan, to the graph's inputs: per
 * tensor and supplier role, the nearest level it is reached at and the tasks,
 * input elements or fused computation that supply it. A tensor both recomputed
 * and read from tasks appears in two rows. The same walk a replay takes,
 * for one task and at the deepest level the plan has, so an output task can be
 * related to the tasks of any tensor above it without a sweep of its family.
 * Rows run by level, then in the order the source declares the tensors.
 */
export function taskLineage(plan: TilePlan, task: TaskRef): LineageRow[] {
  const family = familyOf(plan, task);
  const depth = replayDepthLimit(plan, task.tensorId);
  const order = new Map(Object.keys(plan.graph.tensors).map((id, i) => [id, i]));
  const rows = [...reachOf(plan, task.tensorId, fromBox(tileBox(family, task.coord)), depth)]
    .flatMap(([tensorId, { roles }]): LineageRow[] => {
      const result: LineageRow[] = [];
      const producer = plan.families.get(tensorId);
      const taskPart = roles.tasks;
      if (producer && taskPart) {
        // Exact covers of tile coordinates, even where the demand is a bound.
        const cover = (r: Region | null): Region => ({
          boxes: r ? r.boxes.map((b) => tileRange(producer, b)) : [],
          exact: true,
          reasons: [],
        });
        const coordinates = cover(taskPart.region);
        const definiteCoordinates = cover(taskPart.definite);
        result.push({
          tensorId, level: taskPart.level, kind: "tasks", region: taskPart.region, coordinates, definiteCoordinates,
          tasks: count(coordinates), definiteTasks: count(definiteCoordinates), of: producer.count,
        });
      }
      for (const kind of ["computed", "input"] as const) {
        const part = roles[kind];
        if (part) result.push({ tensorId, level: part.level, kind, region: part.region });
      }
      return result;
    });
  return rows.sort((a, b) => a.level - b.level || order.get(a.tensorId)! - order.get(b.tensorId)!);
}
