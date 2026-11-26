/**
 * The bounds on what the plan subsystem computes, in one place.
 *
 * Each field is named for what it counts. Past a work bound the computation
 * declines or leaves a figure unmeasured, and says so; an output cap shapes
 * the answer (frames cut into runs, rows kept). As with the region engine's
 * `Limits` (`core/ops/limits.ts`), they are a parameter rather than module
 * constants so a test can lower one until a small graph reaches the branch it
 * guards. Production passes nothing and gets `DEFAULT_PLAN_LIMITS`.
 *
 * Display sizes and UI policy (the matrix side, producers per page, plans
 * evaluated without a request) are not here; they belong to the components
 * and the store.
 */
import { PlanError } from "./tile-family";

export type PlanLimits = Readonly<{
  /** Tasks in one family that `interfaceOf` and `planReport` evaluate, one
   * bounded query each; a family with more is reported over budget. */
  familyTasks: number;
  /** Dependencies a family's fan-out is counted over, at one step and at most
   * one map entry each; past it, fan-out is unmeasured and the family's other
   * figures stand. 2^20 takes about 0.3 s. */
  familyDependencies: number;
  /** Task and step evaluations `familyPayload` spends finding a family's
   * largest step before it leaves the step unmeasured. */
  payloadEvaluations: number;
  /** Steps `taskLargestStep` measures to find one task's largest; past it,
   * the largest is unmeasured and the panel measures only the step shown.
   * Not spent where position cannot matter, which measures two steps. */
  taskStepEvaluations: number;
  /** Bounded queries a stepped replay may run before declining the depth. */
  stepQueries: number;
  /** Task paths a stepped replay may follow. Separate from `stepQueries`:
   * shared task queries do not bound the paths through a DAG. */
  stepPaths: number;
  /** Traversal steps a stepped replay may take. */
  stepTraversals: number;
  /**
   * Frames a depth-1 replay shows one task each before it cuts tasks into
   * runs. A task is the granularity a replay exists to show: a run paints the
   * union of several tasks, a strip several tiles long, and its demand bands
   * are that many times wider than one task's. Every frame's reach is computed
   * up front and copied out of the Worker, so the cap bounds that work: 512
   * frames of an attention layer at S = 1024 take about 100 ms and 2 MB, where
   * 2048 took about 370 ms and 8 MB.
   */
  replayFrames: number;
  /**
   * Frames a stepped replay shows one step each before it cuts steps into
   * runs. A step deeper than 1 is one producer tile and the block it meets,
   * smaller than a family task, and runs of steps paint a whole row of
   * producer tiles - the picture depth 1 already gives - so steps are kept
   * single for longer.
   */
  stepFrames: number;
  /** Tasks in one family for the sweep. Every tile extent of every tensor is
   * measured task by task, so this bounds the sweep's work. Finer tilings are
   * counted in `overTasks`, not silently dropped. */
  sweepFamilyTasks: number;
  /** Step evaluations for one chunking of one tile extent, where every step
   * must be measured; a chunking needing more is not tried. */
  sweepStepEvaluations: number;
  /**
   * The sweep's work: candidate visits plus task and step evaluations, each
   * counted as the number of operations in the graph, since a cone visits
   * each. Rejected candidates also consume work. Sets not reached are not
   * searched.
   */
  sweepWork: number;
  /** `sweepWork` for a sweep given one set of tiled tensors in `tiled`. That
   * set is the whole search, so a work limit that ends it lists nothing; it
   * gets the share the default would have spread over several sets. A default
   * search that happens to have one set keeps `sweepWork`. */
  sweepWorkOneSet: number;
  /** Partial combinations kept per set while building candidates. */
  sweepPlans: number;
  /** Rows evaluated as whole plans and returned. */
  sweepRows: number;
  /** Chunkings tried per tile extent; the smallest chunks of each axis are
   * left out first. */
  sweepChunkings: number;
  /** Computed intermediates up to which the sweep tries every combination of
   * tiling and fusing them; above it, none fused, each alone, and all. */
  sweepAllFusionsUpTo: number;
}>;

export const DEFAULT_PLAN_LIMITS: PlanLimits = Object.freeze({
  familyTasks: 4096,
  familyDependencies: 2 ** 20,
  payloadEvaluations: 512,
  taskStepEvaluations: 512,
  stepQueries: 4096,
  stepPaths: 16_384,
  stepTraversals: 65_536,
  replayFrames: 512,
  stepFrames: 2048,
  sweepFamilyTasks: 256,
  sweepStepEvaluations: 4096,
  sweepWork: 200_000,
  sweepWorkOneSet: 1_000_000,
  sweepPlans: 4096,
  sweepRows: 64,
  sweepChunkings: 256,
  sweepAllFusionsUpTo: 4,
});

/**
 * The limits a plan function runs under: the caller's, checked, or the
 * defaults. Every field must be a positive safe integer.
 */
export function planLimitsOf(options: { limits?: PlanLimits } = {}): PlanLimits {
  const limits = options.limits ?? DEFAULT_PLAN_LIMITS;
  if (limits === DEFAULT_PLAN_LIMITS) return limits;
  for (const key of Object.keys(DEFAULT_PLAN_LIMITS) as (keyof PlanLimits)[]) {
    const value: unknown = limits[key];
    if (typeof value !== "number" || !Number.isSafeInteger(value) || value < 1)
      throw new PlanError("PLAN_LIMIT", `plan limit ${key} must be a positive safe integer, not ${String(value)}`);
  }
  return limits;
}
