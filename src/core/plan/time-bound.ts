import { addFigures, figure, type Figure } from "../metrics";
import type { Work } from "./interfaces";
import { PlanError } from "./tile-family";

export type TimeBoundRates = {
  flopsPerSecond?: number;
  bytesPerSecond?: number;
  /**
   * The highest FLOP rate one task can run at: on a GPU, one SM's share of the
   * peak when a task runs on one SM.
   */
  taskFlopsPerSecond?: number;
};

export type PlanTimeBound = {
  seconds: Figure;
  terms: {
    compute: Figure | null;
    memory: Figure | null;
    memorySummed: { seconds: Figure; scenario: "summed-logical-reads-and-writes" } | null;
    largestTask: Figure | null;
  };
  completeness: "complete" | "partial";
  limiting: "compute" | "memory" | "largest-task" | "tied" | "undetermined";
  scope: "declared-work-and-traffic";
  assumptions: {
    countedArithmeticExecuted: boolean;
    countedDistinctReadsAndWritesCrossBandwidthBoundary: boolean;
    ratesAreUpperLimits: true;
    taskRateBoundsEachTask: boolean;
  };
};

/**
 * Conditional lower bound under the declared model, not a physical runtime
 * guarantee: counted arithmetic must execute, and logical distinct reads and
 * writes must cross the specified bandwidth boundary. Logical reads can include
 * cache reads. The assumption flags indicate which channels were requested.
 *
 * The largest-task term divides the FLOPs of the task that does the most work
 * by the rate one task can run at, under the assumption that no task executes
 * faster than that rate. A plan cannot finish before its largest task does, so
 * this term is what makes a plan with a few large tasks lose to one that
 * spreads the same work over many: the compute term alone sees only the total.
 *
 * Each supplied rate must be finite and positive (otherwise PLAN_BUDGET is
 * thrown). No supplied rates returns null. An absent channel has a null term;
 * an upper, approximate, unknown, or non-finite input gives an unknown term.
 * `seconds` is the maximum available lower term, or unknown if none is known.
 * Completeness requires the compute and memory terms to be known, and the
 * largest-task term too when its rate was supplied. Limiting identifies the
 * largest modeled lower term only when complete; it does not prove a physical
 * bottleneck, particularly when the input figures themselves are lower bounds.
 *
 * memorySummed reports a separate summed logical reads plus writes scenario. Its
 * figure retains the input arithmetic's status; it is neither a physical runtime
 * bracket nor an input to seconds. It makes no boundary-crossing claim.
 */
export function planTimeBound(work: Work, rates?: TimeBoundRates): PlanTimeBound | null {
  for (const rate of [rates?.flopsPerSecond, rates?.bytesPerSecond, rates?.taskFlopsPerSecond]) {
    if (rate !== undefined && (!Number.isFinite(rate) || rate <= 0))
      throw new PlanError("PLAN_BUDGET", "Time-bound rates must be finite and positive");
  }
  const computeRate = rates?.flopsPerSecond;
  const memoryRate = rates?.bytesPerSecond;
  const taskRate = rates?.taskFlopsPerSecond;
  if (computeRate === undefined && memoryRate === undefined && taskRate === undefined) return null;

  const lowerTerm = (input: Figure, rate: number): Figure => {
    const value = input.value === null ? NaN : input.value / rate;
    return (input.status === "exact" || input.status === "lower") && Number.isFinite(value)
      ? figure(value, "lower", input.reasons)
      : figure(0, "unknown", [...input.reasons, "cannot establish a time bound from this figure"]);
  };
  const compute = computeRate === undefined ? null : lowerTerm(work.flops, computeRate);
  const memory = memoryRate === undefined ? null : lowerTerm(addFigures(work.readDistinct, work.written), memoryRate);
  const largestTask = taskRate === undefined ? null : lowerTerm(work.largestTask, taskRate);
  const summed = memoryRate === undefined ? null : addFigures(work.read, work.written);
  const summedValue = summed?.value === null || summed === null ? NaN : summed.value / memoryRate!;
  const memorySummed = summed === null ? null : {
    seconds: Number.isFinite(summedValue)
      ? figure(summedValue, summed.status, summed.reasons)
      : figure(0, "unknown", [...summed.reasons, "cannot calculate summed traffic scenario"]),
    scenario: "summed-logical-reads-and-writes" as const,
  };
  const named = [
    { name: "compute", term: compute },
    { name: "memory", term: memory },
    { name: "largest-task", term: largestTask },
  ] as const;
  const terms = named.map(n => n.term);
  const known = named.flatMap(({ name, term }) => (term?.value != null ? [{ name, value: term.value }] : []));
  const complete = compute?.value != null && memory?.value != null && (largestTask === null || largestTask.value !== null);
  const reasons = terms.flatMap(term => term?.reasons ?? []);
  const seconds = known.length
    ? figure(Math.max(...known.map(term => term.value)), "lower", reasons)
    : figure(0, "unknown", reasons);
  const ranked = [...known].sort((a, b) => b.value - a.value);
  const limiting = !complete ? "undetermined"
    : ranked[0].value === ranked[1].value ? "tied"
    : ranked[0].name;
  return {
    seconds,
    terms: { compute, memory, memorySummed, largestTask },
    completeness: complete ? "complete" : "partial",
    limiting,
    scope: "declared-work-and-traffic",
    assumptions: {
      countedArithmeticExecuted: computeRate !== undefined,
      countedDistinctReadsAndWritesCrossBandwidthBoundary: memoryRate !== undefined,
      ratesAreUpperLimits: true,
      taskRateBoundsEachTask: taskRate !== undefined,
    },
  };
}
