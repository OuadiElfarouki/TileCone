/**
 * How a sweep's rows and limits are worded in the Plan view. Pure.
 */

import type { TilePlan } from "../core/plan/plan";
import { stagingOf } from "../core/plan/steps";
import { PlanError } from "../core/plan/tile-family";
import type { Sweep, SweepRow } from "../core/plan/sweep";
import { planTimeBound, type TimeBoundRates } from "../core/plan/time-bound";

const plural = (n: number, one: string, many = `${one}s`): string => `${n.toLocaleString("en-US")} ${n === 1 ? one : many}`;

/**
 * What a sweep left out, one sentence per limit that bit, most consequential
 * first. Empty when the rows are the whole answer for the sets searched.
 *
 * A reader acts on the rows, so each sentence says what its limit means for
 * them: whether a better plan could be among what was not looked at.
 */
export function sweepCaveats(counts: Sweep["counts"]): string[] {
  const out: string[] = [];
  const unsearched = counts.fusionSetsTotal - counts.fusionSets - counts.setsInexact - counts.setsSkipped;
  if (counts.combinationsDropped)
    out.push(
      `${plural(counts.combinationsDropped, "partial combination")} dropped at the plan limit: the rows are unbeaten among the plans kept, not among all.`
    );
  // A capped chunk search weakens rows that are listed, so it follows the
  // other limit that does.
  if (counts.chunkingsCapped)
    out.push(`${plural(counts.chunkingsCapped, "candidate tile extent")} from a capped chunk search: fewer steps or a smaller step payload may exist among untried chunkings.`);
  if (counts.setsSkipped)
    out.push(`${plural(counts.setsSkipped, "fusion choice")} not reached within the work limit.`);
  if (counts.setsInexact)
    out.push(
      `${plural(counts.setsInexact, "fusion choice")} not searched: a region in ${counts.setsInexact === 1 ? "it" : "them"} is over-approximated, and the sweep ranks exact figures only.`
    );
  if (unsearched > 0)
    out.push(`${plural(unsearched, "fusion choice")} not considered: with many intermediates only none, each alone and all are tried.`);
  if (counts.overTasks)
    out.push(`${plural(counts.overTasks, "tile extent")} not measured: more tasks than the sweep measures per tensor.`);
  if (counts.overSteps)
    out.push(`${plural(counts.overSteps, "tile extent")} left out: too many steps to measure, so within the budget or not is not known.`);
  if (counts.cappedUnresolved)
    out.push(`${plural(counts.cappedUnresolved, "tile extent")} left out: only a chunking the search did not try fits.`);
  return out;
}

/** What a sweep did measure, in one line. */
export function sweepSummary(sweep: Sweep): string {
  const { counts, rows } = sweep;
  const sets = `${plural(counts.fusionSets, "fusion choice")}`;
  const shown = counts.unbeaten > rows.length ? `the first ${rows.length} of ${counts.unbeaten.toLocaleString("en-US")}` : plural(rows.length, "plan");
  return `${shown} unbeaten · ${plural(counts.measured, "tile extent")} measured over ${sets} · ${plural(counts.overBudget, "extent")} over the budget`;
}

/**
 * A finished sweep in a few words, for its closed section's heading. It keeps
 * apart what the lines under the rows do: nothing measured is not a finding
 * about the budget, and a search a limit cut short is marked as partial.
 */
export function sweepHeading({ counts, rows }: Pick<Sweep, "rows"> & { counts: Sweep["counts"] }): string {
  if (counts.measured === 0) return "nothing measured";
  const found = !rows.length ? "none fit"
    : counts.unbeaten > rows.length ? `${rows.length} of ${plural(counts.unbeaten, "plan")}`
    : plural(rows.length, "plan");
  return sweepCaveats(counts).length ? `${found} · partial search` : found;
}

/** Compare effective steps, including defaults, without measuring either plan. */
export function rowIsCurrent(
  row: Pick<SweepRow, "tiles">,
  current: TilePlan,
  rowPlan: TilePlan
): boolean {
  const ids = Object.keys(row.tiles);
  if (ids.length !== current.families.size) return false;
  return ids.every((id) => {
    const tile = current.families.get(id)?.tile;
    if (!tile || tile.length !== row.tiles[id].length || tile.some((extent, axis) => extent !== row.tiles[id][axis])) return false;
    try {
      const a = stagingOf(current, id);
      const b = stagingOf(rowPlan, id);
      if (!a.staged || !b.staged) return !a.staged && !b.staged;
      return a.accumulator === b.accumulator && a.reduced.length === b.reduced.length &&
        a.reduced.every((axis, i) => axis.label === b.reduced[i].label && axis.chunk === b.reduced[i].chunk);
    } catch (error) {
      // Invalid declarations on an unstaged tensor cannot match an installable row.
      if (error instanceof PlanError && error.code === "PLAN_STEPS") return false;
      throw error;
    }
  });
}

export type SweepOrder = Readonly<{
  /** Indices into the rows, in the order they are shown. */
  order: number[];
  /** Each row's time bound in seconds, by original index; null where no bound is established. */
  bounds: (number | null)[];
  basis: "time-bound" | "key";
}>;

/**
 * The order the rows are shown in. The sweep compares plans by figures that do
 * not depend on the stated rates, so its rows come back in the order of that
 * comparison key, which is not an order by speed. With a rate stated the rows
 * are shown by their time bound instead; the sort is stable, so ties keep the
 * key order, and rows without a bound go last rather than being placed by a
 * number that was not established.
 */
export function orderSweepRows(rows: readonly SweepRow[], rates: TimeBoundRates): SweepOrder {
  const bounds = rows.map((row) => planTimeBound(row.total, rates)?.seconds.value ?? null);
  const indices = rows.map((_, i) => i);
  if (bounds.every((bound) => bound === null)) return { order: indices, bounds, basis: "key" };
  const order = indices.sort((a, b) => {
    const x = bounds[a];
    const y = bounds[b];
    if (x === null || y === null) return x === y ? 0 : x === null ? 1 : -1;
    return x - y;
  });
  return { order, bounds, basis: "time-bound" };
}

/** What the rows are ordered by, so the order is not read as a ranking it is not. */
export function sweepOrderNote(basis: SweepOrder["basis"], shown: number, unbeaten: number): string {
  if (basis === "key")
    return "Ordered by recomputed FLOPs, then bytes moved, then the largest task; not by speed. State a rate under the plan's totals to order by the time bound.";
  const note = "Ordered by the time bound under the stated rates (a lower bound, not a run time), then by recomputed FLOPs and bytes moved.";
  // Rows past the sweep's limit were never returned, so a faster plan may be among them.
  return shown < unbeaten
    ? `${note} Only the ${shown.toLocaleString("en-US")} rows listed are ordered; the sweep found ${unbeaten.toLocaleString("en-US")} unbeaten plans.`
    : note;
}
