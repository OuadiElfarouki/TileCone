/**
 * A tiled tensor's closed forms as the Plan view lists them. Pure.
 *
 * The engine's general forms hold at every task and step and carry a `min` per
 * axis for the tails. What a reader carries away is the law of a full tile and
 * a full chunk, so those are the ones listed, under the condition that makes
 * them hold; the family's sums need no condition, since tails add up to the
 * axis. Each row has the figure at the current plan beside the expression, and
 * a full-tile law has none where the tiling has no full tile to be the law of.
 */

import {
  closedFormsOf,
  evaluateClosedForm,
  formatClosedForm,
  type AvailableClosedForms,
  type ClosedExpr,
} from "../core/plan/closed-forms";
import type { TilePlan } from "../core/plan/plan";
import { PlanError } from "../core/plan/tile-family";

export type LawRow = Readonly<{
  label: string;
  expr: string;
  /** At the current plan; null where it cannot be evaluated or names no task. */
  value: number | null;
  unit: "bytes" | "flops" | "count";
}>;

export type PlanLaws =
  | Readonly<{ status: "unavailable"; reason: string }>
  | Readonly<{
      status: "available";
      /** What must hold of a task and step for `full` to be its figures. */
      conditions: readonly string[];
      /** False where a tile extent exceeds its axis: no task is a full tile. */
      hasFullTile: boolean;
      full: readonly LawRow[];
      family: readonly LawRow[];
      assumptions: readonly string[];
    }>;

const valueOf = (forms: AvailableClosedForms, expr: ClosedExpr): number | null => {
  try {
    return evaluateClosedForm(forms, expr, forms.defaults);
  } catch (e) {
    // Past safe integers, or a binding the form does not admit; anything else
    // is a fault in the form.
    if (e instanceof PlanError) return null;
    throw e;
  }
};

export function planLaws(plan: TilePlan, tensorId: string): PlanLaws {
  const forms = closedFormsOf(plan, tensorId);
  if (forms.status === "unavailable") return forms;
  const family = plan.families.get(tensorId)!;
  const hasFullTile = family.tile.every((extent, axis) => extent <= family.shape[axis]);
  const { interior } = forms;
  // The compact FLOP law drops the term that separates a reduction of one
  // term from a longer one. It is listed where it gives the same number here,
  // with the condition it adds.
  const compact =
    valueOf(forms, interior.accumulating.stepFlops) === valueOf(forms, interior.step.flops) &&
    valueOf(forms, interior.accumulating.taskFlops) === valueOf(forms, interior.task.flops);
  const row = (label: string, expr: ClosedExpr, unit: LawRow["unit"], conditional: boolean): LawRow => ({
    label,
    expr: formatClosedForm(expr, forms),
    value: conditional && !hasFullTile ? null : valueOf(forms, expr),
    unit,
  });
  return {
    status: "available",
    conditions: compact ? interior.accumulating.conditions : interior.conditions,
    hasFullTile,
    full: [
      row("FLOPs per step", compact ? interior.accumulating.stepFlops : interior.step.flops, "flops", true),
      row("step reads", interior.step.payload, "bytes", true),
      row("FLOPs per task", compact ? interior.accumulating.taskFlops : interior.task.flops, "flops", true),
      row("task reads", interior.task.readBytes, "bytes", true),
      row("task writes", interior.task.outputBytes, "bytes", true),
      row("accumulator", interior.task.accumulatorBytes, "bytes", true),
    ],
    family: [
      row("tasks", forms.taskCount, "count", false),
      row("steps per task", forms.stepCount, "count", false),
      row("FLOPs", forms.family.flops, "flops", false),
      row("reads", forms.family.readBytes, "bytes", false),
      row("writes", forms.family.writtenBytes, "bytes", false),
    ],
    assumptions: forms.assumptions,
  };
}
