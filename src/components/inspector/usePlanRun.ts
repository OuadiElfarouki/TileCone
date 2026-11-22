import type { PlanReport } from "../../core/plan/interfaces";
import type { TilePlan } from "../../core/plan/plan";
import { AUTO_PLAN_TASKS, planTaskCount } from "../../state/plan";
import { useStore } from "../../state/store";

/** The plan's evaluation as the panel reads it (`State.planEvaluation`). */
export type PlanRun = {
  report: PlanReport | null;
  evaluating: boolean;
  error: string | null;
  /** Tasks across every family. */
  tasks: number;
  /** Whether the plan is evaluated without being asked. */
  auto: boolean;
  evaluate: () => void;
};

export function usePlanRun(plan: TilePlan | null): PlanRun {
  const evaluation = useStore((s) => s.planEvaluation);
  const evaluatePlan = useStore((s) => s.evaluatePlan);
  const tasks = plan ? planTaskCount(plan) : 0;
  return {
    report: evaluation.status === "done" ? evaluation.report : null,
    evaluating: evaluation.status === "running",
    error: evaluation.status === "failed" ? evaluation.message : null,
    tasks,
    auto: tasks <= AUTO_PLAN_TASKS,
    evaluate: () => void evaluatePlan(true),
  };
}
