/**
 * The Plan view: which produced tensors are divided into tasks, what each
 * family of tasks and the whole plan cost, what one task reads and computes,
 * and which producer tasks supply it.
 *
 * Every figure here is a function of the graph and the declared tiling. It is
 * exact for the plan as given, or an upper bound with the reason named. The
 * plan evaluation declines a family above its budget instead of reporting part
 * of a sum.
 *
 * The panel reads in the order its questions come up: the task and what it
 * reads, the tiling and budget, then the comparison of kept plans. Everything
 * after that is a closed section with its answer in the heading (`Fold`).
 *
 * This file composes the panel and the inspected task's heading. Each section
 * has its own file: `PlanOverview` (tiled tensors, the whole plan, kept plans),
 * `PlanSweep`, `PlanTaskReads` (what the task reads and computes), `PlanSteps`,
 * `PlanLineage`, and `PlanFamily` with `PlanReplay` (the family's demand and
 * its replay).
 */

import React, { useMemo, useState } from "react";
import { producerNode } from "../../core/graph";
import { operandReads } from "../../core/multiplicity";
import { opCallLabel } from "../../core/ops/index";
import type { TaskRef } from "../../core/plan/plan";
import { stagingOf } from "../../core/plan/steps";
import { tileBox } from "../../core/plan/tile-family";
import { formatBoxIndices } from "../../core/region";
import { fmt, formatFigure } from "../../view/format";
import { boxColor, rgbCss } from "../../view/palette";
import { readOrder, taskName } from "../../view/plan-work";
import { activePlanTrail } from "../../state/plan";
import { useDark, useStore } from "../../state/store";
import { OperandReuse } from "./operand-reuse";
import { FamilySection } from "./PlanFamily";
import { LineageSection } from "./PlanLineage";
import { TiledTensors } from "./PlanOverview";
import { TaskStepsSection } from "./PlanSteps";
import { PlanSweep } from "./PlanSweep";
import { ComputedSection, DemandGroup } from "./PlanTaskReads";
import type { PlanReplayControl } from "./usePlanReplay";
import { usePlanRun } from "./usePlanRun";

export function PlanPanel({ replay }: { replay: PlanReplayControl }): React.ReactElement {
  const [sweepRequest, setSweepRequest] = useState(0);
  const resolved = useStore((s) => s.resolved)!;
  const plan = useStore((s) => s.plan);
  const task = useStore((s) => s.planTask);
  const supply = useStore((s) => s.planSupply);
  const followPlanTask = useStore((s) => s.followPlanTask);
  const backPlanTask = useStore((s) => s.backPlanTask);
  const trail = useStore(activePlanTrail);
  const setFocusNode = useStore((s) => s.setFocusNode);
  const dark = useDark();
  const run = usePlanRun(plan);
  /* Counted for the inspected task only, over what it computes: one task's
     operations, where a family evaluation would be every task's. */
  const reads = useMemo(
    () => (plan && supply ? operandReads(plan.graph, supply.work) : null),
    [plan, supply]
  );

  /** Following a producer makes it the task, remembers where it came from, and
   *  brings its tensor into view. */
  const follow = (next: TaskRef) => {
    followPlanTask(next);
    setFocusNode({ kind: "tensor", id: next.tensorId });
  };
  const back = (index: number) => {
    const target = trail?.from[index];
    if (!target) return;
    backPlanTask(index);
    setFocusNode({ kind: "tensor", id: target.tensorId });
  };
  const nameOf = (tensorId: string) => resolved.tensors[tensorId]?.name ?? tensorId;

  const family = plan && task ? plan.families.get(task.tensorId) : undefined;
  const tensor = task ? resolved.tensors[task.tensorId] : undefined;
  const node = task ? producerNode(resolved, task.tensorId) : undefined;
  const staging = plan && task ? stagingOf(plan, task.tensorId) : null;

  return (
    <div className="ins-tabpanel" role="region" id="ins-panel-plan" aria-labelledby="view-plan">
      {plan && task && family && tensor && node && supply ? (
        <>
          <div className="ins-section">
            {/* Where this task was reached from, by following producer lists:
                any step back returns there, Alt+← to the last. */}
            {trail && (
              <nav className="plan-trail" aria-label="followed from">
                {trail.from.map((step, i) => (
                  <React.Fragment key={i}>
                    <button
                      className="mini"
                      onClick={() => back(i)}
                      title={i === trail.from.length - 1 ? "back to this task (Alt+←)" : "back to this task"}
                    >
                      {taskName(nameOf(step.tensorId), step.coord)}
                    </button>
                    <span className="muted" aria-hidden>›</span>
                  </React.Fragment>
                ))}
                <span className="muted">{taskName(tensor.name, task.coord)}</span>
              </nav>
            )}
            <div className="ins-title">Task {taskName(tensor.name, task.coord)}</div>
            <p className="plan-op">
              <code>{`${tensor.name}[${formatBoxIndices(tileBox(family, task.coord))}]`}</code>
              <span className="muted">
                {" "}computed by {opCallLabel(node)} ·{" "}
                <span title={supply.flops.reasons.join("; ") || undefined}>
                  {formatFigure(supply.flops, fmt)} FLOP
                </span>
              </span>
            </p>
          </div>
          <section className="ins-section">
            <div className="ins-title">
              <span className="cone-key needs" style={{ color: rgbCss(boxColor(0, dark)) }} aria-hidden />{" "}
              Reads
            </div>
            {supply.demand.length === 0 ? (
              <p className="hint">This task reads nothing.</p>
            ) : (
              readOrder(supply.demand, node.id, plan.graph.topo).map((tensorId) => (
                <DemandGroup
                  key={tensorId}
                  tensorId={tensorId}
                  demands={supply.demand.filter((d) => d.tensorId === tensorId)}
                  node={node}
                  plan={plan}
                  supply={supply}
                  onSelect={follow}
                />
              ))
            )}
          </section>
        </>
      ) : null}
      <TiledTensors plan={plan} run={run} exploreAlternatives={() => setSweepRequest((n) => n + 1)} />
      {plan && task && family && tensor && node && supply ? (
        <>
          <TaskStepsSection plan={plan} task={task} />
          {supply.computes.length > 0 && <ComputedSection plan={plan} computes={supply.computes} stepped={!!staging?.staged && staging.steps > 1} />}
          <LineageSection plan={plan} task={task} onFollow={follow} />
          {reads && (
            <OperandReuse
              reads={reads}
              title="Operand reuse in this task"
              empty="The operations this task computes read nothing for its tile."
              nameOf={(tensorId) => resolved.tensors[tensorId]?.name ?? tensorId}
              view="plan"
            />
          )}
          <FamilySection plan={plan} task={task} run={run} replay={replay} />
        </>
      ) : null}
      <PlanSweep openRequest={sweepRequest} />
    </div>
  );
}
