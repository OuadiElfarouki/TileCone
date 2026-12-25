/**
 * What the inspected task's whole family reads: demand per tensor, the
 * producer/consumer matrix, and the replay that walks the family on the cards.
 */
import React, { useMemo } from "react";
import type { BoundaryDemand, InterfaceReport } from "../../core/plan/interfaces";
import type { TaskRef, TilePlan } from "../../core/plan/plan";
import { tileOrdinal, tiles, type TileFamily } from "../../core/plan/tile-family";
import { demandDetail, demandSummary } from "../../view/demand";
import { boxColor, rgbCss } from "../../view/palette";
import { producerReads, taskName } from "../../view/plan-work";
import { useDark, useStore } from "../../state/store";
import { Fold } from "./Fold";
import { useExplanation } from "../chrome/Explain";
import { ReplayDepth, ReplaySlices, ReplayStatus, replayExplanation } from "./PlanReplay";
import type { PlanReplayControl } from "./usePlanReplay";
import type { PlanRun } from "./usePlanRun";

/** The dependency matrix is drawn when both sides have at most this many tiles. */
export const MATRIX_MAX_SIDE = 64;

/**
 * Consumer tasks down, producer tiles across; a mark where the consumer reads
 * the producer. Solid for a definite dependency, hollow for a possible one.
 */
function DependencyMatrix({
  plan,
  consumer,
  producer,
  current,
  onSelect,
}: {
  plan: TilePlan;
  consumer: TileFamily;
  producer: TileFamily;
  current: number;
  onSelect: (task: TaskRef) => void;
}): React.ReactElement {
  const dark = useDark();
  const rows = useMemo(
    () =>
      [...tiles(consumer)].map((coord) => ({
        coord,
        needs: producerReads(plan, { tensorId: consumer.tensorId, coord }, producer.tensorId),
      })),
    [plan, consumer, producer]
  );
  const cell = Math.max(3, Math.min(10, Math.floor(260 / producer.count)));
  const width = cell * producer.count;
  const height = cell * consumer.count;
  const hue = rgbCss(boxColor(0, dark));
  const consumerName = plan.graph.tensors[consumer.tensorId].name;
  const producerName = plan.graph.tensors[producer.tensorId].name;
  const links = rows.reduce((n, row) => n + row.needs.size, 0);

  return (
    <svg
      className="plan-matrix"
      width={width}
      height={height}
      role="img"
      aria-label={`${consumer.count} ${consumerName} tasks by ${producer.count} ${producerName} tiles, ${links} dependencies`}
    >
      {rows.map((row, r) => (
        <g key={r} onClick={() => onSelect({ tensorId: consumer.tensorId, coord: row.coord })}>
          <title>{taskName(consumerName, row.coord)}: {row.needs.size} {producerName} tiles</title>
          <rect
            className={`plan-matrix-row${r === current ? " current" : ""}`}
            x={0}
            y={r * cell}
            width={width}
            height={cell}
          />
          {[...row.needs].map(([p, definite]) => (
            <rect
              key={p}
              x={p * cell + 0.5}
              y={r * cell + 0.5}
              width={cell - 1}
              height={cell - 1}
              fill={definite ? hue : "none"}
              stroke={hue}
              strokeWidth={definite ? 0 : 1}
            />
          ))}
        </g>
      ))}
    </svg>
  );
}

export function BoundaryRow({
  row,
  plan,
  tasks,
}: {
  row: BoundaryDemand;
  plan: TilePlan;
  tasks: number;
}): React.ReactElement {
  const tensor = plan.graph.tensors[row.tensorId];
  const family = plan.families.get(row.tensorId);
  const fan = row.fanOut;
  const unread = family && fan?.status === "measured" ? family.count - fan.tilesRead : 0;
  return (
    <li>
      <code>{tensor.name}</code>
      <span className="muted" title={demandDetail(row, `${row.readers} of ${tasks} tasks`)}>
        {demandSummary(row)}
      </span>
      {!row.exact && (
        <span className="badge approx" title={row.reasons.join("; ")}>≈</span>
      )}
      {fan?.status === "measured" && fan.tilesRead > 0 && (row.exact ? (
        <span className="plan-fan muted">
          each tile read by {fan.min === fan.max ? fan.min : `${fan.min}–${fan.max}`}{" "}
          task{fan.max === 1 ? "" : "s"}
          {unread > 0 && `, ${unread} by none`}
        </span>
      ) : (
        // Possible reads are counted: a tile's count and the tiles read are
        // upper bounds, so only the largest count and the unread tiles bound
        // the truth, from above and from below.
        <span className="plan-fan muted" title="Counts include tiles a task may read but is not known to.">
          each tile read by at most {fan.max} task{fan.max === 1 ? "" : "s"}
          {unread > 0 && `, at least ${unread} by none`}
        </span>
      ))}
      {fan?.status === "unmeasured" && (
        <span className="plan-fan muted" title={fan.reason}>tasks per tile not counted</span>
      )}
    </li>
  );
}

export function FamilySection({
  plan,
  task,
  run,
  replay,
}: {
  plan: TilePlan;
  task: TaskRef;
  run: PlanRun;
  replay: PlanReplayControl;
}): React.ReactElement {
  const selectPlanTask = useStore((s) => s.selectPlanTask);
  const family = plan.families.get(task.tensorId)!;
  const name = plan.graph.tensors[task.tensorId].name;
  const report: InterfaceReport | undefined =
    run.report?.families.find((r) => r.tensorId === task.tensorId);

  const explain = useExplanation(
    "family demand and replay",
    <>
      Demand is the mean number of tasks reading each element they read. It is not a cache hit
      rate or a count of memory transfers.{" "}
      {replayExplanation(replay.playback, name, (tensorId) => plan.graph.tensors[tensorId].name)}
    </>
  );
  const matrixFor = (row: BoundaryDemand) => {
    const producer = plan.families.get(row.tensorId);
    return row.supplier === "tasks" &&
      producer &&
      producer.count <= MATRIX_MAX_SIDE &&
      family.count <= MATRIX_MAX_SIDE
      ? producer
      : null;
  };

  return (
    <Fold
      title={`Across all ${family.count} ${name} task${family.count === 1 ? "" : "s"}`}
      actions={
        <>
          <button
            className="mini"
            data-replay-keys
            onClick={replay.run}
            disabled={replay.pending || run.evaluating}
            title={`replay this family's tasks on the cards: what each one reads, and what it shares with task ${taskName(name, task.coord)}`}
          >
            {replay.pending ? "preparing…" : "replay"}
          </button>
          {explain.button}
        </>
      }
      /* What a replay needs stays in reach; the demand figures and the matrix open. */
      lead={
        <>
          {explain.panel}
          {replay.depthLimit > 1 && (
            <ReplayDepth
              tensorId={task.tensorId}
              name={name}
              nameOf={(tensorId) => plan.graph.tensors[tensorId].name}
              replay={replay}
            />
          )}
          <ReplaySlices tensor={plan.graph.tensors[task.tensorId]} replay={replay} />
          {replay.error && <p className="hint overlap">Replay failed: {replay.error}</p>}
          {replay.playback && (
            <ReplayStatus
              playback={replay.playback}
              name={name}
              nameOf={(tensorId) => plan.graph.tensors[tensorId].name}
              replay={replay}
            />
          )}
        </>
      }
    >
      {run.error ? (
        <p className="hint overlap">Plan analysis failed: {run.error}</p>
      ) : run.evaluating ? (
        <p className="hint">Evaluating one bounded query per task…</p>
      ) : !report ? (
        <p className="hint">Evaluate the plan above to see what the family reads.</p>
      ) : report.status === "over-budget" ? (
        <p className="hint">
          {report.tasks} tasks is over the budget of {report.budget}. No totals are shown: a sum over
          part of the family would understate them.
        </p>
      ) : (
        <>
          <ul className="reuse-list">
            {report.boundary.map((row) => (
              <BoundaryRow key={row.tensorId} row={row} plan={plan} tasks={report.tasks} />
            ))}
          </ul>
          {report.boundary.map((row) => {
            const producer = matrixFor(row);
            return (
              producer && (
                <div className="plan-matrix-wrap" key={row.tensorId}>
                  <div className="plan-matrix-label muted">
                    {name} tasks ↓ · {plan.graph.tensors[row.tensorId].name} tiles →
                  </div>
                  <DependencyMatrix
                    plan={plan}
                    consumer={family}
                    producer={producer}
                    current={tileOrdinal(family, task.coord)}
                    onSelect={selectPlanTask}
                  />
                </div>
              )
            );
          })}
        </>
      )}
    </Fold>
  );
}
