/**
 * What the inspected task reads, by tensor and supplier, and the untiled
 * tensors it computes on the way to its tile.
 */
import React, { useMemo, useState } from "react";
import { nodeById, type Node } from "../../core/graph";
import { byteFigure, regionSliceExprs } from "../../core/metrics";
import { producerPage, type Computed, type Demand, type ProducerNeed, type TaskSupply } from "../../core/plan/interfaces";
import type { TaskRef, TilePlan } from "../../core/plan/plan";
import { tileBox, tileOrdinal, type TileFamily } from "../../core/plan/tile-family";
import { count, formatBoxIndices, unionOf } from "../../core/region";
import { FIGURE_MARK, fmt, formatBytes, formatFigure } from "../../view/format";
import { taskName } from "../../view/plan-work";
import { useStore } from "../../state/store";
import { useExplanation } from "../chrome/Explain";

function ProducerRow({
  need,
  name,
  family,
  onSelect,
}: {
  need: ProducerNeed;
  name: string;
  family: TileFamily;
  onSelect: (task: TaskRef) => void;
}): React.ReactElement {
  const used = need.used.value ?? 0;
  const share = need.volume ? (100 * used) / need.volume : 0;
  const slice = `${name}[${formatBoxIndices(tileBox(family, need.task.coord))}]`;
  const reasons = [...new Set(need.witnesses.flatMap((w) => w.region.reasons))];
  return (
    <li>
      <button
        className="plan-task"
        title={`inspect this task: ${slice}`}
        onClick={() => onSelect(need.task)}
      >
        {taskName(name, need.task.coord)}
      </button>
      <span className="muted" title={`reads ${formatFigure(need.used, String)} of the ${need.volume} elements in ${slice}`}>
        {FIGURE_MARK[need.used.status]}
        {share === 100 ? "whole tile" : `${share.toFixed(share < 10 ? 1 : 0)}% of tile`}
      </span>
      {!need.definite && (
        <span className="badge approx" title={`possible: reached only through widened demand (${reasons.join(", ")})`}>
          ≈
        </span>
      )}
    </li>
  );
}

/** Producer details per page; the compact set and totals are never truncated. */
export const PRODUCERS_SHOWN = 8;

/**
 * One tensor a task reads, with a line per operand slot that reads it.
 *
 * Grouped by tensor rather than by slot because the producers and the supplier
 * are facts about the tensor. Listed per slot, an operation reading one tensor
 * twice printed its whole producer list twice.
 */
export function DemandGroup({
  tensorId,
  demands,
  node,
  plan,
  supply,
  onSelect,
}: {
  tensorId: string;
  demands: Demand[];
  node: Node;
  plan: TilePlan;
  supply: TaskSupply;
  onSelect: (task: TaskRef) => void;
}): React.ReactElement {
  const tensor = plan.graph.tensors[tensorId];
  const [paging, setPaging] = useState({ supply, page: 0 });
  const page = paging.supply === supply ? paging.page : 0;
  const setPage = (page: number) => setPaging({ supply, page });
  const family = plan.families.get(tensorId);
  const group = supply.producerGroups.find((g) => g.tensorId === tensorId);
  const total = group?.count ?? 0;
  const lastPage = Math.max(0, Math.ceil(total / PRODUCERS_SHOWN) - 1);
  const currentPage = Math.min(page, lastPage);
  const shown = useMemo(() => producerPage(plan, supply, tensorId, currentPage * PRODUCERS_SHOWN, PRODUCERS_SHOWN),
    [plan, supply, tensorId, currentPage]);
  // A task that computes an untiled tensor reads through that tensor's
  // operation, and such a slot is named by the tensor it computes: two matmuls
  // are both `matmul`, and the tensor is what the reader can find on the graph.
  const own = demands.every((d) => d.node === node.id);
  const named = demands.length > 1 || !own || node.inputs.length > 1;
  const slotLabel = (d: Demand) => {
    if (d.node === node.id) return `arg${d.slot}`;
    const reader = nodeById(plan.graph, d.node)!;
    return `arg${d.slot} of ${plan.graph.tensors[reader.outputs[0]].name}`;
  };

  // One element counts once however many slots read it, as the family figures
  // count it, so the bytes here and under the family mean the same thing.
  const union = unionOf(demands.map((d) => d.region));

  return (
    <div className="plan-demand">
      <div className="plan-demand-head">
        <code>{tensor.name}</code>
        {demands[0].supplier === "input" && (
          <span className="badge input" title="read from memory; no task produces it">graph input</span>
        )}
        <span className="muted">
          {named ? `${demands.map(slotLabel).join(", ")} · ` : ""}
          {formatFigure(byteFigure(tensor, count(union), union), formatBytes)}
        </span>
        {!union.exact && (
          <span className="badge approx" title={union.reasons.join("; ")}>≈</span>
        )}
      </div>
      {demands.map((d) => (
        <pre className="plan-slice" key={d.slot}>
          {regionSliceExprs(tensor.name, d.region).join("\n")}
        </pre>
      ))}
      {demands[0].supplier === "tasks" && (
        family && (
          <>
            <p className="plan-need" title={`${total} of the ${family.count} tasks of ${tensor.name}`}>
              requires {group && group.definiteCount < total ? FIGURE_MARK.upper : ""}{total}/{family.count} task{family.count === 1 ? "" : "s"}
            </p>
            <ul className="plan-list">
              {shown.map((need) => (
                <ProducerRow
                  key={tileOrdinal(family, need.task.coord)}
                  need={need}
                  name={tensor.name}
                  family={family}
                  onSelect={onSelect}
                />
              ))}
            </ul>
            {total > PRODUCERS_SHOWN && (
              <div className="plan-producer-pages">
                <button className="mini" disabled={currentPage === 0} onClick={() => setPage(currentPage - 1)}>previous</button>
                <span className="muted">{currentPage * PRODUCERS_SHOWN + 1}–{Math.min((currentPage + 1) * PRODUCERS_SHOWN, total)} of {total}</span>
                <button className="mini" disabled={currentPage === lastPage} onClick={() => setPage(currentPage + 1)}>next</button>
              </div>
            )}
          </>
        )
      )}
    </div>
  );
}

/**
 * The untiled tensors a task computes on the way to its tile. Tiling one here
 * writes it to memory instead, and the task reads it from its producer tasks.
 */
export function ComputedSection({ plan, computes, stepped }: { plan: TilePlan; computes: Computed[]; stepped: boolean }): React.ReactElement {
  const tilePlanTensor = useStore((s) => s.tilePlanTensor);
  const explain = useExplanation(
    "computed in this task",
    <>Not tiled, so this task computes them itself rather than reading them. Materializing one writes it to memory in tasks of its own, and this task reads it.</>
  );
  const contents = <>
      {explain.panel}
      {computes.map(({ tensorId, region }) => {
        const tensor = plan.graph.tensors[tensorId];
        return (
          <div className="plan-demand" key={tensorId}>
            <div className="plan-demand-head">
              <code>{tensor.name}</code>
              <span className="muted">{fmt(count(region))} elements</span>
              {!region.exact && (
                <span className="badge approx" title={region.reasons.join("; ")}>≈</span>
              )}
              <button
                className="mini"
                title={`materialize ${tensor.name}: write it to memory in tiles of its own tasks, and this task reads it`}
                onClick={() => tilePlanTensor(tensorId)}
              >
                materialize
              </button>
            </div>
            <pre className="plan-slice">{regionSliceExprs(tensor.name, region).join("\n")}</pre>
          </div>
        );
      })}
    </>;
  return stepped ? (
    <details className="ins-section plan-computed">
      <summary className="ins-title">Computed over the whole task</summary>
      <div className="plan-computed-explain">{explain.button}</div>
      {contents}
    </details>
  ) : (
    <section className="ins-section">
      <div className="ins-title with-action">Computed in this task{explain.button}</div>
      {contents}
    </section>
  );
}
