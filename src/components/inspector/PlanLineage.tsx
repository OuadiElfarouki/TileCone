/** Everything one task depends on through the plan, to the graph's inputs. */
import React, { useEffect, useMemo } from "react";
import { byteFigure } from "../../core/metrics";
import type { TaskRef, TilePlan } from "../../core/plan/plan";
import { taskLineage, type LineageRow } from "../../core/plan/replay";
import { coordinatePage } from "../../core/plan/tile-family";
import { count } from "../../core/region";
import { FIGURE_MARK, formatBytes, formatFigure } from "../../view/format";
import { taskName } from "../../view/plan-work";
import { useStore } from "../../state/store";
import { Fold } from "./Fold";
import { useExplanation } from "../chrome/Explain";

const levelNote = (level: number) =>
  level === 1 ? "this task" : level === 2 ? "the tasks producing those tiles" : `${level - 1} levels of producers up`;

/**
 * Everything the inspected task depends on through the plan, to the graph's
 * inputs (`taskLineage`): per upstream tensor, the producer tasks it needs, the
 * input elements it reads, or the fused computation its producers do, level by
 * level. An output task relates to the tasks of any tensor above it here
 * without replaying its family. Pointing at a row outlines those tasks on the
 * tensor's card; a row's first task can be followed into, keeping the trail.
 */
export function LineageSection({
  plan,
  task,
  onFollow,
}: {
  plan: TilePlan;
  task: TaskRef;
  onFollow: (task: TaskRef) => void;
}): React.ReactElement | null {
  const setLineageFocus = useStore((s) => s.setLineageFocus);
  const rows = useMemo(() => taskLineage(plan, task), [plan, task]);
  const explain = useExplanation(
    "upstream levels",
    <>
      Level 1 is what this task reads; each further level is what the tasks producing those tiles
      read, which is whole tiles. Point at a row to outline its tasks on the card.
    </>
  );
  // A focus left behind by a row that went away with its task would outline
  // tiles nothing on screen is pointing at.
  useEffect(() => () => setLineageFocus(null), [plan, task, setLineageFocus]);
  if (!rows.length) return null;
  const levels = [...new Set(rows.map((row) => row.level))];
  const name = (row: LineageRow) => plan.graph.tensors[row.tensorId].name;
  return (
    <Fold
      title="Upstream, to the inputs"
      label="upstream to the inputs"
      note={`${levels.length} level${levels.length === 1 ? "" : "s"}`}
      actions={explain.button}
      lead={explain.panel}
    >
      {levels.map((level) => (
        <div className="plan-lineage-level" key={level}>
          <div className="plan-lineage-head muted">
            level {level} · {levelNote(level)}
          </div>
          <ul className="reuse-list">
            {rows.filter((row) => row.level === level).map((row) => {
              const tensor = plan.graph.tensors[row.tensorId];
              const bytes = formatFigure(byteFigure(tensor, count(row.region), row.region), formatBytes);
              if (row.kind === "tasks") {
                const first = [...coordinatePage(row.coordinates, 0, 1)][0];
                return (
                  <li
                    key={row.tensorId}
                    onMouseEnter={() => setLineageFocus({
                      tensorId: row.tensorId, coordinates: row.coordinates, definite: row.definiteCoordinates,
                    })}
                    onMouseLeave={() => setLineageFocus(null)}
                  >
                    <code>{name(row)}</code>
                    <span
                      className="muted"
                      title={`${row.tasks} of the ${row.of} tasks of ${name(row)}${
                        row.definiteTasks < row.tasks ? `, ${row.definiteTasks} of them definite and the rest only possible` : ""
                      }; point to outline them`}
                    >
                      requires {row.definiteTasks < row.tasks ? FIGURE_MARK.upper : ""}{row.tasks}/{row.of} task{row.of === 1 ? "" : "s"} · {bytes}
                    </span>
                    {!row.region.exact && (
                      <span className="badge approx" title={row.region.reasons.join("; ")}>≈</span>
                    )}
                    {first && (
                      <button
                        className="mini reads-figures"
                        title={`inspect ${taskName(name(row), first)}, the first of them, keeping the way back`}
                        onClick={() => onFollow({ tensorId: row.tensorId, coord: first })}
                      >
                        {taskName(name(row), first)}
                      </button>
                    )}
                  </li>
                );
              }
              return (
                <li key={row.tensorId}>
                  <code>{name(row)}</code>
                  {row.kind === "input" ? (
                    <span className="badge input" title="read from memory; no task produces it">graph input</span>
                  ) : (
                    <span className="muted">fused, computed by {levelNote(level)}</span>
                  )}
                  <span className="muted">{bytes}</span>
                  {!row.region.exact && (
                    <span className="badge approx" title={row.region.reasons.join("; ")}>≈</span>
                  )}
                </li>
              );
            })}
          </ul>
        </div>
      ))}
    </Fold>
  );
}
