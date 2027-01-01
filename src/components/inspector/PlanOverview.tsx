/**
 * The top of the Plan panel: the tiled tensors with their work, and the whole
 * plan beside the plans kept for comparison.
 */
import React, { useMemo } from "react";
import type { Figure } from "../../core/metrics";
import type { PlanReport, Work } from "../../core/plan/interfaces";
import { tilePlan, type TilePlan } from "../../core/plan/plan";
import { budgetVerdict, heldUncounted, stagingOf } from "../../core/plan/steps";
import { fmt, formatBytes, formatFigure, formatIntensity } from "../../view/format";
import { describePayloadChange, describePlanChange, describeTiling, sameOutputs, WORK_ROWS, workCell, workCellTitle } from "../../view/plan-work";
import { type PlanPayload, planPayload } from "../../view/plan-steps";
import { sameLinks } from "../../state/history";
import { NO_PLAN_LINKS, samePlanConfiguration, followOptions, AUTO_PLAN_TASKS, MAX_KEPT_PLANS } from "../../state/plan";
import { useStore } from "../../state/store";
import { useExplanation } from "../chrome/Explain";
import { TensorLaws } from "./PlanLaws";
import { PlanBudget, PlanRates } from "./PlanBudgetRates";
import { TensorSteps, VerdictMark } from "./PlanSteps";
import { AddPlanTensor, PlanTileAxes } from "./PlanTileControls";
import type { PlanRun } from "./usePlanRun";

const flopText = (f: Figure) => formatFigure(f, fmt);

/** One family's work on a line: what it computes, moves, and the ratio of the two. */
function WorkLine({ work }: { work: Work }): React.ReactElement {
  const recomputed = (work.recomputed.value ?? 0) !== 0;
  return (
    <span className="plan-work muted">
      <span title={work.flops.reasons.join("; ") || undefined}>{flopText(work.flops)} FLOP</span>
      {recomputed && (
        <span title="work more than one task does">, {flopText(work.recomputed)} recomputed</span>
      )}
      {" · "}
      <span title={`each task's reads summed; ${formatFigure(work.readDistinct, formatBytes)} distinct`}>
        reads {formatFigure(work.read, formatBytes)}
      </span>
      {" · "}
      <span>writes {formatFigure(work.written, formatBytes)}</span>
      {" · "}
      <span title="FLOPs per byte read or written">{formatIntensity(work.intensity)}</span>
    </span>
  );
}

/** The largest step or accumulator of each compared plan, with its side of the
 * shared budget under the figure. */
function PayloadRow({ label, title, columns, pick, limit }: {
  label: string;
  title: string;
  columns: readonly { key: string; payload: PlanPayload | null }[];
  pick: (payload: PlanPayload) => Figure | null;
  limit: number | undefined;
}): React.ReactElement {
  return (
    <>
      <span className="muted" title={title}>{label}</span>
      {columns.map(({ key, payload }) => {
        const figure = payload && pick(payload);
        return (
          <span
            key={key}
            className="num"
            title={payload?.unmeasured ? `not measured: ${payload.unmeasured}` : figure?.reasons.join("; ") || undefined}
          >
            {figure ? formatFigure(figure, formatBytes) : payload?.unmeasured ? <span className="muted">not measured</span> : "–"}
            {figure && (
              <span className="plan-compare-verdict">
                <VerdictMark verdict={budgetVerdict(figure, limit)} limit={limit} what={`the ${label} of ${key}`} />
              </span>
            )}
          </span>
        );
      })}
    </>
  );
}

/**
 * The whole plan in the figures plans are compared by, beside the plans kept
 * for comparison. Every row is always shown, so the columns line up.
 */
function PlanTotals({ report }: { report: PlanReport | null }): React.ReactElement {
  const resolved = useStore((s) => s.resolved)!;
  const planTiles = useStore((s) => s.planTiles);
  const kept = useStore((s) => s.keptPlans);
  const links = useStore((s) => s.planLinks);
  const keepPlan = useStore((s) => s.keepPlan);
  const dropKeptPlan = useStore((s) => s.dropKeptPlan);
  const restoreKeptPlan = useStore((s) => s.restoreKeptPlan);
  const nameOf = (tensorId: string) => resolved.tensors[tensorId].name;
  const current = useStore(s => s.plan);
  const steps = useStore(s => s.planSteps);
  const saved = useMemo(() => kept.map(k => tilePlan(resolved, k.tiles, k.steps)), [resolved, kept]);
  const budget = useStore(s => s.planBudget);
  // Apart from the sentences below, so a budget edit repeats neither the
  // measurement nor the search for repeated work.
  const savedPayloads = useMemo(() => saved.map(planPayload), [saved]);
  const payload = useMemo(() => (kept.length && current ? planPayload(current) : null), [kept.length, current]);
  const total = report?.total ?? null;
  const uncounted = useMemo(() => heldUncounted(resolved, Object.keys(resolved.tensors)), [resolved]);

  const same = kept.find(k => samePlanConfiguration(k.tiles, k.steps, planTiles, steps));
  const sameOwnership = same && sameLinks(same.links ?? NO_PLAN_LINKS, links);
  const changes = useMemo(() => kept.map((k, i) => {
    if (k === same) return sameOwnership
      ? `P${k.id} is the current plan.`
      : `P${k.id} has the same tiles and steps but different tile ownership.`;
    return describePlanChange(
      `P${k.id}`,
      { tiles: k.tiles, work: k.total, plan: saved[i] },
      { tiles: planTiles, work: total, plan: current },
      id => !resolved.consumers[id]?.length,
      id => resolved.tensors[id].name
    );
  }), [kept, saved, current, planTiles, total, resolved, same, sameOwnership]);
  const full = kept.length >= MAX_KEPT_PLANS;
  const keepTitle = !total
    ? "evaluate the plan to keep its figures"
    : same
      ? `this plan is kept as P${same.id}`
      : full
        ? `at most ${MAX_KEPT_PLANS} plans are kept: remove one to keep this one`
        : "keep tiling and step settings for comparison";
  const columns = [
    ...kept.map((k) => ({ key: `P${k.id}`, work: k.total as Work | null, unwritten: k.unwritten })),
    { key: "current", work: total, unwritten: report?.unwritten ?? [] },
  ];
  const payloads = columns.map((c, i) => ({ key: c.key, payload: i < kept.length ? savedPayloads[i] : payload }));
  const isOutput = (id: string) => !resolved.consumers[id]?.length;
  const works = columns.flatMap((c) => (c.work ? [c.work] : []));
  const figures = works.flatMap((w) => WORK_ROWS.map((row) => row.figure(w)));
  const explain = useExplanation(
    "these figures",
    <>
      Logical figures for each plan: each task reads its own demand and each tiled tensor is
      written once. Not measured traffic; FLOPs follow each operation's cost formula.
    </>
  );

  return (
    <>
      <div className="plan-total-head">
        <span className="muted">whole plan</span>
        <span className="ins-title-actions">
          <button
            className="mini"
            onClick={() => report && keepPlan(report)}
            disabled={!total || !!same || full}
            title={keepTitle}
          >
            keep
          </button>
          {explain.button}
        </span>
      </div>
      {explain.panel}
      <div
        className="plan-compare"
        style={{ gridTemplateColumns: `auto repeat(${columns.length}, auto)` }}
      >
        {kept.length > 0 && (
          <>
            <span />
            {columns.map((c) => (
              <span key={c.key} className="plan-compare-head">{c.key}</span>
            ))}
          </>
        )}
        {WORK_ROWS.map((row) => (
          <React.Fragment key={row.label}>
            <span className="muted" title={row.title}>{row.label}</span>
            {columns.map((c) => (
              <span
                key={c.key}
                className="num"
                title={c.work ? workCellTitle(row, c.work, total) : undefined}
              >
                {c.work ? workCell(row, c.work) : "–"}
              </span>
            ))}
          </React.Fragment>
        ))}
        {kept.length > 0 && (
          <>
            <PayloadRow
              label="largest step"
              title="the most any one step of the plan reads, over every tiled tensor"
              columns={payloads}
              pick={(p) => p.step}
              limit={budget.stepBytes}
            />
            <PayloadRow
              label="accumulator"
              title="the largest running sum any task holds, over every tiled tensor"
              columns={payloads}
              pick={(p) => p.accumulator}
              limit={budget.accumulatorBytes}
            />
          </>
        )}
        {/* A plan that skips an output looks cheaper for doing less of the
            program. The row is shown whenever any plan here does, so that
            reading stays beside the figures it qualifies. */}
        {columns.some((c) => c.work && c.unwritten.length > 0) && (
          <>
            <span
              className="muted"
              title="graph outputs the plan does not tile: its figures leave out their work"
            >
              not written
            </span>
            {columns.map((c) => (
              <span key={c.key} className="num">
                {c.work ? (c.unwritten.length ? c.unwritten.map(nameOf).join(", ") : "none") : "–"}
              </span>
            ))}
          </>
        )}
      </div>
      {kept.length > 0 && (
        <ul className="plan-list plan-kept">
          {kept.map((k, i) => (
            <li key={k.id}>
              <span className="plan-compare-head">P{k.id}</span>
              <span className="muted plan-kept-tiling">{describeTiling(k.tiles, nameOf)}</span>
              <button
                className="mini"
                onClick={() => restoreKeptPlan(k.id)}
                disabled={k === same && sameOwnership}
                title="restore this tiling, step settings and tile ownership"
              >
                restore
              </button>
              <button
                className="mini danger"
                aria-label={`stop keeping P${k.id}`}
                title={`stop keeping P${k.id}`}
                onClick={() => dropKeptPlan(k.id)}
              >
                ×
              </button>
              <span className="plan-change">
                {changes[i]}
                {k !== same && payload && current && sameOutputs(saved[i], current, isOutput) &&
                  ` ${describePayloadChange(savedPayloads[i], payload, budget)}`}
              </span>
            </li>
          ))}
        </ul>
      )}
      {kept.length > 0 && uncounted && (
        <p className="hint">A step's bytes are without {uncounted}, which a kernel needs room for too.</p>
      )}
      {works.some((w) => w.flops.status === "unknown") ? (
        <p className="hint overlap">
          No FLOP total: some task computes an operation whose arithmetic is not modelled. The byte
          figures still hold.
        </p>
      ) : figures.some((f) => f.status === "upper" || f.status === "lower" || f.status === "approximate") ? (
        <p className="hint overlap">
          Some figures are bounded: ≤ is “no more than”, ≥ is “at least”, ~ moved in an unknown direction.
        </p>
      ) : null}
    </>
  );
}

/** Whether a tiled tensor's tile follows a consumer's or was set. */
function Ownership({ tensorName, followed }: { tensorName: string; followed: string | null }): React.ReactElement {
  const resolved = useStore((s) => s.resolved)!;
  const consumer = followed && (resolved.tensors[followed]?.name ?? followed);
  return (
    <span className="plan-ownership muted"
      title={consumer
        ? `${tensorName} takes what one ${consumer} task reads of it, a suggestion derived from demand, and moves when ${consumer} is retiled. Editing its tile fixes it.`
        : `${tensorName} keeps the tile it was given when the tensors that read it are retiled.`}>
      {consumer ? `follows ${consumer}` : "fixed"}
    </span>
  );
}

/** One action per tiled tensor that reads `tensorId` directly. */
function FollowButtons({ tensorId, options }: { tensorId: string; options: readonly string[] }): React.ReactElement {
  const resolved = useStore((s) => s.resolved)!;
  const setPlanFollow = useStore((s) => s.setPlanFollow);
  const name = (id: string) => resolved.tensors[id]?.name ?? id;
  return (
    <>
      {options.map((id) => (
        <button key={id} className="mini"
          title={`tile ${name(tensorId)} at what one ${name(id)} task reads of it, and move it when ${name(id)} is retiled`}
          aria-label={`make ${name(tensorId)} follow ${name(id)}`} onClick={() => setPlanFollow(tensorId, id)}>
          follow {name(id)}
        </button>
      ))}
    </>
  );
}

export function TiledTensors({ plan, run, exploreAlternatives }: {
  plan: TilePlan | null; run: PlanRun; exploreAlternatives: () => void;
}): React.ReactElement {
  const resolved = useStore((s) => s.resolved)!;
  // The store refuses a requested evaluation while a replay of this plan is
  // computed (`evaluatePlan`); the button says so rather than doing nothing.
  const replaying = useStore((s) => s.replayJob.status === "running" && s.replayJob.plan === plan);
  const setPlanTile = useStore((s) => s.setPlanTile);
  const setPlanFollow = useStore((s) => s.setPlanFollow);
  const links = useStore((s) => s.planLinks);
  // What each produced tensor can follow, computed once per plan: tiled ones
  // for their row, and untiled ones that a tiled tensor reads, listed as fused.
  const options = useMemo(() => new Map(plan ? Object.values(resolved.tensors).flatMap((tensor) => {
    if (!tensor.producer) return [];
    const ids = followOptions(plan, tensor.id);
    return plan.families.has(tensor.id) || ids.length ? [[tensor.id, ids] as const] : [];
  }) : []), [plan, resolved]);
  const fused = [...options.keys()].filter((id) => !plan?.families.has(id));
  const name = (id: string) => resolved.tensors[id]?.name ?? id;
  const families = plan ? [...plan.families.values()] : [];
  const reports = new Map(run.report?.families.map((r) => [r.tensorId, r]) ?? []);
  const rates = useStore(s => s.planRates);
  const keptCount = useStore((s) => s.keptPlans.length);
  // A report is about the plan it was evaluated for, and there is none to
  // show while nothing is tiled; kept plans are still shown, to restore one.
  const total = plan ? run.report?.total ?? null : null;
  const unwritten = run.report?.unwritten ?? [];
  const explain = useExplanation(
    "a plan",
    <>
      A plan divides produced tensors into tiles, one task per tile, and writes each tiled tensor
      to memory. A task computes any untiled tensor it needs itself, so fusing a tensor makes the
      tasks that read it compute it; type new extents to divide it differently. Figures are exact
      for the plan as given, or bounded with the reason named. The arrow keys step the inspected
      task.
    </>
  );
  return (
    <div className="ins-section">
      <div className="ins-title with-action">
        Tiled tensors
        <span className="ins-title-actions">
          {plan && !run.auto && !run.report && (
            <button
              className="mini"
              onClick={run.evaluate}
              disabled={run.evaluating || replaying}
              title={replaying
                ? "a replay is being prepared on the same query lane; evaluate once it is ready"
                : "run one bounded query per task of every tiled tensor"}
            >
              {run.evaluating ? "evaluating…" : "evaluate"}
            </button>
          )}
          {explain.button}
        </span>
      </div>
      {explain.panel}
      <AddPlanTensor />
      <PlanBudget />
      {families.length === 0 ? (
        <p className="hint">Nothing is tiled yet. Graph inputs have no tasks and cannot be tiled.</p>
      ) : (
        <>
        <ul className="plan-list">
          {families.map((family) => {
            const tensor = resolved.tensors[family.tensorId];
            const report = reports.get(family.tensorId);
            // Untiling an intermediate fuses it into its readers; untiling a
            // graph output leaves it unwritten. Different results, so different words.
            const output = !resolved.consumers[family.tensorId]?.length;
            const followed = links[family.tensorId] ?? null;
            return (
              <li key={family.tensorId}>
                <code>{tensor.name}</code>
                <Ownership tensorName={tensor.name} followed={followed} />
                <PlanTileAxes tensor={tensor} tile={family.tile} />
                <span className="muted">
                  {family.count} task{family.count === 1 ? "" : "s"}
                </span>
                {followed && (
                  <button className="mini" title={`keep ${tensor.name}'s tile where it is when ${name(followed)} is retiled`}
                    aria-label={`fix ${tensor.name} tile`} onClick={() => setPlanFollow(tensor.id, null)}>fix</button>
                )}
                <FollowButtons tensorId={tensor.id} options={(options.get(tensor.id) ?? []).filter((id) => id !== followed)} />
                <button
                  className="mini"
                  title={output
                    ? `stop writing ${tensor.name}: this plan no longer computes the graph output`
                    : `fuse ${tensor.name} into its consumers: the tasks that read it compute it instead of reading it from memory`}
                  aria-label={output ? `stop writing ${tensor.name}` : `fuse ${tensor.name} into its consumers`}
                  onClick={() => setPlanTile(family.tensorId, null)}
                >
                  {output ? "stop writing" : "fuse"}
                </button>
                {families.length > 1 && report?.status === "evaluated" && (
                  <WorkLine work={report.work} />
                )}
                {report?.status === "over-budget" && (
                  <span className="plan-work muted">over the budget of {report.budget} tasks</span>
                )}
                {plan && <TensorSteps plan={plan} tensorId={family.tensorId} exploreAlternatives={exploreAlternatives} />}
                {plan && stagingOf(plan, family.tensorId).staged && (
                  <TensorLaws plan={plan} tensorId={family.tensorId} />
                )}
              </li>
            );
          })}
        </ul>
        {fused.length > 0 && (
          <ul className="plan-list plan-fused">
            {fused.map((id) => (
              <li key={id}>
                <code>{name(id)}</code>
                <span className="plan-ownership muted"
                  title={`${name(id)} is not tiled: the tasks that read it compute it instead of reading it from memory`}>fused</span>
                <FollowButtons tensorId={id} options={options.get(id) ?? []} />
              </li>
            ))}
          </ul>
        )}
        {run.error ? (
          <p className="hint overlap">Plan analysis failed: {run.error}</p>
        ) : run.evaluating ? (
          <p className="hint">Evaluating one bounded query per task…</p>
        ) : !run.report ? (
          <p className="hint">
            {run.tasks} tasks in all · plans above {AUTO_PLAN_TASKS} tasks are evaluated on request.
          </p>
        ) : !total ? (
          <p className="hint">
            No totals: a tensor is over the task budget, and a total over part of the plan would
            understate it.
          </p>
        ) : null}
        {run.report && unwritten.length > 0 && (
          <p className="hint">
            Not written by this plan:{" "}
            {unwritten.map((id) => resolved.tensors[id].name).join(", ")}. Tile a graph output to
            count its work.
          </p>
        )}
        </>
      )}
      {(total || keptCount > 0) && <PlanTotals report={plan ? run.report : null} />}
      {/* A new tiling temporarily clears the report. Keep the disclosure mounted
          so evaluating or installing a sweep row preserves the user's choice. */}
      <details className="time-settings" hidden={!total}>
        <summary>Time bound and hardware rates{(rates.bytesPerSecond || rates.flopsPerSecond) && " · active"}</summary>
        {total && <PlanRates total={total} />}
      </details>
    </div>
  );
}
