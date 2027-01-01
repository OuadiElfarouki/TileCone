import React, { useEffect, useMemo, useState } from "react";
import type { DType } from "../../core/dtypes";
import { regionSliceExprs, type Figure } from "../../core/metrics";
import { type ChunkFit, fitChunks } from "../../core/plan/chunking";
import type { TaskRef, TilePlan } from "../../core/plan/plan";
import {
  budgetVerdict,
  checkStepDeclaration,
  computedInTask,
  computedInTasks,
  familyPayload,
  heldUncounted,
  stagingOf,
  stepOf,
  stepPayload,
  taskLargestStep,
  taskSteps,
  type Staging,
  type Verdict,
} from "../../core/plan/steps";
import { DTYPE_TO_DSL } from "../../parse/bind";
import { formatBytes, formatFigure, fmt } from "../../view/format";
import {
  accumulatorChoices,
  axisNeedsName,
  chunkFitText,
  parseChunk,
  parseOrder,
  reducedAxisNames,
  withAccumulator,
  withChunk,
  withOrder,
} from "../../view/plan-steps";
import { useStore } from "../../state/store";
import { DraftField } from "../chrome/DraftField";
import { Fold } from "./Fold";
import { useExplanation } from "../chrome/Explain";
import "./PlanSteps.css";

const bytesText = (f: Figure) => formatFigure(f, formatBytes);

/** Where a payload stands against the budget, as a word beside the figure. The
 * figure carries the number; this says which side of the stated limit it is on. */
export function VerdictMark({ verdict, limit, what }: { verdict: Verdict | null; limit: number | undefined; what: string }): React.ReactElement | null {
  if (!verdict || limit === undefined || verdict === "unknown") return null;
  return (
    <span
      className={`verdict ${verdict}`}
      title={
        verdict === "within"
          ? `${what} is within the stated ${formatBytes(limit)}, by payload: padding and alignment are not counted`
          : `${what} is over the stated ${formatBytes(limit)}`
      }
    >
      {verdict === "within" ? "within" : "over"}
    </span>
  );
}

/** Slices joined by a union, each its own code span, so a line breaks between
 * slices rather than inside one. */
function Slices({ exprs }: { exprs: string[] }): React.ReactElement {
  return (
    <>
      {exprs.map((expr, i) => (
        <React.Fragment key={i}>
          {i > 0 && " ∪ "}
          <code>{expr}</code>
        </React.Fragment>
      ))}
    </>
  );
}

/** Beside a step's bytes, what they leave out (`OpSpec.holdsInside`). */
function Uncounted({ what }: { what: string }): React.ReactElement {
  return (
    <span className="muted" title="the operation computes them inside itself, so a kernel needs room for them beyond the step">
      without {what}
    </span>
  );
}

/**
 * What `fitChunks` finds for a tensor whose largest step is over the budget;
 * null where it is not over, has nothing to chunk, or is not searched yet. The search measures many
 * chunkings where the row's own figure is one, over 100 ms on some examples, so
 * it runs once the row has painted. An answer about an earlier plan or budget is
 * not shown.
 */
function useChunkFit(plan: TilePlan, tensorId: string, over: boolean, stepBytes: number): ChunkFit | null {
  const [found, setFound] = useState<{ plan: TilePlan; tensorId: string; stepBytes: number; fit: ChunkFit | null } | null>(null);
  useEffect(() => {
    if (!over) return;
    // A frame paints after its callbacks, so the search takes the task after one. A deferred
    // render would not do: it runs at once on a first render, and may run before the paint.
    let task = 0;
    const frame = requestAnimationFrame(() => {
      task = window.setTimeout(() => setFound({ plan, tensorId, stepBytes, fit: fitChunks(plan, tensorId, stepBytes) }));
    });
    return () => {
      cancelAnimationFrame(frame);
      window.clearTimeout(task);
    };
  }, [plan, tensorId, over, stepBytes]);
  return over && found?.plan === plan && found.tensorId === tensorId && found.stepBytes === stepBytes ? found.fit : null;
}

/**
 * One tiled tensor's steps, under its row: a chunk per reduced axis, the steps
 * per task that gives, and the family's largest step and accumulator against
 * the budget, with the chunk that would bring an over-budget step within it.
 * A tensor without steps says why in a word, and in full on hover.
 */
export function TensorSteps({ plan, tensorId, exploreAlternatives }: {
  plan: TilePlan; tensorId: string; exploreAlternatives?: () => void;
}): React.ReactElement {
  const budget = useStore((s) => s.planBudget);
  const setPlanSteps = useStore((s) => s.setPlanSteps);
  const staging: Staging = useMemo(() => stagingOf(plan, tensorId), [plan, tensorId]);
  const payload = useMemo(() => familyPayload(plan, tensorId), [plan, tensorId]);
  const names = useMemo(() => (staging.staged ? reducedAxisNames(plan, staging) : []), [plan, staging]);
  const name = plan.graph.tensors[tensorId].name;
  const declared = plan.steps.get(tensorId);
  const choices = useMemo(() => (staging.staged ? accumulatorChoices(plan, staging) : []), [plan, staging]);

  const measured = payload.status === "measured" ? payload : null;
  const stepVerdict = measured ? budgetVerdict(measured.stepBytes, budget.stepBytes) : null;
  const accVerdict = measured?.accumulatorBytes ? budgetVerdict(measured.accumulatorBytes, budget.accumulatorBytes) : null;
  const fit = useChunkFit(plan, tensorId, stepVerdict === "over", budget.stepBytes);
  const uncounted = useMemo(() => heldUncounted(plan.graph, computedInTasks(plan, tensorId)), [plan, tensorId]);

  return (
    <div className="plan-steps">
      {staging.staged ? (
        <>
          {staging.reduced.map((axis, i) => (
            <label className="plan-chunk" key={axis.label}>
              <span className="muted">chunk</span>
              {axisNeedsName(staging, names, i) && <code>{names[i]}</code>}
              <DraftField
                value={axis.chunk === axis.extent ? "all" : String(axis.chunk)}
                parse={(text) => {
                  const chunk = parseChunk(text, axis.extent);
                  if (chunk === null) return null;
                  const declaration = withChunk(declared, axis.label, chunk);
                  return checkStepDeclaration(plan, tensorId, declaration) ? null : { declaration };
                }}
                apply={({ declaration }) => setPlanSteps(tensorId, declaration)}
                label={`${name} chunk along ${names[i]}`}
                title={`elements of ${names[i]} one step of a ${name} task reduces, of ${axis.extent}; "all" takes the axis in one step`}
                invalidTitle={`expected a whole number from 1 to ${axis.extent}, or "all", with a total step count within the safe integer range`}
                className="box-range plan-chunk-field"
                inputMode="numeric"
              />
              <span className="muted">of {axis.extent}</span>
            </label>
          ))}
          <span className="muted">
            {staging.steps} step{staging.steps === 1 ? "" : "s"} per task
          </span>
          {choices.length > 1 && (
            <label
              className="plan-steps-choice"
              title="the dtype one task's running sum is held in; the cast to the result's dtype is in the epilogue"
            >
              <span className="muted">accumulate in</span>
              <select
                value={staging.accumulator}
                onChange={(e) => setPlanSteps(tensorId, withAccumulator(declared, e.target.value as DType, plan, staging))}
                aria-label={`${name} accumulator dtype`}
              >
                {choices.map((dtype) => (
                  <option key={dtype} value={dtype}>{DTYPE_TO_DSL[dtype]}</option>
                ))}
              </select>
            </label>
          )}
          {staging.reduced.length > 1 && (
            <label className="plan-steps-choice">
              <span className="muted">order</span>
              <DraftField
                value={names.join(", ")}
                parse={(text) => parseOrder(text, staging, names)}
                apply={(order) => setPlanSteps(tensorId, withOrder(declared, order, staging))}
                label={`${name} loop order`}
                title="the reduced axes, outermost loop first; the steps of a task run in this order"
                invalidTitle={`expected each reduced axis once: ${names.join(", ")}`}
                className="box-range plan-order-field"
              />
            </label>
          )}
        </>
      ) : (
        <span className="muted" title={`${staging.reason}, so a task has no reduction to divide`}>
          one step per task
        </span>
      )}
      {measured ? (
        <span className="plan-steps-figures">
          <span title={measured.stepBytes.reasons.join("; ") || "the largest step over every task of this tensor"}>
            <span className="muted">largest step</span> {bytesText(measured.stepBytes)}
            <VerdictMark verdict={stepVerdict} limit={budget.stepBytes} what={`the largest step of ${name}`} />
          </span>
          {uncounted && <Uncounted what={uncounted} />}
          {fit && staging.staged && (
            <span className="plan-fit" data-fit={fit.status}>
              <span className="muted">{chunkFitText(fit, staging, names)}</span>
              {fit.status === "fits" && (
                <button
                  className="mini"
                  aria-label={`use the chunk that fits for ${name}`}
                  title={fit.fewerUntried
                    ? "declare it: the fewest steps within the budget of the chunks tried at this tile. There are more than are tried, and others may take fewer. Undo takes it back."
                    : "declare it: of the power-of-two chunks, the fewest steps within the budget at this tile. Undo takes it back."}
                  onClick={() => setPlanSteps(tensorId, fit.spec)}
                >
                  use
                </button>
              )}
              {exploreAlternatives && (
                <button className="mini" onClick={exploreAlternatives}>
                  explore alternatives
                </button>
              )}
            </span>
          )}
          {measured.accumulatorBytes && staging.staged && (
            <span title={measured.accumulatorBytes.reasons.join("; ") || `the running sum of the largest tile, held as ${staging.accumulator}`}>
              <span className="muted">accumulator</span> {bytesText(measured.accumulatorBytes)}
              <VerdictMark verdict={accVerdict} limit={budget.accumulatorBytes} what={`the accumulator of ${name}`} />
            </span>
          )}
        </span>
      ) : (
        <span className="plan-steps-figures muted" title="the largest step is taken over every task and step, and is not sampled; inspect a task to see its own steps">
          <span>largest step not measured: {payload.status === "unmeasured" ? payload.reason : ""}</span>
        </span>
      )}
    </div>
  );
}

/**
 * The inspected task's steps: how many, what one of them reads and needs, the
 * accumulator they build, and what the epilogue reads once at the end.
 */
export function TaskStepsSection({ plan, task }: { plan: TilePlan; task: TaskRef }): React.ReactElement {
  const budget = useStore((s) => s.planBudget);
  const steps = useMemo(() => taskSteps(plan, task), [plan, task]);
  const staged = "staging" in steps ? steps : null;
  const count = staged?.staging.steps ?? 1;
  // The step shown is the store's, so the cards paint the one the panel
  // describes. It belongs to this task of this plan; any other starts at the
  // first step, and a task taken in one step shows none.
  const planStep = useStore((s) => s.planStep);
  const setPlanStep = useStore((s) => s.setPlanStep);
  const current = planStep && planStep.plan === plan && planStep.task === task ? planStep.index : null;
  const index = current === null ? 0 : Math.min(current, count - 1);
  const setIndex = (next: number) => setPlanStep(Math.max(0, Math.min(count - 1, next)));
  useEffect(() => {
    if (staged && count > 1) {
      if (current === null) setPlanStep(0);
    } else if (planStep) setPlanStep(null);
  }, [staged, count, current, planStep, setPlanStep]);
  // Leaving the panel leaves no step on the cards.
  useEffect(() => () => setPlanStep(null), [setPlanStep]);

  const names = useMemo(() => (staged ? reducedAxisNames(plan, staged.staging) : []), [plan, staged]);
  const step = useMemo(() => (staged ? stepOf(plan, staged, index) : null), [plan, staged, index]);
  const uncounted = useMemo(
    () => heldUncounted(plan.graph, step ? step.needs.map((need) => need.tensorId) : computedInTask(plan, task)),
    [plan, task, step]
  );
  const payload = useMemo(() => (step ? stepPayload(plan, step) : null), [plan, step]);
  const largest = useMemo(() => (staged && count > 1 ? taskLargestStep(plan, staged) : null), [plan, staged, count]);

  const explain = useExplanation(
    "steps",
    <>
      A task's contraction sums over its reduced axes. A chunk divides such an axis, and a step is
      the task's tile with one chunk of each: what a step reads is what any kernel running it
      touches at a time, whatever it does with it. The accumulator is the running sum over the
      tile, complete after the last step. Work after the contraction - a bias, an activation, a
      cast - applies to the finished sum, and what it reads is read once per task. Set chunks
      beside the tensor's tile above.
    </>
  );
  const nameOf = (tensorId: string) => plan.graph.tensors[tensorId].name;

  return (
    <Fold
      title="Steps"
      note={count === 1 ? "one step" : `showing ${index + 1} of ${count}`}
      actions={explain.button}
      lead={explain.panel}
    >
      {!staged || !step || !payload ? (
        <p className="hint">
          One step: {"reason" in steps ? steps.reason : ""}. What this task reads, above, is what it
          holds{uncounted && `, beside ${uncounted}`}.
        </p>
      ) : (
        <>
          <dl className="plan-facts">
            <dt>steps</dt>
            <dd>
              {count}
              <span className="muted">
                {staged.staging.reduced.map((axis, i) =>
                  axis.chunk === axis.extent ? "" : ` · ${axis.chunk} of ${names[i]} ${axis.extent}`
                )}
              </span>
            </dd>
            <dt>accumulator</dt>
            <dd title={staged.accumulator.bytes.reasons.join("; ") || undefined}>
              {bytesText(staged.accumulator.bytes)}{" "}
              <VerdictMark
                verdict={budgetVerdict(staged.accumulator.bytes, budget.accumulatorBytes)}
                limit={budget.accumulatorBytes}
                what="this task's accumulator"
              />
              <span className="muted"> · {DTYPE_TO_DSL[staged.accumulator.dtype]}</span>
              <pre className="plan-slice">
                {nameOf(staged.staging.output)}[{staged.outBox.map((I) => `${I.lo}:${I.hi}`).join(", ")}]
              </pre>
            </dd>
          </dl>
          {count > 1 && (
            <div className="plan-step-nav" role="group" aria-label="step">
              <button className="mini" onClick={() => setIndex(index - 1)} disabled={index === 0} aria-label="previous step" title="previous step">‹</button>
              <input
                type="range"
                min={0}
                max={count - 1}
                value={index}
                onChange={(e) => setIndex(Number(e.target.value))}
                aria-label="step of this task"
              />
              <button className="mini" onClick={() => setIndex(index + 1)} disabled={index === count - 1} aria-label="next step" title="next step">›</button>
            </div>
          )}
          <p className="plan-step-where">
            step {index + 1} of {count}
            <span className="muted">
              {staged.staging.reduced.map((axis, i) => {
                const I = step.box[axis.axis];
                return ` · ${names[i]} ${I.lo}:${I.hi}`;
              })}
            </span>
          </p>
          <p className="plan-op">
            <span className="muted">this step reads</span> {bytesText(payload.bytes)}{" "}
            <VerdictMark verdict={budgetVerdict(payload.bytes, budget.stepBytes)} limit={budget.stepBytes} what="this step" />
            {uncounted && <> <Uncounted what={uncounted} /></>}
            <span className="muted" title={step.flops.reasons.join("; ") || undefined}> · {formatFigure(step.flops, fmt)} FLOP</span>
          </p>
          {payload.tensors.map((t) => (
            <div className="plan-demand" key={t.tensorId}>
              <div className="plan-demand-head">
                <code>{nameOf(t.tensorId)}</code>
                <span className="muted">{bytesText(t.bytes)}</span>
                {!t.region.exact && <span className="badge approx" title={t.region.reasons.join("; ")}>≈</span>}
              </div>
              <pre className="plan-slice">{regionSliceExprs(nameOf(t.tensorId), t.region).join("\n")}</pre>
            </div>
          ))}
          {step.needs.length > 0 && (
            <p className="hint plan-steps-slices" title="untiled tensors between what the step reads and the contraction; whether a kernel keeps them or recomputes them is not modelled">
              needs{" "}
              {step.needs.map((need, i) => (
                <React.Fragment key={need.tensorId}>
                  {i > 0 && ", "}
                  <Slices exprs={regionSliceExprs(nameOf(need.tensorId), need.region)} />
                </React.Fragment>
              ))}
              , computed in the task
            </p>
          )}
          {count > 1 && largest && (
            <p className="hint">
              {largest.status === "measured" ? (
                <>
                  {largest.uniform ? "Every step of this task reads" : "Largest step of this task:"}{" "}
                  {bytesText(largest.bytes)}
                  {!largest.uniform && largest.index !== index && (
                    <>
                      {" "}
                      <button className="mini" onClick={() => setIndex(largest.index)} title={largest.bytes.status === "exact" ? "show that step" : "show the step with the largest bound; its true size may be smaller"}>
                        step {largest.index + 1}
                      </button>
                    </>
                  )}
                </>
              ) : (
                <>Largest step of this task not measured ({largest.reason}): only the step shown is measured here.</>
              )}
            </p>
          )}
          {staged.epilogue.length > 0 && (
            <p className="hint plan-steps-slices" title="read by the work after the contraction, once per task and in no step">
              After the last step, read once:{" "}
              {staged.epilogue.map((read, i) => (
                <React.Fragment key={`${read.node}/${read.slot}`}>
                  {i > 0 && ", "}
                  <Slices exprs={regionSliceExprs(nameOf(read.tensorId), read.region)} />
                </React.Fragment>
              ))}
            </p>
          )}
        </>
      )}
    </Fold>
  );
}
