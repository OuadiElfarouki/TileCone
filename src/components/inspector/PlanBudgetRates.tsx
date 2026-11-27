/**
 * The numbers the engineer states for the Plan view: the step and accumulator
 * budget the payloads are checked against, and the rates and SM count the time
 * bound divides by.
 */
import React, { useMemo } from "react";
import type { Work } from "../../core/plan/interfaces";
import { MACHINE_PRESETS } from "../../core/plan/presets";
import { planTimeBound } from "../../core/plan/time-bound";
import { formatBudgetBytes, parseBudgetBytes, parseBytes } from "../../view/plan-steps";
import { formatRate, parseRate, timeBoundRates, timeBoundText } from "../../view/plan-time";
import { useStore } from "../../state/store";
import { DraftField } from "../chrome/DraftField";
import "./PlanBudgetRates.css";

/** The budget the engineer states: two numbers, typed as byte counts. */
export function PlanBudget(): React.ReactElement {
  const budget = useStore((s) => s.planBudget);
  const setPlanBudget = useStore((s) => s.setPlanBudget);
  return (
    <div className="plan-budget" role="group" aria-label="budget">
      <span className="plan-budget-key">budget</span>
      <label>
        <span className="muted">step</span>
        <DraftField
          value={formatBudgetBytes(budget.stepBytes)}
          parse={(text) => parseBudgetBytes(text, budget.stepBytes)}
          apply={(stepBytes) => setPlanBudget({ ...budget, stepBytes })}
          label="bytes a task may hold of its operands per step"
          title="bytes a task may hold of its operands at a time: what one step of its contraction reads. Typed as 99 KB, 1.5 MB or a byte count"
          invalidTitle="expected a byte count such as 99 KB, 1.5 MB or 4096"
          className="box-range plan-budget-field"
        />
      </label>
      <label>
        <span className="muted">accumulator</span>
        <DraftField
          value={budget.accumulatorBytes === undefined ? "no limit" : formatBudgetBytes(budget.accumulatorBytes)}
          parse={(text) => (/^\s*(|none|no limit)\s*$/i.test(text) ? ("none" as const) :
            budget.accumulatorBytes === undefined ? parseBytes(text) : parseBudgetBytes(text, budget.accumulatorBytes))}
          apply={(parsed) =>
            setPlanBudget(parsed === "none" ? { stepBytes: budget.stepBytes } : { ...budget, accumulatorBytes: parsed })
          }
          label="bytes an accumulator may take"
          title="bytes one task's running sum may take; empty for no limit. Without a limit the sweep is led by one task computing a whole output"
          invalidTitle="expected a byte count such as 16 KB, or nothing for no limit"
          className="box-range plan-budget-field"
        />
      </label>
    </div>
  );
}

/**
 * The two rates the time bound divides by, typed like the budget, and the
 * bound they give for the current plan's whole-plan work. Both are upper
 * limits the engineer states, so the bound is a lower one and says so.
 */
export function PlanRates({ total }: { total: Work }): React.ReactElement {
  const rates = useStore((s) => s.planRates);
  const setPlanRates = useStore((s) => s.setPlanRates);
  // One task runs on one SM, so its rate is at most one SM's share of the
  // stated peak. The SM count is the engineer's when stated, else the preset's,
  // and the hint below says which.
  const preset = MACHINE_PRESETS[0];
  const sms = rates.sms ?? preset.sms;
  const bound = useMemo(() => planTimeBound(total, timeBoundRates(rates, preset.sms)), [total, rates, preset.sms]);
  const smsUnset = preset.sms === undefined ? "unset" : `${preset.sms} (preset)`;
  const text = bound ? timeBoundText(bound) : null;
  const without = (key: "flopsPerSecond" | "bytesPerSecond" | "sms") => {
    const next = { ...rates };
    delete next[key];
    return next;
  };
  return (
    <>
      <div className="plan-budget plan-rates" role="group" aria-label="rates">
        <span className="plan-budget-key">rates</span>
        <label>
          <span className="muted">compute</span>
          <DraftField
            value={rates.flopsPerSecond === undefined ? "unset" : formatRate(rates.flopsPerSecond, "FLOP/s")}
            parse={parseRate}
            apply={(rate) =>
              setPlanRates(rate === "none" ? without("flopsPerSecond") : { ...rates, flopsPerSecond: rate })
            }
            label="peak FLOPs per second"
            title="the peak arithmetic rate, an upper limit: typed as 36e12, 36 T or 36 TFLOP/s; empty for none"
            invalidTitle="expected a rate such as 36e12, 36 T or 36 TFLOP/s, or nothing for none"
            className="box-range plan-budget-field"
          />
        </label>
        <label>
          <span className="muted">SMs</span>
          <DraftField
            value={rates.sms === undefined ? smsUnset : String(rates.sms)}
            parse={(text) => {
              const trimmed = text.trim();
              if (/^(|none|unset)$/i.test(trimmed) || trimmed === smsUnset) return "none" as const;
              const count = /^\d+$/.test(trimmed) ? Number(trimmed) : NaN;
              return Number.isSafeInteger(count) && count > 0 ? count : null;
            }}
            apply={(count) => setPlanRates(count === "none" ? without("sms") : { ...rates, sms: count })}
            label="streaming multiprocessors"
            title={`how many SMs the compute rate is spread over: a task runs on one, so no task runs faster than the rate divided by this; empty for the preset's ${preset.sms ?? "count"}`}
            invalidTitle={`expected a whole number of SMs, or nothing for the preset's ${preset.sms ?? "count"}`}
            className="box-range plan-budget-field"
            inputMode="numeric"
          />
        </label>
        <label>
          <span className="muted">memory</span>
          <DraftField
            value={rates.bytesPerSecond === undefined ? "unset" : formatRate(rates.bytesPerSecond, "B/s")}
            parse={parseRate}
            apply={(rate) =>
              setPlanRates(rate === "none" ? without("bytesPerSecond") : { ...rates, bytesPerSecond: rate })
            }
            label="memory bandwidth in bytes per second"
            title="the bandwidth the bytes read and written cross, an upper limit: typed as 1.8 TB/s or 900e9; empty for none"
            invalidTitle="expected a rate such as 1.8 TB/s or 900e9, or nothing for none"
            className="box-range plan-budget-field"
          />
        </label>
      </div>
      {text && (
        <>
          <p className="plan-time">
            time {text.bound ?? "no bound"}
            {/* One span per term, so a line breaks between terms and not inside a figure. */}
            {text.terms.map((term) => (
              <span className="muted plan-time-term" key={term}> · {term}</span>
            ))}
          </p>
          {text.notes.map((note) => (
            <p className="hint" key={note}>{note}</p>
          ))}
          <p className="hint">
            A lower bound under the stated rates, not a run time: it assumes the counted arithmetic is
            executed and the distinct bytes read and written cross that bandwidth. Cache residency or
            another algorithm can break those assumptions.
            {bound?.terms.largestTask &&
              ` The largest-task term assumes a task runs on one SM, at most the compute rate ÷ ${sms} SMs (${rates.sms === undefined ? preset.name : "stated"}); a plan cannot finish before its largest task.`}
          </p>
        </>
      )}
    </>
  );
}
