import React, { useMemo } from "react";
import type { TilePlan } from "../../core/plan/plan";
import { fmt, formatBytes } from "../../view/format";
import { planLaws, type LawRow } from "../../view/plan-laws";
import "./PlanLaws.css";

/** The word an exact value is followed by in its title. A count names its own
 * thing in the row's label, so it takes none. */
const UNIT_WORD: Record<LawRow["unit"], string> = { bytes: " bytes", flops: " FLOPs", count: "" };

/** One law: its label, the expression, and its figure at the current plan
 * where there is one. The figure is rounded for reading, so the exact integer
 * is on hover. */
function LawRows({ rows }: { rows: readonly LawRow[] }): React.ReactElement {
  return (
    <dl className="plan-facts plan-laws-rows">
      {rows.map((row) => (
        <React.Fragment key={row.label}>
          <dt>{row.label}</dt>
          <dd>
            <code>{row.expr}</code>
            {row.value !== null && (
              <span className="muted" title={`${row.value.toLocaleString("en-US")}${UNIT_WORD[row.unit]}`}>
                {" "}= {row.unit === "bytes" ? formatBytes(row.value) : fmt(row.value)}
              </span>
            )}
          </dd>
        </React.Fragment>
      ))}
    </dl>
  );
}

/**
 * A staged tensor's closed forms, closed by default under its steps. The laws
 * of a full tile and chunk hold under stated conditions, so those are listed
 * with them; the family's sums hold without any.
 */
export function TensorLaws({ plan, tensorId }: { plan: TilePlan; tensorId: string }): React.ReactElement {
  const laws = useMemo(() => planLaws(plan, tensorId), [plan, tensorId]);
  return (
    <details className="plan-laws">
      <summary title={laws.status === "available" ? laws.assumptions.join("; ") : undefined}>closed forms</summary>
      {laws.status === "unavailable" ? (
        <p className="hint">No closed form: {laws.reason}.</p>
      ) : (
        <>
          <div className="plan-laws-head">a full tile and chunk</div>
          <p className="muted plan-laws-note">Holds where {laws.conditions.join("; ")}.</p>
          {!laws.hasFullTile && (
            <p className="muted plan-laws-note">No tile of this tiling is full, so these have no figure here.</p>
          )}
          <LawRows rows={laws.full} />
          <div className="plan-laws-head">the whole tensor</div>
          <p className="muted plan-laws-note">Sums over every task of this tensor; they hold for any tile and chunk extents.</p>
          <LawRows rows={laws.family} />
          <p className="muted plan-laws-note">
            <code>tile[·]</code> and <code>chunk[·]</code> are this tensor's tile and chunk extents; edit them
            above and the figures follow.
          </p>
        </>
      )}
    </details>
  );
}
