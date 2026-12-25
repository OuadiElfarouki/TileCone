/** The Backward and Forward Cone sections: one row per tensor, with its footprint. */

import React from "react";
import type { RegionChange } from "../../core/cone-change";
import { Contribution } from "../../core/contribution";
import { sumFigures, TensorReadout } from "../../core/metrics";
import { count, Region, subtract, union } from "../../core/region";
import { fmt, formatBytes, formatFigure } from "../../view/format";
import { boxColor, rgbCss } from "../../view/palette";
import { SHORTCUTS } from "../../view/shortcuts";
import { changedCount, regionChangeText, regionChangeTitle } from "../../view/tile-change";
import { ConeDirection, MAX_PER_BOX_PROPS, partHue } from "../../view/workspace";
import { useStore } from "../../state/store";
import { CopyButton } from "../chrome/CopyButton";
import type { ConeChange } from "./inspector-analysis";

/** Past the cap there is no per-tile propagation left to read, and three places
 *  used to say so in three different ways. */
export const MERGED_AT_CAP = `over ${MAX_PER_BOX_PROPS} tiles: traced as one merged region, not per tile`;

/** Both cones report an empty selection the same way. */
export const NO_ENABLED_TILES = "No tiles are enabled, include one above to analyse it.";

export const EMPTY_REGION: Region = { boxes: [], exact: true, reasons: [] };

/**
 * How a readout is attributed to individual tiles: the per-tile propagation
 * when there is one, which tiles are switched off, which one is focused, and
 * the theme the tile hues are mixed for. The footprint bar, the row around it
 * and the section around that all need the same four, so they travel together
 * rather than being restated at every level.
 */
export type TileAttribution = {
  perBox: ReturnType<typeof useStore.getState>["perBox"];
  hiddenBoxes: Set<number>;
  focusedBox: number | null;
  dark: boolean;
};

export function FootprintBar({
  tensorId,
  direction,
  elements,
  totalElements,
  attr: { perBox, hiddenBoxes, focusedBox, dark },
}: {
  tensorId: string;
  direction: ConeDirection;
  elements: number;
  totalElements: number;
  attr: TileAttribution;
}): React.ReactElement {
  const parts = useStore((s) => s.selection?.parts);
  if (totalElements <= 0) return <span className="footprint-bar" />;

  const regions = perBox?.map(
    (prop, index) => hiddenBoxes.has(index)
      ? EMPTY_REGION
      : prop[direction]?.tensors.get(tensorId)?.region ?? EMPTY_REGION
  );
  const segments: { elements: number; color: string; title: string; shared?: boolean }[] = [];

  if (regions && focusedBox !== null && regions[focusedBox]) {
    segments.push({
      elements,
      color: rgbCss(boxColor(partHue(parts, focusedBox), dark)),
      title: `tile ${focusedBox + 1}: ${fmt(elements)} elements`,
    });
  } else if (regions) {
    let exclusiveTotal = 0;
    regions.forEach((region, index) => {
      let others = EMPTY_REGION;
      regions.forEach((other, otherIndex) => {
        if (otherIndex !== index) others = union(others, other);
      });
      const exclusive = count(subtract(region, others));
      exclusiveTotal += exclusive;
      if (exclusive > 0)
        segments.push({
          elements: exclusive,
          color: rgbCss(boxColor(partHue(parts, index), dark)),
          title: `tile ${index + 1} only: ${fmt(exclusive)} elements`,
        });
    });
    const shared = Math.max(0, elements - exclusiveTotal);
    if (shared > 0)
      segments.push({
        elements: shared,
        color: "",
        title: `shared by multiple tiles: ${fmt(shared)} elements`,
        shared: true,
      });
  } else if (elements > 0) {
    segments.push({ elements, color: "var(--muted)", title: `${fmt(elements)} elements touched` });
  }

  return (
    <span
      className="footprint-bar"
      title={`whole bar = ${fmt(totalElements)} tensor elements`}
      aria-label={`${fmt(elements)} of ${fmt(totalElements)} elements touched`}
    >
      {segments.map((segment, index) => (
        <i
          key={index}
          className={segment.shared ? "shared" : ""}
          title={segment.title}
          style={{
            width: `${Math.min(100, (segment.elements / totalElements) * 100)}%`,
            background: segment.color || undefined,
          }}
        />
      ))}
    </span>
  );
}

/** Slice expressions minus the over-approximation comment the readout appends. */
export const sliceLines = (row: TensorReadout) =>
  row.sliceExprs.filter((line) => !line.startsWith("#"));

/** What the last edit of the tile changed for one tensor. */
function RowChange({ tensorId, direction, change }: {
  tensorId: string;
  direction: ConeDirection;
  change: RegionChange;
}): React.ReactElement | null {
  const tensor = useStore((s) => s.resolved?.tensors[tensorId]);
  return tensor ? (
    <span className="tile-change" data-change={change.kind} title={regionChangeTitle(tensor, change, direction)}>
      {regionChangeText(tensor, change)}
    </span>
  ) : null;
}

/** The tensors the last edit took out of the list. What was needed of one the earlier readout
 *  over-approximated is not known - not even that any of it was - so those are said apart. */
function GoneTensors({ direction, change }: { direction: ConeDirection; change: ConeChange }): React.ReactElement {
  const verb = direction === "backward" ? "needed" : "fed";
  const known = change.gone.filter((row) => change.byTensor.get(row.tensorId)?.kind === "changed");
  const line = (lead: string, rows: TensorReadout[]) => rows.length > 0 && (
    <p className="hint cone-gone" title={`before the edit: ${rows.map((row) => `${row.name} ${formatFigure(row.byteFigure, formatBytes)}`).join(", ")}`}>
      {lead}: {rows.map((row) => row.name).join(", ")}
    </p>
  );
  return (
    <>
      {line(`no longer ${verb}`, known)}
      {line(`not ${verb} now, over-approximated before`, change.gone.filter((row) => !known.includes(row)))}
    </>
  );
}

/**
 * One tensor in one direction: how much of it the tile touches, why it has that
 * shape, and -downstream- whether the tile finishes it or only feeds it. After
 * an edit of the tile, also what the edit changed of it.
 */
export function ConeRow({
  row,
  direction,
  hue,
  flags,
  contribution,
  attr,
  change,
}: {
  row: TensorReadout;
  direction: ConeDirection;
  hue: string;
  flags: string[];
  contribution?: Contribution;
  attr: TileAttribution;
  change?: RegionChange;
}): React.ReactElement {
  const exprs = sliceLines(row);
  const share = row.totalElements > 0 ? (row.elements / row.totalElements) * 100 : 0;

  return (
    <div className="cone-row">
      {/* The slice is the answer, so it leads the row whole: wrapped when long,
          never cut. More than one box moves to its own block below. */}
      <div className="cone-row-head">
        <b>{row.name}</b>
        {exprs.length === 1 && (
          <code className="cone-expr">{exprs[0].slice(row.name.length)}</code>
        )}
        {!row.exact && <span className="badge approx" title={row.reasons.join("; ")}>≈</span>}
        {/* At the line's end, where the marks form a column and an edit adds no line. */}
        {change && <RowChange tensorId={row.tensorId} direction={direction} change={change} />}
      </div>
      {attr.perBox ? (
        <FootprintBar
          tensorId={row.tensorId}
          direction={direction}
          elements={row.elements}
          totalElements={row.totalElements}
          attr={attr}
        />
      ) : (
        <span
          className="cone-bar"
          title={`${fmt(row.elements)} of ${fmt(row.totalElements)} elements`}
          aria-label={`${share.toFixed(1)} percent of ${row.name}`}
        >
          <i style={{ width: `${Math.min(100, share)}%`, background: hue }} />
        </span>
      )}
      <div className="cone-row-meta">
        {row.isInput && <span title="read from memory: no operation produces it">graph input</span>}
        <span title={`operations between this tensor and the tile, along this direction`}>
          {row.depth} op{row.depth === 1 ? "" : "s"} away
        </span>
        <span className="row-stats">
          {share.toFixed(1)}% · {formatFigure(row.byteFigure, formatBytes)}
          {row.boxCount > 1 && ` · ${row.boxCount} boxes`}
          {/* Boxes may overlap - two operand slots reading one tensor give two
              bands sharing a corner. Without this the listed boxes visibly sum
              past the element total and the row looks like it is miscounting,
              when in fact the total is the union and the shared elements are
              read twice. Stated only when there are some. */}
          {row.overlap > 0 && (
            <span
              className="row-shared"
              title={`${row.overlap.toLocaleString()} element${row.overlap === 1 ? "" : "s"} lie in more than one box, counted once in the total`}
            >
              {" "}· {row.overlap.toLocaleString()} shared
            </span>
          )}
        </span>
        <CopyButton
          className="mini copy-exprs"
          title="copy this tensor's slice expressions"
          text={() => exprs.join("\n")}
          label="copy"
        />
      </div>
      {flags.map((flag) => (
        <span className="cone-flag" key={flag}>
          {flag}
        </span>
      ))}
      {contribution?.partial && (
        <span className="cone-flag">
          partial : {contribution.detail}
          {!contribution.exact && " (from an over-approximated region)"}
        </span>
      )}
      {exprs.length > 1 && (
        <div className="slice-exprs">
          {exprs.slice(0, 4).map((line, index) => (
            <code key={index}>{line}</code>
          ))}
          {exprs.length > 4 && (
            <code className="muted"># … {exprs.length - 4} more boxes</code>
          )}
        </div>
      )}
    </div>
  );
}

/* One direction, one identity: the heading, the glyph, the paint and the key
   that toggles it all follow from `direction`, so a call site names only the
   direction. The shortcut letters come from the manifest that binds them. */

export const CONE = {
  backward: { title: "Backward Cone", arrow: "↑", paint: "needs", key: SHORTCUTS.needs },
  forward: { title: "Forward Cone", arrow: "↓", paint: "feeds", key: SHORTCUTS.feeds },
} as const satisfies Record<ConeDirection, unknown>;

/* The two classes of question the panel answers, and the promise each one
   makes. A figure under Dependencies is a function of the graph and the drawn
   region - exact, or a bound that names why. A figure under Plan rests on a
   declared tiling, and is exact for that tiling or bounded; nothing in either
   view assumes an execution the reader did not state. */

export function ConeSection({
  direction,
  rows,
  hue,
  flags,
  contributions: contrib,
  enabled,
  onToggle,
  empty,
  attr,
  change,
}: {
  direction: ConeDirection;
  rows: TensorReadout[];
  hue: string;
  flags: Map<string, string[]>;
  contributions?: Map<string, Contribution>;
  enabled: boolean;
  onToggle: () => void;
  empty: string;
  attr: TileAttribution;
  /** What the last edit of the tile changed, when the rows are about that tile. */
  change?: ConeChange;
}): React.ReactElement {
  const { title, arrow, paint, key } = CONE[direction];
  const bytes = sumFigures(rows.map((row) => row.byteFigure));
  const verdicts = contrib ? [...contrib.values()] : [];
  const partial = verdicts.filter((item) => item.partial).length;
  const completed = verdicts.length - partial;
  const renderRow = (row: TensorReadout) => (
    <ConeRow key={row.tensorId} row={row} direction={direction} hue={hue}
      flags={flags.get(row.tensorId) ?? []} contribution={contrib?.get(row.tensorId)} attr={attr}
      change={change?.byTensor.get(row.tensorId)} />
  );

  return (
    <section className="cone-section">
      <div className="cone-head">
        <button
          className={`cone-toggle${enabled ? " on" : ""}`}
          onClick={onToggle}
          aria-pressed={enabled}
          aria-expanded={enabled}
          title={`${enabled ? "hide" : "show"} ${title.toLowerCase()} (${key.keys[0]})`}
        >
          <span className={`cone-key ${paint}`} aria-hidden />
          <span className="cone-arrow" aria-hidden>{arrow}</span>
          <span>{direction === "backward" ? "What it needs" : "What it feeds"}</span>
          <span className="sr-only"> ({title})</span>
        </button>
        <span className="rollup">
          {rows.length} tensor{rows.length === 1 ? "" : "s"}
          {verdicts.length > 0 && ` · ${completed} completed, ${partial} partial`}
          {` · ${formatFigure(bytes, formatBytes)}`}
        </span>
      </div>
      {enabled &&
        (rows.length ? (
          coneGroups(direction, rows).map((group) => (
            <React.Fragment key={group.title ?? "rows"}>
              {group.title && (
                <div className="cone-group">
                  <span>{group.title}</span>
                  <span className="rollup">
                    {group.rows.length} · {formatFigure(sumFigures(group.rows.map((row) => row.byteFigure)), formatBytes)}
                  </span>
                </div>
              )}
              {group.rows.slice(0, 2).map(renderRow)}
              {group.rows.length > 2 && (
                <details className="cone-more">
                  {/* The rows in view say what changed for themselves; the folded ones are counted. */}
                  <summary>
                    {group.rows.length - 2} more tensors
                    {change && ` · ${changedCount(group.rows.slice(2).map((row) => row.tensorId), change.byTensor)}`}
                  </summary>
                  {group.rows.slice(2).map(renderRow)}
                </details>
              )}
            </React.Fragment>
          ))
        ) : (
          <p className="hint">{empty}</p>
        ))}
      {enabled && change && <GoneTensors direction={direction} change={change} />}
    </section>
  );
}

/**
 * The Backward Cone's rows, graph inputs first. What a tile reads from memory
 * is what its cost is made of; the intermediates are how it got there, and in
 * a layer they are most of the rows. Order within each group is kept. A cone
 * with only one kind of row, and the Forward Cone, are listed as they are.
 * @internal Exported for tests.
 */
export function coneGroups(
  direction: ConeDirection,
  rows: TensorReadout[]
): { title: string | null; rows: TensorReadout[] }[] {
  const inputs = rows.filter((row) => row.isInput);
  const intermediates = rows.filter((row) => !row.isInput);
  if (direction !== "backward" || !inputs.length || !intermediates.length)
    return [{ title: null, rows }];
  return [
    { title: "Graph inputs", rows: inputs },
    { title: "Intermediates", rows: intermediates },
  ];
}
