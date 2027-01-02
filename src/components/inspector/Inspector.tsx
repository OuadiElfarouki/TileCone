import React, { useMemo } from "react";
import { MAX_CONTRIBUTION_PROBES } from "../../core/contribution";
import { type AggregateReadout, type Figure, sumFigures } from "../../core/metrics";
import { formatBoxIndices } from "../../core/region";
import { fmt, formatBytes, formatFigure } from "../../view/format";
import { demandDetail, demandSummary } from "../../view/demand";
import { aggregateColors, boxColor, rgbCss } from "../../view/palette";
import { SHORTCUTS } from "../../view/shortcuts";
import { figureChange, lastTileEdit } from "../../view/tile-change";
import { graphIsInteractive, MAX_PER_BOX_PROPS, partHue, partsOn } from "../../view/workspace";
import { useDark, useStore } from "../../state/store";
import { AxisEditor } from "./AxisEditor";
import { PlanPanel } from "./PlanPanel";
import { ConeSection, MERGED_AT_CAP, NO_ENABLED_TILES, sliceLines, TileAttribution } from "./cones";
import {
  analysisTensorId,
  groupAttribution,
  groupFocus,
  useInspectorAnalysis,
} from "./inspector-analysis";
import { DependencyNotes } from "./notes";
import { OperandReuse } from "./operand-reuse";
import { EmptyPanel } from "./empty-panel";
import { RegionEditor } from "./tiles";
import { usePlanReplay } from "./usePlanReplay";
import { useExplanation } from "../chrome/Explain";

export function Inspector(): React.ReactElement {
  const interactive = useStore(graphIsInteractive);
  if (!interactive) return (
    <aside className="inspector" aria-label="Tile inspector">
      <p className="hint inactive-graph-message" role="status">Run the source to inspect the graph.</p>
    </aside>
  );
  return <ActiveInspector />;
}

/* Summed through the figure algebra rather than by adding three numbers, so
   the total inherits the weakest of the three claims instead of presenting
   itself as whatever the last one was. It is every byte the cone touches,
   not what is live at one time, so it is not called a working set. */
const footprintOf = (metrics: AggregateReadout): Figure =>
  sumFigures([metrics.inputBytes, metrics.intermediateBytes, metrics.outputBytes]);

/** The cost block's rows. */
const COSTS: { label: string; title?: string; figure: (metrics: AggregateReadout) => Figure; format: (value: number) => string }[] = [
  { label: "FLOPs", figure: (m) => m.flops, format: fmt },
  { label: "input bytes", figure: (m) => m.inputBytes, format: formatBytes },
  { label: "intermediate bytes", figure: (m) => m.intermediateBytes, format: formatBytes },
  { label: "output bytes", figure: (m) => m.outputBytes, format: formatBytes },
  {
    label: "footprint",
    title: "every byte of the graph's tensors that the cone touches: inputs, intermediates and outputs together, not what is live at one time",
    figure: footprintOf,
    format: formatBytes,
  },
];

/** Unmounting retires pending analysis and replay timers with the active view. */
function ActiveInspector(): React.ReactElement {
  const costHelp = useExplanation(
    "the cost",
    <>
      Each tensor counts the elements the tile needs of it once, at its own dtype&apos;s width. Input bytes are the
      graph inputs; intermediate bytes the tensors computed along the way, apart from views (permute, slice,
      broadcast, a reshape that copies nothing), which share their input&apos;s storage; output bytes the tile.
      FLOPs count arithmetic, a multiply-add as two, whatever the dtype. The footprint is every byte involved,
      not memory traffic or what is live at once: whether an intermediate is written to memory is a plan&apos;s
      choice.
    </>
  );
  const resolved = useStore((s) => s.resolved);
  const dark = useDark();
  const selection = useStore((s) => s.selection);
  const byTensorRes = useStore((s) => s.byTensorRes);
  const direction = useStore((s) => s.direction);
  const toggleDirection = useStore((s) => s.toggleDirection);
  const showEntangled = useStore((s) => s.showEntangled);
  const toggleEntangled = useStore((s) => s.toggleEntangled);
  const entangled = useStore((s) => s.entangled);
  const perBox = useStore((s) => s.perBox);
  const hiddenBoxes = useStore((s) => s.hiddenBoxes);
  const tab = useStore((s) => s.inspectorTab);
  const tileFocus = useStore((s) => s.focusedBox);
  /**
   * The tile group everything below the tiles list describes, and the focus
   * that is allowed to narrow it.
   *
   * The group is store state named by a draw, a pin, or the group header, so a
   * tile drawn on another tensor moves the readout with it. Focus narrows
   * within that group and stops there: `groupFocus` is null while the pointer
   * is over another group's row, which leaves that row lit on the canvas
   * without re-scoping the panel under it.
   */
  const selectedGroup = useStore((s) => s.analysisGroup);
  // Above the attribution cap, tile hover must not masquerade as a single-tile readout.
  const rawFocus = perBox ? tileFocus : null;
  // Stable across renders, so the memos below key off the selection itself
  // rather than off a fresh empty array.
  const parts = useMemo(() => selection?.parts ?? [], [selection]);
  const activeTensorId = analysisTensorId(parts, selectedGroup);
  /** Everything below the tiles list reads the narrowed focus, never the raw
   *  one, so a hover outside the group cannot reach any of it. */
  const focusedBox = groupFocus(parts, rawFocus, activeTensorId);
  const selectGroup = useStore((s) => s.selectAnalysisGroup);
  const history = useStore((s) => s.workspaceHistory);
  const edit = useMemo(() => lastTileEdit(selection, history), [selection, history]);
  /** The tile the axis table describes: the focused one, else the last drawn in
   *  the group. */
  const axisIndex = focusedBox ?? (activeTensorId
    ? parts.reduce<number | null>((last, part, i) => part.tensorId === activeTensorId ? i : last, null)
    : null);

  const plan = useStore((s) => s.plan);
  const planTask = useStore((s) => s.planTask);
  const replay = usePlanReplay({ plan, task: planTask, tab });

  const {
    metrics,
    sharing,
    reads,
    findings,
    seeds,
    contribution: contrib,
    upstream,
    downstream,
    change,
  } = useInspectorAnalysis({
    resolved,
    selection,
    perBox,
    byTensorRes,
    hiddenBoxes,
    focusedBox,
    activeTensorId,
    direction,
    tab,
    edit,
  });

  if (!resolved) return <aside className="inspector" aria-label="Tile inspector" />;

  /**
   * Everything below the tiles list is counted over the active group, not over
   * the whole selection: a tile on another tensor is not part of this answer
   * and must not appear in its totals or its "N tiles" wording.
   */
  const groupParts = activeTensorId ? partsOn(selection, activeTensorId) : [];
  const selBoxes = groupParts.length;
  const enabledBoxes = groupParts.filter((part) => !hiddenBoxes.has(part.index)).length;
  /** What the cone sections need to paint a readout per tile, in one piece. */
  const attribution: TileAttribution = {
    perBox: groupAttribution(perBox, parts, activeTensorId),
    hiddenBoxes,
    focusedBox,
    dark,
  };
  /** Past the cap the cones are still correct, but merged rather than attributed.
   *  The cap counts the whole selection, because that is what `perBox` tracks. */
  const merged = !perBox;
  const aggregate = aggregateColors(dark);
  /** A bar carries the hue of the tile it belongs to, or the aggregate when the
   *  rows describe several tiles at once. */
  const coneHue = (cone: "upstream" | "downstream") => {
    if (focusedBox !== null) return rgbCss(boxColor(partHue(selection?.parts, focusedBox), dark));
    if (selBoxes === 1 && !merged) return rgbCss(boxColor(partHue(selection?.parts, groupParts[0].index), dark));
    return rgbCss(cone === "upstream" ? aggregate.upstream : aggregate.downstream);
  };

  // Both questions keep their heading in the inspector; the filter collapses
  // its rows and canvas paint. The store refuses to collapse the final one.
  const showUpstream = direction === "backward" || direction === "both";
  const showDownstream = direction === "forward" || direction === "both";

  // An empty section has two causes, and they are different findings: the
  // selection sits at the edge of the graph, or what it reaches is selected too
  // and is therefore not something it reads or feeds.
  const seedIds = [...seeds.keys()];
  const upstreamEmpty = enabledBoxes === 0
    ? NO_ENABLED_TILES
    : seedIds.some((id) => resolved.tensors[id].producer)
      ? "Everything the selection needs is itself selected."
      : "Every selected tensor is a graph input, it needs nothing earlier.";
  const downstreamEmpty = enabledBoxes === 0
    ? NO_ENABLED_TILES
    : seedIds.some((id) => resolved.consumers[id]?.length)
      ? "Everything the selection feeds is itself selected."
      : "Nothing consumes this selection, it feeds no later tensor.";

  const visibleRows = [...(showUpstream ? upstream : []), ...(showDownstream ? downstream : [])];
  const approxRows = visibleRows.filter((row) => !row.exact).length;
  const approxReasons = [
    ...new Set(visibleRows.filter((row) => !row.exact).flatMap((row) => row.reasons)),
  ];
  /* One row per entangled region, skipping tiles the user hid so the list and
     the paint describe the same set. */
  const entangledRows = (entangled ?? []).flatMap((forPart, index) =>
    parts[index]?.tensorId !== activeTensorId || hiddenBoxes.has(index) || (focusedBox !== null && focusedBox !== index)
      ? []
      : forPart.map((e) => ({
          name: resolved?.tensors[e.tensorId]?.name ?? e.tensorId,
          op: e.op,
          region: e.region,
        }))
  );

  /**
   * What the Cost figures actually cover, named in the heading.
   *
   * Merged is the common case and it was the one the heading got wrong: with
   * several tiles and no focus every figure describes their *union*, and the
   * heading still read "this tile". Past the attribution cap `hiddenBoxes` is
   * not honoured either (`enabledPropResult` returns the whole aggregate), so
   * the count has to come from what was measured rather than from what is
   * switched on.
   */
  const measuredBoxes = perBox ? enabledBoxes : selBoxes;
  const costScope =
    focusedBox !== null && perBox
      ? `tile ${focusedBox + 1}`
      : measuredBoxes > 1
        ? `${measuredBoxes === selBoxes ? measuredBoxes : `${measuredBoxes} of ${selBoxes}`} tiles · merged`
        : "this tile";

  /* Each figure now carries its own status, so its mark comes from the figure
     rather than from whether anything in the readout was approximate. One
     widened weight used to put `\u2264` on an output-byte count that was exact, and
     - worse - the same `\u2264` on a FLOP total spanning a barrier, which is not a
     bound in that direction or any other. `formatFigure` writes what each one
     has earned, including the word `unknown` where there is no number. */

  const nameOf = (tensorId: string) => resolved.tensors[tensorId]?.name ?? tensorId;

  const activeTensor = activeTensorId ? resolved.tensors[activeTensorId] : undefined;
  /* A tile on a graph input is read, never computed: it has no cost, no
     operand reuse and no constraint to report, and three sections saying so
     in turn would bury the two cones that do answer something. */
  const computed = !!activeTensor?.producer;
  /* Sharing compares tiles, so the section appears when there is a comparison
     to state - or a reason it cannot be made - rather than as a placeholder. */
  const sharingCapped = !perBox && parts.length > MAX_PER_BOX_PROPS;
  const comparable = enabledBoxes >= 2 && focusedBox === null;

  return (
    <aside className="inspector" aria-label="Tile inspector">
      <div className="inspector-scroll">
        {/* The view switch rides the canvas (`ViewModeBar`); the Plan view
            describes tasks rather than drawn tiles, so it needs none drawn. */}
        {tab === "plan" ? (
          <PlanPanel replay={replay} />
        ) : !selection ? (
          <EmptyPanel />
        ) : (
          <>
            {tab === "dependencies" && (
              <div
                className="ins-tabpanel"
                role="region"
                id="ins-panel-dependencies"
                aria-labelledby="view-dependencies"
              >
            {/* The tiles list is the selector for everything below it: it picks
                which cone the two sections describe, so it sits above them. */}
            <RegionEditor
              edit={edit}
              activeTensorId={activeTensorId}
              onSelectGroup={selectGroup}
              coneExprs={() =>
                [...upstream, ...downstream].flatMap((row) => sliceLines(row)).join("\n")
              }
            />
            <ConeSection
              direction="backward"
              rows={upstream}
              hue={coneHue("upstream")}
              flags={findings?.flags ?? new Map()}
              enabled={showUpstream}
              onToggle={() => toggleDirection("backward")}
              empty={upstreamEmpty}
              attr={attribution}
              change={change?.upstream}
            />
            <ConeSection
              direction="forward"
              rows={downstream}
              hue={coneHue("downstream")}
              flags={new Map()}
              contributions={contrib?.byTensor}
              enabled={showDownstream}
              onToggle={() => toggleDirection("forward")}
              empty={downstreamEmpty}
              attr={attribution}
              change={change?.downstream}
            />
            {direction === "none" && (
              <p className="view-mode-note" role="status">
                Figures only · Backward & Forward cones are hidden.
              </p>
            )}
            {showDownstream && contrib?.capped && (
              <p className="hint">
                more than {MAX_CONTRIBUTION_PROBES} tensors are fed: the rows above do not
                say whether this tile completes them or only feeds them
              </p>
            )}

            {axisIndex !== null && <AxisEditor index={axisIndex} />}

            {/* The answer first: what computing this tile costs and what
                constrains it, then the regions that account for it. Every
                row is still listed below, in the cone it belongs to. */}
            {metrics && !computed && (
              <p className="hint">
                A graph input is read, not computed: this tile has no cost, operand reuse or
                dependency constraint of its own.
              </p>
            )}
            {metrics && computed && (
              <>
                {/* Each figure says for itself what may be read into it: a
                    bare number is a count, `<=` is "no more than", and a figure
                    whose arithmetic crosses an operation nobody described says
                    `unknown` instead of offering a number that is neither a
                    ceiling nor a floor. */}
                <div className="ins-section">
                  <div className="ins-title">
                    {`Cost to compute ${costScope} `}
                    {!metrics.exact && (
                      <span className="badge approx" title={metrics.reasons.join("; ")}>≈</span>
                    )}
                    {costHelp.button}
                  </div>
                  {costHelp.panel}
                  <div className="kv">
                    {COSTS.map(({ label, title, figure, format }) => {
                      const now = figure(metrics);
                      const moved = change?.metrics && figureChange(figure(change.metrics), now, format);
                      return (
                        <React.Fragment key={label}>
                          <span title={title}>{label}</span>
                          <span title={now.reasons.join("; ")}>
                            {moved && (
                              <span className="tile-change" data-change={moved.kind} title={moved.title}>
                                {moved.text}
                              </span>
                            )}
                            {" "}
                            {formatFigure(now, format)}
                          </span>
                        </React.Fragment>
                      );
                    })}
                  </div>
                  {metrics.flops.status === "unknown" && (
                    /* The one qualification a reader cannot act on without
                       being told: every other figure here is still a bound,
                       and only the arithmetic is missing. Without this the
                       word `unknown` beside a full set of byte counts reads
                       as a glitch rather than as the answer. */
                    <p className="hint overlap">
                      No FLOP total through {metrics.unknownOperations} unmodelled
                      {metrics.unknownOperations === 1 ? " operation" : " operations"}:
                      its arithmetic is not described, so a sum across it would be
                      neither an upper nor a lower bound. The byte figures still hold.
                    </p>
                  )}
                  {metrics.exact || metrics.flops.status === "unknown" ? null : (
                    <p className="hint overlap">
                      Bounds, not counts: read ≤ as “no more than”, never understated.
                    </p>
                  )}
                </div>

                <DependencyNotes
                  findings={findings}
                  hasSelection={enabledBoxes > 0}
                  focusedBox={focusedBox}
                  attributed={!!perBox}
                />
                {/* A function of the tiles on screen: duplicate element demand
                    at graph inputs. It is a shareable footprint, not a claim
                    about cache hits, transactions, or bytes actually loaded.
                    Demand across a declared family belongs under Plan. */}
                {(sharing?.length || sharingCapped || comparable) ? (
                <div className="ins-section">
                  <div className="ins-title">Shared graph-input demand</div>
                  {sharing && sharing.length > 0 ? (
                    <ul className="reuse-list">
                      {sharing.map((row) => (
                        <li key={row.tensorId}>
                          <code>{resolved.tensors[row.tensorId].name}</code>
                          <span
                            className="muted"
                            title={demandDetail(row, `${row.readers} of ${row.selectedTiles} tiles`)}
                          >
                            {demandSummary(row)}
                          </span>
                          {!row.exact && (
                            <span className="badge approx" title={row.reasons.join("; ")}>≈</span>
                          )}
                        </li>
                      ))}
                    </ul>
                  ) : sharingCapped ? (
                    <p className="hint">
                      Per-tile sharing is unavailable above {MAX_PER_BOX_PROPS} total tiles.
                    </p>
                  ) : (
                    <p className="hint">
                      These tiles have no graph-input demand.
                    </p>
                  )}
                </div>
                ) : null}
                {/* Scoped like the cost figures, and named the same way: a
                    hover over a tile row narrows these counts to that tile,
                    and the heading is what says so. */}
                {reads && (
                  <OperandReuse
                    reads={reads}
                    title={`Operand reuse in ${costScope}`}
                    empty={activeTensor?.producer
                      ? "The operations computing this tile read nothing for it."
                      : "No operation computes this tile: it is on a graph input."}
                    nameOf={nameOf}
                    view="dependencies"
                    before={change?.reads}
                  />
                )}
              </>
            )}

            {/* A third relation, so a third section rather than rows folded into
                one of the cones: "what this tile is multiplied against" is not
                a hop along the graph and does not belong under a direction. */}
            <section className="cone-section">
              <div className="cone-head">
                <button
                  className={`cone-toggle${showEntangled ? " on" : ""}`}
                  onClick={toggleEntangled}
                  aria-pressed={showEntangled}
                  aria-expanded={showEntangled}
                  title={`${showEntangled ? "hide" : "show"} the co-access surface (${SHORTCUTS.entangled.keys[0]})`}
                >
                  <span className="cone-key combined" aria-hidden="true" />
                  Co-access Surface
                </button>
                <span className="rollup">
                  {showEntangled
                    ? `${entangledRows.length} region${entangledRows.length === 1 ? "" : "s"}`
                    : "what this tile is combined with"}
                </span>
              </div>
              {showEntangled &&
                (merged ? (
                  <p className="hint">{MERGED_AT_CAP}</p>
                ) : entangledRows.length ? (
                  <ul className="ent-list">
                    {entangledRows.map((row, i) => (
                      <li key={i}>
                        <code>
                          {row.name}[{formatBoxIndices(row.region.boxes[0])}
                          {row.region.boxes.length > 1 ? ", …" : ""}]
                        </code>
                        <span className="muted"> via {row.op}</span>
                        {!row.region.exact && (
                          <span className="badge approx" title={row.region.reasons.join("; ")}>
                            ≈
                          </span>
                        )}
                      </li>
                    ))}
                  </ul>
                ) : (
                  <p className="hint">Nothing meets this tile in a shared term.</p>
                ))}
            </section>

            {approxReasons.length > 0 && (
              /* Contract A1 asks this section to name a *reason*. Counting the
                 badges restated something already on screen and left the
                 reasons in a title, which is the one place a mouse-less reader
                 never reaches. The count stays because it says how far to
                 look; the reasons are now the content. */
              <div className="ins-section warn">
                ≈ {approxRows} row{approxRows === 1 ? "" : "s"} over-approximated:{" "}
                {approxReasons.join(", ")}
              </div>
            )}

              </div>
            )}
          </>
        )}
      </div>
    </aside>
  );
}
