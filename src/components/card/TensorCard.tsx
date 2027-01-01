import React, { useEffect, useMemo, useRef, useState } from "react";
import { DTYPE_BYTES } from "../../core/dtypes";
import { ResolvedTensor } from "../../core/graph";
import { elementCount } from "../../core/shapes";
import { useStore } from "../../state/store";
import { formatBytes } from "../../view/format";
import { coversAxesLine, OVERVIEW_SCALE, overviewTextScale } from "../../view/graph/overview-labels";
import { withMarksMenu, type MenuHandlers } from "../../view/menu";
import { viewTags } from "../../view/tensor/card-size";
import { DECK_ROOM_PX, DECK_STEP_PX, deckSheets } from "../../view/tensor/deck";
import { canvasTile } from "../../view/tensor/axis-grid";
import { proposedPlanTile } from "../../view/tensor/seeds";
import { gridGeometry } from "../../view/tensor/grid";
import { gestureTile } from "../../view/tensor/tile-spec";
import { displayTile } from "../../view/tensor/tiling";
import { useCanvasGrid } from "../hooks/useCanvasGrid";
import { cardDisplayMenu, cardGridMenu, cardViewMenu, hiddenViewCfg, type CardViewAction, type CardViewChoice } from "../../view/tensor/menus";
import type { ResizeCorner } from "../../view/tensor/resize";
import { followedSliders } from "../../view/tensor/replay-slice";
import { distinctAxisNames, shapeLabel, shapeReadings } from "../../view/tensor/shape-label";
import {
  axesWith,
  hiddenAxes,
  hiddenMode,
  projectedTileAxes,
  sliceOrdinal,
  viewAxes,
} from "../../view/tensor/tensor-view";
import { opensTensorMenu } from "../../view/canvas-gestures";
import { graphIsInteractive, layoutMovable } from "../../view/workspace";
import { OptionsMenu, useOptionsMenu } from "../chrome/OptionsMenu";
import { CardGridDialog, CardScaleDialog } from "./CardDialogs";
import { useCardGesture } from "./useCardGesture";
import { useCardPaint } from "./useCardPaint";
import { useLensPaint } from "./useLensPaint";
import { canvasGroupFocus } from "../graph/focus-when-drawn";
import { useOperationGroupMenu } from "../hooks/useOperationGroupMenu";

export { cardSize } from "../../view/tensor/card-size";

const NO_IDS: readonly string[] = [];

function TensorCardView({
  tensor,
  px,
  sharedPx,
  renderScale = 1,
  viewScale = 1,
  overviewWidth,
  overviewBottom,
  rasterize = true,
  rasterPixels,
  crowded = false,
  withMarks = false,
  onResizeStart,
  onResizeKeyDown,
  onMakeRoom,
}: {
  tensor: ResolvedTensor;
  /** Px per element of this card, and the scale most cards share. */
  px: number;
  sharedPx: number;
  renderScale?: number;
  viewScale?: number;
  overviewWidth?: number;
  /** Set where the enlarged label includes the shape: where the two lines end. */
  overviewBottom?: number;
  rasterize?: boolean;
  rasterPixels?: number;
  /** The card overlaps another node, so making room is offered. */
  crowded?: boolean;
  /** Grouping the marked operations would hide this tensor, so it is drawn with them. */
  withMarks?: boolean;
  onResizeStart?: (event: React.PointerEvent<HTMLElement>, id: string, corner: ResizeCorner) => void;
  onResizeKeyDown?: (event: React.KeyboardEvent, id: string, corner: ResizeCorner) => void;
  onMakeRoom?: (id: string) => void;
}): React.ReactElement {
  const shape = tensor.resolved;
  const rank = shape.length;
  const interactive = useStore(graphIsInteractive);
  const graph = useStore((s) => s.resolved);
  const [scaleEditor, setScaleEditor] = useState<number | null>(null);
  const [gridEditor, setGridEditor] = useState(false);
  useEffect(() => { setScaleEditor(null); setGridEditor(false); }, [graph, interactive]);
  const storedCfg = useStore((s) => s.viewCfgs[tensor.id]);
  /** The slice a replay holds this card at, as text so that only a change of
   *  slice renders the card; null while the card shows the reader's own. */
  const followed = useStore((s) => followedSliders(s, tensor.id, shape, s.viewCfgs[tensor.id])?.join(",") ?? null);
  const following = followed !== null;
  /** The view as drawn. Everything on the card reads this one, so the sliders,
   *  the deck, the paint and a press agree on the slice. */
  const cfg = useMemo(
    () => followed === null || followed === storedCfg.sliders.join(",")
      ? storedCfg
      : { ...storedCfg, sliders: followed.split(",").map(Number) },
    [storedCfg, followed]
  );
  const setViewCfg = useStore((s) => s.setViewCfg);
  const setViewAxes = useStore((s) => s.setViewAxes);
  const resizing = useStore((s) => s.resizingTensor === tensor.id);
  const movable = useStore((s) => layoutMovable(s.inspectorTab));
  /** How the tensor is drawn is its own setting, so it is changed here, on the
   *  card, from a right-click rather than from the inspected tile's table. */
  const menuOpens = useStore(opensTensorMenu);
  const viewMenu = useOptionsMenu(interactive && menuOpens);
  /** How to reach the card's menu, for the tooltips that send the reader there. */
  const menuHint = menuOpens ? "Right-click" : "Under arrange, right-click";
  const axisMode = useStore((s) => s.axisMode);
  const grid = useCanvasGrid();
  const planView = useStore((s) => s.inspectorTab === "plan");
  const plan = useStore((s) => s.plan);
  /** The reuse lens, when it is on this card: counts take the place of cones. */
  const lens = useLensPaint(tensor.id);
  const setReuseLens = useStore((s) => s.setReuseLens);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  /** The picture from before a slice change, which the deal carries away. */
  const outRef = useRef<HTMLCanvasElement>(null);
  /* A new graph reaches this selector a render before it unmounts the card of
     a tensor it dropped, which then has only the slider's tile to draw. */
  const display = useMemo(
    () => graph?.tensors[tensor.id] ? canvasTile(graph, tensor.id, grid) : displayTile(shape, grid.gridTile),
    [graph, tensor.id, shape, grid]
  );
  /* In Plan, an untiled tensor is gridded by the tile proposed for it, so what
     is drawn, what a click takes and what a drag snaps to are one lattice. */
  const viewCfgs = useStore((s) => (s.inspectorTab === "plan" ? s.viewCfgs : null));
  const gestureCfg = useMemo(
    () => viewCfgs && tensor.producer && graph?.tensors[tensor.id] && !plan?.families.has(tensor.id)
      ? { ...cfg, tile: proposedPlanTile(graph, plan, tensor.id, grid, viewCfgs) }
      : cfg,
    [viewCfgs, tensor.producer, tensor.id, graph, plan, grid, cfg]
  );
  const geom = useMemo(() => gridGeometry(shape, gestureCfg, display, px), [shape, gestureCfg, display, px]);
  const { rowAxis, colAxis } = viewAxes(shape, cfg);
  const mode = rank > 2 ? hiddenMode(cfg) : "project";
  /** A slice card is a deck: the slices still to come lie behind the one shown. */
  const slicing = mode === "slice";
  const ordinal = sliceOrdinal(shape, cfg);
  const sheets = slicing ? deckSheets(ordinal.index, ordinal.count) : 0;

  const gesture = useCardGesture({ tensor, cfg: gestureCfg, geom, canvasRef, interactive, planView, plan, lens, following, display });
  const { isSelected, approximation } = useCardPaint({
    tensor, cfg, geom, canvasRef, outRef, interactive, planView, plan, lens, gesture,
    slice: slicing ? ordinal.index : null, viewScale, renderScale, rasterize, rasterPixels,
  });

  const totalBytes = elementCount(shape) * DTYPE_BYTES[tensor.dtype];
  const axisNames = useMemo(() => distinctAxisNames(tensor), [tensor]);
  const nameOf = (ax: number) => axisNames[ax];
  const planeSpec = cardViewMenu(shape, cfg, nameOf);
  const viewHandlers: MenuHandlers<CardViewAction, CardViewChoice> = {
    action: {
      swap: () => setViewAxes(tensor.id, [colAxis, rowAxis]),
      default: () => setViewAxes(tensor.id, null),
      resize: () => useStore.getState().setResizingTensor(resizing ? null : tensor.id),
      resetSize: () => useStore.getState().setCardScale(tensor.id, 1),
      setSize: () => {
        useStore.getState().setResizingTensor(null);
        setScaleEditor(cfg.scale ?? 1);
      },
      makeRoom: () => onMakeRoom?.(tensor.id),
      setGrid: () => setGridEditor(true),
      resetGrid: () => useStore.getState().setTensorTile(tensor.id, null),
    },
    choice: {
      hidden: (value) => setViewCfg(tensor.id, hiddenViewCfg(value)),
      rows: (axis) => setViewAxes(tensor.id, axesWith(shape, cfg, axis, "rows")),
      cols: (axis) => setViewAxes(tensor.id, axesWith(shape, cfg, axis, "cols")),
    },
  };
  const tags = viewTags(shape, cfg, nameOf);
  const hiddenNames = hiddenAxes(shape, cfg).map(nameOf);
  const tilePositions = projectedTileAxes(shape, cfg);
  /** In projection, the position controls choose the tile a gesture takes. */
  const heldTiles = mode === "project"
    ? tilePositions
        .map((axis) => {
          const lo = Math.floor((cfg.sliders[axis] ?? 0) / cfg.tile![axis]) * cfg.tile![axis];
          return `${nameOf(axis)} ${lo}:${Math.min(shape[axis], lo + cfg.tile![axis])}`;
        })
    : [];
  const hiddenTitle =
    mode === "unfold"
      ? `unfolded: every index of ${hiddenNames.join(", ")} has a panel of its own, the slowest axis outermost, so the panels read in the order the tensor is stored. A drag can span panels. ${menuHint} the card to project or slice instead.`
      : mode === "slice"
        ? `sliced: one index of ${hiddenNames.join(", ")} at a time, chosen by the sliders or [ and ]. The sheets behind are the slices still to come in row-major order. ${menuHint} the card to project or unfold instead.`
        : `projected: each cell stands for every index of ${hiddenNames.join(", ")}, shaded by how much of them a region covers; a drag takes them all${
            heldTiles.length ? `, except where the tensor's tile is narrower - here it takes ${heldTiles.join(", ")}. The tile position controls choose each axis; [ and ] step the first` : ""
          }. ${menuHint} the card to slice or unfold instead.`;
  // Keep the compact header to one reading. The details popover preserves the
  // separate axis-label, symbolic-extent, and numeric-extent facts.
  const symbolicShape = shapeLabel(tensor, "symbolic");
  const numericShape = shapeLabel(tensor, "numeric");
  const shownShape = axisMode === "numeric" ? numericShape : symbolicShape;
  const tileSpanRows = Math.min(geom.rows, geom.rowTile);
  const tileSpanCols = Math.min(geom.cols, geom.colTile);
  const ownTile = cfg.tile;
  const roleTag = tensor.producer ? null : tensor.role === "weight" ? "weight" : "input";
  const planFamily = planView ? plan?.families.get(tensor.id) : undefined;
  // What a press does here: draw, pick a task of a tiling that a drag cannot
  // redraw, or nothing on a graph input, which a plan never tiles.
  const cursor = !planView ? "crosshair" : planFamily ? "pointer" : tensor.producer ? "crosshair" : "default";
  // While its menu or a dialog of it is open, the card shows it is the one being
  // set up, in the grey a card takes while pointed at to move.
  const settingUp = (!!viewMenu.anchor || scaleEditor !== null || gridEditor) && interactive;

  /* The grid the card draws, kept out of the header, which names the tensor
     and its shape only. In the Plan view it is the plan's tile. */
  const gridInfo = planView
    ? planFamily && {
        kind: "info" as const,
        label: `plan tile ${Math.min(geom.rows, rowAxis >= 0 ? planFamily.tile[rowAxis] : 1)}×` +
          `${Math.min(geom.cols, colAxis >= 0 ? planFamily.tile[colAxis] : 1)} · ` +
          `${planFamily.count} task${planFamily.count === 1 ? "" : "s"}`,
        title: "the plan tile on the drawn axes, rows × columns",
      }
    : {
        kind: "info" as const,
        label: `grid ${tileSpanRows}×${tileSpanCols}${ownTile ? ", this tensor's own" : ""}`,
        title: ownTile
          ? `this tensor's tile: [${ownTile.join(", ")}]`
          : "the tile a click or snapped drag takes here, rows × columns",
      };
  const viewSpec = [...planeSpec, ...(planeSpec.length ? [{ kind: "separator" as const }] : []),
    ...(gridInfo ? [gridInfo] : []),
    ...cardGridMenu(rank > 0, !!ownTile, planView),
    { kind: "separator" as const },
    ...cardDisplayMenu(shape, cfg, { card: px, shared: sharedPx }, movable, resizing, crowded, !!onMakeRoom)];
  /* A tensor drawn with the marks offers what the marks do above its own entries:
     it looks part of them, and it is still this tensor. Checking whether the marks
     can form a group walks the graph, and every card drawn with them would repeat it
     on each change of the marks, so a card checks only while its menu is open. */
  const offersMarks = withMarks && !!viewMenu.anchor;
  const markedIds = useStore((s) => (offersMarks ? s.operationMarks.ids : NO_IDS));
  const marksMenu = useOperationGroupMenu(markedIds, "canvas", canvasGroupFocus);
  const menuSpec = offersMarks
    ? withMarksMenu(marksMenu.spec, markedIds.length, viewSpec, tensor.name)
    : viewSpec;
  const menuHandlers = {
    action: { ...viewHandlers.action, ...marksMenu.handlers.action },
    choice: viewHandlers.choice,
  };
  /* The shading is scaled to this lens's own largest count, so the
   card states that count: two tiles' strongest shades can stand for
   8 uses and for 64. */
  const lensBadge = lens && (
    <span
      className="tc-lens"
      title={`shaded by how many outputs use each element, 0 to ${lens.max}${lens.exact ? "" : " (upper bounds)"}; the strongest shade is this lens's largest count, so compare the numbers across tiles, not the shades`}
    >
      uses {lens.exact ? "" : "≤"}{lens.min === lens.max ? lens.max : `${lens.min}–${lens.max}`}
      <button
        type="button"
        aria-label={`clear the reuse shading on ${tensor.name}`}
        title="clear the reuse shading (Esc)"
        onClick={() => setReuseLens(null)}
      >
        ×
      </button>
    </span>
  );
  const approxMark = approximation.approximate && (
    <span
      className="tc-approx"
      title={`over-approximation: ${approximation.reasons.join(", ") || "conservative bound"}`}
      aria-label="highlight is a conservative over-approximation"
    >
      ≈
    </span>
  );
  return (
    <div
      className={`tensor-card${isSelected ? " selected" : ""}${settingUp ? " setting-up" : ""}${viewScale < OVERVIEW_SCALE ? " overview" : ""}`}
      data-tensor={tensor.id}
      style={{
        "--view-scale": viewScale,
        "--label-scale": overviewTextScale(viewScale),
      } as React.CSSProperties}
      onContextMenu={withMarks || viewSpec.length ? viewMenu.onContextMenu : undefined}
    >
      <OptionsMenu menu={viewMenu} label={`${tensor.name} view`} spec={menuSpec} handlers={menuHandlers} />
      {scaleEditor !== null && interactive && <CardScaleDialog name={tensor.name} scale={scaleEditor}
        onClose={() => setScaleEditor(null)}
        onApply={(scale) => { useStore.getState().setCardScale(tensor.id, scale); setScaleEditor(null); }} />}
      {gridEditor && interactive && <CardGridDialog name={tensor.name} axes={axisNames} shape={shape}
        tile={gestureTile(shape, cfg, display)} onClose={() => setGridEditor(false)}
        onApply={(tile) => { useStore.getState().setTensorTile(tensor.id, tile); setGridEditor(false); }} />}
      {/* The tensor plate is deliberately frameless. Its persistent label is the
          name, the resolved numeric shape, and the two facts that change how the
          grid below should be read: where the tensor comes from, and whether its
          highlight is exact. */}
      <div className="tc-header">
        <span
          className={`tc-name-wrap${overviewWidth ? " overview-name" : ""}${overviewBottom !== undefined ? " with-shape" : lens ? " over-lens" : ""}`}
          style={overviewWidth ? { width: overviewWidth, top: overviewBottom } : undefined}
        >
          <span className="tc-name-line">
            <span className="tc-name" tabIndex={0} title={overviewWidth ? tensor.name : undefined}>{tensor.name}</span>
            {/* The enlarged name would cover a mark left at the card's corner. */}
            {overviewWidth && approxMark}
          </span>
          {/* The lens's count takes the second line while its shading is on. */}
          {overviewBottom !== undefined && (lensBadge || <span className="tc-shape">{shownShape}</span>)}
          <span className="tc-info" role="tooltip">
            {shapeReadings(tensor).map((reading) => (
              <React.Fragment key={reading.label}>
                <span>{reading.label}</span><b>{reading.value}</b>
              </React.Fragment>
            ))}
            <span>dtype</span><b>{tensor.dtype}</b>
            <span>size</span><b>{formatBytes(totalBytes)}</b>
          </span>
        </span>
        {overviewBottom === undefined && <span className="tc-shape">{shownShape}</span>}
        {roleTag && <span className="tc-role">{roleTag}</span>}
        {overviewBottom === undefined && lensBadge}
        {!overviewWidth && approxMark}
      </div>
      {(tags.hidden || tags.plane) && !coversAxesLine(overviewBottom) && (
        <div className="tc-axes">
          {/* How the card reads the axes it does not draw is always stated,
              so a union, a slice and an unfolded strip cannot be mistaken for
              one another. It is changed from the card's right-click menu. */}
          {tags.hidden && (
            <span className="tc-plane" title={hiddenTitle}>
              {tags.hidden}
            </span>
          )}
          {/* A chosen pair is stated on the card itself, so the canvas cannot be
              read as the default plane or as a transposed tensor. */}
          {tags.plane && (
            <span
              className="tc-plane"
              title={`display only: the card draws ${nameOf(rowAxis)} down and ${nameOf(colAxis)} across; the graph is unchanged. ${menuHint} the card to change it.`}
            >
              {tags.plane}
            </span>
          )}
        </div>
      )}
      {slicing && shape.map((e, ax) => {
        if (ax === rowAxis || ax === colAxis) return null;
        return (
          <div className={`tc-slider${following ? " following" : ""}`} key={ax}>
            <span>{nameOf(ax)}</span>
            <input
              type="range"
              aria-label={`${nameOf(ax)} slice index`}
              title={following
                ? "Displayed slice index, following the replay; moving it pauses the replay"
                : "Displayed slice index"}
              min={0}
              max={e - 1}
              step={1}
              value={cfg.sliders[ax] ?? 0}
              onChange={(ev) => {
                const sliders = cfg.sliders.slice();
                sliders[ax] = Number(ev.target.value);
                setViewCfg(tensor.id, { sliders });
              }}
            />
            <span className="tc-slider-val">{cfg.sliders[ax] ?? 0}</span>
          </div>
        );
      })}
      {tilePositions.map((ax) => {
        const tile = cfg.tile![ax];
        const index = Math.floor((cfg.sliders[ax] ?? 0) / tile);
        const lo = index * tile;
        return (
          <div className="tc-slider tc-tile-position" key={ax}>
            <span>{nameOf(ax)} tile</span>
            <input
              type="number"
              aria-label={`${nameOf(ax)} tile position`}
              title="Which tile a gesture takes on this projected axis (zero-based)"
              min={0}
              max={Math.ceil(shape[ax] / tile) - 1}
              step={1}
              value={index}
              onChange={(ev) => {
                const value = ev.target.valueAsNumber;
                if (!Number.isSafeInteger(value)) return;
                const sliders = cfg.sliders.slice();
                sliders[ax] = Math.max(0, Math.min(Math.ceil(shape[ax] / tile) - 1, value)) * tile;
                setViewCfg(tensor.id, { sliders });
              }}
            />
            <span className="tc-slider-val">{lo}:{Math.min(shape[ax], lo + tile)}</span>
          </div>
        );
      })}
      <div
        className={`tc-canvas-wrap${slicing ? " deck" : ""}`}
        style={slicing ? { paddingTop: DECK_ROOM_PX, paddingRight: DECK_ROOM_PX } : undefined}
      >
        {/* The deck: one sheet per slice still to come, nearest in front. They
            hold no elements; their count is the depth behind this slice. */}
        {Array.from({ length: sheets }, (_, i) => sheets - i).map((depth) => (
          <div
            key={depth}
            className="tc-deck-sheet"
            aria-hidden
            style={{
              left: depth * DECK_STEP_PX,
              top: DECK_ROOM_PX - depth * DECK_STEP_PX,
              width: geom.canvasW,
              height: geom.canvasH,
              opacity: 1 - (depth - 1) * 0.14,
            }}
          />
        ))}
        {slicing && (
          <canvas
            ref={outRef}
            width={0}
            height={0}
            className="tc-deck-out"
            aria-hidden
            style={{ top: DECK_ROOM_PX, width: geom.canvasW, height: geom.canvasH }}
          />
        )}
        <canvas
          ref={canvasRef}
          className="tc-front"
          style={{ width: geom.canvasW, height: geom.canvasH, cursor }}
          {...gesture.handlers}
        />
        {resizing && onResizeStart && (["top", "bottom"] as const).map((corner) => (
          <button key={corner} className={`tc-resize-handle ${corner}`} data-card-resize={corner}
            aria-label={`resize ${tensor.name} from ${corner} right corner`}
            title="drag to resize · Escape finishes resizing"
            style={{ left: geom.canvasW, top: (slicing ? DECK_ROOM_PX : 0) + (corner === "bottom" ? geom.canvasH : 0) }}
            onPointerDown={(event) => onResizeStart(event, tensor.id, corner)}
            onKeyDown={(event) => onResizeKeyDown?.(event, tensor.id, corner)} />
        ))}
        {gesture.hover && <div className="tc-tooltip">{gesture.hover}</div>}
      </div>
    </div>
  );
}

/**
 * Cards re-render only when their own props or store slices change.
 *
 * The graph re-renders on every pointer event of a pan and on every frame of a
 * card drag, because the viewport transform and the moved card's position live
 * there. Neither changes anything about the other cards, but every card was
 * reconciled anyway - twenty subtrees, each with its own subscriptions, for a
 * translate. The props below are primitives, or objects held stable by the
 * graph for exactly this reason, so the comparison is sound: what a card draws
 * comes from the store, which `useStore` re-subscribes to on its own.
 */
export const TensorCard = React.memo(TensorCardView);
TensorCard.displayName = "TensorCard";
