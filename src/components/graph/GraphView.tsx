import React, { useCallback, useEffect, useMemo, useRef } from "react";
import { isExpandable } from "../../core/expand";
import { opCallLabel, opLabel } from "../../core/ops/index";
import { compareText } from "../../core/order";
import { useStore } from "../../state/store";
import { rectsOverlap } from "../../view/graph/graph-geometry";
import { foldTargets, hiddenTensors, mainCall } from "../../view/graph/folds";
import { buildGraphScene, nodeKey, sameFolds, type PlacedGraphNode } from "../../view/graph/graph-scene";
import {
  OPERAND_FONT_PX,
  OVERVIEW_SCALE,
  operandLabelsLegible,
  overviewLabels,
  overviewTextScale,
} from "../../view/graph/overview-labels";
import { cardShapeView, type CardShapeView } from "../../view/tensor/card-size";
import { visibleApproximation } from "../../view/tensor/gesture";
import { paintScale } from "../../view/tensor/grid";
import { graphRasterAllocation } from "../../view/tensor/raster";
import { longestShapeLabel } from "../../view/tensor/shape-label";
import { displayedCards } from "../../view/tensor/resize";
import { activeCanvasTool, enabledPropResult, focusOperation, graphIsInteractive, involvedTensorIds, layoutMovable, selectedTensorIds } from "../../view/workspace";
import { TensorCard } from "../card/TensorCard";
import { GridControls } from "../chrome/GridControls";
import { StudiedTile } from "../inspector/PlanTileControls";
import { LayoutControls } from "../chrome/LayoutControls";
import { ViewModeBar } from "../chrome/ViewModeBar";
import { useGraphLayout } from "../hooks/useGraphLayout";
import { useMoveModifier } from "../hooks/useMoveModifier";
import { isPrimaryPress } from "../pointer";
import { useGraphGestures } from "./useGraphGestures";
import { INITIAL_TRANSFORM, useGraphViewport, type Transform } from "./useGraphViewport";
import { usePlacementCarry } from "./usePlacementCarry";

type EdgePresentation = {
  className: "edge" | "edge hot" | "edge dim";
  layer: "behind" | "front";
};

/** Dim connectors are context, so cards should occlude them. Connectors in the
 * active answer stay above cards and read as crossings instead of broken links. */
/** @internal Pure stacking seam for graph-view tests. */
export function edgePresentation(hasResult: boolean, hot: boolean): EdgePresentation {
  if (hasResult && !hot) return { className: "edge dim", layer: "behind" };
  return { className: hot ? "edge hot" : "edge", layer: "front" };
}

/** Under the select tool a press anywhere on an operation selects it, except on
 * the substitute button and a folded chain's count, which own their clicks. Under the move tool the node's
 * contents stop taking the pointer, so the whole box moves it. */
const OPERATION_SELECT_BLOCKERS = ".expand-btn, .fold-btn";

/** @internal DOM-light hit-test seam for the node gesture tests. */
export function canSelectOperation(target: unknown): boolean {
  if (!target || typeof (target as { closest?: unknown }).closest !== "function") return true;
  return !(target as { closest: (selector: string) => unknown }).closest(OPERATION_SELECT_BLOCKERS);
}

/** Tensors carrying visible combined-with regions. Kept separate from the
 * directional cone set because restoring a card's opacity must not make its
 * unrelated producer or consumer edges look like dependency paths.
 * @internal Pure visibility seam exported for graph-view tests. */
export function visibleEntangledTensorIds(
  entangled: { tensorId: string }[][] | null,
  hiddenBoxes: ReadonlySet<number>,
  enabled: boolean
): Set<string> {
  const visible = new Set<string>();
  if (!enabled || !entangled) return visible;
  entangled.forEach((entries, index) => {
    if (hiddenBoxes.has(index)) return;
    for (const entry of entries) visible.add(entry.tensorId);
  });
  return visible;
}

export function GraphView(): React.ReactElement {
  const interactive = useStore(graphIsInteractive);
  const resolved = useStore((s) => s.resolved);
  const workerBaseLayout = useStore((s) => s.baseLayout);
  const workerGraphId = useStore((s) => s.workerGraphId);
  const graphPx = useStore((s) => s.graphPx);
  const backwardRes = useStore((s) => s.backwardRes);
  const forwardRes = useStore((s) => s.forwardRes);
  const perBox = useStore((s) => s.perBox);
  const hiddenBoxes = useStore((s) => s.hiddenBoxes);
  const selection = useStore((s) => s.selection);
  const expandNodeInPlace = useStore((s) => s.expandNodeInPlace);
  const direction = useStore((s) => s.direction);
  const showEntangled = useStore((s) => s.showEntangled);
  const entangled = useStore((s) => s.entangled);
  const setSelectedOp = useStore((s) => s.setSelectedOp);
  const selectedOp = useStore((s) => s.selectedOp);
  const focusOp = useStore(focusOperation);
  const setFocusNode = useStore((s) => s.setFocusNode);
  const storedOffsets = useStore((s) => s.nodeOffsets);
  const offsetsCarried = useStore((s) => s.offsetsCarried);
  const moveTool = useStore((s) => activeCanvasTool(s) === "move");
  const movable = useStore((s) => layoutMovable(s.inspectorTab));
  // Holding Ctrl/Cmd shows the move cursor only where a drag could follow.
  const moveHeld = useMoveModifier() && movable;
  const resetNodeLayout = useStore((s) => s.resetNodeLayout);

  // Highlighting follows the direction filter, not the analysis: both cones are
  // always computed, and a hot edge should mean "the cone you asked for".
  const planView = useStore((s) => s.inspectorTab === "plan");
  const planSupply = useStore((s) => s.planSupply);
  // The replay's frames, not its playback: they change once per replay rather
  // than on every step, so the graph does not re-render with each run.
  const replay = useStore((s) => (s.inspectorTab === "plan" ? s.replayPlayback?.replay ?? null : null));
  const contributing = useMemo(
    () =>
      // The Plan view lights the inspected task's tensor, the ones it reads and
      // the untiled ones it computes, so the graph shows what the cards show.
      // A replay adds what its runs reach, which at depth reaches past them.
      planView
        ? new Set([
            ...(planSupply
              ? [
                  planSupply.task.tensorId,
                  ...planSupply.demand.map((d) => d.tensorId),
                  ...planSupply.computes.map((c) => c.tensorId),
                ]
              : []),
            ...(replay ? replay.frames.flatMap((frame) => [...frame.reach.keys()]) : []),
          ])
        : involvedTensorIds(selection, backwardRes, forwardRes, perBox, hiddenBoxes, direction),
    [backwardRes, direction, forwardRes, hiddenBoxes, perBox, selection, planView, planSupply, replay]
  );

  const hasResult = contributing.size > 0;
  const visibleEntangled = useMemo(
    () => visibleEntangledTensorIds(entangled, hiddenBoxes, showEntangled),
    [entangled, hiddenBoxes, showEntangled]
  );

  /**
   * The cards whose footprint is not the default, as a stable key: a chosen
   * pair of axes, or hidden axes sliced or unfolded. Only these change a
   * footprint, as does adding or removing a projected tile-position control.
   * Position and tile extent edits that keep the same controls do not re-run placement.
   */
  const footprintKey = useStore((s) => JSON.stringify(
    Object.entries(s.viewCfgs)
      .map(([id, cfg]) => [id, s.resolved?.tensors[id] && cardShapeView(s.resolved.tensors[id].resolved, cfg)] as const)
      .filter(([, view]) => !!view)
      .sort(([a], [b]) => compareText(a, b))
  ));
  const layoutViews = useMemo(
    () => Object.fromEntries(JSON.parse(footprintKey) as [string, CardShapeView][]),
    [footprintKey]
  );
  const arrangement = useStore((s) => s.arrangement);
  const recordArrangement = useStore((s) => s.recordArrangement);
  const setFolded = useStore((s) => s.setFolded);
  const planTiles = useStore((s) => s.planTiles);
  const drawnArrangement = useMemo(() => arrangement && resolved && {
    ...arrangement,
    folded: hiddenTensors(resolved, arrangement.folded, selectedTensorIds(selection), planTiles, planView ? contributing : new Set()),
  }, [resolved, arrangement, selection, planTiles, planView, contributing]);
  const { layout: baseLayout, pending: layoutPending, error: layoutError } = useGraphLayout(
    resolved, workerBaseLayout, workerGraphId, graphPx, layoutViews, drawnArrangement,
  );
  /* Without a Worker the arrangement is chosen here, and a link has to name it. */
  useEffect(() => {
    if (baseLayout && !layoutPending) recordArrangement(baseLayout);
  }, [baseLayout, layoutPending, recordArrangement]);

  /* The Plan view may draw folded tensors, among which offsets carried from the folded
     layout would scatter the cards. Nothing moves there, so they are only left out. */
  const nodeOffsets = useMemo(() => planView && offsetsCarried && arrangement && baseLayout &&
    !sameFolds(arrangement.folded, baseLayout.folded) ? {} : storedOffsets,
  [planView, offsetsCarried, arrangement, baseLayout, storedOffsets]);

  /** Resized cards' stored scales, as a stable key. */
  const cardScaleKey = useStore((s) => JSON.stringify(Object.entries(s.viewCfgs).flatMap(([id, cfg]) =>
    cfg.scale === undefined ? [] : [[id, cfg.scale]])));
  /** Resized cards' scale and size, by node key. */
  const cardDisplay = useMemo(
    () => resolved
      ? displayedCards(useStore.getState().viewCfgs, resolved, graphPx)
      : { scales: {}, sizes: {} },
    // The two keys are the parts of `viewCfgs` that change a card's size.
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [resolved, graphPx, footprintKey, cardScaleKey]
  );
  /** Offsets, resized cards and connector routes are cheap live scene projection, not layout. */
  const scene = useMemo(
    () =>
      baseLayout
        ? buildGraphScene(baseLayout, nodeOffsets, cardDisplay.sizes)
        : null,
    [baseLayout, nodeOffsets, cardDisplay]
  );
  /** Cards whose footprint overlaps another node: a later layout can leave a
   * resized card less room than it had, and making room is then offered. */
  const crowded = useMemo(() => {
    const nodes = scene?.nodes ?? [];
    return new Set(nodes.filter((node) => node.kind === "tensor" &&
      nodes.some((other) => other !== node && rectsOverlap(node, other, 0))).map((node) => node.id));
  }, [scene]);
  const nodeById = useMemo(
    () => new Map(resolved?.nodes.map((node) => [node.id, node]) ?? []),
    [resolved]
  );
  const hotNodes = useMemo(() => {
    const hot = new Set<string>();
    if (!hasResult || !resolved) return hot;
    for (const node of resolved.nodes)
      if ([...node.inputs, ...node.outputs].some((tensorId) => contributing.has(tensorId)))
        hot.add(node.id);
    // A folded node is part of the answer when any call it hides is.
    for (const { id, calls } of baseLayout?.nodes ?? []) if (calls?.some((call) => hot.has(call))) hot.add(id);
    return hot;
  }, [baseLayout, contributing, hasResult, resolved]);

  /** The folded tensors whose region is an over-approximation, which only the
   * operation hiding them can say. The Plan view shows every tensor it reaches. */
  const approximateFolds = useMemo(() => {
    const cones = (["backward", "forward"] as const).map((way) => planView || (direction !== way && direction !== "both") ? null
      : enabledPropResult(way === "backward" ? backwardRes : forwardRes, perBox, hiddenBoxes, null, way));
    const linked = planView || !showEntangled ? [] : (entangled ?? []).filter((_, index) => !hiddenBoxes.has(index)).flat();
    return new Set((baseLayout?.folded ?? []).filter((id) => visibleApproximation(
      ...cones.map((cone) => cone?.tensors.get(id)?.region),
      ...linked.filter((entry) => entry.tensorId === id).map((entry) => entry.region),
    ).approximate));
  }, [backwardRes, baseLayout, direction, entangled, forwardRes, hiddenBoxes, perBox, planView, showEntangled]);
  /** What an operation node says and stands for. */
  const operationOf = useCallback((placed: PlacedGraphNode) => {
    const calls = (placed.calls ?? [placed.id]).flatMap((id) => nodeById.get(id) ?? []);
    const main = mainCall(calls);
    const folds = (baseLayout?.folded ?? []).filter((id) => calls.some((call) => call.inputs.includes(id)));
    return { calls, main, folds, approximate: folds.some((id) => approximateFolds.has(id)) };
  }, [approximateFolds, baseLayout, nodeById]);

  const sceneRef = useRef(scene);
  sceneRef.current = scene;
  const baseLayoutRef = useRef(baseLayout);
  baseLayoutRef.current = baseLayout;

  const tfRef = useRef<Transform>(INITIAL_TRANSFORM);
  /** True once the user has panned or zoomed away from a fitted view. Resizing
   * the viewport re-fits only while this is false, so collapsing a panel keeps a
   * fitted graph fitted without throwing away a view someone deliberately set. */
  const movedRef = useRef(false);
  const keepViewRef = usePlacementCarry({ resolved, baseLayout, layoutPending, scene, movedRef });
  const { movingNode, blockedNode, startNodeDrag, startResize, resizeByKey,
    nudgeNode, clearBlocked, dragFollow, isDraggingNode, isResizing } = useGraphGestures({
      sceneRef, baseLayoutRef, tfRef, movedRef, interactive,
    });
  const { containerRef, tf, viewport, panning, fit, zoomBy, refitAfterLayout, atFloor, panHandlers } = useGraphViewport({
    resolved, baseLayout, layoutPending, scene, sceneRef, nodeById, tfRef, movedRef, keepViewRef, isResizing,
  });

  // Canvas backing-store multiplier, bucketed to powers of two so that zooming
  // reallocates only at bucket crossings. Fine paint buckets separately bound redraws.
  const renderScale = useMemo(
    () => Math.min(4, Math.max(1, 2 ** Math.ceil(Math.log2(Math.max(1, tf.k))))),
    [tf.k]
  );
  const raster = useMemo(
    () => graphRasterAllocation(scene?.nodes ?? [], tf, viewport),
    [scene, tf, viewport],
  );
  /* Bucketed, not raw: the label solver is an all-pairs collision pass over
     every node, and keyed to `tf.k` it re-ran on every wheel event at the zoom
     range where node counts are highest. `paintScale` is the same 1/32-octave
     bucketing the canvas already trusts for its own redraws, and a 2% change in
     scale cannot flip a collision that was close enough to matter. */
  const labelScale = paintScale(tf.k);
  const zoomedOut = labelScale < OVERVIEW_SCALE;
  const overview = useMemo(() => overviewLabels(
    scene?.nodes ?? [], labelScale,
    {
      ...Object.fromEntries(
        Object.values(resolved?.tensors ?? {}).map((tensor) => [tensor.id, tensor.name])
      ),
      ...Object.fromEntries(
        (scene?.nodes ?? []).filter((node) => node.kind === "op").map((node) => {
          const { calls, main, approximate } = operationOf(node);
          return [node.id, `${opLabel(main)}${calls.length > 1 ? ` +${calls.length - 1}` : ""}${approximate ? " ≈ " : ""}`];
        })
      ),
    },
    Object.fromEntries(
      Object.values(resolved?.tensors ?? {}).map((tensor) => [tensor.id, longestShapeLabel(tensor)])
    ),
    Object.fromEntries((scene?.nodes ?? []).flatMap((node) => node.calls ? [[node.id, `+${node.calls.length - 1}${operationOf(node).approximate ? " ≈" : ""}`]] : []))
  ), [scene, labelScale, resolved, operationOf]);

  const makeRoom = useCallback((id: string) => {
    if (!baseLayout || layoutPending) return;
    const before = useStore.getState().nodeOffsets;
    useStore.getState().makeRoomForCard(id, baseLayout);
    if (useStore.getState().nodeOffsets !== before) refitAfterLayout();
  }, [baseLayout, layoutPending, refitAfterLayout]);

  const resetLayout = () => {
    if (!movable || !Object.keys(storedOffsets).length) return;
    refitAfterLayout();
    resetNodeLayout();
  };

  const foldable = useMemo(() => resolved ? [...foldTargets(resolved).keys()] : [], [resolved]);
  /** Hide every tensor that can fold, or show them all, and fit what results. */
  const toggleFolds = () => {
    if (layoutPending || !arrangement) return;
    movedRef.current = false;
    setFolded(arrangement.folded.length ? [] : foldable);
  };

  if (!resolved) return <div className="canvas-empty">no graph loaded</div>;
  if (!scene) return <div className="canvas-empty" role="status">{layoutError ? "Unable to arrange graph." : "Arranging graph…"}</div>;

  const operandsShown = operandLabelsLegible(tf.k);
  const focused = focusOp !== null ? nodeById.get(focusOp) : undefined;
  const focusLabel = focused
    ? `${focused.outputs.map((id) => resolved.tensors[id]?.name ?? id).join(", ")} = ${opCallLabel(focused)}`
    : "the operation";
  const renderEdges = (layer: EdgePresentation["layer"]) => (
    <svg className={`edges ${layer}`} width={scene.width} height={scene.height} aria-hidden>
      {scene.edges.map((edge) => {
        const hot = contributing.has(edge.tensorId) && hotNodes.has(edge.opId);
        const presentation = edgePresentation(hasResult, hot);
        if (presentation.layer !== layer) return null;
        return (
          <g key={edge.key}>
            <path d={edge.path} className={presentation.className} />
            {/* Flow direction. Structural, so it is drawn whether or not a
                query is live. */}
            {edge.mark && <path d={edge.mark} className={`${presentation.className} edge-arrow`} />}
            {/* Sized with the connector it labels, so it never outgrows the
                nodes around it, and left out once it is too small to read. */}
            {edge.operandLabel && operandsShown && (
              <text
                x={edge.operandLabel.x}
                y={edge.operandLabel.y}
                className={`edge-operand${hot ? " hot" : hasResult ? " dim" : ""}`}
                style={{ fontSize: OPERAND_FONT_PX }}
              >
                {edge.operandLabel.text}
              </text>
            )}
          </g>
        );
      })}
    </svg>
  );

  return (
    <div
      ref={containerRef}
      className={`graph-canvas${interactive ? "" : " inactive"}${panning ? " panning" : ""}${interactive && (moveTool || moveHeld) ? " move-tool" : ""}`}
      /* On macOS a Ctrl press is also a right-click, so a borrowed move would
         open the card's menu over the node being dragged. */
      onContextMenuCapture={(e) => {
        if (!isDraggingNode()) return;
        e.preventDefault();
        e.stopPropagation();
      }}
      {...panHandlers}
    >
      <div
        className="graph-inner"
        {...(!interactive ? { inert: "" } : {})}
        aria-disabled={!interactive || undefined}
        style={{ transform: `translate(${tf.x}px, ${tf.y}px) scale(${tf.k})`, width: scene.width, height: scene.height }}
      >
        {renderEdges("behind")}
        {scene.nodes.map((p) => {
          if (p.kind === "op") {
            const node = nodeById.get(p.id)!;
            const { calls, main, folds, approximate } = operationOf(p);
            const selected = selectedOp !== null && calls.some((call) => call.id === selectedOp);
            const hot = !hasResult || hotNodes.has(p.id);
            const label = overview.ops.get(p.id);
            const key = nodeKey("op", p.id);
            return (
              <div
                key={`n:${p.id}`}
                className={`op-node${hot ? "" : " dim"}${label ? " overview" : ""}${approximate ? " approximate" : ""}${
                  selected ? " selected" : ""
                }${movingNode === key ? " moving" : ""}${blockedNode === key ? " blocked" : ""}`}
                style={{
                  left: p.x, top: p.y, width: p.w, height: p.h,
                  "--view-scale": tf.k,
                  "--label-scale": overviewTextScale(tf.k),
                } as React.CSSProperties}
                /* The registry name stays in the tooltip beside the attributes:
                   the card says what was written, the title says what runs. The
                   move tool adds a line rather than replacing them: the
                   operation is still the subject, dragging is just now available. */
                title={`${calls.length > 1
                  ? calls.map((call) => `${call.outputs.map((id) => resolved.tensors[id].name).join(", ")} = ${opCallLabel(call)}`).join("\n")
                  : `${node.op}\n${JSON.stringify(node.attrs)}`}${
                  moveTool
                    ? blockedNode === key
                      ? "\ndrag: blocked by a neighbouring node"
                      : "\ndrag to reposition"
                    : ""
                }`}
                /* Selection is always available; the move tool adds movement. */
                tabIndex={0}
                role="group"
                data-node-move={moveTool ? "" : undefined}
                aria-label={`${opCallLabel(main)} operation${calls.length > 1 ? ` with ${calls.length - 1} folded` : ""}${selected ? ", selected" : ""}`}
                aria-keyshortcuts={moveTool ? "Enter Space ArrowUp ArrowDown ArrowLeft ArrowRight" : "Enter Space"}
                onKeyDown={(e) => {
                  if (!graphIsInteractive(useStore.getState())) return;
                  if (e.target !== e.currentTarget) return;
                  if (e.key === "Enter" || e.key === " ") {
                    e.preventDefault();
                    e.stopPropagation();
                    setSelectedOp(main.id);
                  } else nudgeNode(e, "op", p.id);
                }}
                onBlur={() => clearBlocked(key)}
                onClick={(e) => {
                  if (!graphIsInteractive(useStore.getState())) return;
                  if (!canSelectOperation(e.target)) return;
                  e.stopPropagation();
                  setSelectedOp(main.id);
                }}
                /* Moving an operation selects it, so the list shows which one
                   is being placed. */
                onPointerDownCapture={(e) => {
                  if (startNodeDrag(e, "op", p.id)) setSelectedOp(main.id);
                }}
                onPointerDown={(e) => {
                  if (!graphIsInteractive(useStore.getState())) return;
                  if (!isPrimaryPress(e) || !canSelectOperation(e.target)) return;
                  e.preventDefault();
                  e.stopPropagation();
                  setSelectedOp(main.id);
                }}
                {...dragFollow}
              >
                {/* Below the overview scale a label the solver could not place
                    is left out rather than drawn at its 100% size inside the
                    box: beside the enlarged labels it read as a different,
                    tiny kind of text. The name stays in the tooltip and the
                    aria label. */}
                {(label || !zoomedOut) && (
                  <span style={label ? { width: label.w, top: label.dy } : undefined}>
                    {/* Enlarged labels have room for the name only. */}
                    {label?.short ? null : zoomedOut ? opLabel(main) : opCallLabel(main)}
                    {calls.length > 1 && (
                      <button
                        className={`fold-btn${label?.short ? " alone" : ""}`}
                        title={`show ${folds.map((id) => resolved.tensors[id].name).join(", ")}`}
                        aria-label={`show the ${folds.length} tensors folded into ${opLabel(main)}`}
                        onClick={(ev) => {
                          ev.stopPropagation();
                          if (!layoutPending) setFolded((arrangement?.folded ?? []).filter((id) => !folds.includes(id)));
                        }}
                      >
                        +{calls.length - 1}
                      </button>
                    )}
                    {approximate && (
                      <span className="op-approx" title="a tensor folded in here is highlighted by an over-approximation">≈</span>
                    )}
                  </span>
                )}
                {calls.length === 1 && isExpandable(node.op) && (
                  <button
                    className="expand-btn"
                    /* The title states the cost, because the action is larger
                       than its affordance: it replaces the written source with
                       generated DSL. Undo restores it, and saying so is what
                       makes the click safe to try. */
                    title={`substitute ${node.op} with its primitive subgraph · rewrites the source (undoable)`}
                    aria-label={`substitute ${node.op} with its primitive subgraph`}
                    onClick={(ev) => {
                      ev.stopPropagation();
                      if (!graphIsInteractive(useStore.getState())) return;
                      expandNodeInPlace(p.id);
                    }}
                  >
                    ⌄
                  </button>
                )}
              </div>
            );
          }
          const t = resolved.tensors[p.id];
          // Entanglement restores the target card so its stipple is legible,
          // but deliberately does not enter `contributing`: doing that would
          // heat every unrelated edge that happens to carry the same tensor.
          const hot = !hasResult || contributing.has(p.id) || visibleEntangled.has(p.id);
          const key = nodeKey("tensor", p.id);
          return (
            <div
              key={`t:${p.id}`}
              className={`${hot ? "card-slot" : "card-slot dim"}${movingNode === key ? " moving" : ""}${blockedNode === key ? " blocked" : ""}`}
              data-tensor-id={p.id}
              style={{ left: p.x, top: p.y, width: p.w, height: p.h }}
              /* Under the move tool the card itself is the keyboard target, as
                 an operation is: Tab reaches it and the arrows move it. Under
                 the select tool it takes no focus, so Tab goes to its name. */
              {...(moveTool
                ? {
                    tabIndex: 0,
                    role: "group",
                    "data-node-move": "",
                    "aria-label": `${t.name} tensor`,
                    "aria-keyshortcuts": "ArrowUp ArrowDown ArrowLeft ArrowRight",
                  }
                : {})}
              title={blockedNode === key ? `${t.name} is blocked by a neighbouring node` : undefined}
              onKeyDown={(e) => {
                if (e.target === e.currentTarget) nudgeNode(e, "tensor", p.id);
              }}
              onBlur={() => clearBlocked(key)}
              onPointerDownCapture={(e) => startNodeDrag(e, "tensor", p.id)}
              {...dragFollow}
            >
              <TensorCard
                tensor={t}
                renderScale={renderScale}
                viewScale={tf.k}
                overviewWidth={overview.tensors.get(t.id)}
                overviewBottom={overview.shapes.get(t.id)}
                rasterize={raster.visible.has(t.id)}
                rasterPixels={raster.pixelsPerCard}
                crowded={crowded.has(t.id)}
                onResizeStart={startResize}
                onResizeKeyDown={resizeByKey}
                onMakeRoom={layoutPending ? undefined : makeRoom}
              />
            </div>
          );
        })}
        {renderEdges("front")}
      </div>
      {!interactive && (
        <p className="graph-inactive-status" role="status">
          Run the source to render the graph · Current is outdated.
        </p>
      )}
      {interactive && <ViewModeBar />}
      {/* Everything that changes the canvas, on the canvas: the viewport on the
          left, the lattice a tile is cut against on the right, where the strip
          that used to carry it sat. */}
      <div className="graph-hud">
        <div className="hud-left">
        {(layoutPending || layoutError) && (
          <span className="hint" role="status" title={layoutError ?? undefined}>
            {layoutError ? "Unable to arrange graph." : "Arranging graph…"}
          </span>
        )}
        <div className="zoom-controls">
          <button onClick={() => zoomBy(1 / 1.25)} title="zoom out">−</button>
          <button onClick={() => zoomBy(1.25)} title="zoom in">+</button>
          <button onClick={fit} title="fit the whole graph to the view (f)">fit</button>
          {/* The readable counterpart to fit: one operation and its operands,
              at a scale where their cards can be read. */}
          <button
            onClick={() => focusOp !== null && setFocusNode({ kind: "op", id: focusOp, frame: "operands" })}
            disabled={!interactive || focusOp === null}
            title={focusOp === null
              ? "select an operation or draw a tile to focus on it and its operands"
              : `zoom to ${focusLabel} and the cards it reads and writes (o)`}
          >
            focus
          </button>
          {/* At the floor the percentage is a number with no reference — 12%
              of what, and why will it not go lower. `fit` names the scale the
              zoom-out is actually resting against, which D72 made a derived
              and knowable quantity. */}
          <span title={`${Math.round(tf.k * 100)}% of actual size`}>
            {atFloor() ? "fit" : `${Math.round(tf.k * 100)}%`}
          </span>
        </div>
          {interactive && <LayoutControls onResetLayout={resetLayout} onToggleFolds={toggleFolds}
            foldable={foldable.length} folded={arrangement?.folded.length ? baseLayout?.folded.length ?? 0 : null} />}
        </div>
        {interactive && (planView ? <StudiedTile /> : <GridControls />)}
      </div>
    </div>
  );
}
