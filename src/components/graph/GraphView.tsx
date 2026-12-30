import React, { useCallback, useEffect, useMemo, useRef } from "react";
import { isExpandable } from "../../core/expand";
import { opCallLabel, opLabel } from "../../core/ops/index";
import { compareText } from "../../core/order";
import { useStore } from "../../state/store";
import { rectsOverlap } from "../../view/graph/graph-geometry";
import { foldTargets, hiddenTensors, mainCall } from "../../view/graph/folds";
import { buildGraphScene, nodeKey, sameFolds, type DrawnArrangement, type PlacedGraphNode } from "../../view/graph/graph-scene";
import { drawnFoldsOf } from "../../view/graph/collapse";
import { tidiedOffsets } from "../../view/graph/tidy";
import { subtractOffsets } from "../../view/graph/node-layout";
import {
  activeHidden, approximateTensors, foldCounts, groupNodeTitle, groupOverviewText, tensorRoles,
} from "../../view/graph/group-activity";
import {
  OPERAND_FONT_PX,
  OVERVIEW_SCALE,
  operandLabelsLegible,
  overviewLabels,
  overviewTextScale,
} from "../../view/graph/overview-labels";
import { cardShapeView, type CardShapeView } from "../../view/tensor/card-size";
import { paintScale } from "../../view/tensor/grid";
import { graphRasterAllocation } from "../../view/tensor/raster";
import { longestShapeLabel } from "../../view/tensor/shape-label";
import { displayedCards } from "../../view/tensor/resize";
import { activeCanvasTool, enabledPropResult, focusOperation, focusRequest, graphIsInteractive, layoutMovable, selectedTensorIds } from "../../view/workspace";
import { TensorCard } from "../card/TensorCard";
import { GridControls } from "../chrome/GridControls";
import { StudiedTile } from "../inspector/PlanTileControls";
import { LayoutControls } from "../chrome/LayoutControls";
import { ViewModeBar } from "../chrome/ViewModeBar";
import { useGraphLayout } from "../hooks/useGraphLayout";
import { useMoveModifier } from "../hooks/useMoveModifier";
import { useGraphGestures } from "./useGraphGestures";
import { INITIAL_TRANSFORM, useGraphViewport, type Transform } from "./useGraphViewport";
import { focusWhenDrawn } from "./focus-when-drawn";
import { useMarkingRectangle } from "./useMarkingRectangle";
import { useLitTensors } from "../hooks/useLitTensors";
import { useArrangeTween } from "./useArrangeTween";
import { usePlacementCarry } from "./usePlacementCarry";
import { canSelectOperation, useOperationMarking } from "./useOperationMarking";
import { CanvasGroupName } from "./CanvasGroupName";
import { GroupFrames, labelSelector } from "./GroupFrames";
import { frameLabels as placeFrameLabels } from "../../view/graph/frame-label";
import { OptionsMenu } from "../chrome/OptionsMenu";
import { nodeUnit, unitInTheWay } from "../../view/graph/marking";
import { unitMark } from "../../view/operation-marks";

export { canSelectOperation };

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

/** The marking gestures, named on each operation and folded group node. */
const MARKING_HINT = "\nCtrl/Cmd-click to mark for grouping, Shift-click to mark the operations between, right-click for group options";
const MARKING_KEYS = "Control+Enter Meta+Enter Shift+Enter Shift+F10";

/** How a node's accessible name says what the marks make of it. */
const markLabel = (mark: "all" | "some" | "none", inTheWay: boolean): string =>
  `${mark === "all" ? ", marked" : mark === "some" ? ", partly marked" : ""}${inTheWay ? ", lies between the marked operations" : ""}`;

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
  const setSelectedGroup = useStore((s) => s.setSelectedGroup);
  const selectedGroup = useStore((s) => s.selectedGroup);
  const toggleOperationGroup = useStore((s) => s.toggleOperationGroup);
  const seedOperationMarks = useStore((s) => s.seedOperationMarks);
  const marks = useStore((s) => s.operationMarks);
  const renamingGroup = useStore((s) => s.renamingGroup);
  const focusOp = useStore(focusOperation);
  const setFocusNode = useStore((s) => s.setFocusNode);
  const storedOffsets = useStore((s) => s.nodeOffsets);
  const placementOffsets = useStore((s) => s.placementOffsets);
  const arranging = useStore((s) => activeCanvasTool(s) === "arrange");
  const movable = useStore((s) => layoutMovable(s.inspectorTab));
  // Holding Ctrl/Cmd shows the move cursor only where a drag could follow.
  const moveHeld = useMoveModifier() && movable;
  const resetNodeLayout = useStore((s) => s.resetNodeLayout);
  const tidyNodeLayout = useStore((s) => s.tidyNodeLayout);

  // Highlighting follows the direction filter, not the analysis: both cones are
  // always computed, and a hot edge should mean "the cone you asked for".
  const planView = useStore((s) => s.inspectorTab === "plan");
  const planSupply = useStore((s) => s.planSupply);
  // The replay's frames, not its playback, for the roles below.
  const replay = useStore((s) => (s.inspectorTab === "plan" ? s.replayPlayback?.replay ?? null : null));
  // The same set the Operations list lights (`useLitTensors`).
  const contributing = useLitTensors();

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
  const operationGroups = useStore((s) => s.operationGroups);
  /* Folds still show a tensor while it is needed. A collapsed group is the reader's
     choice and stays a black box: nothing here expands it, and its node says what of
     the answer it hides. Folds stop at group boundaries, collapsed or not, and the
     ones a folded group hides are left out, as they change nothing drawn. */
  const drawnArrangement = useMemo((): DrawnArrangement | null => arrangement && resolved && {
    ...arrangement,
    folded: drawnFoldsOf(resolved,
      hiddenTensors(resolved, arrangement.folded, selectedTensorIds(selection), planTiles, planView ? contributing : new Set()),
      operationGroups),
    collapsed: operationGroups.filter((group) => group.collapsed)
      .map((group) => ({ key: group.nodeIds[0], name: group.name, nodeIds: group.nodeIds })),
    framed: operationGroups.filter((group) => !group.collapsed)
      .map((group) => ({ key: group.nodeIds[0], nodeIds: group.nodeIds })),
  }, [resolved, arrangement, selection, planTiles, planView, contributing, operationGroups]);
  const { layout: baseLayout, pending: layoutPending, error: layoutError } = useGraphLayout(
    resolved, workerBaseLayout, workerGraphId, graphPx, layoutViews, drawnArrangement,
  );
  /* Without a Worker the arrangement is chosen here, and a link has to name it. */
  useEffect(() => {
    if (baseLayout && !layoutPending) recordArrangement(baseLayout);
  }, [baseLayout, layoutPending, recordArrangement]);

  /* The Plan view may draw folded tensors, among which the offsets that hold the folded
     layout in place would scatter the cards. Nothing moves there, so they are only left
     out, and what the reader moved stays moved.
     Groups cut folds before the layout sees them, so the comparison is with the folds
     drawn (`drawnFoldsOf`), not with every stored fold. */
  const nodeOffsets = useMemo(() => planView && arrangement && baseLayout && resolved &&
    !sameFolds(drawnFoldsOf(resolved, arrangement.folded, operationGroups), baseLayout.folded) ? subtractOffsets(storedOffsets, placementOffsets) : storedOffsets,
  [planView, placementOffsets, arrangement, baseLayout, resolved, operationGroups, storedOffsets]);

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
  const placedScene = useMemo(
    () =>
      baseLayout
        ? buildGraphScene(baseLayout, nodeOffsets, cardDisplay.sizes)
        : null,
    [baseLayout, nodeOffsets, cardDisplay]
  );
  /* A group edit glides to its placement: the scene drawn is built from the
     animated offsets meanwhile. Gestures, the viewport and placement read the
     placed scene, which is where everything settles. */
  const arrange = useArrangeTween(baseLayout, nodeOffsets, cardDisplay.sizes);
  const scene = useMemo(
    () => baseLayout && arrange.offsets ? buildGraphScene(baseLayout, arrange.offsets, cardDisplay.sizes) : placedScene,
    [baseLayout, arrange.offsets, cardDisplay, placedScene]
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
    // A folded node or a collapsed group is part of the answer when any call it hides is.
    for (const { id, calls, group } of baseLayout?.nodes ?? [])
      if ((calls ?? (group !== undefined ? [group] : [])).some((call) => hot.has(call))) hot.add(id);
    return hot;
  }, [baseLayout, contributing, hasResult, resolved]);

  /** The tensors each collapsed group node hides, by node id, as the layout recorded them. */
  const groupHidden = useMemo(() => new Map((baseLayout?.nodes ?? []).flatMap((node) =>
    node.group === undefined ? [] : [[node.id, node.hidden ?? []] as const])),
  [baseLayout]);
  /** Every tensor's part in the answer, from the same sources as `contributing`,
   * kept per role so a group node can say why a tensor it hides is active. */
  const roles = useMemo(() => {
    const cone = (way: "backward" | "forward") => direction === way || direction === "both"
      ? [...(enabledPropResult(way === "backward" ? backwardRes : forwardRes, perBox, hiddenBoxes, null, way)?.tensors.keys() ?? [])]
      : [];
    return tensorRoles(planView
      ? {
          "plan task": planSupply ? [planSupply.task.tensorId] : [],
          "plan reads": planSupply?.demand.map((d) => d.tensorId) ?? [],
          "plan computes": planSupply?.computes.map((c) => c.tensorId) ?? [],
          "plan tiles": Object.keys(planTiles),
          replay: replay ? replay.frames.flatMap((frame) => [...frame.reach.keys()]) : [],
        }
      : {
          "selected tile": selectedTensorIds(selection),
          "backward dependency": cone("backward"),
          "forward dependency": cone("forward"),
          // Entangled regions are drawn in the Dependencies view only, as the cards do.
          entangled: visibleEntangled,
        });
  }, [backwardRes, direction, forwardRes, hiddenBoxes, perBox, selection, planView, planSupply, planTiles, replay, visibleEntangled]);

  /** The folded tensors, and those a collapsed group hides, whose region is an
   * over-approximation, which only the node hiding them can say. The Plan view
   * draws every folded tensor it reaches, so there only group-hidden tensors are
   * checked, against the regions their cards would mark: the inspected task's
   * demand and what it computes. */
  const approximateFolds = useMemo(() => {
    const groupHiddenIds = [...groupHidden.values()].flat();
    if (planView)
      return approximateTensors(groupHiddenIds, [...(planSupply?.demand ?? []), ...(planSupply?.computes ?? [])]);
    const cones = (["backward", "forward"] as const).map((way) => direction !== way && direction !== "both" ? null
      : enabledPropResult(way === "backward" ? backwardRes : forwardRes, perBox, hiddenBoxes, null, way));
    const linked = !showEntangled ? [] : (entangled ?? []).filter((_, index) => !hiddenBoxes.has(index)).flat();
    const candidates = [...(baseLayout?.folded ?? []), ...groupHiddenIds];
    return approximateTensors(candidates, [
      ...candidates.flatMap((id) => cones.map((cone) => ({ tensorId: id, region: cone?.tensors.get(id)?.region }))),
      ...linked,
    ]);
  }, [backwardRes, baseLayout, direction, entangled, forwardRes, groupHidden, hiddenBoxes, perBox, planView, planSupply, showEntangled]);
  /** What an operation node says and stands for. */
  const operationOf = useCallback((placed: PlacedGraphNode) => {
    const calls = (placed.calls ?? [placed.group ?? placed.id]).flatMap((id) => nodeById.get(id) ?? []);
    const main = mainCall(calls);
    const folds = (baseLayout?.folded ?? []).filter((id) => calls.some((call) => call.inputs.includes(id)));
    const hidden = groupHidden.get(placed.id) ?? [];
    return { calls, main, folds, approximate: [...folds, ...hidden].some((id) => approximateFolds.has(id)) };
  }, [approximateFolds, baseLayout, groupHidden, nodeById]);
  /** A collapsed group's name, by key. */
  const groupNames = useMemo(
    () => new Map(operationGroups.map((group) => [group.nodeIds[0], group.name])),
    [operationGroups]
  );
  /* Each folded or group node's active hidden count and over-approximation mark, as a
     string. The cones change on every step of a tile drag, while these rarely do; the
     overview label solver, an all-pairs pass over every node, depends on this key
     rather than on the role maps, so it runs again only when a label would change. */
  const activityKey = useMemo(() => JSON.stringify((baseLayout?.nodes ?? []).flatMap((node) => {
    if (node.kind !== "op" || (node.group === undefined && !node.calls)) return [];
    const active = node.group === undefined ? 0 : activeHidden(groupHidden.get(node.id) ?? [], roles).length;
    const approximate = operationOf(node).approximate;
    return active || approximate ? [[node.id, active, approximate]] : [];
  })), [baseLayout, groupHidden, roles, operationOf]);
  const activity = useMemo(
    () => new Map((JSON.parse(activityKey) as [string, number, boolean][])
      .map(([id, active, approximate]) => [id, { active, approximate }])),
    [activityKey]
  );

  const sceneRef = useRef(placedScene);
  sceneRef.current = placedScene;
  const baseLayoutRef = useRef(baseLayout);
  baseLayoutRef.current = baseLayout;

  const tfRef = useRef<Transform>(INITIAL_TRANSFORM);
  /** True once the user has panned or zoomed away from a fitted view. Resizing
   * the viewport re-fits only while this is false, so collapsing a panel keeps a
   * fitted graph fitted without throwing away a view someone deliberately set. */
  const movedRef = useRef(false);
  const keepViewRef = usePlacementCarry({
    resolved, baseLayout, layoutPending, scene: placedScene, sizes: cardDisplay.sizes, movedRef, onArrange: arrange.start,
  });
  const { movingNode, blockedNode, startNodeDrag, startResize, resizeByKey,
    nudgeNode, clearBlocked, dragFollow, isDraggingNode, isResizing } = useGraphGestures({
      sceneRef, baseLayoutRef, tfRef, movedRef, interactive,
    });
  const { preview, menu, groupMenu, nodeHandlers, markingKeyDown } = useOperationMarking(startNodeDrag);
  const { containerRef, tf, viewport, panning, fit, zoomBy, refitAfterLayout, atFloor, panHandlers } = useGraphViewport({
    resolved, baseLayout, layoutPending, scene: placedScene, sceneRef, nodeById, tfRef, movedRef, keepViewRef, isResizing,
  });
  const { markRect, handlers: canvasHandlers } = useMarkingRectangle({ containerRef, tfRef, sceneRef, baseLayoutRef, panHandlers });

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
  /** Each unfolded group's frame label, sized for the scale the overview labels use. */
  const frameLabels = useMemo(() => scene ? placeFrameLabels(scene, labelScale, new Map(operationGroups.map((group) =>
    [group.nodeIds[0], { name: group.name, count: group.nodeIds.length }]))) : [],
  [scene, labelScale, operationGroups]);
  const overview = useMemo(() => {
    const mark = (id: string, spaced = false) => activity.get(id)?.approximate ? spaced ? " ≈ " : " ≈" : "";
    const callsOf = (node: PlacedGraphNode) => (node.calls ?? [node.group ?? node.id]).flatMap((id) => nodeById.get(id) ?? []);
    const groupText = (node: PlacedGraphNode) =>
      groupOverviewText(groupNames.get(node.group!) ?? node.group!, callsOf(node).length, activity.get(node.id)?.active ?? 0);
    return overviewLabels(
      scene?.nodes ?? [], labelScale,
      {
        ...Object.fromEntries(
          Object.values(resolved?.tensors ?? {}).map((tensor) => [tensor.id, tensor.name])
        ),
        ...Object.fromEntries(
          (scene?.nodes ?? []).filter((node) => node.kind === "op").map((node) => {
            // A group says ≈ after its name and active count when it hides an over-approximation.
            if (node.group !== undefined) return [node.id, `${groupText(node).full}${mark(node.id)}`];
            const calls = callsOf(node);
            return [node.id, `${opLabel(mainCall(calls))}${calls.length > 1 ? ` +${calls.length - 1}` : ""}${mark(node.id, true)}`];
          })
        ),
      },
      Object.fromEntries(
        Object.values(resolved?.tensors ?? {}).map((tensor) => [tensor.id, longestShapeLabel(tensor)])
      ),
      /* The short forms, for when the full label collides: a fold's count of folded
         calls; a group's active hidden count, else its count of operations. A group
         of one operation has no `calls`. */
      Object.fromEntries((scene?.nodes ?? []).flatMap((node) => node.group !== undefined
        ? [[node.id, `${groupText(node).short}${mark(node.id)}`]]
        : node.calls ? [[node.id, `+${node.calls.length - 1}${mark(node.id)}`]] : [])),
      frameLabels.map((label) => label.request)
    );
  }, [scene, labelScale, resolved, nodeById, activity, groupNames, frameLabels]);

  const makeRoom = useCallback((id: string) => {
    if (!baseLayout || layoutPending) return;
    const before = useStore.getState().nodeOffsets;
    useStore.getState().makeRoomForCard(id, baseLayout);
    if (useStore.getState().nodeOffsets !== before) refitAfterLayout();
  }, [baseLayout, layoutPending, refitAfterLayout]);

  /* What tidying would install, null when the picture has no empty band to close. */
  const tidied = useMemo(() => baseLayout && placedScene && !layoutPending
    ? tidiedOffsets(baseLayout.nodes, placedScene.nodes, placedScene.frames, baseLayout.direction, storedOffsets, placementOffsets) : null,
  [baseLayout, placedScene, layoutPending, storedOffsets, placementOffsets]);
  const tidyLayout = () => {
    if (!movable || !tidied) return;
    refitAfterLayout();
    tidyNodeLayout(tidied);
  };

  const resetLayout = () => {
    if (!movable || !Object.keys(storedOffsets).length) return;
    refitAfterLayout();
    resetNodeLayout();
  };

  const foldable = useMemo(() => resolved ? [...foldTargets(resolved).keys()] : [], [resolved]);
  /* The toggle stores every fold target, so folds cut by a group come back when it is
     removed; the counts say what the drawing can show. */
  const folds = useMemo(() => resolved
    ? foldCounts(resolved, operationGroups, baseLayout?.folded ?? [], [...groupHidden.values()].flat())
    : { available: 0, folded: 0 }, [resolved, operationGroups, baseLayout, groupHidden]);
  /** Hide every tensor that can fold, or show them all, and fit what results. */
  const toggleFolds = () => {
    if (layoutPending || !arrangement) return;
    movedRef.current = false;
    setFolded(arrangement.folded.length ? [] : foldable);
  };

  if (!resolved) return <div className="canvas-empty">no graph loaded</div>;
  if (!scene) return <div className="canvas-empty" role="status">{layoutError ? "Unable to arrange graph." : "Arranging graph…"}</div>;

  const operandsShown = operandLabelsLegible(tf.k);
  // A single operation cannot form a group, so a graph of one names no marking.
  const markingHint = resolved.topo.length >= 2 ? MARKING_HINT : "";
  const focused = focusOp !== null ? nodeById.get(focusOp) : undefined;
  const focusGroup = selectedOp === null && selectedGroup !== null ? groupNames.get(selectedGroup) : undefined;
  const focusLabel = focusGroup !== undefined ? `the ${focusGroup} group` : focused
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
      className={`graph-canvas${interactive ? "" : " inactive"}${panning ? " panning" : ""}${interactive && (arranging || moveHeld) ? " move-tool" : ""}`}
      /* On macOS a Ctrl press is also a right-click, so a borrowed move would
         open the card's menu over the node being dragged. */
      // A press ends a group edit's animation, so it acts on the placed scene.
      onPointerDownCapture={arrange.finish}
      onContextMenuCapture={(e) => {
        if (!isDraggingNode()) return;
        e.preventDefault();
        e.stopPropagation();
      }}
      {...canvasHandlers}
    >
      <div
        className="graph-inner"
        {...(!interactive ? { inert: "" } : {})}
        aria-disabled={!interactive || undefined}
        style={{ transform: `translate(${tf.x}px, ${tf.y}px) scale(${tf.k})`, width: scene.width, height: scene.height }}
      >
        {/* A folded group's frame, shrinking onto its node while the fold animates. */}
        {arrange.ghost && (
          <div className="group-ghost" aria-hidden style={{
            left: arrange.ghost.rect.x, top: arrange.ghost.rect.y, width: arrange.ghost.rect.w, height: arrange.ghost.rect.h,
            opacity: arrange.ghost.opacity,
          }} />
        )}
        {/* Behind everything else: connectors pass over a frame, and nodes are never under one. */}
        <GroupFrames
          frames={scene.frames} labels={frameLabels} placed={overview.frames} viewScale={tf.k}
          hot={(unit) => !hasResult || unit.some((id) => hotNodes.has(id))}
          nodeHandlers={nodeHandlers} markingKeyDown={markingKeyDown} nudgeNode={nudgeNode} dragFollow={dragFollow} clearBlocked={clearBlocked}
          movingNode={movingNode} blockedNode={blockedNode} hint={markingHint}
        />
        {renderEdges("behind")}
        {markRect && (
          <div className="mark-rect" aria-hidden style={{
            left: markRect.x, top: markRect.y, width: markRect.w, height: markRect.h, borderWidth: 1 / tf.k,
          }} />
        )}
        {scene.nodes.map((p) => {
          if (p.kind === "op" && p.group !== undefined) {
            /* A collapsed group: a black box the reader chose. The app never opens
               it, so it says what of the answer it hides instead - a count on the
               node, and each hidden tensor's part in the tooltip. It has no
               substitute and no fold count, which belong to single operations. */
            const groupKey = p.group;
            const name = groupNames.get(groupKey) ?? groupKey;
            const { calls, approximate } = operationOf(p);
            const hidden = groupHidden.get(p.id) ?? [];
            const active = activeHidden(hidden, roles).length;
            const selected = selectedGroup === groupKey;
            // A member chosen elsewhere is inside the box: the node says so without
            // reading as the group itself being selected.
            const containsSelected = !selected && selectedOp !== null && calls.some((call) => call.id === selectedOp);
            const toggle = () => toggleOperationGroup(groupKey);
            const hot = !hasResult || hotNodes.has(p.id);
            const label = overview.ops.get(p.id);
            const key = nodeKey("op", p.id);
            const select = () => setSelectedGroup(groupKey);
            const unit = nodeUnit(p, operationGroups);
            const mark = unitMark(marks, unit);
            const inTheWay = unitInTheWay(unit, preview.between);
            const renaming = renamingGroup?.surface === "canvas" && renamingGroup.key === groupKey;
            return (
              <div
                key={`n:${p.id}`}
                className={`op-node group-node${hot ? "" : " dim"}${label ? " overview" : ""}${approximate ? " approximate" : ""}${
                  selected ? " selected" : containsSelected ? " contains-selected" : ""
                }${movingNode === key ? " moving" : ""}${blockedNode === key ? " blocked" : ""}${
                  mark === "all" ? " marked" : mark === "some" ? " marked-some" : ""}${inTheWay ? " in-the-way" : ""}`}
                style={{
                  left: p.x, top: p.y, width: p.w, height: p.h,
                  "--view-scale": tf.k,
                  "--label-scale": overviewTextScale(tf.k),
                  ...arrange.nodeStyle(key),
                } as React.CSSProperties}
                title={`${groupNodeTitle(name, calls.length, hidden, roles, (id) => resolved.tensors[id]?.name ?? id, approximateFolds)}${
                  containsSelected ? "\ncontains the selected operation" : ""}${
                  inTheWay ? "\nlies between the marked operations" : ""}${markingHint}${
                  arranging
                    ? blockedNode === key
                      ? "\ndrag: blocked by a neighbouring node"
                      : "\ndrag to reposition"
                    : "\nthe arrow unfolds it"
                }`}
                tabIndex={0}
                role="group"
                data-node-move={arranging ? "" : undefined}
                data-group={groupKey}
                data-unit={unit.join(" ")}
                aria-label={`${name} group, ${calls.length} operations, folded${
                  active ? `, ${active} active hidden tensor${active === 1 ? "" : "s"}` : ""}${
                  approximate ? ", over-approximated" : ""}${
                  selected ? ", selected" : containsSelected ? ", contains the selected operation" : ""}${
                  markLabel(mark, inTheWay)}`}
                aria-keyshortcuts={`${arranging ? "Enter Space ArrowUp ArrowDown ArrowLeft ArrowRight" : "Enter Space"} ${MARKING_KEYS}`}
                onKeyDown={(e) => {
                  if (!graphIsInteractive(useStore.getState())) return;
                  if (e.target !== e.currentTarget) return;
                  if (markingKeyDown(e, unit)) return;
                  if (e.key === "Enter" || e.key === " ") {
                    e.preventDefault();
                    e.stopPropagation();
                    select();
                  } else nudgeNode(e, key, { select });
                }}
                onBlur={() => clearBlocked(key)}
                {...nodeHandlers(key, { kind: "group", unit, select })}
                {...dragFollow}
              >
                {/* Rename group chosen from the canvas menu edits the name here. */}
                {renaming && (
                  <CanvasGroupName groupKey={groupKey} name={name} onEnd={(refocus) => {
                    if (refocus) requestAnimationFrame(() =>
                      document.querySelector<HTMLElement>(`.group-node[data-group="${CSS.escape(groupKey)}"]`)?.focus());
                  }} />
                )}
                {!renaming && (label || !zoomedOut) && (
                  <span className="group-text" style={label ? { width: label.w, top: label.dy } : undefined}>
                    {/* The overview label says the active hidden count before the name,
                        and the name before the operation count, as `groupOverviewText`
                        orders them; the solver measured the same text. */}
                    <span className="group-name">{label
                      ? label.short
                        ? active > 0 ? <span className="group-active">{active} active</span> : `${calls.length} ops`
                        : <>{name}{active > 0 && <> · <span className="group-active">{active} active</span></>}</>
                      : name}{approximate && (
                      <span className="op-approx" title="a tensor hidden in this group is highlighted by an over-approximation"> ≈</span>
                    )}</span>
                    {/* What the box hides that takes part in the answer, on the count's
                        line rather than on a corner, where it covered a connector's arrowhead. */}
                    {!label && (
                      <span className="group-count">
                        {calls.length} ops{active > 0 && <> · <span className="group-active">{active} hidden active</span></>}
                      </span>
                    )}
                  </span>
                )}
                {/* How the canvas expands a group, drawn as a folded operation's
                    substitute button is and blocked from selecting the node in the
                    same way; the sidebar's arrow and group menu do the same. */}
                <button
                  className="expand-btn"
                  title={`unfold ${name}`}
                  aria-label={`unfold ${name}`}
                  onClick={(ev) => {
                    ev.stopPropagation();
                    if (!graphIsInteractive(useStore.getState())) return;
                    toggle();
                    // The frame's label takes focus from the arrow, which goes with the node.
                    focusWhenDrawn(labelSelector(groupKey), ev.currentTarget);
                  }}
                >
                  ⌄
                </button>
              </div>
            );
          }
          if (p.kind === "op") {
            const node = nodeById.get(p.id)!;
            const { calls, main, folds, approximate } = operationOf(p);
            const selected = selectedOp !== null && calls.some((call) => call.id === selectedOp);
            const hot = !hasResult || hotNodes.has(p.id);
            const label = overview.ops.get(p.id);
            const key = nodeKey("op", p.id);
            const unit = nodeUnit(p, operationGroups);
            const mark = unitMark(marks, unit);
            const inTheWay = unitInTheWay(unit, preview.between);
            return (
              <div
                key={`n:${p.id}`}
                className={`op-node${hot ? "" : " dim"}${label ? " overview" : ""}${approximate ? " approximate" : ""}${
                  selected ? " selected" : ""
                }${movingNode === key ? " moving" : ""}${blockedNode === key ? " blocked" : ""}${
                  mark === "all" ? " marked" : mark === "some" ? " marked-some" : ""}${inTheWay ? " in-the-way" : ""}`}
                style={{
                  left: p.x, top: p.y, width: p.w, height: p.h,
                  "--view-scale": tf.k,
                  "--label-scale": overviewTextScale(tf.k),
                  ...arrange.nodeStyle(key),
                } as React.CSSProperties}
                /* The registry name stays in the tooltip beside the attributes:
                   the card says what was written, the title says what runs. The
                   Arrange tool adds a line rather than replacing them: the
                   operation is still the subject, dragging is just now available. */
                title={`${calls.length > 1
                  ? calls.map((call) => `${call.outputs.map((id) => resolved.tensors[id].name).join(", ")} = ${opCallLabel(call)}`).join("\n")
                  : `${node.op}\n${JSON.stringify(node.attrs)}`}${
                  inTheWay ? "\nlies between the marked operations" : ""}${markingHint}${
                  arranging
                    ? blockedNode === key
                      ? "\ndrag: blocked by a neighbouring node"
                      : "\ndrag to reposition"
                    : ""
                }`}
                /* Selection is always available; Arrange adds movement. */
                tabIndex={0}
                role="group"
                data-node-move={arranging ? "" : undefined}
                data-op={p.id}
                data-unit={unit.join(" ")}
                aria-label={`${opCallLabel(main)} operation${calls.length > 1 ? ` with ${calls.length - 1} folded` : ""}${selected ? ", selected" : ""}${
                  markLabel(mark, inTheWay)}`}
                aria-keyshortcuts={`${arranging ? "Enter Space ArrowUp ArrowDown ArrowLeft ArrowRight" : "Enter Space"} ${MARKING_KEYS}`}
                onKeyDown={(e) => {
                  if (!graphIsInteractive(useStore.getState())) return;
                  if (e.target !== e.currentTarget) return;
                  if (markingKeyDown(e, unit)) return;
                  if (e.key === "Enter" || e.key === " ") {
                    e.preventDefault();
                    e.stopPropagation();
                    // The keyboard's plain click: it probes and clears the marks.
                    seedOperationMarks(unit);
                    setSelectedOp(main.id);
                  } else nudgeNode(e, key, { select: () => setSelectedOp(main.id) });
                }}
                onBlur={() => clearBlocked(key)}
                {...nodeHandlers(key, {
                  kind: "operation",
                  unit,
                  select: () => setSelectedOp(main.id),
                })}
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
          // Folding the marks as a group would hide this tensor: it shows the marks' trail, lighter.
          const foldPreview = preview.folds.has(p.id);
          return (
            <div
              key={`t:${p.id}`}
              className={`${hot ? "card-slot" : "card-slot dim"}${movingNode === key ? " moving" : ""}${blockedNode === key ? " blocked" : ""}${
                foldPreview ? " fold-preview" : ""}`}
              data-tensor-id={p.id}
              style={foldPreview
                ? { left: p.x, top: p.y, width: p.w, height: p.h, "--label-scale": overviewTextScale(tf.k), ...arrange.nodeStyle(key) } as React.CSSProperties
                : { left: p.x, top: p.y, width: p.w, height: p.h, ...arrange.nodeStyle(key) }}
              /* Under Arrange the card itself is the keyboard target, as
                 an operation is: Tab reaches it and the arrows move it. Under
                 the Tiles tool it takes no focus, so Tab goes to its name. */
              {...(arranging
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
                if (e.target === e.currentTarget) nudgeNode(e, key);
              }}
              onBlur={() => clearBlocked(key)}
              /* A drag on a tensor the marks would hide moves the marks with it
                 (see useGraphGestures), and its menu offers the marks' actions too. */
              onPointerDownCapture={(e) => startNodeDrag(e, key)}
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
                withMarks={foldPreview}
                onResizeStart={startResize}
                onResizeKeyDown={resizeByKey}
                onMakeRoom={layoutPending ? undefined : makeRoom}
              />
            </div>
          );
        })}
        {renderEdges("front")}
      </div>
      {/* One menu for every node on the canvas, the same one the Operations list opens. */}
      <OptionsMenu menu={menu} label="operation options" spec={groupMenu.spec} handlers={groupMenu.handlers} />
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
            onClick={() => {
              const request = focusRequest(useStore.getState());
              if (request) setFocusNode(request);
            }}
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
          {interactive && <LayoutControls onResetLayout={resetLayout} onTidyLayout={tidied && tidyLayout} onToggleFolds={toggleFolds}
            foldable={folds.available} folded={arrangement?.folded.length ? folds.folded : null} />}
        </div>
        {interactive && (planView ? <StudiedTile /> : <GridControls />)}
      </div>
    </div>
  );
}
