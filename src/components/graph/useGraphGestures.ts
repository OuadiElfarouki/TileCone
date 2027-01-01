import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { ResolvedGraph } from "../../core/graph";
import type { Rect } from "../../view/graph/graph-geometry";
import { constrainSetMotion } from "../../view/graph/frames";
import { markedSetKeys, markPreview, nodeUnit } from "../../view/graph/marking";
import { CLICK_SLOP_PX } from "../../view/graph/viewport";
import {
  type BaseGraphLayout, type GraphScene, type GroupFrame, type PlacedGraphNode, nodeKey, readNodeKey,
} from "../../view/graph/graph-scene";
import { unitMark } from "../../view/operation-marks";
import { cardPxIn } from "../../view/tensor/drawing-scale";
import { canvasSize, cardCanResize, tensorCardSize } from "../../view/tensor/card-size";
import { resizeScale, type ResizeCorner } from "../../view/tensor/resize";
import type { NodeOffset, NodeOffsets } from "../../view/graph/node-layout";
import { useStore } from "../../state/store";
import { useFrameThrottle } from "../hooks/useFrameThrottle";
import { pressGesture } from "../../view/canvas-gestures";
import { activeCanvasTool, graphIsInteractive } from "../../view/workspace";
import { matchesShortcut, SHORTCUTS } from "../../view/shortcuts";
import { isPrimaryPress } from "../pointer";

/** What one move carries: the scene keys that move together, the scene as it
 * was when the move began, and the frames the move must keep clean. `from` is the
 * offset each key is drawn at, and `before` its stored offset, which undo and
 * cancel restore. They differ where the scene drew a node back to its layout
 * position (`keepFramesClean`), which also draws back every member of the frame
 * involved; such nodes are in both, moving or not, so the move stores what the
 * reader sees for all of them and starts from it. */
type SetMotion = {
  moving: ReadonlySet<string>;
  nodes: readonly PlacedGraphNode[];
  frames: readonly GroupFrame[];
  base: BaseGraphLayout | null;
  before: Readonly<Record<string, NodeOffset>>;
  from: Readonly<Record<string, NodeOffset>>;
};

type NodeDrag = SetMotion & {
  graph: ResolvedGraph;
  host: HTMLElement;
  /** What was pressed: a scene key, or `frame:<group key>` for a frame. */
  key: string;
  pointerId: number;
  /** Where the press landed; the node stays put until the pointer leaves the click slop. */
  pressClient: { x: number; y: number };
  lastClient: { x: number; y: number };
  /** How far the set has moved so far, in world px. */
  total: { x: number; y: number };
  moved: boolean;
  /** Whether the pointer left the click slop, moved or blocked: a drag, not a click. */
  dragged: boolean;
  onRelease?: (dragged: boolean) => void;
  viewportMovedBefore: boolean;
};

/** A card about to be resized from one corner. It starts from its stored
 * scale, and an undo or cancel returns it and every node it moved aside to
 * where they were. */
type ResizeTarget = {
  placed: Rect; fromScale: number; beforeScale: number; beforeOffset: NodeOffset;
  beforeOffsets: NodeOffsets; layout: BaseGraphLayout;
  canvas: { w: number; h: number }; measure: (scale: number) => Rect;
};

type CardResize = ResizeTarget & {
  graph: ResolvedGraph;
  id: string; pointerId: number; host: HTMLElement; corner: ResizeCorner;
  start: { x: number; y: number }; viewportMovedBefore: boolean;
};

/** How far one arrow press moves a node, in world px, and what Shift
 * multiplies it by. The pair mirrors the tile nudge's one-step / eight-step
 * relationship, so the two sets of arrows behave alike even though they move
 * different things. A single px would be true to the tile nudge's literal step
 * and useless here: a node is furniture, not a coordinate. */
const NUDGE_PX = 8;
const NUDGE_FAST = 8;

const ARROW_DELTAS: Record<string, { x: number; y: number }> = {
  ArrowLeft: { x: -1, y: 0 },
  ArrowRight: { x: 1, y: 0 },
  ArrowUp: { x: 0, y: -1 },
  ArrowDown: { x: 0, y: 1 },
};

/** What a node's move or nudge carries, when not only the node itself: a frame's
 * contents. A marked operation node carries the marked set without being told. */
export type MoveTarget = { moving?: readonly string[]; select?: () => void };

type GestureContext = {
  sceneRef: React.MutableRefObject<GraphScene | null>;
  baseLayoutRef: React.MutableRefObject<BaseGraphLayout | null>;
  tfRef: React.MutableRefObject<{ k: number }>;
  movedRef: React.MutableRefObject<boolean>;
  interactive: boolean;
};

/** Owns node move/resize transactions. Geometry stays in the pure view helpers;
 * pointer updates preview in the store, release commits one history entry, and
 * cancellation restores the snapshot only while its graph is still current. */
export function useGraphGestures({ sceneRef, baseLayoutRef, tfRef, movedRef, interactive }: GestureContext) {
  const resolved = useStore((s) => s.resolved);
  const setDragging = useStore((s) => s.setDragging);
  const resizingTensor = useStore((s) => s.resizingTensor);
  const setNodeOffsets = useStore((s) => s.setNodeOffsets);
  const commitNodeMoves = useStore((s) => s.commitNodeMoves);
  const [movingNode, setMovingNode] = useState<string | null>(null);
  const [blockedNode, setBlockedNode] = useState<string | null>(null);
  const nodeDragRef = useRef<NodeDrag | null>(null);
  /* The nodes one move carries. An operation node whose operations are all marked
     carries the marked set and the tensors its preview shows; anything else moves
     alone, or with what its caller names. Frames come from the layout, so a move
     that would put a node inside a frame it does not belong to, or grow one over a
     node, stops at the edge rather than being undone by the scene afterwards. */
  const motionFor = useCallback((key: string, named?: readonly string[]): SetMotion | null => {
    const nodes = sceneRef.current?.nodes ?? [];
    const state = useStore.getState();
    let keys: readonly string[] = named ?? [key];
    const pressed = readNodeKey(key);
    /* A marked operation, or a tensor that grouping the marks would hide, moves
       the whole marked set: everything drawn with the marks' trail moves alike. */
    if (!named && pressed && state.resolved && state.operationMarks.ids.length) {
      const { folds } = markPreview(state.resolved, state.operationGroups, state.operationMarks.ids, state.drawnFolds);
      const node = nodes.find((other) => other.kind === pressed.kind && other.id === pressed.id);
      const inSet = pressed.kind === "op"
        ? !!node && unitMark(state.operationMarks, nodeUnit(node, state.operationGroups)) === "all"
        : folds.has(pressed.id);
      if (inSet) keys = markedSetKeys(nodes, state.operationGroups, state.operationMarks, folds);
    }
    const present = new Set(nodes.map((node) => nodeKey(node.kind, node.id)));
    const moving = new Set(keys.filter((one) => present.has(one)));
    if (!moving.size) return null;
    const base = baseLayoutRef.current;
    const laidOut = new Map((base?.nodes ?? []).map((node) => [nodeKey(node.kind, node.id), node]));
    const stored = (key: string) => state.nodeOffsets[key] ?? { dx: 0, dy: 0 };
    const from: Record<string, NodeOffset> = {}, before: Record<string, NodeOffset> = {};
    for (const node of nodes) {
      const key = nodeKey(node.kind, node.id), home = laidOut.get(key), was = stored(key);
      const drawnAt = home ? { dx: node.x - home.x, dy: node.y - home.y } : was;
      const repaired = Math.abs(drawnAt.dx - was.dx) > 1e-6 || Math.abs(drawnAt.dy - was.dy) > 1e-6;
      if (!moving.has(key) && !repaired) continue;
      from[key] = drawnAt;
      before[key] = was;
    }
    return { moving, nodes, frames: base?.frames ?? [], base, before, from };
  }, [sceneRef, baseLayoutRef]);
  /** Where a set's nodes are after moving `total` from where the move began. */
  const shifted = (motion: SetMotion, total: { x: number; y: number }): PlacedGraphNode[] =>
    motion.nodes.map((node) => motion.moving.has(nodeKey(node.kind, node.id))
      ? { ...node, x: node.x + total.x, y: node.y + total.y } : node);
  const placeSet = useCallback((motion: SetMotion, total: { x: number; y: number }) => {
    setNodeOffsets(Object.fromEntries(Object.entries(motion.from).map(([key, was]) =>
      [key, motion.moving.has(key) ? { dx: was.dx + total.x, dy: was.dy + total.y } : was])));
  }, [setNodeOffsets]);
  const resizeRef = useRef<CardResize | null>(null);
  /* Stable across renders. Everything the drag handlers read that changes - the
     scene, the viewport scale, the stored offsets - is reached through a ref or
     the store rather than captured.

     Each node calls this from its capture phase, so a press that moves the node
     stops before anything inside it - a card's canvas, a slider, the substitute
     button - sees it. The return value says whether it did. `onRelease` hears
     a committed release and whether the press was a drag; a press that never
     left the click slop is the owner's click, such as a Ctrl/Cmd-click that marks. */
  const startNodeDrag = useCallback((
    e: React.PointerEvent<HTMLElement>,
    key: string,
    onRelease?: (dragged: boolean) => void,
    moving?: readonly string[]
  ): boolean => {
    if (nodeDragRef.current || resizeRef.current) return false;
    if (!graphIsInteractive(useStore.getState())) return false;
    if (!isPrimaryPress(e)) return false;
    // Portal events follow the React tree, but the card's menu lives outside
    // this DOM node and must keep its own pointer gestures.
    if (!e.currentTarget.contains(e.target as Node)) return false;
    if ((e.target as HTMLElement | null)?.closest?.("[data-card-resize]")) return false;
    // Read here rather than captured, so a change of tool takes effect on the next press.
    const state = useStore.getState();
    if (pressGesture(state, readNodeKey(key)?.kind === "tensor" ? "tensor" : "operation", e).drag !== "move") return false;
    const motion = motionFor(key, moving);
    if (!motion) return false;
    e.preventDefault();
    e.stopPropagation();
    // Cancelling the press also cancels native focus. Under Arrange, subsequent
    // arrow presses should fine-tune the node that was just dragged.
    if (activeCanvasTool(useStore.getState()) === "arrange") {
      e.currentTarget.focus({ preventScroll: true });
    }
    e.currentTarget.setPointerCapture(e.pointerId);
    nodeDragRef.current = {
      ...motion,
      graph: state.resolved!,
      host: e.currentTarget,
      key,
      pointerId: e.pointerId,
      pressClient: { x: e.clientX, y: e.clientY },
      lastClient: { x: e.clientX, y: e.clientY },
      total: { x: 0, y: 0 },
      moved: false,
      dragged: false,
      onRelease,
      viewportMovedBefore: movedRef.current,
    };
    setMovingNode(key);
    setBlockedNode(null);
    setDragging(true);
    return true;
  }, [setDragging, movedRef, motionFor]);

  const cardPointRef = useRef<{ x: number; y: number } | null>(null);
  /** Cancels the drag in progress; set once `finishCardDrag` exists, which needs the move first. */
  const cancelDragRef = useRef<() => void>(() => {});
  const applyCardMove = useCallback(() => {
    if (!graphIsInteractive(useStore.getState())) return;
    const drag = nodeDragRef.current;
    const point = cardPointRef.current;
    if (!drag || !point || useStore.getState().resolved !== drag.graph) return;
    // A layout that arrived since the press moved what the move was checked
    // against; continuing would check the new frames against old positions.
    if (baseLayoutRef.current !== drag.base) return cancelDragRef.current();
    // A hand's tremor on a click is not a move. Once past the slop the node
    // catches up with the pointer, since `lastClient` is still the press.
    if (!drag.dragged && Math.hypot(point.x - drag.pressClient.x, point.y - drag.pressClient.y) <= CLICK_SLOP_PX) return;
    drag.dragged = true;
    const delta = {
      x: (point.x - drag.lastClient.x) / tfRef.current.k,
      y: (point.y - drag.lastClient.y) / tfRef.current.k,
    };
    if (delta.x === 0 && delta.y === 0) return;
    // Each axis is still swept over the whole requested distance, so coalescing
    // moves cannot tunnel a card through a neighbour: a frame's worth of
    // movement is one larger request, not a skipped one.
    const accepted = constrainSetMotion(shifted(drag, drag.total), drag.moving, delta, drag.frames);
    drag.lastClient = { x: point.x, y: point.y };
    if (accepted.x === 0 && accepted.y === 0) {
      if (Math.abs(delta.x) > 0.1 || Math.abs(delta.y) > 0.1) setBlockedNode(drag.key);
      return;
    }
    setBlockedNode(null);
    drag.moved = true;
    movedRef.current = true;
    drag.total = { x: drag.total.x + accepted.x, y: drag.total.y + accepted.y };
    placeSet(drag, drag.total);
  }, [placeSet, movedRef, tfRef, baseLayoutRef]);
  const requestCardMove = useFrameThrottle(applyCardMove);

  const moveCard = useCallback((e: React.PointerEvent<HTMLElement>) => {
    const drag = nodeDragRef.current;
    if (!drag || drag.pointerId !== e.pointerId) return;
    e.preventDefault();
    e.stopPropagation();
    cardPointRef.current = { x: e.clientX, y: e.clientY };
    requestCardMove();
  }, [requestCardMove]);

  const finishCardDrag = useCallback((commit: boolean) => {
    const drag = nodeDragRef.current;
    if (!drag) return;
    const sameGraph = useStore.getState().resolved === drag.graph;
    commit = commit && sameGraph && graphIsInteractive(useStore.getState());
    // The last coalesced position is part of the gesture, so it is applied
    // before the gesture is read: a drag released inside the same frame as its
    // final move must commit where the pointer left it.
    if (commit) applyCardMove();
    cardPointRef.current = null;
    nodeDragRef.current = null;
    if (commit && drag.moved) commitNodeMoves(drag.before);
    else if (!commit && sameGraph && drag.moved) {
      setNodeOffsets(drag.before);
      movedRef.current = drag.viewportMovedBefore;
    }
    if (drag.host.hasPointerCapture(drag.pointerId)) drag.host.releasePointerCapture(drag.pointerId);
    setMovingNode(null);
    setBlockedNode(null);
    setDragging(false);
    if (commit) drag.onRelease?.(drag.dragged);
  }, [applyCardMove, commitNodeMoves, setDragging, setNodeOffsets, movedRef]);
  useEffect(() => { cancelDragRef.current = () => finishCardDrag(false); }, [finishCardDrag]);

  const resizePointRef = useRef<{ x: number; y: number } | null>(null);
  const applyResize = useCallback(() => {
    const drag = resizeRef.current;
    const point = resizePointRef.current;
    if (!drag || !point || !graphIsInteractive(useStore.getState()) || useStore.getState().resolved !== drag.graph) return;
    const scale = resizeScale(drag.fromScale, drag.canvas,
      { x: (point.x - drag.start.x) / tfRef.current.k, y: (point.y - drag.start.y) / tfRef.current.k }, drag.corner);
    const rect = drag.measure(scale);
    const state = useStore.getState();
    // The card takes the size asked for, and its neighbours make room for it.
    state.setCardGeometry(drag.id, scale, { dx: drag.beforeOffset.dx, dy: drag.beforeOffset.dy + rect.y - drag.placed.y }, false,
      { layout: drag.layout, from: drag.beforeOffsets });
    movedRef.current = true;
  }, [movedRef, tfRef]);
  const requestResize = useFrameThrottle(applyResize);
  const finishResize = useCallback((commit: boolean) => {
    const drag = resizeRef.current;
    if (!drag) return;
    commit = commit && graphIsInteractive(useStore.getState()) && useStore.getState().resolved === drag.graph;
    if (commit) applyResize();
    resizeRef.current = null;
    resizePointRef.current = null;
    const state = useStore.getState();
    if (commit) state.commitCardResize(drag.id, drag.beforeScale, drag.beforeOffsets);
    else if (state.resolved === drag.graph) {
      state.restoreCardGeometry(drag.id, drag.beforeScale, drag.beforeOffsets);
      movedRef.current = drag.viewportMovedBefore;
    }
    if (drag.host.hasPointerCapture(drag.pointerId)) drag.host.releasePointerCapture(drag.pointerId);
    setMovingNode(null); setBlockedNode(null); setDragging(false);
  }, [applyResize, setDragging, movedRef]);
  const resizeTarget = useCallback((id: string, corner: ResizeCorner): ResizeTarget | null => {
    const state = useStore.getState();
    const tensor = state.resolved?.tensors[id];
    const placed = sceneRef.current?.nodes.find((node) => node.kind === "tensor" && node.id === id);
    const layout = baseLayoutRef.current;
    if (!tensor || !placed || !layout || !graphIsInteractive(state) || state.resizingTensor !== id) return null;
    const key = nodeKey("tensor", id), cfg = state.viewCfgs[id], px = cardPxIn(layout.scale, id);
    if (!cardCanResize(tensor.resolved, cfg, px)) return null;
    const fromScale = cfg.scale ?? 1;
    const measure = (scale: number): Rect => {
      const size = tensorCardSize(tensor, px, { ...cfg, scale });
      return { ...size, x: placed.x, y: placed.y + (corner === "top" ? placed.h - size.h : 0) };
    };
    return {
      placed, fromScale, beforeScale: cfg.scale ?? 1, beforeOffset: state.nodeOffsets[key] ?? { dx: 0, dy: 0 },
      beforeOffsets: state.nodeOffsets, layout,
      canvas: canvasSize(tensor.resolved, { ...cfg, scale: fromScale }, px), measure,
    };
  }, [baseLayoutRef, sceneRef]);

  const startResize = useCallback((e: React.PointerEvent<HTMLElement>, id: string, corner: ResizeCorner) => {
    if (nodeDragRef.current || resizeRef.current) return;
    const target = isPrimaryPress(e) ? resizeTarget(id, corner) : null;
    if (!target) return;
    e.preventDefault(); e.stopPropagation();
    resizeRef.current = { ...target, id, graph: useStore.getState().resolved!, pointerId: e.pointerId,
      host: e.currentTarget, corner, start: { x: e.clientX, y: e.clientY }, viewportMovedBefore: movedRef.current };
    e.currentTarget.setPointerCapture(e.pointerId);
    setMovingNode(nodeKey("tensor", id)); setDragging(true);
  }, [resizeTarget, setDragging, movedRef]);

  const resizeByKey = useCallback((e: React.KeyboardEvent, id: string, corner: ResizeCorner) => {
    const delta = ARROW_DELTAS[e.key];
    // As in `nudgeNode`: a drag in progress owns the geometry.
    if (delta && useStore.getState().dragging) return e.preventDefault();
    const target = delta ? resizeTarget(id, corner) : null;
    if (!target) return;
    e.preventDefault(); e.stopPropagation();
    const { fromScale, beforeOffset, beforeOffsets, layout, measure, placed } = target;
    const step = e.shiftKey ? NUDGE_PX * NUDGE_FAST : NUDGE_PX;
    const scale = resizeScale(fromScale, target.canvas, { x: delta.x * step, y: delta.y * step }, corner);
    const state = useStore.getState();
    state.setCardGeometry(id, scale, { dx: beforeOffset.dx, dy: beforeOffset.dy + measure(scale).y - placed.y }, !e.repeat,
      { layout, from: beforeOffsets });
    movedRef.current = true;
  }, [resizeTarget, movedRef]);

  useEffect(() => {
    if (!interactive || resizeRef.current?.id !== resizingTensor) finishResize(false);
    if (!interactive && resizingTensor !== null) useStore.getState().setResizingTensor(null);
  }, [interactive, resizingTensor, finishResize]);
  useEffect(() => {
    if (resizingTensor === null) return;
    const outside = (event: PointerEvent) => {
      const target = event.target instanceof Element ? event.target : null;
      if (target?.closest("[role=menu]")) return;
      if (target?.closest("[data-tensor]")?.getAttribute("data-tensor") === resizingTensor) return;
      finishResize(false);
      useStore.getState().setResizingTensor(null);
    };
    document.addEventListener("pointerdown", outside, true);
    return () => document.removeEventListener("pointerdown", outside, true);
  }, [resizingTensor, finishResize]);
  useEffect(() => () => {
    finishResize(false);
    finishCardDrag(false);
  }, [finishResize, finishCardDrag]);

  useEffect(() => {
    if (nodeDragRef.current && nodeDragRef.current.graph !== resolved) finishCardDrag(false);
    if (resizeRef.current && resizeRef.current.graph !== resolved) finishResize(false);
  }, [resolved, finishCardDrag, finishResize]);

  useEffect(() => {
    if (!interactive) {
      finishCardDrag(false);
      useStore.getState().setPreviewBox(null);
    }
  }, [interactive, finishCardDrag]);

  /**
   * Move a node by keyboard, one press at a time.
   *
   * A pointer drag is the same motion sampled continuously: same set, same
   * collision sweep and frame check, same accepted-delta accounting. It differs
   * in what a gesture is - a press is complete on arrival, so each one records
   * its own undo step rather than one per press-to-release. `key` is a scene key
   * or `frame:<group key>`; the caller says what a move selects, since only it
   * knows whether the node is an operation, a fold or a group.
   *
   * An arrow pressed during a drag does nothing: the drag records its undo step
   * from where it began, and a step recorded in between would hold a position the
   * node only passed through.
   */
  const nudgeNode = useCallback((
    e: React.KeyboardEvent<HTMLElement>,
    key: string,
    target: MoveTarget = {}
  ) => {
    if (!graphIsInteractive(useStore.getState())) return;
    const step = ARROW_DELTAS[e.key];
    if (!step || e.ctrlKey || e.metaKey || e.altKey) return;
    if (activeCanvasTool(useStore.getState()) !== "arrange") return;
    if (useStore.getState().dragging) return e.preventDefault();
    const motion = motionFor(key, target.moving);
    if (!motion) return;
    e.preventDefault();
    e.stopPropagation();
    target.select?.();
    const reach = NUDGE_PX * (matchesShortcut(e, SHORTCUTS.moveNodeFast) ? NUDGE_FAST : 1);
    const accepted = constrainSetMotion(motion.nodes, motion.moving, { x: step.x * reach, y: step.y * reach }, motion.frames);
    if (accepted.x === 0 && accepted.y === 0) {
      setBlockedNode(key);
      return;
    }
    setBlockedNode(null);
    movedRef.current = true;
    placeSet(motion, accepted);
    commitNodeMoves(motion.before);
  }, [commitNodeMoves, placeSet, movedRef, motionFor]);

  /** Blocked is feedback on the last attempt, so it belongs to the element that
   * made it: leaving clears it rather than leaving a stale mark behind. */
  const clearBlocked = useCallback((key: string) => {
    setBlockedNode((current) => (current === key ? null : current));
  }, []);

  /** What follows a press that started a drag, the same for every node. The
   * node holds pointer capture, so these arrive on it wherever the pointer goes. */
  const ownsPointer = useCallback((e: React.PointerEvent<HTMLElement>) =>
    (resizeRef.current ?? nodeDragRef.current)?.pointerId === e.pointerId, []);
  const cancel = useCallback(() => {
    finishResize(false);
    finishCardDrag(false);
  }, [finishResize, finishCardDrag]);
  const commit = useCallback(() => {
    finishResize(true);
    finishCardDrag(true);
  }, [finishResize, finishCardDrag]);
  const dragFollow = useMemo(
    () => ({
      onPointerMove: (e: React.PointerEvent<HTMLElement>) => {
        if (!resizeRef.current) return moveCard(e);
        if (resizeRef.current.pointerId !== e.pointerId) return;
        e.preventDefault(); e.stopPropagation();
        resizePointRef.current = { x: e.clientX, y: e.clientY }; requestResize();
      },
      onPointerUp: (e: React.PointerEvent<HTMLElement>) => {
        if (!ownsPointer(e)) return;
        // Pointerup can carry a newer position than the last animation frame.
        const point = { x: e.clientX, y: e.clientY };
        if (resizeRef.current) resizePointRef.current = point;
        else cardPointRef.current = point;
        commit();
      },
      onPointerCancel: (e: React.PointerEvent<HTMLElement>) => { if (ownsPointer(e)) cancel(); },
      onLostPointerCapture: (e: React.PointerEvent<HTMLElement>) => { if (ownsPointer(e)) cancel(); },
    }),
    [moveCard, commit, cancel, ownsPointer, requestResize]
  );

  useEffect(() => {
    const cancel = (e: KeyboardEvent) => {
      if (e.key !== "Escape" || (!nodeDragRef.current && !resizeRef.current)) return;
      e.preventDefault();
      finishResize(false);
      finishCardDrag(false);
    };
    window.addEventListener("keydown", cancel);
    return () => window.removeEventListener("keydown", cancel);
  }, [finishCardDrag, finishResize]);

  return { movingNode, blockedNode, startNodeDrag, startResize, resizeByKey,
    nudgeNode, clearBlocked, dragFollow,
    isDraggingNode: () => nodeDragRef.current !== null,
    isResizing: () => resizeRef.current !== null };
}
