import React, { useCallback, useEffect, useRef, useState } from "react";
import { useStore } from "../../state/store";
import type { ResolvedGraph } from "../../core/graph";
import type { Rect } from "../../view/graph/graph-geometry";
import type { BaseGraphLayout, GraphScene } from "../../view/graph/graph-scene";
import { operationsTouched } from "../../view/graph/marking";
import { pressGesture } from "../../view/canvas-gestures";
import { CLICK_SLOP_PX } from "../../view/graph/viewport";
import { graphIsInteractive } from "../../view/workspace";
import { isPrimaryPress } from "../pointer";
import { useFrameThrottle } from "../hooks/useFrameThrottle";
import { canStartGraphPan } from "./useGraphViewport";

type PanHandlers = {
  onPointerDown: (e: React.PointerEvent) => void;
  onPointerMove: (e: React.PointerEvent) => void;
  onPointerUp: (e: React.PointerEvent) => void;
  onPointerCancel: (e: React.PointerEvent) => void;
  onLostPointerCapture: (e: React.PointerEvent) => void;
};

type Drawing = {
  pointerId: number;
  /** Where the press landed, in client and world px. */
  pressClient: { x: number; y: number };
  from: { x: number; y: number };
  to: { x: number; y: number };
  /** Ctrl/Cmd was held at the press: the rectangle's operations join the marks. */
  add: boolean;
  /** The layout and graph the rectangle was drawn over; another one cancels it. */
  base: BaseGraphLayout | null;
  graph: ResolvedGraph | null;
};

const spanned = ({ from, to }: Pick<Drawing, "from" | "to">): Rect => ({
  x: Math.min(from.x, to.x), y: Math.min(from.y, to.y), w: Math.abs(to.x - from.x), h: Math.abs(to.y - from.y),
});

/**
 * Shift-drag on empty canvas draws a rectangle; on release the operations whose
 * nodes it touches are marked, replacing the marks, or joining them with Ctrl/Cmd.
 * Escape cancels it, and so does a new layout or graph arriving while it is drawn,
 * since its nodes would then be other ones. A Shift press that never leaves the
 * click slop marks nothing.
 * Every other press on the background goes on to the pan it would have started.
 *
 * The rectangle is kept in world px, so it stays on the nodes it was drawn over.
 */
export function useMarkingRectangle({ containerRef, tfRef, sceneRef, baseLayoutRef, panHandlers }: {
  containerRef: React.RefObject<HTMLElement | null>;
  tfRef: React.MutableRefObject<{ x: number; y: number; k: number }>;
  sceneRef: React.MutableRefObject<GraphScene | null>;
  baseLayoutRef: React.MutableRefObject<BaseGraphLayout | null>;
  panHandlers: PanHandlers;
}): { markRect: Rect | null; handlers: PanHandlers } {
  const drawingRef = useRef<Drawing | null>(null);
  const [markRect, setMarkRect] = useState<Rect | null>(null);
  const setDragging = useStore((s) => s.setDragging);

  const toWorld = useCallback((e: { clientX: number; clientY: number }) => {
    const box = containerRef.current?.getBoundingClientRect();
    const t = tfRef.current;
    return { x: (e.clientX - (box?.left ?? 0) - t.x) / t.k, y: (e.clientY - (box?.top ?? 0) - t.y) / t.k };
  }, [containerRef, tfRef]);

  // The rectangle is redrawn once per frame, as a pan is applied.
  const redraw = useFrameThrottle(useCallback(() => {
    if (drawingRef.current) setMarkRect(spanned(drawingRef.current));
  }, []));

  const finish = useCallback((release?: { clientX: number; clientY: number }) => {
    const drawing = drawingRef.current;
    if (!drawing) return;
    drawingRef.current = null;
    setMarkRect(null);
    setDragging(false);
    if (!release || !graphIsInteractive(useStore.getState())) return;
    if (baseLayoutRef.current !== drawing.base || useStore.getState().resolved !== drawing.graph) return;
    if (Math.hypot(release.clientX - drawing.pressClient.x, release.clientY - drawing.pressClient.y) <= CLICK_SLOP_PX) return;
    const state = useStore.getState();
    const nodes = sceneRef.current?.nodes ?? [];
    const touched = operationsTouched(nodes, state.operationGroups, spanned({ ...drawing, to: toWorld(release) }));
    state.markOperations(touched, drawing.add);
    if (touched.length) state.arrangeNodes();
  }, [sceneRef, baseLayoutRef, setDragging, toWorld]);

  useEffect(() => {
    const cancel = (e: KeyboardEvent) => {
      if (e.key !== "Escape" || !drawingRef.current) return;
      // Ahead of the other Escape handlers, which would otherwise clear the marks too.
      e.preventDefault();
      e.stopImmediatePropagation();
      finish();
    };
    window.addEventListener("keydown", cancel, true);
    return () => window.removeEventListener("keydown", cancel, true);
  }, [finish]);

  const handlers: PanHandlers = {
    onPointerDown: (e) => {
      // A second pointer while drawing neither pans nor starts another rectangle.
      if (drawingRef.current) return;
      const state = useStore.getState();
      const groupable = (state.resolved?.topo.length ?? 0) >= 2;
      const gesture = pressGesture(state, "background", e);
      if (gesture.drag !== "rectangle" || !isPrimaryPress(e) || !canStartGraphPan(e.target) || !graphIsInteractive(state) || !groupable)
        return panHandlers.onPointerDown(e);
      e.preventDefault();
      (e.currentTarget as HTMLElement).setPointerCapture(e.pointerId);
      const at = toWorld(e);
      drawingRef.current = {
        pointerId: e.pointerId, pressClient: { x: e.clientX, y: e.clientY }, from: at, to: at, add: gesture.add,
        base: baseLayoutRef.current, graph: state.resolved,
      };
      setMarkRect(spanned(drawingRef.current));
      setDragging(true); // so the drag guard suppresses text selection
    },
    onPointerMove: (e) => {
      const drawing = drawingRef.current;
      if (!drawing) return panHandlers.onPointerMove(e);
      if (drawing.pointerId !== e.pointerId) return;
      if (baseLayoutRef.current !== drawing.base || useStore.getState().resolved !== drawing.graph) return finish();
      drawing.to = toWorld(e);
      redraw();
    },
    onPointerUp: (e) => {
      if (!drawingRef.current) return panHandlers.onPointerUp(e);
      if (drawingRef.current.pointerId === e.pointerId) finish(e);
    },
    onPointerCancel: (e) => {
      if (!drawingRef.current) return panHandlers.onPointerCancel(e);
      if (drawingRef.current.pointerId === e.pointerId) finish();
    },
    onLostPointerCapture: (e) => {
      if (!drawingRef.current) return panHandlers.onLostPointerCapture(e);
      if (drawingRef.current.pointerId === e.pointerId) finish();
    },
  };
  return { markRect, handlers };
}
