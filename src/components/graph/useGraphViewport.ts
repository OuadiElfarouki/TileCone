import React, { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState, type MutableRefObject } from "react";
import type { ResolvedGraph } from "../../core/graph";
import { useStore } from "../../state/store";
import { sameDrawing, type BaseGraphLayout, type GraphScene } from "../../view/graph/graph-scene";
import { frameBounds } from "../../view/graph/frames";
import {
  centredOn,
  fittedTransform,
  graphZoomBounds,
  heldOffset,
  isBackgroundClick,
  lowZoomBound,
  membersFrame,
  operandFrame,
  ZOOM_EPSILON,
  type Insets,
} from "../../view/graph/viewport";
import { graphIsInteractive } from "../../view/workspace";
import { useFrameThrottle } from "../hooks/useFrameThrottle";
import { FIT_GRAPH_EVENT } from "../hooks/useKeyboard";
import { isPrimaryPress } from "../pointer";

export type Transform = { x: number; y: number; k: number };
export const INITIAL_TRANSFORM: Transform = { x: 20, y: 20, k: 1 };

/** How much of the canvas the overlay bars cover, top and bottom, as laid out. */
function overlayInsets(canvas: HTMLElement): Insets {
  const bar = canvas.querySelector<HTMLElement>(".view-mode-bar");
  const hud = canvas.querySelector<HTMLElement>(".graph-hud");
  return {
    top: bar ? bar.offsetTop + bar.offsetHeight : 0,
    bottom: hud ? canvas.clientHeight - hud.offsetTop : 0,
  };
}

/** How long the viewport takes to slide to a focused node, in ms. Long enough
 * to show the direction travelled, short enough not to be waited on. */
const GLIDE_MS = 320;

/** Elements that own their pointer gesture instead of panning the viewport. */
const GRAPH_PAN_BLOCKERS =
  ".card-slot, .op-node, .group-frame-label, .zoom-controls, .layout-controls, .grid-controls, .view-mode-switch, .tool-switch, .shape-reading, .canvas-controls-slot";

/** @internal DOM-light hit-test seam for the graph interaction tests. */
export function canStartGraphPan(target: unknown): boolean {
  if (!target || typeof (target as { closest?: unknown }).closest !== "function") return true;
  return !(target as { closest: (selector: string) => unknown }).closest(GRAPH_PAN_BLOCKERS);
}

/**
 * The canvas viewport: its transform, and everything that moves it - fitting,
 * the wheel, the zoom buttons, panning, sliding to a focused node, and holding
 * still while a panel resizes.
 *
 * `tfRef` and `movedRef` belong to the caller because the node gestures, which
 * `isResizing` comes from, read them too.
 */
export function useGraphViewport({ resolved, baseLayout, layoutPending, scene, sceneRef, nodeById, tfRef, movedRef, keepViewRef, isResizing }: {
  resolved: ResolvedGraph | null;
  baseLayout: BaseGraphLayout | null;
  layoutPending: boolean;
  scene: GraphScene | null;
  sceneRef: MutableRefObject<GraphScene | null>;
  nodeById: ReadonlyMap<string, ResolvedGraph["nodes"][number]>;
  tfRef: MutableRefObject<Transform>;
  movedRef: MutableRefObject<boolean>;
  /** Set when the next fit is to be skipped (`usePlacementCarry`). */
  keepViewRef: MutableRefObject<boolean>;
  isResizing: () => boolean;
}) {
  const focusNode = useStore((s) => s.focusNode);
  const setFocusNode = useStore((s) => s.setFocusNode);
  const setSelectedOp = useStore((s) => s.setSelectedOp);
  const setSelectedGroup = useStore((s) => s.setSelectedGroup);
  const operationGroups = useStore((s) => s.operationGroups);
  const setDragging = useStore((s) => s.setDragging);
  const [tf, setTf] = useState<Transform>(INITIAL_TRANSFORM);
  const [viewport, setViewport] = useState({ width: 0, height: 0 });
  const [panning, setPanning] = useState(false);
  const containerRef = useRef<HTMLDivElement>(null);
  const panRef = useRef<{ x0: number; y0: number; tx: number; ty: number } | null>(null);
  const fitAfterResetRef = useRef(false);
  tfRef.current = tf;
  /** The canvas element exists only once there is a scene to draw. */
  const mounted = scene !== null;
  const zoomBounds = useMemo(
    () => graphZoomBounds(baseLayout?.nodes ?? []),
    [baseLayout]
  );

  /* A focused node is slid into view rather than jumped to, because a viewport
     that changes without showing the movement leaves the reader to work out
     what moved and which way. Any deliberate viewport gesture cancels it: the
     user's own pan or zoom always wins over an animation still in flight. */
  const glideRef = useRef<number | null>(null);
  const cancelGlide = useCallback(() => {
    if (glideRef.current !== null) cancelAnimationFrame(glideRef.current);
    glideRef.current = null;
  }, []);

  const glideTo = useCallback((target: { x: number; y: number; k?: number }) => {
    cancelGlide();
    const from = { ...tfRef.current };
    const to = { ...target, k: target.k ?? from.k };
    const still = Math.abs(to.x - from.x) < 0.5 && Math.abs(to.y - from.y) < 0.5 &&
      Math.abs(to.k - from.k) < ZOOM_EPSILON;
    // Honour a reduced-motion preference, and skip the machinery when the view
    // is already where it is going.
    if (still || window.matchMedia?.("(prefers-reduced-motion: reduce)")?.matches) {
      setTf(to);
      return;
    }
    const started = performance.now();
    const step = (now: number) => {
      const p = Math.min(1, (now - started) / GLIDE_MS);
      // Ease out: leaves quickly, arrives gently, so the end reads as settling
      // rather than stopping.
      const e = 1 - (1 - p) ** 3;
      setTf({
        x: from.x + (to.x - from.x) * e,
        y: from.y + (to.y - from.y) * e,
        k: from.k + (to.k - from.k) * e,
      });
      glideRef.current = p < 1 ? requestAnimationFrame(step) : null;
    };
    glideRef.current = requestAnimationFrame(step);
  }, [cancelGlide, tfRef]);

  useEffect(() => cancelGlide, [cancelGlide]);
  /* The low zoom clamp. `fittedTransform` deliberately ignores `zoomBounds.min`
     so an overview is never cropped, which means the fitted scale can sit below
     the manual legibility floor. Clamping against the current `k` let the user
     zoom in past the floor and then be unable to get back out, so the floor is
     derived from the scene instead: the fitted scale is recomputed here rather
     than remembered, because a viewport resize changes it while `movedRef` is
     true and a cached value would go stale. */
  const lowZoom = useCallback(() => {
    const el = containerRef.current;
    const current = sceneRef.current;
    if (!el || !current || el.clientWidth <= 0 || el.clientHeight <= 0)
      return zoomBounds.min;
    return lowZoomBound(
      current,
      { width: el.clientWidth, height: el.clientHeight },
      zoomBounds,
      overlayInsets(el)
    );
  }, [zoomBounds, sceneRef]);

  const fit = useCallback(() => {
    cancelGlide();
    // A size-only rebuild must carry against the final remapped layout first.
    if (useStore.getState().placementCarry) return;
    const el = containerRef.current;
    if (!el || el.clientWidth <= 0 || el.clientHeight <= 0) return;
    const current = sceneRef.current;
    if (!current) return;
    setTf(fittedTransform(
      current,
      { width: el.clientWidth, height: el.clientHeight },
      zoomBounds,
      overlayInsets(el)
    ));
    movedRef.current = false;
  }, [zoomBounds, cancelGlide, movedRef, sceneRef]);

  /* Folding or showing tensors arranges the graph again. An untouched overview is
     fitted to it below; a view the reader has set stays on what it was showing. */
  const arrangedRef = useRef<{ resolved: typeof resolved; layout: BaseGraphLayout; scene: GraphScene } | null>(null);
  useLayoutEffect(() => {
    if (!baseLayout || !scene || layoutPending) return;
    const previous = arrangedRef.current;
    arrangedRef.current = { resolved, layout: baseLayout, scene };
    const el = containerRef.current;
    if (!el || !movedRef.current || previous?.resolved !== resolved || sameDrawing(previous!.layout, baseLayout)) return;
    /* A group edit placed in place (`usePlacementCarry`) keeps every other node
       where it was, so the view has nothing to follow; this commit's scene is the
       generated placement that the one kept replaces before it is painted. */
    if (keepViewRef.current) return;
    const held = heldOffset(previous!.scene.nodes, scene.nodes, tfRef.current, { width: el.clientWidth, height: el.clientHeight });
    if (!held) return;
    cancelGlide();
    keepViewRef.current = true;
    setTf({ ...held, k: tfRef.current.k });
  }, [resolved, baseLayout, scene, layoutPending, movedRef, tfRef, keepViewRef, cancelGlide]);

  useEffect(() => {
    if (layoutPending) return;
    if (keepViewRef.current) {
      keepViewRef.current = false;
      return;
    }
    fit();
  }, [resolved, fit, layoutPending, keepViewRef]);

  /**
   * Hold the world still when the left panel opens, closes, or is dragged.
   *
   * The scene is translated from this container's top-left corner. On a wide
   * workspace the source changes its left edge; in the stacked layout it
   * changes its top edge. Measure that origin rather than assuming a panel's
   * stored width is a horizontal displacement.
   *
   * The correction has to happen in the same commit as the width change, which
   * is why it measures in a layout effect on a panel edit. A ResizeObserver
   * fires after layout and paint; React flushes the layout effect's correction
   * before paint. Viewport-size updates also refresh the origin after a window
   * resize, but only a changed panel signature compensates the camera.
   *
   * `movedRef` is untouched. Cancelling a shift is not a gesture, and a view
   * that was fitted is still showing everything afterwards.
   */
  const panelLayout = useStore((s) => `${s.panelCollapsed.left}:${s.panelW.left}:${s.panelCollapsed.right}:${s.panelW.right}`);
  const panelOriginRef = useRef<{ signature: string; left: number; top: number } | null>(null);
  useLayoutEffect(() => {
    const viewport = containerRef.current;
    if (!viewport) return;
    const { left, top } = viewport.getBoundingClientRect();
    const previous = panelOriginRef.current;
    panelOriginRef.current = { signature: panelLayout, left, top };
    if (!previous || previous.signature === panelLayout) return;
    const dx = left - previous.left;
    const dy = top - previous.top;
    if (dx !== 0 || dy !== 0) setTf((t) => ({ ...t, x: t.x - dx, y: t.y - dy }));
  }, [panelLayout, viewport.width, viewport.height]);

  /**
   * Keep an untouched overview an overview when the room available changes.
   *
   * A window resize genuinely changes what "show me all of it" means, so a view
   * nobody has moved re-fits. A panel does not: how much room the reader wants
   * *beside* the graph is not a question answered by moving the graph, and the
   * left panel's own displacement is already cancelled above. The observer is
   * used rather than a window listener because it fires when layout has settled
   * and covers the container reaching a usable size on first paint.
   */
  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const measure = () => setViewport((current) =>
      current.width === el.clientWidth && current.height === el.clientHeight
        ? current : { width: el.clientWidth, height: el.clientHeight });
    measure();
    if (typeof ResizeObserver === "undefined") return;
    const panelSignature = () => {
      const { panelW, panelCollapsed } = useStore.getState();
      return `${panelCollapsed.left}:${panelW.left}:${panelCollapsed.right}:${panelW.right}`;
    };
    let lastPanels = panelSignature();
    const ro = new ResizeObserver(() => {
      measure();
      const panels = panelSignature();
      const panelDriven = panels !== lastPanels;
      lastPanels = panels;
      if (!panelDriven && !movedRef.current) fit();
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, [fit, resolved, mounted, movedRef]);

  useEffect(() => {
    const onFit = () => fit();
    window.addEventListener(FIT_GRAPH_EVENT, onFit);
    return () => window.removeEventListener(FIT_GRAPH_EVENT, onFit);
  }, [fit]);

  useEffect(() => {
    if (!fitAfterResetRef.current) return;
    fitAfterResetRef.current = false;
    fit();
  }, [scene, fit]);

  useEffect(() => {
    // A tile just drawn on a folded tensor is about to bring its card back.
    if (!focusNode || layoutPending) return;
    const el = containerRef.current;
    /* A group is framed whole: collapsed, its node; expanded, every member and the
       cards they read and write, so neither state frames just its first member. */
    if (focusNode.kind === "group") {
      const group = operationGroups.find((candidate) => candidate.nodeIds[0] === focusNode.id);
      const members = (group?.nodeIds ?? [focusNode.id]).flatMap((id) => nodeById.get(id) ?? []);
      const around = sceneRef.current ? membersFrame(sceneRef.current, members) : null;
      /* An unfolded group drawn in a frame takes in that frame, label included, as
         well as the cards its members read and write outside it. */
      const placed = sceneRef.current?.frames.find((candidate) => candidate.key === focusNode.id);
      const bounds = placed && frameBounds(placed.rect);
      const frame = around && bounds ? (() => {
        const left = Math.min(around.left, bounds.x), top = Math.min(around.top, bounds.y);
        return {
          left, top,
          width: Math.max(around.left + around.width, bounds.x + bounds.w) - left,
          height: Math.max(around.top + around.height, bounds.y + bounds.h) - top,
        };
      })() : around;
      if (!frame || !el) return;
      glideTo(fittedTransform(frame, { width: el.clientWidth, height: el.clientHeight }, zoomBounds, overlayInsets(el)));
      movedRef.current = true;
      setFocusNode(null);
      return;
    }
    /* A member of a collapsed group, or a tensor the group hides, is framed by the
       group's node: the group stays a black box, so it is never expanded to show it. */
    const groupNode = baseLayout?.nodes.find((node) => {
      if (node.group === undefined) return false;
      const members = node.calls ?? [node.group];
      return focusNode.kind === "op" ? members.includes(focusNode.id) : !!node.hidden?.includes(focusNode.id);
    });
    // A tensor or operation without a node of its own is inside a folded one.
    const id = groupNode ? groupNode.id : focusNode.kind === "tensor" && baseLayout?.folded.includes(focusNode.id)
      ? resolved?.consumers[focusNode.id]?.[0]?.nodeId : focusNode.id;
    const kind = id === focusNode.id ? focusNode.kind : "op";
    const target = sceneRef.current?.nodes.find((node) =>
      (node.kind === "tensor") === (kind === "tensor") && (node.id === id || !!node.calls?.includes(id ?? "")));
    if (target && el) {
      const viewportSize = { width: el.clientWidth, height: el.clientHeight };
      const calls = focusNode.kind === "op" && focusNode.frame === "operands"
        ? (target.calls ?? [target.id]).flatMap((call) => nodeById.get(call) ?? [])
        : [];
      const frame = calls.length && sceneRef.current ? operandFrame(sceneRef.current, {
        id: target.id, inputs: calls.flatMap((call) => call.inputs), outputs: calls.flatMap((call) => call.outputs),
      }) : null;
      glideTo(frame
        ? fittedTransform(frame, viewportSize, zoomBounds, overlayInsets(el))
        : centredOn(target, viewportSize, tfRef.current.k));
      // Centring is a deliberate viewport position like a pan or a zoom. Left
      // unmarked, the ResizeObserver still considered the view fitted and the
      // next panel collapse or window resize re-fitted away from the node the
      // user asked to see.
      movedRef.current = true;
      // Consumed, so asking for the same node again centres it again after a
      // pan has moved it off screen. Cleared only on success: a request that
      // arrives before the scene has the node stays pending.
      setFocusNode(null);
    }
  }, [focusNode, setFocusNode, glideTo, nodeById, operationGroups, resolved, baseLayout, layoutPending, zoomBounds, movedRef, sceneRef, tfRef]);

  const onWheel = (e: WheelEvent) => {
    // Popover fields and their scrollable lists own the wheel, including at
    // the end of a list. Reaching its edge must not suddenly zoom the graph.
    // Ctrl+wheel and a pinch scroll nothing, and left alone would zoom the page.
    if (e.target instanceof Element && e.target.closest(".grid-popover-panel")) {
      if (e.ctrlKey) e.preventDefault();
      return;
    }
    e.preventDefault();
    if (isResizing()) return;
    cancelGlide();
    const el = containerRef.current!;
    const rect = el.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;
    movedRef.current = true;
    setTf((t) => {
      const k = Math.min(zoomBounds.max, Math.max(lowZoom(), t.k * Math.exp(-e.deltaY * 0.0012)));
      const scale = k / t.k;
      return { k, x: mx - (mx - t.x) * scale, y: my - (my - t.y) * scale };
    });
  };
  /* Attached natively: React's root wheel listener is passive, so a handler
     given as a prop cannot stop Ctrl+wheel or a trackpad pinch from zooming the
     page along with the graph. The listener reads the latest handler. */
  const onWheelRef = useRef(onWheel);
  onWheelRef.current = onWheel;
  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const listener = (e: WheelEvent) => onWheelRef.current(e);
    el.addEventListener("wheel", listener, { passive: false });
    return () => el.removeEventListener("wheel", listener);
  }, [resolved, mounted]);

  const zoomBy = (factor: number) => {
    cancelGlide();
    const el = containerRef.current;
    if (!el) return;
    movedRef.current = true;
    const mx = el.clientWidth / 2;
    const my = el.clientHeight / 2;
    setTf((t) => {
      const k = Math.min(zoomBounds.max, Math.max(lowZoom(), t.k * factor));
      const scale = k / t.k;
      return { k, x: mx - (mx - t.x) * scale, y: my - (my - t.y) * scale };
    });
  };

  const onPointerDown = (e: React.PointerEvent) => {
    if (!isPrimaryPress(e) || !canStartGraphPan(e.target)) return;
    cancelGlide();
    e.preventDefault();
    (e.currentTarget as HTMLElement).setPointerCapture(e.pointerId);
    panRef.current = { x0: e.clientX, y0: e.clientY, tx: tf.x, ty: tf.y };
    setPanning(true);
    setDragging(true); // so the drag guard suppresses text selection
  };
  /* Pan, card drag and the hover preview all arrive at pointer rate and are
     all read at frame rate. The position is kept in a ref and applied once per
     frame: an intermediate transform is overwritten before it reaches a pixel,
     so computing it only spends the frame the next one needs. The applied
     position is absolute rather than incremental, which is what makes a
     coalesced move identical to the moves it replaced. */
  const panPointRef = useRef<{ x: number; y: number } | null>(null);
  const applyPan = useCallback(() => {
    const p = panRef.current;
    const point = panPointRef.current;
    if (!p || !point) return;
    setTf((t) => ({ ...t, x: p.tx + point.x - p.x0, y: p.ty + point.y - p.y0 }));
  }, []);
  const requestPan = useFrameThrottle(applyPan);

  const onPointerMove = (e: React.PointerEvent) => {
    if (!panRef.current) return;
    movedRef.current = true;
    panPointRef.current = { x: e.clientX, y: e.clientY };
    requestPan();
  };
  /* `release` is the pointer-up that ended the gesture, absent when it was
     cancelled. A release that travelled no further than a click was one, and a
     click on empty canvas lets the selected operation or group and the marks
     go; a pan or a zoom keeps them, since moving the view is not choosing
     anything else. */
  const endPan = (release?: { clientX: number; clientY: number }) => {
    const p = panRef.current;
    if (!p) return;
    // Apply the last coalesced position before the gesture's state is cleared,
    // or a pending frame would find nothing to apply and drop the final move.
    applyPan();
    if (graphIsInteractive(useStore.getState()) && release && isBackgroundClick(p, release)) {
      if (useStore.getState().selectedOp !== null) setSelectedOp(null);
      if (useStore.getState().selectedGroup !== null) setSelectedGroup(null);
      // Clicking away lets go of the marks too, as in other tools, with the anchor and
      // seed of the probe it dismissed; Escape drops the marks alone.
      useStore.getState().clearOperationMarks(true);
      useStore.getState().releaseEditBox();
    }
    panRef.current = null;
    panPointRef.current = null;
    setPanning(false);
    setDragging(false);
  };

  /** Fit once the layout change being made has produced its scene. */
  const refitAfterLayout = useCallback(() => {
    fitAfterResetRef.current = true;
    movedRef.current = false;
  }, [movedRef]);

  return {
    containerRef, tf, viewport, panning, fit, zoomBy, refitAfterLayout,
    /** Whether the view rests at the lowest scale a zoom reaches. */
    atFloor: () => Math.abs(tf.k - lowZoom()) < ZOOM_EPSILON,
    panHandlers: {
      onPointerDown,
      onPointerMove,
      onPointerUp: endPan,
      onPointerCancel: () => endPan(),
      onLostPointerCapture: () => endPan(),
    },
  };
}
