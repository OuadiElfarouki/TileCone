import React, { useCallback, useEffect, useMemo, useRef, useState, type RefObject } from "react";
import type { ResolvedTensor } from "../../core/graph";
import type { TilePlan } from "../../core/plan/plan";
import { Box, formatBoxIndices, fromBox, iv } from "../../core/region";
import { useStore } from "../../state/store";
import { lensReading, lensReadingText } from "../../view/reuse-lens";
import {
  CellDrag,
  dragAt,
  dragSpansTiles,
  planElementFromCell,
  planGesture,
  samePanel,
  selectionBoxFromDrag,
} from "../../view/tensor/gesture";
import { CardCell, elementFromEvent, type GridGeom } from "../../view/tensor/grid";
import type { ViewCfg } from "../../view/tensor/tensor-view";
import { seedTile } from "../../view/tensor/tile-spec";
import { graphIsInteractive } from "../../view/workspace";
import { useFrameThrottle } from "../hooks/useFrameThrottle";
import { isPrimaryPress } from "../pointer";
import type { useLensPaint } from "./useLensPaint";

/**
 * The pointer on a card's canvas: drawing and cutting tiles, dividing and
 * inspecting tasks in the Plan view, the hover readout and the preview cone.
 */
export function useCardGesture({ tensor, cfg, geom, canvasRef, interactive, planView, plan, lens, following, display }: {
  tensor: ResolvedTensor;
  cfg: ViewCfg;
  geom: GridGeom;
  canvasRef: RefObject<HTMLCanvasElement>;
  interactive: boolean;
  planView: boolean;
  plan: TilePlan | null;
  lens: ReturnType<typeof useLensPaint>;
  /** The tile the canvas grid gives each axis. */
  display: readonly number[];
  /** A replay chooses the slice in `cfg`, and would turn it under a press. */
  following: boolean;
}) {
  const shape = tensor.resolved;
  const setSelection = useStore((s) => s.setSelection);
  const setPreviewBox = useStore((s) => s.setPreviewBox);
  const snapToGrid = useStore((s) => s.snapToGrid);
  const setDragging = useStore((s) => s.setDragging);
  const planTaskAt = useStore((s) => s.planTaskAt);
  const setPlanTileAt = useStore((s) => s.setPlanTileAt);

  const previewKeyRef = useRef<string | null>(null);
  const [drag, setDrag] = useState<CellDrag | null>(null);
  const [hover, setHover] = useState<string | null>(null);
  /** The element under the pointer: the Plan view outlines the tile a click takes. */
  const [hoverCell, setHoverCell] = useState<CardCell | null>(null);

  /** The extents a click would divide this tensor at while it is untiled. */
  const planProposal = useMemo(
    () => seedTile(shape, cfg, display),
    [shape, cfg, display]
  );

  const commitPlan = (d: CellDrag) => {
    if (!tensor.producer) return;
    const gesture = planGesture(shape, cfg, geom, d, !!plan?.families.has(tensor.id));
    if (gesture.kind === "inspect") planTaskAt(tensor.id, gesture.element);
    else setPlanTileAt(tensor.id, gesture.tile, gesture.element);
  };

  /** The tile the pointer is over, or the band being dragged, in the Plan view. */
  const planPointer = useMemo(() => {
    if (!planView || !tensor.producer) return null;
    const tiled = !!plan?.families.get(tensor.id);
    // The tile as it will commit. A tensor that already has a tiling cannot be
    // redrawn, so a drag over one previews the task it will inspect, not a band.
    if (drag && !tiled && dragSpansTiles(cfg, geom, drag))
      return fromBox(selectionBoxFromDrag(shape, cfg, geom, drag, true));
    const cell = drag ? { row: drag.r0, col: drag.c0, panel: drag.p0 } : hoverCell;
    if (!cell) return null;
    const extents = plan?.families.get(tensor.id)?.tile ?? planProposal;
    const element = planElementFromCell(shape, cfg, geom, cell);
    return fromBox(
      element.map((index, axis) => {
        const lo = Math.floor(index / extents[axis]) * extents[axis];
        return iv(lo, Math.min(lo + extents[axis], shape[axis]));
      })
    );
  }, [planView, tensor.producer, tensor.id, drag, hoverCell, plan, planProposal, shape, cfg, geom]);

  useEffect(() => {
    if (!drag) return;
    setDragging(true);
    const onKey = (e: KeyboardEvent) => {
      if (e.key !== "Escape") return;
      e.preventDefault();
      setDrag(null); // abandon the rubber-band; the selection is left untouched
      setDragging(false);
    };
    window.addEventListener("keydown", onKey);
    return () => {
      window.removeEventListener("keydown", onKey);
      setDragging(false);
    };
  }, [drag, setDragging]);

  /** Drag rectangle in tile-cell coordinates -> element-space box. */
  const dragToBox = useCallback(
    // The drag is tracked in elements; snapping is a presentation choice applied
    // at the end, so turning it off costs no precision that was ever available.
    (d: CellDrag): Box => selectionBoxFromDrag(shape, cfg, geom, d, snapToGrid),
    [shape, cfg, geom, snapToGrid]
  );

  /** Direct drawing adds by default; Alt turns the gesture into subtraction. */
  function composeOf(e: React.MouseEvent): "union" | "subtract" | undefined {
    if (e.altKey) return "subtract";
    if (e.shiftKey) return "union";
    return undefined;
  }

  function commit(box: Box, e: React.MouseEvent) {
    setSelection(tensor.id, fromBox(box), composeOf(e));
  }

  /* The preview runs a full dependency query, and pointer events outrun frames
     by an order of magnitude on a high-polling-rate mouse. Only the last
     position in a frame can be seen, so only that one is computed.
     Every preview update goes through this, clears included: a clear that
     bypassed it would be overtaken by a move still pending for the frame. */
  const requestPreview = useFrameThrottle((...args: Parameters<typeof setPreviewBox>) => {
    if (args[0] === null || graphIsInteractive(useStore.getState())) setPreviewBox(...args);
  });

  useEffect(() => {
    if (!interactive) {
      setDrag(null);
      setHover(null);
      setHoverCell(null);
      previewKeyRef.current = null;
    }
  }, [interactive]);

  useEffect(() => {
    setHover(null);
    if (previewKeyRef.current !== null) {
      previewKeyRef.current = null;
      requestPreview(null);
    }
  }, [cfg, requestPreview]);

  /**
   * The Plan view takes a click as "inspect the task here". The element is
   * resolved as an unsnapped one-element selection, so the task named is the
   * one under the pointer even when the plan lattice differs from the display
   * lattice. An untiled produced tensor is tiled first, at the displayed tile
   * on the visible axes and one element on the others: one task per hidden-axis
   * index, as a kernel grid usually assigns batch and head.
   */
  const onPointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (!graphIsInteractive(useStore.getState())) return;
    if (!isPrimaryPress(e)) return;
    const cell = elementFromEvent(e, canvasRef.current!, geom);
    if (!cell) return;
    e.preventDefault();
    if (planView && !tensor.producer) return; // a graph input has no tasks to divide
    // The press takes the slice on screen as the reader's own. Otherwise the
    // replay could turn the card before the release, which would then inspect
    // a task of another slice, or the card would leave the task it inspected.
    if (following) useStore.getState().setViewCfg(tensor.id, { sliders: cfg.sliders });
    (e.target as HTMLElement).setPointerCapture(e.pointerId);
    if (previewKeyRef.current !== null) requestPreview(null);
    previewKeyRef.current = null;
    setDrag(dragAt(cell));
  };

  const onPointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (!graphIsInteractive(useStore.getState())) return;
    const cell = elementFromEvent(e, canvasRef.current!, geom);
    // Only a change of cell changes anything drawn. Pointer events outrun the
    // cells they land in by an order of magnitude on a large card, and a fresh
    // object for the same cell repainted the canvas for a picture identical to
    // the one already on it.
    if (drag && cell && (cell.row !== drag.r1 || cell.col !== drag.c1 || !samePanel(cell.panel, drag.p1)))
      setDrag({ ...drag, r1: cell.row, c1: cell.col, p1: cell.panel });
    if (cell) {
      setHoverCell((current) =>
        current && current.row === cell.row && current.col === cell.col && samePanel(current.panel, cell.panel)
          ? current
          : cell
      );
      // The Plan tooltip is derived from the current outline below, so a
      // release or a retile updates it even with the pointer stationary.
      if (planView && tensor.producer && !lens) return;
      // A hover is the click that has not happened yet. Both the readout and the
      // preview cone are therefore built from the box that click would commit,
      // by the same function the commit uses, so neither can drift from it.
      const box = dragToBox(dragAt(cell));
      const key = formatBoxIndices(box);
      if (lens) {
        // Under the lens the reading is the element's count, so the position
        // is the element's too, not the tile a click would take.
        const element = selectionBoxFromDrag(shape, cfg, geom, dragAt(cell), false);
        setHover(`(${formatBoxIndices(element)}) · ${
          lens.complete ? lensReadingText(lensReading(lens, element)) : "counts too fine to draw"
        }`);
      } else setHover(`(${key})`);
      if (planView) return; // the Plan view has no cone preview
      if (!drag && previewKeyRef.current !== key) {
        previewKeyRef.current = key;
        requestPreview(tensor.id, box, cfg);
      }
    } else {
      setHoverCell(null);
      setHover(null);
      if (previewKeyRef.current !== null) requestPreview(null);
      previewKeyRef.current = null;
    }
  };

  const onPointerUp = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (!drag) return;
    setDrag(null);
    if (!graphIsInteractive(useStore.getState())) return;
    if (planView) return commitPlan(drag);
    commit(dragToBox(drag), e);
  };

  const cancelPointerDrag = () => {
    if (!drag) return;
    setDrag(null);
    setDragging(false);
  };

  const onLeave = () => {
    setHover(null);
    setHoverCell(null);
    if (previewKeyRef.current !== null) requestPreview(null);
    previewKeyRef.current = null;
  };

  const planBox = planPointer?.boxes[0];
  const tooltip = planView && tensor.producer && !lens
    ? (planBox ? `(${formatBoxIndices(planBox)})` : null)
    : hover;

  return {
    drag, hover: tooltip, hoverCell, dragToBox, planPointer, planProposal,
    handlers: {
      onPointerDown,
      onPointerMove,
      onPointerUp,
      onPointerCancel: cancelPointerDrag,
      onLostPointerCapture: cancelPointerDrag,
      onPointerLeave: onLeave,
    },
  };
}
