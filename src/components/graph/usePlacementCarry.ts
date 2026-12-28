import { useLayoutEffect, useRef, type MutableRefObject } from "react";
import type { ResolvedGraph } from "../../core/graph";
import { useStore } from "../../state/store";
import { carriedOffsets } from "../../view/graph/carry-placement";
import type { Rect } from "../../view/graph/graph-geometry";
import { nodeKey, sameDrawing, type BaseGraphLayout, type GraphScene } from "../../view/graph/graph-scene";

/**
 * Keeps every node where it was drawn when a new layout replaces the one on
 * screen without the reader having asked for a new arrangement. Returns the
 * flag that tells the viewport to skip the fit following such a layout.
 */
export function usePlacementCarry({ resolved, baseLayout, layoutPending, scene, movedRef }: {
  resolved: ResolvedGraph | null;
  baseLayout: BaseGraphLayout | null;
  layoutPending: boolean;
  scene: GraphScene | null;
  movedRef: MutableRefObject<boolean>;
}): MutableRefObject<boolean> {
  /* A run that changed only sizes keeps every node where it was on screen. The
     store flags it; the canvas, which owns placement, measures where each node
     was last drawn against the new generated layout and installs the offsets
     that hold it there, before the browser paints the generated one. The view
     is kept too, so the fit that follows a new graph is skipped once. */
  const placementCarry = useStore((s) => s.placementCarry);
  const carryPlacement = useStore((s) => s.carryPlacement);
  const drawnRef = useRef<Map<string, Rect>>(new Map());
  const keepViewRef = useRef(false);
  useLayoutEffect(() => {
    if (!placementCarry || !baseLayout || layoutPending) return;
    keepViewRef.current = true;
    // A new layout recreates the ResizeObserver, whose initial notification
    // would otherwise re-fit an untouched viewport after the skipped fit.
    movedRef.current = true;
    carryPlacement(carriedOffsets(drawnRef.current, baseLayout.nodes));
  }, [placementCarry, baseLayout, layoutPending, carryPlacement, movedRef]);
  /* A new layout of the same graph is a card's footprint changing - a swapped
     plane, a slice or unfold, a tile-position control. Placement reruns, and
     offsets measured against the old layout would put the cards somewhere the
     reader never left them, a grown card on top of its neighbour. Carry the
     drawn placement across instead, as a size-only run does: every card stays
     where it was drawn, and one that grew is nudged clear.
     Folding or showing tensors, or collapsing or expanding a group, is different: the cards that come back need room
     between the others, so the new placement stands and the offsets apply to it
     untouched. Folding again then gives back exactly the picture before. */
  const layoutSourceRef = useRef<{ resolved: typeof resolved; layout: typeof baseLayout } | null>(null);
  useLayoutEffect(() => {
    if (!baseLayout || layoutPending || !resolved) return;
    const previous = layoutSourceRef.current;
    layoutSourceRef.current = { resolved, layout: baseLayout };
    if (placementCarry || !previous || previous.resolved !== resolved || previous.layout === baseLayout) return;
    if (previous.layout && !sameDrawing(previous.layout, baseLayout)) return;
    carryPlacement(carriedOffsets(drawnRef.current, baseLayout.nodes));
  }, [resolved, baseLayout, layoutPending, placementCarry, carryPlacement]);
  useLayoutEffect(() => {
    // Not while a carry is pending: this commit's scene is the generated layout
    // the carry is about to replace, and the previous one is what it reads.
    if (!scene || placementCarry) return;
    drawnRef.current = new Map(
      scene.nodes.map((node) => [nodeKey(node.kind, node.id), { x: node.x, y: node.y, w: node.w, h: node.h }])
    );
  }, [scene, placementCarry]);
  return keepViewRef;
}
