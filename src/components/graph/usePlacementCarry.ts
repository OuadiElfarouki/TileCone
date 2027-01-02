import { useLayoutEffect, useRef, type MutableRefObject } from "react";
import type { ResolvedGraph } from "../../core/graph";
import { useStore } from "../../state/store";
import type { ArrangeMotion } from "../../view/graph/arrange-tween";
import { carriedOffsets } from "../../view/graph/carry-placement";
import { carriedAroundFrames, placeGroupEdit } from "../../view/graph/disclosure-placement";
import type { Rect } from "../../view/graph/graph-geometry";
import { nodeKey, sameDrawing, type BaseGraphLayout, type GraphScene } from "../../view/graph/graph-scene";

type Sizes = Readonly<Record<string, Pick<Rect, "w" | "h">>>;

/** The layout's nodes at the sizes they are drawn at. */
const sizedNodes = (layout: BaseGraphLayout, sizes: Sizes) => layout.nodes.map((node) => {
  const size = sizes[nodeKey(node.kind, node.id)];
  return size ? { ...node, w: size.w, h: size.h } : node;
});

const carried = (drawn: ReadonlyMap<string, Rect>, layout: BaseGraphLayout, sizes: Sizes) => layout.frames?.length
  ? carriedAroundFrames(drawn, sizedNodes(layout, sizes), layout.frames)
  : carriedOffsets(drawn, layout.nodes);

/**
 * Keeps every node where it was drawn when a new layout replaces the one on
 * screen without the reader having asked for a new arrangement. Returns the
 * flag that tells the viewport to skip the fit following such a layout.
 */
export function usePlacementCarry({ resolved, baseLayout, layoutPending, scene, sizes, movedRef, onArrange }: {
  resolved: ResolvedGraph | null;
  baseLayout: BaseGraphLayout | null;
  layoutPending: boolean;
  /** The scene as placed, without any animation in progress. */
  scene: GraphScene | null;
  /** The sizes cards are drawn at, by scene key, as `buildGraphScene` takes them. */
  sizes: Sizes;
  movedRef: MutableRefObject<boolean>;
  /** Called when a group edit is placed in place, with what it moves from. */
  onArrange: (motion: ArrangeMotion, layout: BaseGraphLayout) => void;
}): MutableRefObject<boolean> {
  /* A run that changed only sizes keeps every node where it was on screen. The
     store flags it; the canvas, which owns placement, measures where each node
     was last drawn against the new generated layout and installs the offsets
     that hold it there, before the browser paints the generated one. The view
     is kept too, so the fit that follows a new graph is skipped once. */
  const placementCarry = useStore((s) => s.placementCarry);
  const carryPlacement = useStore((s) => s.carryPlacement);
  const drawnRef = useRef<Map<string, Rect>>(new Map());
  /** The frames drawn last, by group key: where a folded group's node goes. */
  const drawnFramesRef = useRef<Map<string, Rect>>(new Map());
  const keepViewRef = useRef(false);
  useLayoutEffect(() => {
    if (!placementCarry || !baseLayout || layoutPending) return;
    keepViewRef.current = true;
    // A new layout recreates the ResizeObserver, whose initial notification
    // would otherwise re-fit an untouched viewport after the skipped fit.
    movedRef.current = true;
    carryPlacement(carried(drawnRef.current, baseLayout, sizes));
  }, [placementCarry, baseLayout, layoutPending, carryPlacement, sizes, movedRef]);
  /* A new layout of the same graph is a card's footprint changing - a swapped
     plane, a slice or unfold, a tile-position control. Placement reruns, and
     offsets measured against the old layout would put the cards somewhere the
     reader never left them, a grown card on top of its neighbour. Carry the
     drawn placement across instead, as a size-only run does: every card stays
     where it was drawn, and one that grew is nudged clear.
     Folding or showing tensors is different: the cards that come back need room
     between the others, so the new placement stands and the offsets apply to it
     untouched. Folding again then gives back exactly the picture before.
     A group edit changes the drawing too, but only the group: it is placed in
     place (`placeGroupEdit`), every other node staying where it was drawn, and
     shown moving there. The view is kept, since nothing else moves. */
  const setGroupPlacement = useStore((s) => s.setGroupPlacement);
  const layoutSourceRef = useRef<{ resolved: typeof resolved; layout: typeof baseLayout } | null>(null);
  useLayoutEffect(() => {
    if (!baseLayout || layoutPending || !resolved) return;
    const previous = layoutSourceRef.current;
    layoutSourceRef.current = { resolved, layout: baseLayout };
    if (placementCarry || !previous || previous.layout === baseLayout) return;
    // Read rather than subscribed: the edit is recorded before its layout arrives.
    const edit = useStore.getState().groupPlacement;
    if (previous.resolved !== resolved) {
      if (edit) setGroupPlacement(null);
      return;
    }
    if (previous.layout && !sameDrawing(previous.layout, baseLayout)) {
      if (!edit) return;
      setGroupPlacement(null);
      const placed = placeGroupEdit(edit, resolved, drawnRef.current, drawnFramesRef.current,
        { ...baseLayout, nodes: sizedNodes(baseLayout, sizes) });
      if (!placed) return;
      keepViewRef.current = true;
      // As for a carry: the ResizeObserver a new layout recreates would re-fit.
      movedRef.current = true;
      carryPlacement(placed.offsets);
      onArrange(placed.motion, baseLayout);
      return;
    }
    carryPlacement(carried(drawnRef.current, baseLayout, sizes));
  }, [resolved, baseLayout, layoutPending, placementCarry, carryPlacement, setGroupPlacement, sizes, movedRef, onArrange]);
  useLayoutEffect(() => {
    // Not while a carry is pending: this commit's scene is the generated layout
    // the carry is about to replace, and the previous one is what it reads.
    if (!scene || placementCarry) return;
    drawnRef.current = new Map(
      scene.nodes.map((node) => [nodeKey(node.kind, node.id), { x: node.x, y: node.y, w: node.w, h: node.h }])
    );
    drawnFramesRef.current = new Map(scene.frames.map((frame) => [frame.key, frame.rect]));
  }, [scene, placementCarry]);
  return keepViewRef;
}
