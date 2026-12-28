import { useCallback, useEffect, useMemo, useRef, useState, type CSSProperties } from "react";
import type { Rect } from "../../view/graph/graph-geometry";
import { nodeKey, type BaseGraphLayout } from "../../view/graph/graph-scene";
import type { NodeOffsets } from "../../view/graph/node-layout";
import {
  ARRANGE_MS, arrangeFrame, arrangeMoves, easeOut, foldGhost, type ArrangeMotion,
} from "../../view/graph/arrange-tween";

type Sizes = Readonly<Record<string, Pick<Rect, "w" | "h"> & { port?: Rect }>>;

/**
 * Shows a group edit placed in place moving to its new placement over
 * `ARRANGE_MS`. Display only: the store holds the final offsets from the first
 * frame, and `offsets` are what the scene is built from meanwhile, so the
 * connectors and frames follow the nodes. A press on the canvas ends the run at
 * the final positions (`finish`), so gestures never act on a moving picture.
 */
export function useArrangeTween(baseLayout: BaseGraphLayout | null, final: Readonly<NodeOffsets>, sizes: Sizes) {
  const [run, setRun] = useState<{ motion: ArrangeMotion; layout: BaseGraphLayout; e: number } | null>(null);
  const frameRef = useRef<number | null>(null);
  const cancel = () => {
    if (frameRef.current !== null) cancelAnimationFrame(frameRef.current);
    frameRef.current = null;
  };
  useEffect(() => cancel, []);

  /* Called while the placement is installed, before the browser paints, so the
     first frame drawn is the picture before the edit. */
  const start = useCallback((motion: ArrangeMotion, layout: BaseGraphLayout) => {
    cancel();
    if (window.matchMedia?.("(prefers-reduced-motion: reduce)")?.matches) {
      setRun(null);
      return;
    }
    const started = performance.now();
    setRun({ motion, layout, e: 0 });
    const step = (now: number) => {
      const progress = (now - started) / ARRANGE_MS;
      if (progress >= 1) {
        frameRef.current = null;
        setRun(null);
        return;
      }
      setRun({ motion, layout, e: easeOut(progress) });
      frameRef.current = requestAnimationFrame(step);
    };
    frameRef.current = requestAnimationFrame(step);
  }, []);

  const finish = useCallback(() => {
    if (frameRef.current === null) return;
    cancel();
    setRun(null);
  }, []);

  // The layout with the sizes drawn, as `buildGraphScene` sizes it.
  const nodes = useMemo(() => (baseLayout?.nodes ?? []).map((node) => {
    const size = sizes[nodeKey(node.kind, node.id)];
    return size ? { ...node, ...size } : node;
  }), [baseLayout, sizes]);

  /* A run belongs to the layout it was placed on: another layout arriving
     meanwhile is drawn as placed. A run in which nothing would move is skipped. */
  const live = run !== null && run.layout === baseLayout && arrangeMoves(nodes, final, run.motion) ? run : null;
  const frame = useMemo(() => live ? arrangeFrame(nodes, final, live.motion, live.e) : null,
    [live, nodes, final]);
  const ghost = useMemo(() => {
    if (!live?.motion.ghost) return null;
    const node = nodes.find((candidate) => nodeKey(candidate.kind, candidate.id) === live.motion.ghost!.to);
    if (!node) return null;
    const offset = final[live.motion.ghost.to];
    const to = { x: node.x + (offset?.dx ?? 0), y: node.y + (offset?.dy ?? 0), w: node.w, h: node.h };
    return { key: live.motion.ghost.to, ...foldGhost(live.motion.ghost.from, to, live.e) };
  }, [live, nodes, final]);

  /** The style a node takes during a run: a node coming out of a folded group
   * fades in, a group's node folding out of its frame scales down to its size. */
  const nodeStyle = useCallback((key: string): CSSProperties | undefined => {
    if (!live) return undefined;
    if (ghost?.key === key) return { transform: `scale(${ghost.scale.x}, ${ghost.scale.y})` };
    return frame?.appearing.has(key) ? { opacity: live.e } : undefined;
  }, [live, frame, ghost]);

  return { offsets: frame?.offsets ?? null, ghost, nodeStyle, start, finish };
}
