import type { ResolvedGraph } from "../../core/graph";
import { foldsWithinGroups, groupHiddenTensors } from "../graph/collapse";
import { foldTargets } from "../graph/folds";
import { cardCanResize, type CardShapeView } from "./card-size";
import { planeOf } from "./seeds";
import { cardPx, graphScale } from "./tiling";

/**
 * Px per element of the cards in one drawing: the scale they share, and that of the
 * weights drawn smaller, by tensor id. What a reader resizes by hand comes on top.
 */
export type DrawingScale = { px: number; small: Readonly<Record<string, number>> };

/** The longer side of a weight that only folded groups read. */
export const SMALL_WEIGHT_PX = 90;

/** Px per element of one tensor's card. A tensor may be named `toString`, so only own keys count. */
export const cardPxIn = (scale: DrawingScale, tensorId: string): number =>
  Object.prototype.hasOwnProperty.call(scale.small, tensorId) ? scale.small[tensorId] : scale.px;

/**
 * The scale while `folded` tensors and the inside of `foldedGroups` are hidden.
 *
 * Only the cards that are drawn set the shared scale: a hidden tensor would otherwise
 * enlarge every card to keep its own short axis visible, or shrink them all to fit its
 * own length. It never exceeds `graphPx`, the scale of the whole graph.
 *
 * A weight that only folded groups read is drawn small. The shared scale lets a reader
 * compare it with the tensor it multiplies, and that product is hidden, while at full
 * size a long weight sets the height of the row it is in.
 */
export function drawingScale(
  graph: ResolvedGraph, graphPx: number, folded: readonly string[], foldedGroups: readonly { nodeIds: readonly string[] }[]
): DrawingScale {
  if (!folded.length && !foldedGroups.length) return { px: graphPx, small: {} };
  const targets = foldTargets(graph), inside = new Set(foldedGroups.flatMap((group) => group.nodeIds));
  const hidden = new Set([...folded, ...foldedGroups.flatMap((group) => groupHiddenTensors(graph, group.nodeIds, targets))]);
  const drawn = Object.values(graph.tensors).filter((tensor) => !hidden.has(tensor.id));
  const weights = new Set(drawn.filter((tensor) => {
    const readers = graph.consumers[tensor.id] ?? [];
    return tensor.role === "weight" && !tensor.producer && readers.length > 0 && readers.every((use) => inside.has(use.nodeId));
  }));
  const shared = drawn.filter((tensor) => !weights.has(tensor));
  const px = shared.length ? Math.min(graphPx, graphScale(shared.map(planeOf))) : graphPx;
  return { px, small: Object.fromEntries([...weights].map((tensor) => {
    const { rows, cols } = planeOf(tensor), { w, h } = cardPx(rows, cols, px);
    return [tensor.id, px * Math.min(1, SMALL_WEIGHT_PX / Math.max(w, h))];
  })) };
}

type Arranged = {
  resolved: ResolvedGraph; graphPx: number; arrangement: { folded: readonly string[] } | null;
  operationGroups: readonly { nodeIds: readonly string[]; collapsed: boolean }[];
};

/** The scale of the arrangement a workspace asks for. A folded tensor that is shown for as
 * long as it is needed does not count, so that a selection or a plan resizes no card. */
export const arrangedScale = ({ resolved, graphPx, arrangement, operationGroups }: Arranged): DrawingScale =>
  drawingScale(resolved, graphPx, foldsWithinGroups(resolved, arrangement?.folded ?? [], operationGroups),
    operationGroups.filter((group) => group.collapsed));

/** Whether resizing the card of `tensorId`, viewed as `cfg`, would change anything. */
export const cardResizable = (
  { resolved, ...state }: Omit<Arranged, "resolved"> & { resolved: ResolvedGraph | null }, tensorId: string, cfg: CardShapeView
): boolean => !!resolved &&
  cardCanResize(resolved.tensors[tensorId].resolved, cfg, cardPxIn(arrangedScale({ ...state, resolved }), tensorId));
