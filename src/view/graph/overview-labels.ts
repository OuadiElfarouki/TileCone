import type { PlacedGraphNode } from "./graph-scene";
import type { Rect } from "./graph-geometry";

export const OVERVIEW_SCALE = 0.75;
/**
 * The lowest view scale overview labels are counter-scaled for. Below it a
 * label keeps the world size it had there and shrinks with the graph, so it
 * never grows past a fixed proportion of the nodes it names.
 */
export const LABEL_FLOOR_SCALE = 0.2;
/** Text smaller than this on screen is not drawn: it reads as a smudge. */
export const MIN_LEGIBLE_PX = 5;
/** Edge operand labels (`arg0`, `arg1`) are sized in the world, like the
 * connectors they annotate, and never counter-scaled. */
export const OPERAND_FONT_PX = 9;
const LINE_PX = 12;
const FONT_PX = 10;
/** Screen-px budget per character, generous enough to cover the widest glyphs
 * at the 10px counter-scaled size both label kinds render at. */
const CHAR_PX = 10;
const MAX_LABEL_PX = 180;
/** The same budget for a name and shape on two lines, close to their real width:
 * a budget as generous as `CHAR_PX` would leave most shapes out. */
const TWO_LINE_CHAR_PX = 6.6;
/** The header's own height on a card, and with the line naming the hidden axes. */
const HEADER_PX = 24;
const HEADER_WITH_AXES_PX = 48;
/** Font size of that line, `--t-micro`. */
const AXES_FONT_PX = 9.5;
/** Air between an enlarged label and what is under it. */
const LABEL_GAP_PX = 3;

/** The scale an overview label is counter-scaled by at view scale `scale`. */
export const overviewTextScale = (scale: number): number => Math.max(scale, LABEL_FLOOR_SCALE);

/** Whether edge operand labels are large enough on screen to draw. */
export const operandLabelsLegible = (scale: number): boolean =>
  OPERAND_FONT_PX * scale >= MIN_LEGIBLE_PX;

/** Where an operation's label sits, in CSS px: its width, and its offset from
 * the node's own top edge. Unlike a tensor name, it may be wider and taller
 * than the box it belongs to, so it carries a position rather than a width. */
export type OpLabelPlacement = { w: number; dy: number; /** Only the count fits, not the name. */ short?: boolean };

export type OverviewLabels = {
  /** CSS-px width for an enlarged tensor name, keyed by tensor id. */
  tensors: Map<string, number>;
  /** Tensors whose shape is shown under the name, with the bottom of the pair in
   * CSS px from the card's top edge. Their width is in `tensors`. */
  shapes: Map<string, number>;
  /** Placement for an enlarged operation label, keyed by node id. */
  ops: Map<string, OpLabelPlacement>;
  /** Where each frame label was placed, keyed by group key, in world px: its
   * left edge and its width, which may be shorter than asked. */
  frames: Map<string, { x: number; w: number }>;
};

/** A frame label to place, in world px: `rect` is its box at the frame's left,
 * and `right` the x a label aligned to the frame's right would end at. */
export type FrameLabelRequest = { key: string; rect: Rect; right: number };

/**
 * Where a name and shape on two lines end, in CSS px from the card's top edge.
 * They take the place of the line naming the hidden axes once that line is too
 * small to read, and sit above it, and above any slider, otherwise.
 */
function labelBottom({ port }: PlacedGraphNode, scale: number): number {
  const top = port?.y ?? HEADER_PX;
  const covers = top === HEADER_WITH_AXES_PX && AXES_FONT_PX * scale < MIN_LEGIBLE_PX;
  return (covers ? top : HEADER_PX) - LABEL_GAP_PX;
}

/** Whether a label ending at `bottom` stands where the hidden axes are named. */
export const coversAxesLine = (bottom: number | undefined): boolean =>
  bottom !== undefined && bottom > HEADER_PX;

/**
 * Counter-scaled labels for a zoomed-out view, placed so none overlaps a node
 * or another label. Presentation only, with no Dagre relayout.
 *
 * Tensor names borrow the free space above their header. When the shape
 * cannot fit, try the full name before truncating it to the card. Where there is room for two lines, the shape goes under the name,
 * and the pair may be wider than the card. Operation labels have no such space: a node box is sized for its
 * label at scale 1, so a label counter-scaled to stay legible at 20% needs
 * roughly five times the width the box reserves. They are therefore allowed to
 * extend past their box into the gaps between ranks, and are dropped when
 * nothing free is within reach - the same trade tensor names already make.
 *
 * Tensors are placed first, because a card is what the reader inspects and an
 * operation label that displaces one would cost more than it gives.
 *
 * Below `LABEL_FLOOR_SCALE` every screen-px budget shrinks with the text, and
 * once the text is below `MIN_LEGIBLE_PX` no label is placed at all.
 */
export function overviewLabels(
  nodes: PlacedGraphNode[],
  scale: number,
  names: Record<string, string>,
  /** Each tensor's shape, in its longest reading, so that changing the reading
   * moves no label. A tensor without one shows its name alone. */
  shapeTexts: Record<string, string> = {},
  /** What an operation says where its name has no room: how many calls it hides. */
  counts: Record<string, string> = {},
  /** Labels of the frames around unfolded groups. Their height and their place on
   * the frame's top edge are fixed; only their side and width can give way. */
  frameLabels: readonly FrameLabelRequest[] = []
): OverviewLabels {
  const tensors = new Map<string, number>();
  const shapes = new Map<string, number>();
  const ops = new Map<string, OpLabelPlacement>();
  const frames = new Map<string, { x: number; w: number }>();
  if (scale >= OVERVIEW_SCALE) return { tensors, shapes, ops, frames };
  const shrink = scale / overviewTextScale(scale);
  if (FONT_PX * shrink < MIN_LEGIBLE_PX) return { tensors, shapes, ops, frames };
  const line = LINE_PX * shrink;
  const char = CHAR_PX * shrink;
  const maxLabel = MAX_LABEL_PX * shrink;
  const occupied: Rect[] = [];
  const intersects = (a: Rect, b: Rect) =>
    a.x < b.x + b.w + 2 && a.x + a.w + 2 > b.x &&
    a.y < b.y + b.h + 2 && a.y + a.h + 2 > b.y;
  const projected = nodes.map((node) => ({
    x: node.x * scale, y: node.y * scale, w: node.w * scale, h: node.h * scale,
  }));
  const free = (label: Rect, index: number) =>
    !projected.some((other, i) => i !== index && intersects(label, other)) &&
    !occupied.some((other) => intersects(label, other));

  nodes.forEach((node, index) => {
    if (node.kind !== "tensor") return;
    const card = projected[index];
    const shape = shapeTexts[node.id];
    if (shape) {
      const chars = Math.max(names[node.id]?.length ?? 1, shape.length);
      const w = Math.min(maxLabel, chars * TWO_LINE_CHAR_PX * shrink + 4);
      const bottom = labelBottom(node, scale);
      const label = { x: card.x + (card.w - w) / 2, y: card.y + bottom * scale - 2 * line, w, h: 2 * line };
      if (free(label, index)) {
        occupied.push(label);
        tensors.set(node.id, w / scale);
        shapes.set(node.id, bottom);
        return;
      }
    }
    // A long shape can collide even when the shorter name fits. Keeping
    // its suffix visible distinguishes e.g. permute_dims_1 from permute_dims_2.
    const length = names[node.id]?.length ?? 1;
    const full = length * TWO_LINE_CHAR_PX * shrink + 4;
    const y = card.y + 17 * scale - line;
    const rect = (w: number) => ({ x: card.x + (card.w - w) / 2, y, w, h: line });
    const w = shape && full > card.w && full <= maxLabel && free(rect(full), index)
      ? full : Math.min(maxLabel, card.w, Math.max(line, length * char + 2));
    if (w < FONT_PX * shrink) return;
    const label = rect(w);
    if (!free(label, index)) return;
    occupied.push(label);
    tensors.set(node.id, w / scale);
  });

  /* A frame label comes after the tensor names, which a reader needs more, and
     before the operation labels, which are free to move and must not cover it.
     It sits at the frame's left, else at its right; where a tensor name is in
     the way on both sides, it is cut short on the left before that name. Its
     box is clear of every node by construction (`frameLabelBox`), so only the
     labels already placed are checked. */
  for (const { key, rect, right } of frameLabels) {
    const at = (x: number, w: number) => ({ x: x * scale, y: rect.y * scale, w: w * scale, h: rect.h * scale });
    const clear = (label: Rect) => !occupied.some((other) => intersects(label, other));
    const sides = [rect.x, Math.max(rect.x, right - rect.w)];
    const side = sides.find((x) => clear(at(x, rect.w)));
    let placed = { x: rect.x, w: rect.w };
    if (side !== undefined) placed = { x: side, w: rect.w };
    else {
      const left = at(rect.x, rect.w);
      const limit = occupied
        .filter((other) => intersects(left, other))
        .reduce((end, other) => Math.min(end, other.x - 2), left.x + left.w);
      placed = { x: rect.x, w: Math.max(0, limit - left.x) / scale };
    }
    occupied.push(at(placed.x, placed.w));
    frames.set(key, placed);
  }

  nodes.forEach((node, index) => {
    if (node.kind === "tensor") return;
    const text = names[node.id];
    if (!text) return;
    const box = projected[index];
    // Across the node first, so a label stays on the thing it names; the gaps
    // above and below are the fallback when a neighbour is in the way.
    const heights = [box.y + (box.h - line) / 2, box.y - line - 2, box.y + box.h + 2];
    const tries = [text, counts[node.id]].flatMap((said, short) => said ? heights.map((y) => ({ said, y, short: short === 1 })) : []);
    for (const { said, y, short } of tries) {
      const w = Math.min(maxLabel, Math.max(line, said.length * char + 2));
      const x = box.x + (box.w - w) / 2;
      const label = { x, y, w, h: line };
      if (!free(label, index)) continue;
      occupied.push(label);
      ops.set(node.id, { w: w / scale, dy: (y - box.y) / scale, ...(short ? { short } : {}) });
      return;
    }
  });

  return { tensors, shapes, ops, frames };
}
