import type { Rect } from "./graph-geometry";
import { frameBounds, FRAME_LABEL_H, type PlacedFrame } from "./frames";
import { nodeKey, type PlacedGraphNode } from "./graph-scene";
import { MIN_LEGIBLE_PX, OVERVIEW_SCALE, overviewTextScale, type FrameLabelRequest } from "./overview-labels";

/** Space between a frame's left or right edge and its label, in world px. */
export const FRAME_LABEL_INSET = 8;
/** The label's font size at and above the overview scale, in world px. */
const FONT_PX = 11;
/** The screen size an overview label is counter-scaled to, as other overview labels are. */
const OVERVIEW_FONT_PX = 10;
/** Line height as a multiple of the font size. */
const LINE = 1.3;
/** Width budgets in em: an average label character, the fold arrow with its gap,
 * and the inline padding on both sides together. Close to the real widths, since
 * they only choose which text to show; the browser cuts what still overflows. */
const CHAR_EM = 0.58;
const ARROW_EM = 1.5;
const PAD_EM = 0.9;

/**
 * The room a frame's label has, in world px: on the top edge from `x` to the
 * frame's right inset, its bottom on the bottom of the tab, which stays above
 * the members since the tab's lower half is shorter than the frame's padding.
 * `font` is the label's font size in world px and `legible` whether it is big
 * enough on screen to be read.
 */
export type FrameLabelBox = Rect & { font: number; legible: boolean; overview: boolean };

/**
 * Where a frame's label goes at view scale `scale`. At and above the overview
 * scale it is world-sized and fits the tab. Below it, it is counter-scaled to
 * stay legible, as other overview labels are, and grows upward only, so it never
 * covers a member: out of the frame, into the gap above it, at whichever end
 * of the frame has more room there. It stops below anything outside the frame
 * (`others`: nodes and other frames) above the text it shows (`text`, else the
 * whole width), and where the room left is too short, the text is made smaller
 * to fit; it may then be too small to read.
 */
export function frameLabelBox(
  frame: Rect, scale: number, others: readonly Rect[] = [], text?: { name: string; count: number }
): FrameLabelBox {
  const bottom = frame.y + FRAME_LABEL_H / 2;
  const x = frame.x + FRAME_LABEL_INSET;
  const w = Math.max(0, frame.w - 2 * FRAME_LABEL_INSET);
  const overview = scale < OVERVIEW_SCALE;
  if (!overview) return { x, y: frame.y - FRAME_LABEL_H / 2, w, h: FRAME_LABEL_H, font: FONT_PX, legible: true, overview };
  const wanted = OVERVIEW_FONT_PX / overviewTextScale(scale);
  // Only what is above the text it would show limits it, not all of the frame's width.
  const reach = text
    ? frameLabelContent({ w, h: wanted * LINE, font: wanted, legible: true, overview }, text.name, text.count).w
    : w;
  const topAt = (left: number) => {
    let top = bottom - Math.max(FRAME_LABEL_H, wanted * LINE);
    for (const other of others) {
      const across = other.x < left + reach && left < other.x + other.w;
      const end = other.y + other.h;
      if (across && end > top && other.y < bottom) top = Math.max(top, end);
    }
    return top;
  };
  /* At the left end, else at the right end when that has more room above it: at
     the opening zoom a node just above one end can leave too little to read. */
  const right = Math.max(x, frame.x + frame.w - FRAME_LABEL_INSET - reach);
  const [at, top] = [x, right].map((left) => [left, topAt(left)] as const)
    .reduce((best, next) => next[1] < best[1] ? next : best);
  // The layout keeps the tab clear of everything outside the frame.
  const room = Math.max(FRAME_LABEL_H, bottom - top);
  const font = Math.min(wanted, room / LINE);
  const h = Math.max(FRAME_LABEL_H, font * LINE);
  return { x: at, y: bottom - h, w: w - (at - x), h, font, legible: font * scale >= MIN_LEGIBLE_PX, overview };
}

/** What a label says besides its arrow: the name and the count, the name alone, the
 * count alone, the name cut short, or nothing, where no text fits or none could be
 * read; an illegible label draws no arrow either. */
export type FrameLabelText = "full" | "name" | "count" | "clipped" | "none";

export const frameCountText = (count: number): string => `${count} op${count === 1 ? "" : "s"}`;

/**
 * The label's text and width, in world px, within `box.w`. At full size it says
 * the name and the count, the name cut short when the frame is narrow. At the
 * overview zoom the larger text has less room, so it says the name alone, or the
 * count when the name does not fit, or the name cut short when neither does.
 */
export function frameLabelContent(
  box: Pick<FrameLabelBox, "w" | "h" | "font" | "legible" | "overview">, name: string, count: number
): { text: FrameLabelText; w: number } {
  const need = (chars: number) => (PAD_EM + ARROW_EM + chars * CHAR_EM) * box.font;
  const arrow = need(0);
  if (!box.legible) return { text: "none", w: Math.min(box.w, Math.max(arrow, box.h)) };
  const counted = frameCountText(count);
  if (!box.overview) return { text: "full", w: Math.min(box.w, need(name.length + 1 + counted.length)) };
  if (need(name.length) <= box.w) return { text: "name", w: need(name.length) };
  if (need(counted.length) <= box.w) return { text: "count", w: need(counted.length) };
  // The arrow is kept even where nothing else fits: it is the visible way to fold.
  return { text: arrow < box.w ? "clipped" : "none", w: Math.max(box.w, arrow) };
}

/** A frame's label before the overview solver has placed it. */
export type FrameLabel = { key: string; name: string; count: number; box: FrameLabelBox; request: FrameLabelRequest };

/**
 * Every frame's label at view scale `scale`: its room, and the box asked of the
 * overview solver, as wide as its text. `groups` names each frame's group and
 * counts its operations; a frame without an entry is named by its key.
 */
export function frameLabels(
  scene: { nodes: readonly PlacedGraphNode[]; frames: readonly PlacedFrame[] }, scale: number,
  groups: ReadonlyMap<string, { name: string; count: number }>
): FrameLabel[] {
  return scene.frames.map((frame) => {
    const held = new Set(frame.nodes);
    const others = [
      ...scene.nodes.filter((node) => !held.has(nodeKey(node.kind, node.id))),
      ...scene.frames.filter((other) => other !== frame).map((other) => frameBounds(other.rect)),
    ];
    const { name, count } = groups.get(frame.key) ?? { name: frame.key, count: 0 };
    const box = frameLabelBox(frame.rect, scale, others, { name, count });
    const { w } = frameLabelContent(box, name, count);
    return {
      key: frame.key, name, count, box,
      request: { key: frame.key, rect: { x: box.x, y: box.y, w, h: box.h }, right: frame.rect.x + frame.rect.w - FRAME_LABEL_INSET },
    };
  });
}
