/**
 * What the last edit of a tile changed, in words: which tile it was, the elements each tensor
 * gained and lost (`core/cone-change.ts`), and how the figures moved. A change is stated
 * between exact quantities only; two bounds can hide any difference, or show one that is not
 * there.
 */

import type { RegionChange } from "../core/cone-change";
import type { Tensor } from "../core/graph";
import { byteFigure, differenceFigure, type Figure, regionSliceExprs } from "../core/metrics";
import type { OperandReads } from "../core/multiplicity";
import { type Box, count, isEmpty, type Region, sameBox } from "../core/region";
import { fmt, formatBytes, formatFigure } from "./format";
import type { ConeDirection, Selection } from "./workspace";

/** A tile and the range it had before its last edit. `index` is its place in the selection. */
export type TileEdit = Readonly<{ index: number; before: Box }>;

/**
 * The one tile whose range differs between the selection and the one undo goes back to, or
 * null when they differ in more than that: a tile drawn, removed or cut in two has no earlier
 * range to compare with. Another tile put in place of the only one on a tensor, as pressing an
 * operation's row can do, is an edit of it. Entries that moved no tile, such as a dragged card
 * or a plan edit, are passed over. One that replaced the graph ends the search, since its
 * tiles are on another graph.
 */
export function lastTileEdit(
  selection: Selection,
  history: readonly Readonly<{ selection: Selection; source?: unknown }>[]
): TileEdit | null {
  if (!selection) return null;
  const { parts } = selection;
  for (let at = history.length - 1; at >= 0 && !history[at].source; at--) {
    const before = history[at].selection?.parts;
    if (before === parts) continue;
    if (before?.length !== parts.length) return null;
    const moved = parts.flatMap((part, i) =>
      part === before[i] || (part.tensorId === before[i].tensorId && sameBox(part.box, before[i].box)) ? [] : [i]);
    if (!moved.length) continue;
    const [index] = moved;
    return moved.length === 1 && parts[index].tensorId === before[index].tensorId
      ? { index, before: before[index].box }
      : null;
  }
  return null;
}

/** What is said wherever a change cannot be established. */
export const CHANGE_UNKNOWN = "change not known";

/**
 * How much of what the tile needs of a tensor now it needed before the edit: `unchanged`,
 * `75% reused`, `0% reused`. A moved tile gains and loses as many bytes, so a byte delta reads
 * `+x −x` on every row it touches; the share says what carries over from one tile to the next,
 * which is what a kernel stepping from tile to tile keeps. A partial share is never rounded to
 * 0 or 100, and a shrunk tile reads `100% reused`: all it needs now was needed before. `now` is
 * the element count of the tensor's region after the edit; the bytes are in the tooltip.
 */
export function regionChangeText(change: RegionChange, now: number): string {
  if (change.kind === "same") return "unchanged";
  if (change.kind === "unknown") return CHANGE_UNKNOWN;
  const fresh = count(change.added);
  const reused = now - fresh;
  const pct = fresh === 0 ? 100 : reused <= 0 ? 0 : Math.min(99, Math.max(1, Math.round((reused / now) * 100)));
  return `${pct}% reused`;
}

/** Slices listed in a change's tooltip before it counts the rest. */
const TITLE_SLICES = 4;

/** The change in full, for the tooltip: the slices gained and lost, or why neither is known. */
export function regionChangeTitle(tensor: Tensor, change: RegionChange, direction: ConeDirection): string {
  const verb = direction === "backward" ? "needed" : "fed";
  if (change.kind === "same") return `the same elements are ${verb} as before the edit`;
  if (change.kind === "unknown") {
    const cause = {
      after: `what is ${verb} is over-approximated`,
      both: `what is ${verb} is over-approximated, as it was before the edit`,
      before: `what was ${verb} before the edit was over-approximated`,
    };
    return `${change.bound ? cause[change.bound] : `what is ${verb} differs from before in more pieces than are kept`}, `
      + `so what the edit changed is not established: ${change.reasons.join("; ")}`;
  }
  const slices = (region: Region) => {
    const lines = regionSliceExprs(tensor.name, region);
    const listed = [...lines.slice(0, TITLE_SLICES), ...(lines.length > TITLE_SLICES ? [`${lines.length - TITLE_SLICES} more`] : [])].join(", ");
    const bytes = byteFigure(tensor, count(region), region);
    return bytes.value === null ? listed : `${listed} · ${formatBytes(bytes.value)}`;
  };
  return [
    ...(isEmpty(change.added) ? [] : [`newly ${verb}: ${slices(change.added)}`]),
    ...(isEmpty(change.dropped) ? [] : [`no longer ${verb}: ${slices(change.dropped)}`]),
  ].join("\n");
}

/** How many of some tensors changed, for the line that stands in for their rows. */
export function changedCount(tensorIds: readonly string[], changes: ReadonlyMap<string, RegionChange>): string {
  const kinds = tensorIds.map((id) => changes.get(id)?.kind);
  const of = (kind: RegionChange["kind"]) => kinds.filter((k) => k === kind).length;
  const [changed, unknown] = [of("changed"), of("unknown")];
  if (unknown) return `${changed} changed, ${unknown} not known`;
  return changed ? `${changed} changed` : "unchanged";
}

/**
 * A figure's signed change, stated between two exact figures only, and for the tooltip what it
 * was. `±0` is about the amount and not the content: a moved tile reads as many bytes, and
 * other ones.
 */
export function figureChange(
  before: Figure,
  after: Figure,
  format: (value: number) => string
): { kind: RegionChange["kind"]; text: string; title: string } {
  const change = differenceFigure(after, before);
  const was = `${formatFigure(before, format)} before the edit`;
  if (change.status !== "exact" || change.value === null)
    return { kind: "unknown", text: CHANGE_UNKNOWN, title: `${was}; the two figures are not both exact, so their difference is not known` };
  if (change.value === 0) return { kind: "same", text: "±0", title: `${was} too, though not always of the same elements` };
  return { kind: "changed", text: `${change.value > 0 ? "+" : "−"}${format(Math.abs(change.value))}`, title: was };
}

/** The uses per element an operand had before, where both counts are exact and read differently. */
export function usesBefore(before: OperandReads | undefined, after: OperandReads): string | null {
  if (!before?.exact || !after.exact) return null;
  const uses = ({ min, max }: OperandReads) =>
    min.value === max.value ? formatFigure(max, fmt) : `${formatFigure(min, fmt)}–${formatFigure(max, fmt)}`;
  return uses(before) === uses(after) ? null : uses(before);
}
