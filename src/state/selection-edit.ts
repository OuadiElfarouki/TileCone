import { Box } from "../core/region";
import { tileBox } from "../core/plan/tile-family";
import { viewAxes } from "../view/tensor/tensor-view";
import { analysisTarget, anchorTensorId, operationForTensor, SelPart, withHues } from "../view/workspace";
import { recompute } from "./analysis";
import { recordWorkspace } from "./history";
import { State } from "./types";

/**
 * Keep a box on screen after it moved along a hidden axis.
 *
 * In slice mode the card shows one index per hidden axis, and in projection a
 * tensor with a tile of its own reads the same position as "the tile a gesture
 * takes". Either way a position outside the box would leave the reader looking
 * at, or about to draw on, a different tile from the one just placed. A
 * position already inside the box is left alone.
 */
export function revealHidden(get: () => State, tensorId: string, box: Box): void {
  const state = get();
  const shape = state.resolved?.tensors[tensorId]?.resolved;
  const cfg = state.viewCfgs[tensorId];
  if (!shape || !cfg || cfg.unfold) return;
  const { rowAxis, colAxis } = viewAxes(shape, cfg);
  let changed = false;
  const sliders = cfg.sliders.slice();
  box.forEach((interval, axis) => {
    if (axis === rowAxis || axis === colAxis) return;
    const at = sliders[axis] ?? 0;
    if (at >= interval.lo && at < interval.hi) return;
    sliders[axis] = interval.lo;
    changed = true;
  });
  if (changed) state.setViewCfg(tensorId, { sliders });
}

/** Undo restores geometry rather than view settings; reveal its active tile. */
export function revealActiveTile(get: () => State): void {
  const state = get();
  const task = state.inspectorTab === "plan" ? state.planTask : null;
  const family = task && state.plan?.families.get(task.tensorId);
  if (task && family) {
    revealHidden(get, task.tensorId, tileBox(family, task.coord));
    return;
  }
  const parts = state.selection?.parts ?? [];
  const target = analysisTarget(parts, state.analysisGroup, state.perBox ? state.focusedBox : null);
  const part = parts[target.index];
  if (part) revealHidden(get, part.tensorId, part.box);
}

/**
 * The hidden tiles after an edit, by their new indices. A tile the edit left
 * alone is the same object in both lists and stays hidden wherever it lands;
 * one that was replaced, cut or removed takes its hidden state with it.
 */
export function carryHidden(
  hidden: ReadonlySet<number>,
  before: readonly SelPart[] | undefined,
  after: readonly SelPart[] | undefined
): Set<number> {
  const next = new Set<number>();
  if (!hidden.size || !before || !after) return next;
  after.forEach((part, index) => {
    const was = before.indexOf(part);
    if (was >= 0 && hidden.has(was)) next.add(index);
  });
  return next;
}

/**
 * Apply a transform to the selection's parts and repropagate.
 * `keepFocus` holds the focused part across edits that preserve indices (a move);
 * edits that reorder or remove parts drop it so a stale index can never be used.
 */
export function editSelection(
  get: () => State,
  set: (partial: Partial<State>) => void,
  fn: (parts: SelPart[], shapeOf: (tensorId: string) => number[]) => SelPart[],
  keepFocus = false,
  record = true
): void {
  const {
    selection,
    resolved,
    workspaceHistory,
    focusedBox,
    perBox,
    entangled,
  } = get();
  if (!selection || !resolved) return;
  const shapeOf = (tensorId: string) => resolved.tensors[tensorId].resolved;
  const parts = withHues(fn(selection.parts, shapeOf));
  const sel = parts.length === 0 ? null : { parts };
  const nextFocus =
    keepFocus && sel && focusedBox !== null && focusedBox < parts.length ? focusedBox : null;
  // Moving or editing a tile is working at its operation, so the list follows.
  // The anchor is the same tile the keyboard acts on, so the row that lights is
  // the one the reader is driving.
  const anchor = anchorTensorId(sel, nextFocus);
  set({
    selectedOp: operationForTensor(resolved, anchor),
    selectedGroup: null,
    selection: sel,
    workspaceHistory: record
      ? recordWorkspace(get())
      : workspaceHistory,
    focusedBox: nextFocus,
    pinnedBox: nextFocus === null ? null : get().pinnedBox,
    editBox: keepFocus && sel && get().editBox !== null && get().editBox! < parts.length ? get().editBox : null,
    // `keepFocus` marks the edits that preserve part order and length (a move),
    // where a moved tile is still the tile that was hidden. Anything else can
    // renumber the parts.
    hiddenBoxes: keepFocus ? get().hiddenBoxes : carryHidden(get().hiddenBoxes, selection.parts, parts),
    // A group is named by tensor, not by index, so an edit that renumbers parts
    // leaves it intact. Deleting the last tile on it is what retires it.
    analysisGroup: parts.some((part) => part.tensorId === get().analysisGroup)
      ? get().analysisGroup
      : null,
    preview: null,
    ...recompute(resolved, sel, { selection, perBox, entangled }),
  });
}
