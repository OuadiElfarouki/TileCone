/**
 * The slice a card shows while a replay plays. A slice card draws one index of
 * each hidden axis, so a walk that moves on to the next head or batch would
 * leave the slice on screen and look as if it had stopped. The card follows
 * the walk instead.
 *
 * The slice is derived from the playback and never written to `ViewCfg`: a
 * replay is not an edit, so autosave, links and undo do not see it, and the
 * reader's own slice is back when the replay clears.
 */
import type { FamilyReplay } from "../../core/plan/replay";
import type { InspectorTab, ReplayPlayback } from "../workspace";
import type { ReuseLens } from "../reuse-lens";
import { walkedOn } from "./replay-paint";
import { hiddenAxes, hiddenMode, type ViewCfg } from "./tensor-view";

/** Whether one slice lies before another in row-major order over the hidden axes. */
const before = (a: readonly number[], b: readonly number[], hidden: readonly number[]): boolean => {
  const axis = hidden.find((ax) => a[ax] !== b[ax]);
  return axis !== undefined && a[axis] < b[axis];
};

/**
 * The slider positions that show the active run on a tensor, or null where the
 * walk has not touched it yet.
 *
 * What a card shows is the tiles the run walks on it, else what the run reads
 * or computes there. A run that misses the tensor leaves the card where the
 * walk last touched it, so with two tiled operands the one not being stepped
 * stays put. The reader's own slice is kept while the run covers it. Otherwise
 * each hidden axis keeps the reader's index where a box allows it, and the
 * first such slice in the deck's order is shown. The slice is taken from one
 * box, since indices taken from different boxes can name a slice that holds
 * nothing.
 *
 * It depends on the position in the replay and not on how it was reached, so
 * stepping back or scrubbing to a run shows what playing to it did.
 */
export function replaySliders(
  replay: FamilyReplay,
  visited: number,
  tensorId: string,
  shape: readonly number[],
  cfg: Pick<ViewCfg, "sliders" | "axes">
): number[] | null {
  const hidden = hiddenAxes(shape, cfg);
  for (let i = Math.min(visited, replay.frames.length) - 1; i >= 0; i--) {
    const frame = replay.frames[i];
    const region = walkedOn(replay, frame, tensorId) ?? frame.reach.get(tensorId)?.region;
    let best: number[] | null = null;
    for (const box of region?.boxes ?? []) {
      if (box.some((interval) => interval.hi <= interval.lo)) continue;
      const at = cfg.sliders.slice();
      let kept = true;
      for (const axis of hidden) {
        const own = at[axis] ?? 0;
        if (own >= box[axis].lo && own < box[axis].hi) continue;
        at[axis] = box[axis].lo;
        kept = false;
      }
      if (kept) return at;
      if (!best || before(at, best, hidden)) best = at;
    }
    if (best) return best;
  }
  return null;
}

/**
 * Whether a replay can be kept to the slice on the family's card: `choice`
 * where the card draws one slice of several. Otherwise why not - the tensor has
 * a single slice (`none`), the card shows every slice at once (`all-shown`), or
 * the replay already covers one task only (`one-task`). Before a replay has run
 * (`replay` null) its scope is not known, and is taken to be the family.
 */
export type SliceChoice = "none" | "all-shown" | "one-task" | "choice";
export function sliceChoice(
  replay: FamilyReplay | null,
  shape: readonly number[] | undefined,
  cfg: ViewCfg | undefined
): SliceChoice {
  if (!shape || !cfg || !hiddenAxes(shape, cfg).some((axis) => shape[axis] > 1)) return "none";
  if (hiddenMode(cfg) !== "slice") return "all-shown";
  return replay?.scope.of === "task" ? "one-task" : "choice";
}

/**
 * The runs of a replay whose tiles on the family's tensor meet the slice its
 * card shows, or the replay itself when that leaves none out. The frames are
 * the same objects, so a position in one replay can be found in the other, and
 * everything that reads the playback - trail, position - counts only the runs
 * walked. A run holding several tasks is kept whole when any of them
 * meets the slice.
 */
export function sliceReplay(whole: FamilyReplay, shape: readonly number[] | undefined, cfg: ViewCfg | undefined): FamilyReplay {
  if (!shape || !cfg || sliceChoice(whole, shape, cfg) !== "choice") return whole;
  const hidden = hiddenAxes(shape, cfg);
  const frames = whole.frames.filter(({ region }) => region.boxes.some((box) =>
    hidden.every((axis) => box[axis].lo <= cfg.sliders[axis] && cfg.sliders[axis] < box[axis].hi)));
  if (!frames.length || frames.length === whole.frames.length) return whole;
  return { ...whole, frames, steps: frames.reduce((sum, frame) => sum + frame.steps, 0) };
}

/**
 * The slider positions a replay holds a card at, or null when the card shows
 * the reader's own: with no replay on screen, on a card that is not sliced,
 * under the reuse lens (which the replay does not draw over), on a card the
 * reader took over at this run (`ReplayPlayback.released`), and on the family's
 * card while the replay is kept to its slice, where the card leads the replay.
 */
export function followedSliders(
  state: {
    replayPlayback: ReplayPlayback | null;
    inspectorTab: InspectorTab;
    reuseLens: ReuseLens | null;
  },
  tensorId: string,
  shape: readonly number[],
  cfg: ViewCfg | undefined
): number[] | null {
  const { replayPlayback: playback, inspectorTab, reuseLens } = state;
  if (!playback || !cfg || inspectorTab !== "plan" || shape.length <= 2 || hiddenMode(cfg) !== "slice") return null;
  if (reuseLens?.tensorId === tensorId && reuseLens.view === inspectorTab) return null;
  if (playback.released?.includes(tensorId)) return null;
  if (playback.whole && tensorId === playback.replay.task.tensorId) return null;
  return replaySliders(playback.replay, playback.visited, tensorId, shape, cfg);
}
