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
 * The slider positions a replay holds a card at, or null when the card shows
 * the reader's own: with no replay on screen, on a card that is not sliced,
 * under the reuse lens (which the replay does not draw over), and on a card
 * the reader took over at this run (`ReplayPlayback.released`).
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
  return replaySliders(playback.replay, playback.visited, tensorId, shape, cfg);
}
