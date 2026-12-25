import { useCallback, useEffect, useRef } from "react";
import type { TaskRef, TilePlan } from "../../core/plan/plan";
import type { FamilyReplay } from "../../core/plan/replay";
import type { InspectorTab, ReplayPlayback } from "../../view/workspace";
import { type SliceChoice, sliceChoice, sliceReplay } from "../../view/tensor/replay-slice";
import { sameTask } from "../../state/history";
import { replayDepthOf } from "../../state/plan";
import { useStore } from "../../state/store";
import type { ReplayJob } from "../../state/types";
import { TOGGLE_REPLAY_EVENT } from "../hooks/useKeyboard";

/** How long a replay takes, and the bounds on one frame's turn within it.
 *  At depth 1 playback is a sweep: it shows where demand moves across the
 *  family, in about ten seconds up to some three hundred frames and longer
 *  past that, and no frame is shorter than two refreshes at 60 Hz. One task
 *  is studied by pausing and stepping, not at playback pace. */
const REPLAY_MS = 10_000;
const MIN_STEP_MS = 32;
const MAX_STEP_MS = 220;
/** Deeper, each frame is a path whose producer tiles and operand blocks the
 *  eye follows from one step to the next, which 32 ms is too short for. A
 *  long walk takes longer instead: 576 steps play in about a minute. */
const MIN_PATH_STEP_MS = 100;

/** The least time a replay kept to one slice is spread over, so that a slice
 *  holding few of a long family's runs does not pass in a blink. */
const SLICE_MS = 1_000;

/** @internal How long one frame of a replay with `frames` frames at `depth`
 *  shows. Kept to one slice, `walked` of them play at the pace of the whole
 *  replay: spreading them over its ten seconds would slow every step down. */
export function replayFrameMs(frames: number, depth: number, walked = frames): number {
  const floor = depth > 1 ? MIN_PATH_STEP_MS : MIN_STEP_MS;
  const pace = REPLAY_MS / Math.max(1, frames);
  const slice = walked < frames ? SLICE_MS / Math.max(1, walked) : 0;
  return Math.max(floor, Math.min(MAX_STEP_MS, Math.round(Math.max(pace, slice))));
}
/** How long a departure takes to fade the overlay. */
const DEPART_FADE_MS = 240;

/** Whether a playback is about this plan and this task, at this depth. */
const about = (playback: ReplayPlayback | null, plan: TilePlan | null, task: TaskRef | null, depth: number) =>
  !!playback && playback.plan === plan && sameTask(playback.replay.task, task) && playback.replay.depth === depth;

/** The runs to walk now: all of them, or those on the family card's slice. */
const scoped = (whole: FamilyReplay): Pick<ReplayPlayback, "replay" | "whole"> => {
  const { replaySliceOnly, resolved, viewCfgs } = useStore.getState();
  const id = whole.task.tensorId;
  const replay = replaySliceOnly ? sliceReplay(whole, resolved?.tensors[id]?.resolved, viewCfgs[id]) : whole;
  return { replay, whole: replay === whole ? undefined : whole };
};

/** Whether a replay job was asked about this plan, task and depth. */
const asked = (job: ReplayJob, plan: TilePlan | null, task: TaskRef | null, depth: number) =>
  job.status !== "idle" && job.plan === plan && sameTask(job.task, task) && job.depth === depth;

export type PlanReplayControl = {
  /** Replay the inspected task's family, computing the frames when needed. */
  run: () => void;
  /** The depth a replay of this family follows, and the most it can. */
  depth: number;
  depthLimit: number;
  pending: boolean;
  error: string | null;
  /** The playback, while it is about the plan and task on screen. */
  playback: ReplayPlayback | null;
  /** Walk on from the current run, or from the first once the last is shown. */
  play: () => void;
  pause: () => void;
  /** Stop on run `visited` (1-based, clamped), pausing the walk. */
  seek: (visited: number) => void;
  /** Whether the walk can be kept to the slice on the family's card. */
  slices: SliceChoice;
  /** Whether it is; false wherever it cannot be. */
  sliceOnly: boolean;
  setSliceOnly: (on: boolean) => void;
  /** Fade the overlay out. */
  clear: () => void;
};

/**
 * The family replay behind the Plan view: the playback that walks its frames
 * on the cards. The frames are computed by the store (`computeReplay`), which
 * holds the job and drops an answer the view no longer asks for; this hook
 * holds what needs a clock.
 *
 * The playback's timers live here, so the hook also owns retiring them: on
 * pausing, at the end of the replay, on leaving the Plan view, when the
 * inspected task or the plan changes, and when the panel unmounts. It lives
 * in the inspector rather than the Plan view so that leaving the view fades
 * the overlay rather than cutting it.
 */
export function usePlanReplay({
  plan,
  task,
  tab,
}: {
  plan: TilePlan | null;
  task: TaskRef | null;
  tab: InspectorTab;
}): PlanReplayControl {
  const playback = useStore((s) => s.replayPlayback);
  const job = useStore((s) => s.replayJob);
  const chosen = useStore((s) => s.replayDepth);
  const { depth, limit: depthLimit } = replayDepthOf({ plan, planTask: task, replayDepth: chosen });
  const sliceOnly = useStore((s) => s.replaySliceOnly);
  const setSliceOnly = useStore((s) => s.setReplaySliceOnly);
  const familyCfg = useStore((s) => (task ? s.viewCfgs[task.tensorId] : undefined));
  const setPlayback = useStore((s) => s.setReplayPlayback);
  const updatePlayback = useStore((s) => s.updateReplayPlayback);
  const computeReplay = useStore((s) => s.computeReplay);
  const cancelReplay = useStore((s) => s.cancelReplay);
  const playbackTimer = useRef<number | null>(null);
  const fadeTimer = useRef<number | null>(null);
  /** Whether this hook still owns the overlay; an answer after unmount starts nothing. */
  const live = useRef(true);

  const stopTimers = useCallback(() => {
    if (playbackTimer.current !== null) window.clearInterval(playbackTimer.current);
    if (fadeTimer.current !== null) window.clearInterval(fadeTimer.current);
    playbackTimer.current = null;
    fadeTimer.current = null;
  }, []);

  const fade = useCallback((duration = DEPART_FADE_MS) => {
    const now = useStore.getState().replayPlayback;
    if (!now || now.exiting) return;
    stopTimers();
    const initial = now.opacity;
    const started = performance.now();
    updatePlayback({ exiting: true });
    fadeTimer.current = window.setInterval(() => {
      const progress = Math.min(1, (performance.now() - started) / duration);
      updatePlayback({ opacity: initial * (1 - progress) });
      if (progress >= 1) {
        window.clearInterval(fadeTimer.current!);
        fadeTimer.current = null;
        setPlayback(null);
      }
    }, 30);
  }, [setPlayback, stopTimers, updatePlayback]);

  /* One run per step, the trail growing behind it. The last run is held
     rather than cleared, so what the walk showed can still be read; clearing
     it, or departing, fades the overlay. */
  const walk = useCallback((from: number) => {
    stopTimers();
    const now = useStore.getState().replayPlayback;
    if (!now || now.exiting) return;
    const frames = now.replay.frames.length;
    let visited = from;
    updatePlayback({ visited, paused: visited >= frames });
    if (visited >= frames) return;
    const step = replayFrameMs((now.whole ?? now.replay).frames.length, now.replay.depth, frames);
    playbackTimer.current = window.setInterval(() => {
      // Taking over a slice card pauses the replay from the store.
      if (useStore.getState().replayPlayback?.paused) return stopTimers();
      updatePlayback({ visited: ++visited });
      if (visited >= frames) {
        stopTimers();
        updatePlayback({ paused: true });
      }
    }, step);
  }, [stopTimers, updatePlayback]);

  /* With reduced motion the whole trail is shown at once, held, and stepped
     by hand rather than walked. */
  const start = useCallback((whole: FamilyReplay, forPlan: TilePlan) => {
    stopTimers();
    const runs = scoped(whole);
    const frames = runs.replay.frames.length;
    const reduced = typeof matchMedia === "function" &&
      matchMedia("(prefers-reduced-motion: reduce)").matches;
    setPlayback({ ...runs, plan: forPlan, visited: 1, paused: false, exiting: false, opacity: 1 });
    walk(reduced ? frames : 1);
  }, [setPlayback, stopTimers, walk]);

  useEffect(() => {
    if (tab !== "plan") fade();
  }, [fade, tab]);

  /* The runs walked depend on the toggle and on the slice the family's card
     shows. When either changes, the walk stays on its run where that run is
     still walked. Otherwise the reader moved to another slice, and it keeps
     its position, which under a regular tiling is the same tile there. */
  useEffect(() => {
    const now = useStore.getState().replayPlayback;
    if (!now || now.exiting) return;
    const next = scoped(now.whole ?? now.replay);
    const { frames } = next.replay;
    const shown = now.replay.frames;
    if (frames.length === shown.length && frames.every((frame, i) => frame === shown[i])) return;
    const kept = frames.indexOf(shown[now.visited - 1]);
    const visited = kept >= 0 ? kept + 1 : Math.min(now.visited, frames.length);
    updatePlayback({ ...next, visited, released: undefined });
    if (!now.paused) walk(visited);
  }, [familyCfg, sliceOnly, updatePlayback, walk]);

  // A replay is about one task under one plan at one depth; another of any of
  // them retires it.
  useEffect(() => {
    if (playback && !about(playback, plan, task, depth)) fade();
  }, [depth, fade, playback, plan, task]);

  useEffect(() => {
    // Departing also invalidates work in flight: returning to the same task
    // must not revive a request made before the departure.
    cancelReplay();
  }, [cancelReplay, plan, task, tab, depth]);

  /* Collapsing the panel unmounts this hook, which would leave the overlay
     frozen on every card with nothing left able to clear it. The state goes
     with the timers, and at once: there is no longer a panel on screen to
     have departed from. Work still in flight is invalidated first, so a late
     answer cannot start a playback nothing owns. */
  useEffect(() => {
    live.current = true;
    return () => {
      live.current = false;
      cancelReplay();
      stopTimers();
      setPlayback(null);
    };
  }, [cancelReplay, setPlayback, stopTimers]);

  const run = () => {
    if (tab !== "plan" || !plan || !task) return;
    if (playback && about(playback, plan, task, depth)) {
      start(playback.whole ?? playback.replay, plan);
      return;
    }
    // The store answers only while the view still asks, so the plan is current.
    void computeReplay().then((replay) => {
      // `cancelReplay` on unmount already drops the answer; this holds even if
      // something asynchronous ever comes between the store's answer and here.
      if (replay && live.current) start(replay, plan);
    });
  };

  const own = tab === "plan" && about(playback, plan, task, depth) ? playback : null;
  const seek = (visited: number) => {
    if (!own || own.exiting) return;
    stopTimers();
    updatePlayback({ visited: Math.max(1, Math.min(own.replay.frames.length, Math.round(visited))), paused: true });
  };
  const play = () => {
    if (!own || own.exiting) return;
    walk(own.visited >= own.replay.frames.length ? 1 : own.visited);
  };
  const pause = () => {
    if (!own || own.exiting) return;
    stopTimers();
    updatePlayback({ paused: true });
  };
  const clear = () => {
    if (own) fade();
  };

  /* Space, through the global listener: pause a walk, or play on from where
     it stands. The listener reads the latest controls, not the first. */
  const keys = useRef({ own, play, pause });
  keys.current = { own, play, pause };
  useEffect(() => {
    const onToggle = () => {
      const { own: now, play: resume, pause: hold } = keys.current;
      if (now) (now.paused ? resume : hold)();
    };
    window.addEventListener(TOGGLE_REPLAY_EVENT, onToggle);
    return () => window.removeEventListener(TOGGLE_REPLAY_EVENT, onToggle);
  }, []);

  const slices = sliceChoice(own && own.replay, task ? plan?.graph.tensors[task.tensorId]?.resolved : undefined, familyCfg);
  const mine = tab === "plan" && asked(job, plan, task, depth) ? job : null;
  return {
    run,
    depth,
    depthLimit,
    pending: mine?.status === "running",
    error: mine?.status === "failed" ? mine.message : null,
    playback: own,
    play,
    pause,
    seek,
    slices,
    sliceOnly: slices === "choice" && sliceOnly,
    setSliceOnly,
    clear,
  };
}
