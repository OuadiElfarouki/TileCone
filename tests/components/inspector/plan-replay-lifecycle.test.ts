import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { type FamilyReplay, familyReplay } from "../../../src/core/plan/replay";
import type { InspectorTab } from "../../../src/view/workspace";

// Drive render and effect commits separately to exercise worker responses that
// arrive between a tab render and its passive effects, without a DOM renderer.
const hooks = vi.hoisted(() => {
  type Slot = { value?: unknown; deps?: readonly unknown[]; cleanup?: () => void };
  let cursor = 0;
  const slots: Slot[] = [];
  let effects: (() => void)[] = [];
  const equal = (a: readonly unknown[] | undefined, b: readonly unknown[]) =>
    a?.length === b.length && a.every((v, i) => Object.is(v, b[i]));
  return {
    begin: () => { cursor = 0; },
    commit: () => { const queued = effects; effects = []; queued.forEach((effect) => effect()); },
    unmount: () => { slots.forEach((slot) => slot.cleanup?.()); slots.length = 0; effects = []; },
    useRef: <T,>(value: T) => {
      const slot = slots[cursor++] ??= { value: { current: value } };
      return slot.value as { current: T };
    },
    useState: <T,>(value: T): [T, (value: T | ((old: T) => T)) => void] => {
      const slot = slots[cursor++] ??= { value };
      return [slot.value as T, (next) => {
        slot.value = typeof next === "function" ? (next as (old: T) => T)(slot.value as T) : next;
      }];
    },
    useCallback: <T,>(fn: T, deps: readonly unknown[]): T => {
      const i = cursor++;
      if (!equal(slots[i]?.deps, deps)) slots[i] = { deps, value: fn };
      return slots[i].value as T;
    },
    useEffect: (fn: () => void | (() => void), deps: readonly unknown[]) => {
      const i = cursor++;
      if (!equal(slots[i]?.deps, deps)) {
        const old = slots[i];
        slots[i] = { deps };
        effects.push(() => { old?.cleanup?.(); slots[i].cleanup = fn() || undefined; });
      }
    },
  };
});
vi.mock("react", async (original) => ({
  ...await original<typeof import("react")>(),
  useRef: hooks.useRef, useState: hooks.useState,
  useCallback: hooks.useCallback, useEffect: hooks.useEffect,
}));
vi.mock("../../../src/state/store", async (original) => {
  const actual = await original<typeof import("../../../src/state/store")>();
  return { ...actual, useStore: Object.assign(
    (select: (state: ReturnType<typeof actual.useStore.getState>) => unknown) => select(actual.useStore.getState()),
    actual.useStore,
  ) };
});
vi.mock("../../../src/state/analysis-worker-client", () => ({
  analysisWorkerAvailable: () => true, isAnalysisCancelled: () => false,
  replayInWorker: vi.fn(),
}));
import { useStore } from "../../../src/state/store";
import { replayInWorker } from "../../../src/state/analysis-worker-client";
import { replayFrameMs, usePlanReplay } from "../../../src/components/inspector/usePlanReplay";
import { TOGGLE_REPLAY_EVENT } from "../../../src/components/hooks/useKeyboard";

/** Interval callbacks by id, so a test can step the playback and its fade. */
const ticks = new Map<number, () => void>();
const interval = vi.fn((tick: () => void) => {
  ticks.set(ticks.size + 1, tick);
  return ticks.size;
});
const clear = vi.fn((id: number) => { ticks.delete(id); });
/** Window listeners by event type: the hook hears Space through one. */
const listeners = new Map<string, () => void>();
const render = (tab: InspectorTab, commit = true) => {
  useStore.getState().setInspectorTab(tab);
  hooks.begin();
  const { plan, planTask: task } = useStore.getState();
  const control = usePlanReplay({ plan, task, tab });
  if (commit) hooks.commit();
  return control;
};
const response = () => familyReplay(useStore.getState().plan!, useStore.getState().planTask!);
const deferred = () => {
  let resolve!: (result: FamilyReplay) => void;
  const promise = new Promise<FamilyReplay>((done) => { resolve = done; });
  vi.mocked(replayInWorker).mockReturnValueOnce(promise);
  return resolve;
};
/** Let an answer settle: the store's job and then the hook's start, however
 * many promise steps lie between them. Effects still commit only by hand. */
const flushResponse = () => new Promise<void>((done) => setTimeout(done, 0));

beforeEach(() => {
  vi.clearAllMocks();
  ticks.clear();
  listeners.clear();
  vi.stubGlobal("window", {
    setInterval: interval, clearInterval: clear,
    addEventListener: (type: string, listener: () => void) => listeners.set(type, listener),
    removeEventListener: (type: string) => listeners.delete(type),
  });
  useStore.getState().applyDSL("X = Tensor(8)\nY = relu(X)\n");
  useStore.getState().setPlanTileAt("Y", [2], [0]);
});
afterEach(() => { hooks.unmount(); vi.unstubAllGlobals(); });

describe("replay responses across tab changes", () => {
  it("starts a requested replay while Plan remains visible", async () => {
    const resolve = deferred();
    render("plan").run();
    expect(render("plan").pending).toBe(true);
    resolve(response());
    await flushResponse();
    expect(render("plan").pending).toBe(false);
    expect(useStore.getState().replayPlayback).toMatchObject({ visited: 1, exiting: false });
    expect(interval).toHaveBeenCalledOnce();
  });

  it("ignores a response after leaving Plan, even before departure effects commit", async () => {
    const resolve = deferred();
    render("plan").run();
    render("dependencies", false);
    resolve(response());
    await flushResponse();
    expect(useStore.getState().replayPlayback).toBeNull();
    expect(interval).not.toHaveBeenCalled();
    hooks.commit();
    expect(render("plan").pending).toBe(false);
    expect(useStore.getState().replayPlayback).toBeNull();
  });

  it("does not revive a pending replay when returning to the same task", async () => {
    const resolve = deferred();
    render("plan").run();
    render("dependencies");
    expect(render("plan").pending).toBe(false);
    resolve(response());
    await flushResponse();
    expect(useStore.getState().replayPlayback).toBeNull();
    expect(interval).not.toHaveBeenCalled();
  });

  it("discards the old request after a round trip and preserves a fresh request", async () => {
    const resolveOld = deferred();
    render("plan").run();
    render("dependencies");
    const resolveNew = deferred();
    render("plan").run();
    resolveOld(response());
    await flushResponse();
    expect(render("plan").pending).toBe(true);
    expect(useStore.getState().replayPlayback).toBeNull();
    resolveNew(response());
    await flushResponse();
    expect(render("plan").pending).toBe(false);
    expect(useStore.getState().replayPlayback).not.toBeNull();
    expect(interval).toHaveBeenCalledOnce();
  });
});

describe("the end of a replay", () => {
  const started = async () => {
    const resolve = deferred();
    render("plan").run();
    resolve(response());
    await flushResponse();
    return [...ticks.values()][0];
  };

  it("walks every run, then holds the last one on the cards", async () => {
    const step = await started();
    const frames = useStore.getState().replayPlayback!.replay.frames.length;
    expect(frames).toBe(4);
    for (let visited = 2; visited < frames; visited++) {
      step();
      expect(useStore.getState().replayPlayback).toMatchObject({ visited, paused: false });
    }
    step();
    expect(useStore.getState().replayPlayback).toMatchObject({ visited: frames, paused: true, exiting: false });
    expect(ticks.size).toBe(0);
  });

  /* Space reaches the hook as an event from the global listener; the hook
     answers with whatever its latest render holds. */
  it("pauses and resumes on Space where the walk stands", async () => {
    const step = await started();
    step();
    render("plan");
    listeners.get(TOGGLE_REPLAY_EVENT)!();
    expect(useStore.getState().replayPlayback).toMatchObject({ visited: 2, paused: true });
    expect(ticks.size).toBe(0);
    render("plan");
    listeners.get(TOGGLE_REPLAY_EVENT)!();
    expect(useStore.getState().replayPlayback).toMatchObject({ visited: 2, paused: false });
    expect(ticks.size).toBe(1);
  });

  it("clears a held replay by fading the whole trail together", async () => {
    const step = await started();
    for (let i = 0; i < 3; i++) step();
    let now = 0;
    vi.spyOn(performance, "now").mockImplementation(() => now);
    render("plan").clear();
    expect(useStore.getState().replayPlayback).toMatchObject({ visited: 4, exiting: true });
    const fadeTick = [...ticks.values()].pop()!;
    now = 120;
    fadeTick();
    expect(useStore.getState().replayPlayback!.opacity).toBeCloseTo(0.5);
    now = 240;
    fadeTick();
    expect(useStore.getState().replayPlayback).toBeNull();
    expect(ticks.size).toBe(0);
  });
});

describe("stepping a replay by hand", () => {
  const started = async () => {
    const resolve = deferred();
    render("plan").run();
    resolve(response());
    await flushResponse();
  };

  it("pauses where it is and plays on from there", async () => {
    await started();
    [...ticks.values()][0]();
    render("plan").pause();
    expect(useStore.getState().replayPlayback).toMatchObject({ visited: 2, paused: true });
    expect(ticks.size).toBe(0);
    render("plan").play();
    expect(useStore.getState().replayPlayback).toMatchObject({ visited: 2, paused: false });
    [...ticks.values()][0]();
    expect(useStore.getState().replayPlayback).toMatchObject({ visited: 3 });
  });

  /* Taking over a slice card pauses from the store, which has no timers. */
  it("stops walking when the replay is paused outside the hook", async () => {
    await started();
    useStore.getState().updateReplayPlayback({ paused: true });
    [...ticks.values()][0]();
    expect(useStore.getState().replayPlayback).toMatchObject({ visited: 1, paused: true });
    expect(ticks.size).toBe(0);
    render("plan").play();
    [...ticks.values()][0]();
    expect(useStore.getState().replayPlayback).toMatchObject({ visited: 2, paused: false });
  });

  it("narrows to the family card's slice, follows it to another, and widens on the same run", async () => {
    const S = useStore.getState;
    S().applyDSL("X = Tensor(3, 4, 4)\nY = relu(X)\n");
    S().setPlanTileAt("Y", [1, 2, 4], [0, 0, 0]);
    S().setViewCfg("Y", { projection: false });
    await started();
    render("plan").seek(4); // Y (1, 1, 0)
    render("plan").setSliceOnly(true);
    render("plan");
    const coord = () => S().replayPlayback!.replay.frames[S().replayPlayback!.visited - 1].first.coord;
    expect(S().replayPlayback).toMatchObject({ visited: 2, paused: true });
    expect(S().replayPlayback!.replay.frames).toHaveLength(2);
    expect(coord()).toEqual([1, 1, 0]);
    S().setViewCfg("Y", { sliders: [2, 0, 0] });
    render("plan");
    expect(coord()).toEqual([2, 1, 0]);
    // Playing, a move to another slice does not stop the walk.
    render("plan").play();
    S().setViewCfg("Y", { sliders: [0, 0, 0] });
    render("plan");
    expect(S().replayPlayback!.paused).toBe(false);
    expect(ticks.size).toBe(1);
    [...ticks.values()][0]();
    expect(coord()).toEqual([0, 1, 0]);
    expect(S().replayPlayback!.paused).toBe(true);
    render("plan").setSliceOnly(false);
    render("plan");
    expect(S().replayPlayback).toMatchObject({ visited: 2, whole: undefined });
    expect(S().replayPlayback!.replay.frames).toHaveLength(6);
  });

  it("plays one slice at the full replay's pace, over a second at least", () => {
    expect(replayFrameMs(64, 1, 8)).toBe(replayFrameMs(64, 1));
    expect(replayFrameMs(512, 1, 64)).toBe(replayFrameMs(512, 1));
    expect(replayFrameMs(512, 1, 8)).toBe(125);
    expect(replayFrameMs(512, 1, 1)).toBe(220);
  });

  it("uses the full replay's pace when a playing walk is kept to a slice", async () => {
    const S = useStore.getState;
    S().applyDSL("X = Tensor(8, 8, 4)\nY = relu(X)\n");
    S().setPlanTileAt("Y", [1, 1, 4], [0, 0, 0]);
    S().setViewCfg("Y", { projection: false });
    await started();
    render("plan").setSliceOnly(true);
    render("plan");
    expect(S().replayPlayback!.replay.frames).toHaveLength(8);
    expect(interval).toHaveBeenLastCalledWith(expect.any(Function), 156);
    S().setReplaySliceOnly(false);
  });

  it("seeks within the runs, pausing the walk", async () => {
    await started();
    render("plan").seek(3);
    expect(useStore.getState().replayPlayback).toMatchObject({ visited: 3, paused: true });
    expect(ticks.size).toBe(0);
    render("plan").seek(99);
    expect(useStore.getState().replayPlayback!.visited).toBe(4);
    render("plan").seek(0);
    expect(useStore.getState().replayPlayback!.visited).toBe(1);
  });

  it("plays again from the first run once the last is held", async () => {
    await started();
    render("plan").seek(4);
    render("plan").play();
    expect(useStore.getState().replayPlayback).toMatchObject({ visited: 1, paused: false });
  });

  it("ignores the controls for a replay of another tab", async () => {
    await started();
    render("plan").seek(2);
    const away = render("dependencies", false);
    away.seek(3);
    away.play();
    expect(useStore.getState().replayPlayback).toMatchObject({ visited: 2, paused: true });
  });
});

describe("replay pacing", () => {
  it("sweeps a depth-1 family in about ten seconds, no frame under 32 ms", () => {
    expect(replayFrameMs(16, 1)).toBe(220);
    expect(replayFrameMs(100, 1)).toBe(100);
    expect(replayFrameMs(512, 1)).toBe(32);
  });

  it("gives each step of a deeper replay at least 100 ms, so a long walk takes longer", () => {
    expect(replayFrameMs(16, 2)).toBe(220);
    expect(replayFrameMs(64, 2)).toBe(156);
    expect(replayFrameMs(576, 3)).toBe(100);
    expect(replayFrameMs(2048, 6)).toBe(100);
  });
});
