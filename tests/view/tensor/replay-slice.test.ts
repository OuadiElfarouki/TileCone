import { beforeEach, describe, expect, it } from "vitest";
import { tilePlan } from "../../../src/core/plan/plan";
import { familyReplay, type FamilyReplay, type ReplayFrame } from "../../../src/core/plan/replay";
import { box, fromBox, type Box, type Region } from "../../../src/core/region";
import { compileDSL } from "../../../src/parse/compiler";
import { useStore } from "../../../src/state/store";
import { followedSliders, replaySliders } from "../../../src/view/tensor/replay-slice";

const SOURCE = `A = Tensor(batch=2, head=4, m=8, k=4)
W = Tensor(batch=2, head=4, k=4, n=8)
C = matmul(A, W)
`;
const at = (...sliders: number[]) => ({ sliders });

describe("the slice a replay shows", () => {
  const { resolved } = compileDSL(SOURCE);
  const plan = tilePlan(resolved, { C: [1, 1, 4, 8] });
  const replay = familyReplay(plan, { tensorId: "C", coord: [0, 0, 0, 0] });
  const shape = [2, 4, 8, 8];

  it("shows every run's tile, turning the head and then the batch, on output and operands alike", () => {
    replay.frames.forEach((frame, i) => {
      const [batch, head] = frame.first.coord;
      for (const id of ["C", "A", "W"])
        expect(replaySliders(replay, i + 1, id, shape, at(0, 0, 0, 0))).toEqual([batch, head, 0, 0]);
    });
    expect(replay.frames).toHaveLength(16);
  });

  it("follows the axes the card hides, whichever plane it draws", () => {
    const last = replay.frames.length;
    expect(replaySliders(replay, last, "C", shape, { sliders: [0, 0, 0, 0], axes: [1, 3] })).toEqual([1, 0, 4, 0]);
  });
});

describe("choosing among the slices a run covers", () => {
  const region = (...boxes: Box[]): Region => ({ boxes, exact: true, reasons: [] });
  const replayOf = (...reads: (Region | null)[]): FamilyReplay => ({
    task: { tensorId: "Y", coord: [0] }, depth: 1, tasks: reads.length, steps: reads.length,
    stepTensors: ["Y"], scope: { of: "family" },
    frames: reads.map((read): ReplayFrame => ({
      first: { tensorId: "Y", coord: [0] }, last: { tensorId: "Y", coord: [0] }, tasks: 1, steps: 1,
      firstPath: [], lastPath: [], region: fromBox(box([0, 1])), walked: new Map(),
      reach: new Map(read ? [["X", { region: read, shared: null, level: 1 }]] : []),
    })),
  });
  const shape = [4, 4, 8, 8];
  const slice = (b: [number, number], h: [number, number]) => box(b, h, [0, 8], [0, 8]);

  it("keeps the reader's slice while the run covers it", () => {
    expect(replaySliders(replayOf(region(slice([0, 4], [0, 4]))), 1, "X", shape, at(2, 3, 0, 0))).toEqual([2, 3, 0, 0]);
    // On one axis only: the head is the reader's, the batch is the run's.
    expect(replaySliders(replayOf(region(slice([1, 2], [0, 4]))), 1, "X", shape, at(0, 3, 0, 0))).toEqual([1, 3, 0, 0]);
  });

  it("never combines indices of different boxes into a slice that holds nothing", () => {
    const run = region(slice([1, 2], [0, 1]), slice([0, 1], [3, 4]));
    // (0, 0) is covered axis by axis, and by neither box.
    expect(replaySliders(replayOf(run), 1, "X", shape, at(0, 0, 0, 0))).toEqual([0, 3, 0, 0]);
  });

  it("holds the last slice through runs that miss the tensor, and is unset before the first", () => {
    const replay = replayOf(null, region(slice([2, 3], [1, 2])), null, region());
    expect([1, 2, 3, 4].map((visited) => replaySliders(replay, visited, "X", shape, at(0, 0, 0, 0))))
      .toEqual([null, [2, 1, 0, 0], [2, 1, 0, 0], [2, 1, 0, 0]]);
  });
});

describe("a card following a replay in the store", () => {
  const S = () => useStore.getState();
  const shown = (id: string) => followedSliders(S(), id, S().resolved!.tensors[id].resolved, S().viewCfgs[id]);

  beforeEach(() => {
    S().applyDSL(SOURCE);
    S().setInspectorTab("plan");
    S().setReuseLens(null);
    S().setPlanTileAt("C", [1, 1, 4, 8], [0, 0, 0, 0]);
    for (const id of ["A", "C"]) S().setViewCfg(id, { projection: false });
    const plan = S().plan!;
    S().setReplayPlayback({
      replay: familyReplay(plan, S().planTask!), plan, visited: 3, paused: false, exiting: false, opacity: 1,
    });
  });

  it("leaves the stored view alone, so the reader's slice is back when it clears", () => {
    const before = S().viewCfgs;
    expect(shown("C")).toEqual([0, 1, 0, 0]);
    S().updateReplayPlayback({ visited: 16 });
    expect(shown("C")).toEqual([1, 3, 0, 0]);
    expect(S().viewCfgs).toBe(before);
    S().setReplayPlayback(null);
    expect(shown("C")).toBeNull();
  });

  it("does not turn projected or unfolded cards, a card under the lens, or any card outside Plan", () => {
    expect(shown("W")).toBeNull(); // projected
    S().setReuseLens({ view: "plan", nodeId: "n", tensorId: "A" });
    expect(shown("A")).toBeNull();
    expect(shown("C")).not.toBeNull();
    S().setViewCfg("C", { unfold: "across" });
    expect(shown("C")).toBeNull();
    S().setInspectorTab("dependencies");
    expect(shown("A")).toBeNull();
  });

  it("gives a card to the reader who chooses a slice, until the replay moves", () => {
    S().setViewCfg("C", { sliders: [1, 1, 0, 0] });
    expect(S().replayPlayback).toMatchObject({ visited: 3, paused: true });
    expect(shown("C")).toBeNull();
    expect(shown("A")).toEqual([0, 1, 0, 0]); // the others hold the run
    S().updateReplayPlayback({ paused: false, visited: 3 });
    expect(shown("C")).toBeNull();
    S().updateReplayPlayback({ visited: 4 });
    expect(shown("C")).toEqual([0, 1, 0, 0]);
    expect(S().viewCfgs.C.sliders).toEqual([1, 1, 0, 0]);
  });

  it("does not pause for a position on a card the replay is not turning", () => {
    S().setViewCfg("W", { sliders: [1, 0, 0, 0] });
    expect(S().replayPlayback!.paused).toBe(false);
  });
});
