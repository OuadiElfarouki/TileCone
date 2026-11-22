/**
 * The plan's evaluation follows the plan (`State.planEvaluation`): the store
 * starts it on every change of plan, runs it in the query Worker where there is
 * one, drops an answer about a tiling no longer current, and asks again when the
 * lane cancels it.
 */

import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { planReport } from "../../src/core/plan/interfaces";
import { planArtifact, replayArtifact } from "../../src/worker/analysis-jobs";
import type { AnalysisRequest } from "../../src/worker/analysis-protocol";
import { FakeWorker } from "./fake-worker";

const DSL = "A = Tensor(4, 8)\nB = Tensor(8, 4)\nY = matmul(A, B)\n";
// 32 x 32 tiles of one element each: 1024 tasks, above AUTO_PLAN_TASKS.
const LARGE = "A = Tensor(32, 8)\nB = Tensor(8, 32)\nY = matmul(A, B)\n";

const queryWorker = () => FakeWorker.instances.filter((w) => w.name === "tilecone-query").slice(-1)[0];
const planRequests = () =>
  FakeWorker.instances
    .filter((w) => w.name === "tilecone-query")
    .flatMap((w) => w.messages.filter((m): m is Extract<AnalysisRequest, { kind: "plan" }> => m.kind === "plan"));
/** Answer the latest plan job as the Worker would. */
const answer = (graph: Parameters<typeof planArtifact>[0]) => {
  const worker = queryWorker();
  const request = planRequests().slice(-1)[0];
  const result = planArtifact(graph, request.tiles);
  worker.respond({ id: request.id, kind: "plan", result });
  return result;
};
const settle = () => new Promise((resolve) => setTimeout(resolve, 0));

describe("without a Worker", () => {
  it("has evaluated the plan when the edit returns, and keeps the report through a steps edit", async () => {
    const { useStore } = await import("../../src/state/store");
    const S = () => useStore.getState();
    S().applyDSL(DSL);
    expect(S().planEvaluation).toEqual({ status: "idle" });
    S().setPlanTile("Y", [2, 2]);
    const evaluation = S().planEvaluation;
    expect(evaluation).toMatchObject({ status: "done", report: planReport(S().plan!) });
    S().setPlanSteps("Y", { chunk: { k: 4 } });
    expect(S().planSteps.Y).toBeDefined();
    expect(S().planEvaluation).toBe(evaluation);
    S().setPlanTile("Y", null);
    expect(S().planEvaluation).toEqual({ status: "idle" });
  });
});

describe("with a Worker", () => {
  beforeEach(() => {
    vi.resetModules();
    FakeWorker.instances = [];
    vi.stubGlobal("Worker", FakeWorker);
  });
  afterEach(() => { vi.unstubAllGlobals(); });

  it("runs the evaluation in the query Worker, once per tiling", async () => {
    const { useStore } = await import("../../src/state/store");
    const S = () => useStore.getState();
    S().applyDSL(DSL);
    S().setPlanTile("Y", [2, 2]);
    expect(S().planEvaluation.status).toBe("running");
    expect(planRequests()).toHaveLength(1);
    expect(planRequests()[0].tiles).toEqual({ Y: [2, 2] });
    // A steps edit changes the plan but not its report: no second job.
    S().setPlanSteps("Y", { chunk: { k: 4 } });
    expect(planRequests()).toHaveLength(1);
    const report = answer(S().resolved!);
    await settle();
    expect(S().planEvaluation).toMatchObject({ status: "done", report });
  });

  it("drops an answer about an earlier tiling", async () => {
    const { useStore } = await import("../../src/state/store");
    const S = () => useStore.getState();
    S().applyDSL(DSL);
    S().setPlanTile("Y", [2, 2]);
    const first = queryWorker();
    const firstRequest = planRequests()[0];
    S().setPlanTile("Y", [4, 4]);
    // The second job superseded the first on the lane; an answer to it lands nowhere.
    first.respond({ id: firstRequest.id, kind: "plan", result: planArtifact(S().resolved!, firstRequest.tiles) });
    await settle();
    expect(S().planEvaluation).toMatchObject({ status: "running", tiles: { Y: [4, 4] } });
    const report = answer(S().resolved!);
    await settle();
    expect(S().planEvaluation).toMatchObject({ status: "done", tiles: { Y: [4, 4] }, report });
  });

  it("asks again when the lane cancels a job still wanted", async () => {
    const { useStore } = await import("../../src/state/store");
    const { replayInWorker } = await import("../../src/state/analysis-worker-client");
    const S = () => useStore.getState();
    S().applyDSL(DSL);
    S().setPlanTile("Y", [2, 2]);
    // Another query on the lane cancels the evaluation.
    void replayInWorker({
      graphId: null, graph: S().resolved!, tiles: { Y: [2, 2] }, task: { tensorId: "Y", coord: [0, 0] }, depth: 1,
    }).catch(() => undefined);
    await settle();
    expect(planRequests()).toHaveLength(2);
    expect(S().planEvaluation.status).toBe("running");
    const report = answer(S().resolved!);
    await settle();
    expect(S().planEvaluation).toMatchObject({ status: "done", report });
  });

  it("evaluates a large plan only on request", async () => {
    const { useStore } = await import("../../src/state/store");
    const S = () => useStore.getState();
    S().applyDSL(LARGE);
    S().setPlanTile("Y", [1, 1]);
    expect(S().planEvaluation).toEqual({ status: "idle" });
    expect(planRequests()).toHaveLength(0);
    void S().evaluatePlan(true);
    expect(S().planEvaluation.status).toBe("running");
    const report = answer(S().resolved!);
    await settle();
    expect(S().planEvaluation).toMatchObject({ status: "done", report });
  });

  it("evaluates a large tiling again when an undo comes back to it", async () => {
    const { useStore } = await import("../../src/state/store");
    const S = () => useStore.getState();
    S().applyDSL(LARGE);
    S().setPlanTile("Y", [1, 1]);
    void S().evaluatePlan(true);
    answer(S().resolved!);
    await settle();
    S().setPlanTile("Y", [1, 2]);
    expect(S().planEvaluation).toEqual({ status: "idle" });
    S().undoWorkspace();
    expect(S().planTiles.Y).toEqual([1, 1]);
    expect(S().planEvaluation.status).toBe("running");
  });

  it("drops an answer about a graph that was replaced", async () => {
    const { useStore } = await import("../../src/state/store");
    const S = () => useStore.getState();
    S().applyDSL(DSL);
    S().setPlanTile("Y", [2, 2]);
    const worker = queryWorker();
    const request = planRequests()[0];
    const graph = S().resolved!;
    S().applyDSL(DSL.replace("Tensor(4, 8)", "Tensor(8, 8)").replace("Tensor(8, 4)", "Tensor(8, 8)"));
    expect(S().resolved).not.toBe(graph);
    worker.respond({ id: request.id, kind: "plan", result: planArtifact(graph, request.tiles) });
    await settle();
    expect(S().planEvaluation.status === "done" && S().planEvaluation).toBe(false);
  });

  it("keeps a failure until it is asked again, and a steps edit is not asking", async () => {
    const { useStore } = await import("../../src/state/store");
    const S = () => useStore.getState();
    S().applyDSL(DSL);
    S().setPlanTile("Y", [2, 2]);
    const request = planRequests()[0];
    queryWorker().respond({ id: request.id, kind: "error", message: "out of memory" });
    await settle();
    expect(S().planEvaluation).toMatchObject({ status: "failed", message: "out of memory" });
    S().setPlanSteps("Y", { chunk: { k: 4 } });
    expect(planRequests()).toHaveLength(1);
    expect(S().planEvaluation).toMatchObject({ status: "failed" });
    void S().evaluatePlan(true);
    expect(planRequests()).toHaveLength(2);
    expect(S().planEvaluation.status).toBe("running");
  });
});

describe("the replay job, which shares the query lane", () => {
  beforeEach(() => {
    vi.resetModules();
    FakeWorker.instances = [];
    vi.stubGlobal("Worker", FakeWorker);
  });
  afterEach(() => { vi.unstubAllGlobals(); });

  const replayRequests = () =>
    FakeWorker.instances
      .filter((w) => w.name === "tilecone-query")
      .flatMap((w) => w.messages.filter((m): m is Extract<AnalysisRequest, { kind: "replay" }> => m.kind === "replay"));
  const answerReplay = (graph: Parameters<typeof replayArtifact>[0]) => {
    const request = replayRequests().slice(-1)[0];
    const result = replayArtifact(graph, request.tiles, request.task, request.depth);
    queryWorker().respond({ id: request.id, kind: "replay", result });
    return result;
  };
  /** A plan in the Plan view with a task inspected, its evaluation answered. */
  const inspecting = async (src = DSL, tile = [2, 2]) => {
    const { useStore } = await import("../../src/state/store");
    const S = () => useStore.getState();
    S().applyDSL(src);
    S().setPlanTile("Y", tile);
    S().selectPlanTask({ tensorId: "Y", coord: [0, 0] });
    S().setInspectorTab("plan");
    if (S().planEvaluation.status === "running") answer(S().resolved!);
    await settle();
    return S;
  };

  it("resolves with the frames while the view still asks for them", async () => {
    const S = await inspecting();
    const replaying = S().computeReplay();
    expect(S().replayJob).toMatchObject({ status: "running", task: { tensorId: "Y", coord: [0, 0] }, depth: 1 });
    const result = answerReplay(S().resolved!);
    await expect(replaying).resolves.toEqual(result);
    expect(S().replayJob).toEqual({ status: "idle" });
  });

  it("is not computed while the plan is being evaluated", async () => {
    const { useStore } = await import("../../src/state/store");
    const S = () => useStore.getState();
    S().applyDSL(DSL);
    S().setPlanTile("Y", [2, 2]);
    S().selectPlanTask({ tensorId: "Y", coord: [0, 0] });
    S().setInspectorTab("plan");
    expect(S().planEvaluation.status).toBe("running");
    await expect(S().computeReplay()).resolves.toBeNull();
    expect(replayRequests()).toHaveLength(0);
  });

  it("holds off a requested evaluation of the same plan while it runs", async () => {
    const S = await inspecting(LARGE, [1, 1]);
    expect(S().planEvaluation).toEqual({ status: "idle" });
    void S().computeReplay();
    void S().evaluatePlan(true);
    expect(planRequests()).toHaveLength(0);
    expect(S().replayJob.status).toBe("running");
  });

  it("drops its answer, and its job, once the view shows another task", async () => {
    const S = await inspecting();
    const replaying = S().computeReplay();
    S().selectPlanTask({ tensorId: "Y", coord: [1, 1] });
    answerReplay(S().resolved!);
    await expect(replaying).resolves.toBeNull();
    expect(S().replayJob).toEqual({ status: "idle" });
  });

  it("asks again when the lane cancels it while still asked", async () => {
    const S = await inspecting();
    const { planInWorker } = await import("../../src/state/analysis-worker-client");
    const replaying = S().computeReplay();
    void planInWorker({ graphId: null, graph: S().resolved!, tiles: { Y: [2, 2] } }).catch(() => undefined);
    await settle();
    expect(replayRequests()).toHaveLength(2);
    const result = answerReplay(S().resolved!);
    await expect(replaying).resolves.toEqual(result);
  });

  it("keeps a failure about the task it was asked for", async () => {
    const S = await inspecting();
    const replaying = S().computeReplay();
    const request = replayRequests()[0];
    queryWorker().respond({ id: request.id, kind: "error", message: "too deep" });
    await expect(replaying).resolves.toBeNull();
    expect(S().replayJob).toMatchObject({ status: "failed", message: "too deep", task: { coord: [0, 0] } });
  });
});
