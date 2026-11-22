/**
 * The plan's evaluation follows the plan (`State.planEvaluation`): the store
 * starts it on every change of plan, runs it in the query Worker where there is
 * one, drops an answer about a tiling no longer current, and asks again when the
 * lane cancels it.
 */

import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { planReport } from "../../src/core/plan/interfaces";
import { planArtifact } from "../../src/worker/analysis-jobs";
import type { AnalysisRequest, AnalysisResponse } from "../../src/worker/analysis-protocol";

const DSL = "A = Tensor(4, 8)\nB = Tensor(8, 4)\nY = matmul(A, B)\n";
// 32 x 32 tiles of one element each: 1024 tasks, above AUTO_PLAN_TASKS.
const LARGE = "A = Tensor(32, 8)\nB = Tensor(8, 32)\nY = matmul(A, B)\n";

class FakeWorker {
  static instances: FakeWorker[] = [];
  readonly messages: AnalysisRequest[] = [];
  readonly name: string;
  terminated = false;
  onmessage: ((event: MessageEvent<AnalysisResponse>) => void) | null = null;
  onerror: ((event: ErrorEvent) => void) | null = null;

  constructor(_url: URL, options?: WorkerOptions) {
    this.name = options?.name ?? "";
    FakeWorker.instances.push(this);
  }
  postMessage(message: AnalysisRequest): void { this.messages.push(message); }
  terminate(): void { this.terminated = true; }
  respond(response: AnalysisResponse): void {
    this.onmessage?.({ data: response } as MessageEvent<AnalysisResponse>);
  }
}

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
