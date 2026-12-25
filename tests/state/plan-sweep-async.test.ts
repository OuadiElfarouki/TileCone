import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { sweepArtifact } from "../../src/worker/analysis-jobs";
import { compileArtifact } from "../../src/worker/layout-jobs";
import { FakeWorker } from "./fake-worker";

const DSL = "A = Tensor(4, 4)\nB = Tensor(4, 4)\nY = matmul(A, B)\n";
const REPLACEMENT = "X = Tensor(4, 4)\nY = relu(X)\n";

beforeEach(() => {
  vi.resetModules();
  FakeWorker.instances = [];
  vi.stubGlobal("Worker", FakeWorker);
});
afterEach(() => { vi.unstubAllGlobals(); });

describe("asynchronous sweep cancellation", () => {
  // The draft is edited while a build is in flight, so the store discards the
  // build. It must not end work on the graph still shown.
  it("keeps the current sweep running when a build it discards arrives", async () => {
    const { useStore } = await import("../../src/state/store");
    const state = () => useStore.getState();
    state().applyDSL(DSL);
    expect(state().dslText).toBe(DSL);
    const graph = state().resolved;
    const sweeping = state().runSweep("all");
    const sweepWorker = FakeWorker.instances.find((worker) => worker.name === "tilecone-sweep")!;
    expect(state().sweep.status).toBe("running");
    const building = state().applyDSLAsync(REPLACEMENT);
    state().setDraftText(`${REPLACEMENT}# changed\n`);
    const compileWorker = FakeWorker.instances.find((worker) => worker.name === "tilecone-compile")!;
    const request = compileWorker.messages.find((message) => message.kind === "compile")!;
    const compiled = compileArtifact(REPLACEMENT);
    if (!compiled.ok) throw new Error(compiled.diagnostics[0].message);
    compileWorker.respond({ id: request.id, kind: "compile", result: {
      ok: true, graphId: 7, artifact: compiled.artifact,
    } });
    await expect(building).resolves.toBe(false);
    expect(sweepWorker.terminated).toBe(false);
    expect(state().resolved).toBe(graph);
    expect(state().sweep).toEqual({ status: "running", scope: "all" });

    const sweepRequest = sweepWorker.messages.find((message) => message.kind === "sweep")!;
    const result = sweepArtifact(graph!, { budget: state().planBudget });
    sweepWorker.respond({ id: sweepRequest.id, kind: "sweep", result });
    await sweeping;
    expect(state().sweep).toMatchObject({ status: "done", scope: "all", result });
  });

  it("ends the current sweep when a build is installed", async () => {
    const { useStore } = await import("../../src/state/store");
    const state = () => useStore.getState();
    state().applyDSL(DSL);
    const sweeping = state().runSweep("all");
    const sweepWorker = FakeWorker.instances.find((worker) => worker.name === "tilecone-sweep")!;
    const building = state().applyDSLAsync(REPLACEMENT);
    const compileWorker = FakeWorker.instances.find((worker) => worker.name === "tilecone-compile")!;
    const request = compileWorker.messages.find((message) => message.kind === "compile")!;
    const compiled = compileArtifact(REPLACEMENT);
    if (!compiled.ok) throw new Error(compiled.diagnostics[0].message);
    compileWorker.respond({ id: request.id, kind: "compile", result: {
      ok: true, graphId: 7, artifact: compiled.artifact,
    } });
    await expect(building).resolves.toBe(true);
    await sweeping;
    expect(sweepWorker.terminated).toBe(true);
    expect(state().dslText).toBe(REPLACEMENT);
    expect(state().sweep).toEqual({ status: "idle" });
  });

  it("does not let a cancelled sweep reset a newer sweep", async () => {
    const { useStore } = await import("../../src/state/store");
    const state = () => useStore.getState();
    state().applyDSL(DSL);
    expect(state().dslText).toBe(DSL);
    const first = state().runSweep("all");
    const second = state().runSweep("current");
    await first;
    expect(state().sweep).toEqual({ status: "running", scope: "current" });
    const workers = FakeWorker.instances.filter((entry) => entry.name === "tilecone-sweep");
    const worker = workers[workers.length - 1];
    const request = worker.messages.find((message) => message.kind === "sweep")!;
    const result = sweepArtifact(state().resolved!, { budget: state().planBudget });
    worker.respond({ id: request.id, kind: "sweep", result });
    await second;
    expect(state().sweep).toMatchObject({ status: "done", scope: "current", result });
  });
});
