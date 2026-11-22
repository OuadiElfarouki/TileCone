/**
 * A Worker that records what it is sent and answers only when a test says so,
 * for the asynchronous store and Worker-client tests. Install it with
 * `vi.stubGlobal("Worker", FakeWorker)` and reset `instances` before each test.
 */

import type { AnalysisRequest, AnalysisResponse } from "../../src/worker/analysis-protocol";

export class FakeWorker {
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

  postMessage(message: AnalysisRequest): void {
    this.messages.push(message);
  }

  terminate(): void {
    this.terminated = true;
  }

  respond(response: AnalysisResponse): void {
    this.onmessage?.({ data: response } as MessageEvent<AnalysisResponse>);
  }
}
