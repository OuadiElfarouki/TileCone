/**
 * The Plan view's closed forms, loop order and accumulator controls, and the
 * time bound, rendered from the live test store.
 */

import { beforeEach, describe, expect, it, vi } from "vitest";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { TensorLaws } from "../../../src/components/inspector/PlanLaws";
import { PlanRates } from "../../../src/components/inspector/PlanBudgetRates";
import { TensorSteps } from "../../../src/components/inspector/PlanSteps";
import { planReport } from "../../../src/core/plan/interfaces";
import { useStore } from "../../../src/state/store";

vi.mock("../../../src/state/store", async (importOriginal) => {
  const actual = await importOriginal<typeof import("../../../src/state/store")>();
  return { ...actual, useStore: Object.assign(
    (selector: (state: ReturnType<typeof actual.useStore.getState>) => unknown) => selector(actual.useStore.getState()),
    actual.useStore
  ) };
});

const S = () => useStore.getState();
const GEMM = "M = 96\nK = 80\nN = 72\nA = Tensor(M, K, dtype=float16)\nB = Tensor(K, N, dtype=float16)\nY = matmul(A, B)\n";
const EINSUM = 'A = Tensor(2, 3, 4, dtype=float16)\nB = Tensor(3, 4, 5, dtype=float16)\nC = einsum("ijk,jkl->il", A, B)\n';

const tensorId = (name: string) => Object.values(S().resolved!.tensors).find((t) => t.name === name)!.id;

describe("a tensor's closed forms", () => {
  beforeEach(() => {
    S().applyDSL(GEMM);
    S().setPlanTile(tensorId("Y"), [32, 24]);
    S().setPlanSteps(tensorId("Y"), { chunk: { k: 16 } });
  });

  it("lists a full tile's laws under their condition, and the family's sums", () => {
    const html = renderToStaticMarkup(createElement(TensorLaws, { plan: S().plan!, tensorId: tensorId("Y") }));
    expect(html).toContain("<summary");
    expect(html).toContain("closed forms");
    expect(html).toContain("a full tile and chunk");
    expect(html).toContain("Holds where ");
    expect(html).toContain("the whole tensor");
    expect(html).toContain("2 · tile[M] · chunk[K] · tile[N]");
    // 2 · 32 · 16 · 24 FLOPs per step, exact on hover.
    expect(html).toContain('title="24,576 FLOPs"');
    expect(html).not.toContain("No tile of this tiling is full");
  });

  it("says there is no figure where no tile is full", () => {
    S().setPlanTile(tensorId("Y"), [128, 24]);
    const html = renderToStaticMarkup(createElement(TensorLaws, { plan: S().plan!, tensorId: tensorId("Y") }));
    expect(html).toContain("No tile of this tiling is full, so these have no figure here.");
  });
});

describe("loop order and accumulator controls", () => {
  it("offers the accumulator dtypes by their DSL names, and no order for one reduced axis", () => {
    S().applyDSL(GEMM);
    S().setPlanTile(tensorId("Y"), [32, 24]);
    const html = renderToStaticMarkup(createElement(TensorSteps, { plan: S().plan!, tensorId: tensorId("Y") }));
    expect(html).toContain('aria-label="Y accumulator dtype"');
    expect(html).toContain(">float16</option>");
    expect(html).toContain(">float32</option>");
    expect(html).not.toContain("loop order");
  });

  it("shows the order field, in loop order, where there are several reduced axes", () => {
    S().applyDSL(EINSUM);
    const id = tensorId("C");
    S().setPlanTile(id, [1, 5]);
    const render = () => renderToStaticMarkup(createElement(TensorSteps, { plan: S().plan!, tensorId: id }));
    expect(render()).toContain('aria-label="C loop order"');
    expect(render()).toContain('value="j, k"');
    S().setPlanSteps(id, { order: ["k", "j"] });
    expect(render()).toContain('value="k, j"');
  });
});

describe("the time bound", () => {
  beforeEach(() => {
    S().applyDSL(GEMM);
    S().setPlanTile(tensorId("Y"), [32, 24]);
    S().setPlanRates({});
  });

  const render = () => renderToStaticMarkup(createElement(PlanRates, { total: planReport(S().plan!).total! }));

  it("shows the fields and no bound while no rate is stated", () => {
    const html = render();
    expect(html).toContain('aria-label="peak FLOPs per second"');
    expect(html).toContain('value="unset"');
    expect(html).not.toContain("time ");
  });

  it("states a lower bound and the condition it holds under", () => {
    S().setPlanRates({ flopsPerSecond: 1e12, bytesPerSecond: 1e9 });
    const html = render();
    expect(html).toContain('value="1 TFLOP/s"');
    expect(html).toContain('value="1 GB/s"');
    expect(html).toMatch(/time ≥ [\d.]+ [mµn]?s/);
    expect(html).toContain("compute ≥");
    expect(html).toContain("memory ≥");
    expect(html).toContain("A lower bound under the stated rates, not a run time");
  });

  it("says when only one rate is stated", () => {
    S().setPlanRates({ flopsPerSecond: 1e12 });
    expect(render()).toContain("Partial: no memory rate is stated, and its term could raise the bound");
  });

  it("spreads the compute rate over the preset's SM count until one is stated", () => {
    S().setPlanRates({ flopsPerSecond: 1e12 });
    let html = render();
    expect(html).toContain('aria-label="streaming multiprocessors"');
    expect(html).toContain('value="188 (preset)"');
    expect(html).toContain("÷ 188 SMs (RTX PRO 6000 Blackwell Workstation Edition)");
    S().setPlanRates({ flopsPerSecond: 1e12, sms: 132 });
    html = render();
    expect(html).toContain('value="132"');
    expect(html).toContain("÷ 132 SMs (stated)");
  });
});
