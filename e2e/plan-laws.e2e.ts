import type { Page } from "@playwright/test";
import type { State } from "../src/state/types";
import { act, expect, runSource, test } from "./fixtures";

const gemm = `M = 96
K = 80
N = 72
A = Tensor(M, K, dtype=float16)
B = Tensor(K, N, dtype=float16)
Y = matmul(A, B)`;

const state = (page: Page) => page.evaluate(() => {
  const s = (window as unknown as { __TILECONE__: { getState(): State } }).__TILECONE__.getState();
  return { planSteps: s.planSteps, planRates: s.planRates };
});

async function tiledGemm(page: Page): Promise<void> {
  await runSource(page, gemm);
  await act(page, "setPlanTile", "Y", [32, 24]);
  await act(page, "setPlanSteps", "Y", { chunk: { k: 16 } });
  await act(page, "setInspectorTab", "plan");
}

test("a tensor's closed forms open under its steps with their figures", async ({ page }) => {
  await tiledGemm(page);
  const laws = page.locator("details.plan-laws");
  await expect(laws).not.toHaveAttribute("open", "");
  await laws.getByText("closed forms", { exact: true }).click();
  await expect(laws).toHaveAttribute("open", "");
  const law = laws.getByText("2 · tile[M] · chunk[K] · tile[N]", { exact: true }).first();
  await expect(law).toBeVisible();
  // 2 · 32 · 16 · 24 FLOPs in one step of a full tile.
  await expect(laws.locator('[title="24,576 FLOPs"]').first()).toHaveText("= 24.6K");
});

test("the accumulator dtype is chosen by its DSL name, and the default is no declaration", async ({ page }) => {
  await tiledGemm(page);
  const select = page.getByLabel("Y accumulator dtype", { exact: true });
  const figure = page.locator(".plan-steps-figures").getByText(/^accumulator /).locator("..");
  await expect(select).toHaveValue("f32");
  await expect(figure).toContainText("3.0 KB");
  await select.selectOption({ label: "float16" });
  await expect.poll(async () => (await state(page)).planSteps.Y?.accumulator).toBe("f16");
  await expect(figure).toContainText("1.5 KB");
  await select.selectOption({ label: "float32" });
  await expect.poll(async () => (await state(page)).planSteps.Y).toEqual({ chunk: { k: 16 } });
});

test("a loop order is typed by the reduced axes' names", async ({ page }) => {
  await runSource(page, `A = Tensor(2, 3, 4, dtype=float16)
B = Tensor(3, 4, 5, dtype=float16)
C = einsum("ijk,jkl->il", A, B)`);
  await act(page, "setPlanTile", "C", [1, 5]);
  await act(page, "setInspectorTab", "plan");
  const order = page.getByLabel("C loop order", { exact: true });
  await expect(order).toHaveValue("j, k");
  await order.fill("k, j");
  await order.press("Enter");
  await expect.poll(async () => (await state(page)).planSteps.C?.order).toEqual(["k", "j"]);
  await expect(order).toHaveValue("k, j");
});

test("two stated rates give a time bound, and clearing them removes it", async ({ page }) => {
  await tiledGemm(page);
  const compute = page.getByLabel("peak FLOPs per second", { exact: true });
  const memory = page.getByLabel("memory bandwidth in bytes per second", { exact: true });
  await compute.fill("1 T");
  await compute.press("Enter");
  await memory.fill("1 G");
  await memory.press("Enter");
  await expect.poll(async () => (await state(page)).planRates).toEqual({ flopsPerSecond: 1e12, bytesPerSecond: 1e9 });
  await expect(page.locator(".plan-time")).toContainText("time ≥");
  await expect(page.getByText(/A lower bound under the stated rates, not a run time/)).toBeVisible();
  for (const field of [compute, memory]) {
    await field.fill("");
    await field.press("Enter");
  }
  await expect.poll(async () => (await state(page)).planRates).toEqual({});
  await expect(page.locator(".plan-time")).toHaveCount(0);
});

test("the sweep keeps a declared accumulator dtype in the rows it installs", async ({ page }) => {
  await tiledGemm(page);
  await act(page, "setPlanSteps", "Y", { chunk: { k: 16 }, accumulator: "f16" });
  await page.getByRole("button", { name: "these tensors", exact: true }).click();
  const table = page.getByRole("table", { name: "plans within the budget" });
  await expect(table).toBeVisible();
  await table.getByRole("button", { name: "use", exact: true }).first().click();
  await expect.poll(async () => (await state(page)).planSteps.Y?.accumulator).toBe("f16");
  await expect(table.locator(".plan-sweep-row.current")).toHaveCount(1);
});
