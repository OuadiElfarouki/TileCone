import type { State } from "../src/state/types";
import { act, expect, runSource, test } from "./fixtures";

const gemm = `A = Tensor(8, 8, dtype=float16)
B = Tensor(8, 8, dtype=float16)
Y = matmul(A, B)`;

test("budget edits keep exact bytes through Enter, blur and restored values", async ({ page }) => {
  await act(page, "setInspectorTab", "plan");
  const step = page.getByLabel("bytes a task may hold of its operands per step", { exact: true });
  const accumulator = page.getByLabel("bytes an accumulator may take", { exact: true });
  for (const field of [step, accumulator]) {
    await field.fill("99999");
    await field.press("Enter");
    await field.press("Tab");
  }
  const budget = () => page.evaluate(() =>
    (window as unknown as { __TILECONE__: { getState(): State } }).__TILECONE__.getState().planBudget);
  expect(await budget()).toEqual({ stepBytes: 99999, accumulatorBytes: 99999 });
  await act(page, "setPlanBudget", { stepBytes: 123457, accumulatorBytes: 234569 });
  for (const field of [step, accumulator]) {
    await field.focus();
    await field.press("Tab");
  }
  expect(await budget()).toEqual({ stepBytes: 123457, accumulatorBytes: 234569 });
  await accumulator.fill("none");
  await accumulator.press("Tab");
  expect(await budget()).toEqual({ stepBytes: 123457 });
});

test("an empty planned family renders its zero payload", async ({ page }) => {
  await runSource(page, "X = Tensor(4, 8)\nY = X[0:0, :]");
  await act(page, "setPlanTile", "Y", [1, 1]);
  await act(page, "setInspectorTab", "plan");
  await expect(page.getByText("largest step 0 B", { exact: false })).toBeVisible();
});

test("step overflow is visible and an unsafe chunk edit is marked invalid", async ({ page }) => {
  await runSource(page, 'A = Tensor(100000001)\nB = Tensor(100000003)\nY = einsum("i,j->", A, B)');
  await act(page, "setPlanTile", "Y", []);
  await act(page, "selectPlanTask", { tensorId: "Y", coord: [] });
  await act(page, "setInspectorTab", "plan");
  await expect(page.getByText("· unknown FLOP", { exact: true })).toHaveAttribute("title", "FLOP count exceeds safe integer range");

  const i = page.getByLabel("Y chunk along i", { exact: true });
  const j = page.getByLabel("Y chunk along j", { exact: true });
  await i.fill("1");
  await i.press("Enter");
  await expect(page.getByText("100000001 steps per task", { exact: true })).toBeVisible();
  await j.fill("1");
  await j.press("Enter");
  await expect(j).toHaveAttribute("aria-invalid", "true");
  await expect(page.getByText("100000001 steps per task", { exact: true })).toBeVisible();
});

test("a step over the budget is brought within it by the chunk offered beside it", async ({ page }) => {
  await act(page, "setPlanTile", "C", [64, 64]);
  await act(page, "setInspectorTab", "plan");
  const row = page.locator(".plan-steps");
  const chunk = page.getByLabel("C chunk along K", { exact: true });
  await expect(row.getByText("over", { exact: true })).toBeVisible();
  await expect(row.getByText("chunk K 256 fits: 2 steps of up to 64.0 KB", { exact: true })).toBeVisible();
  const use = page.getByRole("button", { name: "use the chunk that fits for C" });
  await expect(use).toHaveAttribute("title", /of the power-of-two chunks, the fewest steps/);
  await use.click();
  await expect(chunk).toHaveValue("256");
  await expect(row.getByText("2 steps per task", { exact: true })).toBeVisible();
  await expect(row.getByText("within", { exact: true })).toBeVisible();
  await expect(row.locator(".plan-fit")).toHaveCount(0);
  // One plan edit, so one undo.
  await act(page, "undoWorkspace");
  await expect(chunk).toHaveValue("all");
  await expect(row.getByText("over", { exact: true })).toBeVisible();
  await expect(row.locator(".plan-fit")).toHaveAttribute("data-fit", "fits");
  // A budget the step is within leaves nothing to offer.
  await act(page, "setPlanBudget", { stepBytes: 128 * 1024 });
  await expect(row.getByText("within", { exact: true })).toBeVisible();
  await expect(row.locator(".plan-fit")).toHaveCount(0);
});

test("a step no chunk brings within the budget says what one still reads", async ({ page }) => {
  await act(page, "setPlanBudget", { stepBytes: 1023 });
  await act(page, "setPlanTile", "C", [256, 256]);
  await act(page, "setInspectorTab", "plan");
  await expect(page.getByText("no chunk fits: at chunk 1 a step still reads 1.0 KB", { exact: true })).toBeVisible();
  await expect(page.getByRole("button", { name: /use the chunk that fits/ })).toHaveCount(0);
});

test("the budget suggestion opens the search and moves keyboard focus to it", async ({ page }) => {
  await act(page, "setPlanTile", "C", [64, 64]);
  await act(page, "setInspectorTab", "plan");
  const explore = page.getByRole("button", { name: "explore alternatives", exact: true });
  const heading = page.getByRole("button", { name: "Plans within the budget" });
  await expect(explore).toBeVisible();
  await expect(heading).toHaveAttribute("aria-expanded", "false");
  await explore.focus();
  await explore.press("Enter");
  await expect(heading).toHaveAttribute("aria-expanded", "true");
  await expect(heading).toBeFocused();
  await expect(page.getByRole("button", { name: "these tensors" })).toBeVisible();
  // Opening the search leaves the choice to the reader and does not run it.
  await expect(page.getByRole("button", { name: "stop", exact: true })).toHaveCount(0);
  await heading.press("Enter");
  await expect(heading).toHaveAttribute("aria-expanded", "false");
  await explore.focus();
  await explore.press("Space");
  await expect(heading).toBeFocused();
  await expect(heading).toHaveAttribute("aria-expanded", "true");
});

test("the chunk search follows the row's own paint, and survives steps past the safe range", async ({ page }) => {
  await act(page, "setInspectorTab", "plan");
  // What the page holds as a frame is about to paint: the figure, without waiting for the search.
  const first = await page.evaluate(async () => {
    (window as unknown as { __TILECONE__: { getState(): State } }).__TILECONE__.getState().setPlanTile("C", [64, 64]);
    for (;;) {
      await new Promise(requestAnimationFrame);
      if (document.querySelector(".plan-steps-figures")) return document.querySelector(".plan-fit") === null;
    }
  });
  expect(first).toBe(true);
  await expect(page.locator(".plan-fit")).toHaveAttribute("data-fit", "fits");

  await runSource(page, 'A = Tensor(100000001)\nB = Tensor(100000003)\nY = einsum("i,j->", A, B)');
  await act(page, "setPlanBudget", { stepBytes: 4096 });
  await act(page, "setPlanTile", "Y", []);
  await act(page, "setInspectorTab", "plan");
  await expect(page.getByText("chunks not all checked: there are more of them than are tried", { exact: true })).toBeVisible();
  // One that fits, of the chunks tried: the button does not call it the fewest steps there are.
  await act(page, "setPlanBudget", { stepBytes: 99 * 1024 });
  await expect(page.getByRole("button", { name: "use the chunk that fits for Y" })).toHaveAttribute("title", /others may take fewer/);
});

test("a sweep row stops being current when its accumulator changes", async ({ page }) => {
  await runSource(page, gemm);
  await act(page, "setPlanTile", "Y", [4, 4]);
  await act(page, "setPlanBudget", { stepBytes: 64, accumulatorBytes: 64 });
  await act(page, "setInspectorTab", "plan");
  await act(page, "runSweep", "current");
  await act(page, "installSweepRow", 0);
  await page.getByRole("button", { name: /Plans within the budget/ }).click();
  const table = page.getByRole("table", { name: "plans within the budget" });
  await expect(table.locator(".plan-sweep-row.current")).toHaveCount(1);
  await page.evaluate(() => {
    const s = (window as unknown as { __TILECONE__: { getState(): State } }).__TILECONE__.getState();
    s.setPlanSteps("Y", { ...s.planSteps.Y, accumulator: "f16" });
  });
  await expect(table.locator(".plan-sweep-row.current")).toHaveCount(0);
  await table.getByRole("button", { name: "use", exact: true }).first().click();
  await expect(table.locator(".plan-sweep-row.current")).toHaveCount(1);
});

test("accepted rows disclose a capped chunk search", async ({ page }) => {
  await runSource(page, `A = Tensor(16, 16, 16, 16, dtype=float16)
B = Tensor(16, 16, 16, 16, dtype=float16)
Y = einsum("abcd,abcd->", A, B)`);
  await act(page, "setPlanTile", "Y", []);
  await act(page, "setPlanBudget", { stepBytes: 64, accumulatorBytes: 4 });
  await act(page, "setInspectorTab", "plan");
  await act(page, "runSweep", "current");
  // A sweep already run opens its section with the panel, so open it only if closed.
  const sweep = page.getByRole("button", { name: /Plans within the budget/ });
  if ((await sweep.getAttribute("aria-expanded")) === "false") await sweep.click();
  await expect(page.getByText("capped chunk search", { exact: true })).toBeVisible();
  await expect(page.getByText(/fewer steps or a smaller step payload may exist/)).toBeVisible();
});

test("whole-task computed detail opens by keyboard and stays open between steps", async ({ page }) => {
  await runSource(page, gemm.replace("Y = matmul(A, B)", "C = matmul(A, B)\nY = relu(C)"));
  await act(page, "setPlanTile", "Y", [4, 4]);
  await act(page, "setPlanSteps", "Y", { chunk: { k: 2 } });
  await act(page, "selectPlanTask", { tensorId: "Y", coord: [0, 0] });
  await act(page, "setInspectorTab", "plan");
  const heading = page.getByRole("button", { name: "Computed over the whole task" });
  const materialize = page.getByRole("button", { name: "materialize", exact: true });
  await expect(heading).toHaveAttribute("aria-expanded", "false");
  await expect(materialize).toBeHidden();
  await heading.focus();
  await heading.press("Enter");
  await expect(heading).toHaveAttribute("aria-expanded", "true");
  await expect(materialize).toBeVisible();
  await act(page, "setPlanStep", 1);
  await expect(heading).toHaveAttribute("aria-expanded", "true");
});
