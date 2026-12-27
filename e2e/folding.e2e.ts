import type { Page } from "@playwright/test";
import { EXAMPLES } from "../src/examples";
import { encodeWorkspace } from "../src/state/share";
import { act, expect, runSource, snapshot, test } from "./fixtures";

const cards = (page: Page) => page.locator(".card-slot");
const card = (page: Page, id: string) => page.locator(`.card-slot[data-tensor-id="${id}"]`);
const attention = async (page: Page) => {
  await act(page, "loadExampleAsync", EXAMPLES.findIndex((e) => e.name === "Multi-head attention"));
  await expect(page.getByRole("button", { name: "8 folded" })).toBeVisible();
  await expect(cards(page)).toHaveCount(12);
};

test("a long graph folds its views, and one operation or all of them open again", async ({ page }) => {
  await attention(page);
  // Fitted, there is no room for the operations' names, and each still says what it hides.
  await expect(page.locator(".fold-btn")).toHaveCount(4);
  // Zoomed in, every operation has its label and so its count.
  await act(page, "setFocusNode", { kind: "tensor", id: "Kh" });
  for (let step = 0; step < 8; step++) await page.getByTitle("zoom in", { exact: true }).click();
  await act(page, "setFocusNode", { kind: "tensor", id: "Kh" });
  const count = page.locator(".op-node", { has: page.locator(".fold-btn") }).filter({ hasText: "+2" }).first().locator(".fold-btn");
  await count.click();
  await expect.poll(() => cards(page).count()).toBe(14);
  await act(page, "undoWorkspace");
  await expect(cards(page)).toHaveCount(12);

  await page.getByRole("button", { name: "8 folded" }).click();
  await expect(cards(page)).toHaveCount(20);
  await page.getByRole("button", { name: "fold 8" }).click();
  await expect(cards(page)).toHaveCount(12);
});

test("a folded tensor is shown while it has a tile, and a click in the operation list gives it one", async ({ page }) => {
  await attention(page);
  await expect(card(page, "Qp")).toHaveCount(0);
  await page.locator("details.operations-section summary").click();
  await page.locator(".operation-row").filter({ hasText: "Qp" }).first().click();
  await expect(card(page, "Qp")).toBeVisible();
  expect((await snapshot(page)).arrangement?.folded).toContain("Qp");
  await act(page, "clearSelection");
  await expect(card(page, "Qp")).toHaveCount(0);
});

test("a link restores which tensors are folded", async ({ page }) => {
  await attention(page);
  const { dslText } = await snapshot(page);
  await page.goto("about:blank");
  await page.goto(`/#s=${encodeWorkspace({ dsl: dslText, dir: "both", sel: null, flow: "TB", fold: ["Qp", "not_a_tensor"] })}`);
  await expect(page.getByRole("button", { name: "1 folded" })).toBeVisible();
  await expect(cards(page)).toHaveCount(19);
});

test("an operation says when a tensor folded into it is over-approximated", async ({ page }) => {
  // T reads W through an index, so W's region, and A's before it, are bounds.
  await runSource(page, "W = Parameter(8, 6, dtype=float32)\nI = Tensor(3, dtype=int32)\nA = relu(W)\nV = reshape(A, [8, 2, 3])\nT = take(V, I, axis=0)\n");
  await act(page, "setSelection", "T", { boxes: [[{ lo: 0, hi: 1 }, { lo: 0, hi: 2 }, { lo: 0, hi: 3 }]], exact: true, reasons: [] }, "replace");
  await expect(card(page, "A").locator(".tc-approx")).toBeVisible();
  await page.getByRole("button", { name: "fold 1" }).click();
  await expect(card(page, "A")).toHaveCount(0);
  await expect(page.locator(".op-approx")).toHaveCount(1);
});

test("the Plan view draws what the inspected task computes, and folds it again on leaving", async ({ page }) => {
  await attention(page);
  await act(page, "setInspectorTab", "plan");
  await act(page, "setPlanTile", "Out", [1, 32, 128]);
  await act(page, "selectPlanTask", { tensorId: "Out", coord: [0, 1, 0] });
  await expect(cards(page)).toHaveCount(20);
  await expect(page.getByRole("button", { name: "0 folded" })).toBeVisible();
  await act(page, "setInspectorTab", "dependencies");
  await expect(cards(page)).toHaveCount(12);
});

test("a card brought back by a tile never flashes an earlier picture", async ({ page }) => {
  await attention(page);
  await page.getByRole("button", { name: "8 folded" }).click();
  await expect(cards(page)).toHaveCount(20);
  await page.getByRole("button", { name: "fold 8" }).click();
  await expect(cards(page)).toHaveCount(12);
  await page.evaluate(() => {
    const seen: number[] = [];
    (window as unknown as { seen: number[] }).seen = seen;
    new MutationObserver(() => seen.push(document.querySelectorAll(".card-slot").length))
      .observe(document.querySelector(".graph-inner")!, { childList: true });
  });
  await act(page, "setSelection", "Qp", { boxes: [[{ lo: 0, hi: 1 }, { lo: 0, hi: 8 }, { lo: 0, hi: 8 }]], exact: true, reasons: [] }, "replace");
  await expect(cards(page)).toHaveCount(13);
  expect(await page.evaluate(() => Math.max(...(window as unknown as { seen: number[] }).seen))).toBe(13);
});
