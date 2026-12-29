import type { Page } from "@playwright/test";
import { act, expect, runSource, test } from "./fixtures";

type S = {
  canvasTool: string; selectedOp: string | null; nodeOffsets: object;
  selection: { parts: unknown[] } | null; operationMarks: { ids: string[] };
};
const store = (page: Page) => page.evaluate(() => {
  const s = (window as unknown as { __TILECONE__: { getState(): S } }).__TILECONE__.getState();
  return { tool: s.canvasTool, op: s.selectedOp, moved: Object.keys(s.nodeOffsets).length,
    tiles: s.selection?.parts.length ?? 0, marks: s.operationMarks.ids.length };
});
const tool = (page: Page, name: "tiles" | "arrange") => page.getByRole("button", { name, exact: true });
const centre = async (page: Page, selector: string) => {
  const box = (await page.locator(selector).first().boundingBox())!;
  return { x: box.x + box.width / 2, y: box.y + box.height / 2 };
};
const Y_CARD = '[data-tensor-id="Y"] canvas', Y_OP = '.op-node[data-op="elementwise_Y"]';

test.beforeEach(async ({ page }) => {
  await runSource(page, "X = Tensor(64, 64)\nY = relu(X)\nZ = abs(Y)\n");
  await act(page, "clearSelection");
});

test("a press edits tiles or the arrangement, never both", async ({ page }) => {
  const at = await centre(page, Y_CARD);
  await expect(tool(page, "tiles")).toHaveAttribute("aria-pressed", "true");
  await page.mouse.click(at.x, at.y);
  expect(await store(page)).toMatchObject({ tiles: 1, moved: 0 });

  await tool(page, "arrange").click();
  await page.mouse.click(at.x, at.y);
  expect(await store(page)).toMatchObject({ tiles: 1, moved: 0 });
  await page.mouse.move(at.x, at.y);
  await page.mouse.down();
  await page.mouse.move(at.x + 40, at.y, { steps: 4 });
  await page.mouse.up();
  const after = await store(page);
  expect(after.tiles).toBe(1);
  expect(after.moved).toBeGreaterThan(0);
});

test("one Escape ends one thing: the drag, then Arrange, then the selection", async ({ page }) => {
  await tool(page, "arrange").click();
  const at = await centre(page, Y_OP);
  await page.mouse.move(at.x, at.y);
  await page.mouse.down();
  await page.mouse.move(at.x + 40, at.y, { steps: 4 });
  expect((await store(page)).moved).toBeGreaterThan(0);
  await page.keyboard.press("Escape");
  await page.mouse.up();
  expect(await store(page)).toMatchObject({ tool: "arrange", op: "elementwise_Y", moved: 0 });
  await page.keyboard.press("Escape");
  expect(await store(page)).toMatchObject({ tool: "tiles", op: "elementwise_Y" });
  await expect(tool(page, "tiles")).toHaveAttribute("aria-pressed", "true");
  await page.keyboard.press("Escape");
  expect(await store(page)).toMatchObject({ tool: "tiles", op: null });
});

test("a gesture is what it was at the press, whatever keys change before the release", async ({ page }) => {
  const at = await centre(page, Y_CARD);
  await page.mouse.click(at.x, at.y);
  // Alt pressed during a drawing drag does not turn it into a cut.
  await page.mouse.move(at.x - 20, at.y - 20);
  await page.mouse.down();
  await page.mouse.move(at.x + 20, at.y + 20, { steps: 4 });
  await page.keyboard.down("Alt");
  await page.mouse.up();
  await page.keyboard.up("Alt");
  expect((await store(page)).tiles).toBe(2);
  // Ctrl pressed after a plain press on an operation does not mark it.
  const op = await centre(page, Y_OP);
  await page.mouse.move(op.x, op.y);
  await page.mouse.down();
  await page.keyboard.down("Control");
  await page.mouse.up();
  await page.keyboard.up("Control");
  expect(await store(page)).toMatchObject({ op: "elementwise_Y", marks: 0 });
});

test("a click raised without a press selects, whatever the last press held", async ({ page }) => {
  await page.locator('.op-node[data-op="elementwise_Z"]').click({ modifiers: ["ControlOrMeta"] });
  expect((await store(page)).marks).toBe(1);
  await page.locator(Y_OP).evaluate((element: HTMLElement) => element.click());
  expect(await store(page)).toMatchObject({ op: "elementwise_Y", marks: 0 });
});

test("ungrouping from a tensor drawn with the marks focuses an operation that is left", async ({ page }) => {
  await act(page, "createOperationGroup", ["elementwise_Y", "elementwise_Z"], "G");
  await expect(page.locator(".group-frame")).toHaveCount(1);
  await act(page, "markOperations", ["elementwise_Y", "elementwise_Z"], false);
  const at = await centre(page, Y_CARD);
  await page.mouse.click(at.x, at.y, { button: "right" });
  await page.getByRole("menuitem", { name: "Ungroup" }).click();
  await expect(page.locator(".group-frame")).toHaveCount(0);
  await expect(page.locator(Y_OP)).toBeFocused();
});
