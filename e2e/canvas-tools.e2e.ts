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

test("a range on the canvas takes fold nodes whole, so the marks can form a group", async ({ page }) => {
  await runSource(page, "Q = Tensor(16, 32)\nK = Tensor(16, 32)\nq = relu(Q)\nk = relu(K)\n" +
    "kt = permute_dims(k, [1, 0])\nS = matmul(q, kt)\nP = softmax(S, axis=1)\n");
  const kt = await page.evaluate(() => {
    const s = (window as unknown as { __TILECONE__: { getState(): {
      resolved: { tensors: Record<string, { name: string }> } } } }).__TILECONE__.getState();
    return Object.entries(s.resolved.tensors).find(([, tensor]) => tensor.name === "kt")![0];
  });
  await act(page, "setFolded", [kt]);
  // The matmul's node also holds the transpose of K, which is on no path from Q.
  const matmul = page.locator('.op-node[data-unit~="matmul_S"]');
  await expect(matmul).toHaveAttribute("data-unit", "permute_dims_kt matmul_S");
  await tool(page, "arrange").click();
  await page.locator('.op-node[data-unit~="elementwise_q"]').click();
  await page.locator('.op-node[data-unit~="softmax_P"]').click({ modifiers: ["Shift"] });
  await expect(matmul).toHaveClass(/marked/);
  await expect(matmul).not.toHaveClass(/marked-some/);
  await matmul.click({ button: "right" });
  await expect(page.getByRole("menuitem", { name: "Group", exact: true })).toBeEnabled();
  await page.keyboard.press("Escape");

  // Marked in part from the list, the node's menu is the marks' and says what is missing.
  await act(page, "markOperations", ["elementwise_k", "matmul_S"], false);
  await expect(matmul).toHaveClass(/marked-some/);
  await matmul.click({ button: "right" });
  await expect(page.getByRole("menuitem", { name: "Group", exact: true })).toHaveAttribute("title", /between the selected operations/);
});

test("tidy closes the space a moved node leaves, keeps the arrangement, and is one undo step", async ({ page }) => {
  const tidy = page.getByRole("button", { name: "tidy", exact: true });
  const offsets = () => page.evaluate(() => JSON.stringify((window as unknown as {
    __TILECONE__: { getState(): { nodeOffsets: Record<string, { dx: number; dy: number }> } };
  }).__TILECONE__.getState().nodeOffsets));
  await expect(tidy).toBeDisabled();
  // The last operation and its result, moved well past the rest and a little to the side.
  await act(page, "setNodeOffsets", { "n:elementwise_Z": { dx: 600, dy: 30 }, "t:Z": { dx: 600, dy: 30 } });
  await expect(tidy).toBeEnabled();
  const before = await offsets();
  await tidy.click();
  await expect(tidy).toBeDisabled();
  const after = JSON.parse(await offsets());
  expect(after["t:Z"].dx).toBeLessThan(1);
  expect(after["t:Z"].dy).toBe(30);
  await page.keyboard.press("ControlOrMeta+z");
  expect(await offsets()).toBe(before);
});
