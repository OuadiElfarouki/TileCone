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

test("a cancelled Ctrl-drag does not swallow the next click raised without a press", async ({ page }) => {
  const at = await centre(page, Y_OP);
  await page.keyboard.down("Control");
  await page.mouse.move(at.x, at.y);
  await page.mouse.down();
  await page.mouse.move(at.x, at.y - 40, { steps: 4 });
  await page.keyboard.press("Escape");
  await page.mouse.up();
  await page.keyboard.up("Control");
  expect(await store(page)).toMatchObject({ op: null, marks: 0, moved: 0 });
  await page.locator('.op-node[data-op="elementwise_Z"]').evaluate((element: HTMLElement) => element.click());
  expect(await store(page)).toMatchObject({ op: "elementwise_Z", marks: 0 });
});

test("an arrow pressed during a drag leaves one undo step for the drag", async ({ page }) => {
  await tool(page, "arrange").click();
  const at = await centre(page, Y_OP);
  await page.mouse.move(at.x, at.y);
  await page.mouse.down();
  await page.mouse.move(at.x, at.y - 40, { steps: 4 });
  await expect.poll(async () => (await store(page)).moved).toBe(1);
  await page.keyboard.press("ArrowLeft");
  await page.mouse.up();
  await act(page, "undoWorkspace");
  expect((await store(page)).moved).toBe(0);
  await act(page, "undoWorkspace");
  expect((await store(page)).moved).toBe(0);
});

for (const folded of [true, false])
  test(`ungrouping a group ${folded ? "folded" : "unfolded"} on the canvas focuses the fold its first operation joins`, async ({ page }) => {
    await runSource(page, "X = Tensor(8)\nA = relu(X)\nB = reshape(A, [2, 4])\nC = exp(B)\nD = relu(C)\n");
    await act(page, "setFolded", ["A"]);
    await expect(page.locator('.op-node[data-unit="elementwise_A reshape_B"]')).toHaveCount(1);
    await act(page, "createOperationGroup", ["elementwise_A", "reshape_B", "elementwise_C"], "G");
    await expect(page.locator(".group-frame")).toHaveCount(1);
    if (folded) await act(page, "toggleOperationGroup", "elementwise_A");
    await page.locator(folded ? ".group-node" : ".group-frame-label").focus();
    await page.keyboard.press("Shift+F10");
    await page.getByRole("menuitem", { name: "Ungroup" }).click();
    await expect(page.locator(".group-frame, .group-node")).toHaveCount(0);
    await expect(page.locator('.op-node[data-unit="elementwise_A reshape_B"]')).toBeFocused();
  });

test("ungrouping from a tensor drawn with the marks focuses an operation that is left", async ({ page }) => {
  await act(page, "createOperationGroup", ["elementwise_Y", "elementwise_Z"], "G");
  await expect(page.locator(".group-frame")).toHaveCount(1);
  await act(page, "markOperations", ["elementwise_Y", "elementwise_Z"], false);
  await tool(page, "arrange").click();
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
  await page.getByRole("menuitem", { name: "Group", exact: true }).hover();
  await expect(page.getByRole("tooltip")).toHaveText(/between the selected operations/);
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

const tilesOf = (page: Page) => page.evaluate(() => JSON.stringify((window as unknown as {
  __TILECONE__: { getState(): S } }).__TILECONE__.getState().selection?.parts ?? null));

test("under Arrange the keys and the Operations list leave the tiles alone", async ({ page }) => {
  const at = await centre(page, Y_CARD);
  await page.mouse.click(at.x, at.y);
  const tiles = await tilesOf(page);
  await tool(page, "arrange").click();
  await page.keyboard.press("ArrowRight");
  await page.locator(Y_OP).focus();
  await page.keyboard.press("Delete");
  expect(await tilesOf(page)).toBe(tiles);
  await page.locator("details.operations-section > summary").click();
  const row = page.locator('.operation-row[data-node-id="elementwise_Z"]');
  await row.click();
  expect(await store(page)).toMatchObject({ op: "elementwise_Z", tiles: 1 });
  expect(await tilesOf(page)).toBe(tiles);
  // Under Tiles the same click starts from a tile on the operation's output.
  await tool(page, "tiles").click();
  await row.click();
  expect(await tilesOf(page)).toContain('"tensorId":"Z"');
});

test("a tensor's menu opens under Arrange, and a right-click under Tiles does nothing", async ({ page }) => {
  const at = await centre(page, '[data-tensor-id="Z"] canvas');
  const before = await store(page);
  await page.mouse.click(at.x, at.y, { button: "right" });
  await page.locator('[data-tensor="Z"] .tc-name').press("Shift+F10");
  await expect(page.getByRole("menu")).toHaveCount(0);
  expect(await store(page)).toEqual(before);

  await tool(page, "arrange").click();
  await page.locator(Y_OP).click();
  await page.mouse.click(at.x, at.y, { button: "right" });
  await expect(page.getByRole("menu", { name: "Z view" })).toBeVisible();
  await page.keyboard.press("Escape");
  await expect(page.getByRole("menu")).toHaveCount(0);
  // Opening a menu is not a choice: the operation stays selected.
  expect((await store(page)).op).toBe("elementwise_Y");

  // The Plan view has no Arrange, so its cards keep their menu.
  await tool(page, "tiles").click();
  await page.getByRole("button", { name: "Plan", exact: true }).click();
  await page.mouse.click(at.x, at.y, { button: "right" });
  await expect(page.getByRole("menu", { name: "Z view" })).toBeVisible();
});

test("picking a node on the canvas chooses Arrange, and a borrowed move does not", async ({ page }) => {
  const op = page.locator(Y_OP);
  const back = async () => {
    await act(page, "clearOperationMarks", true);
    await tool(page, "tiles").click();
    expect((await store(page)).tool).toBe("tiles");
  };
  await op.click();
  expect(await store(page)).toMatchObject({ tool: "arrange", op: "elementwise_Y", tiles: 0 });
  await back();
  await op.click({ modifiers: ["ControlOrMeta"] });
  expect(await store(page)).toMatchObject({ tool: "arrange" });
  expect((await store(page)).marks).toBeGreaterThan(0);
  await back();
  await op.click({ button: "right" });
  await expect(page.getByRole("menu", { name: "operation options" })).toBeVisible();
  expect((await store(page)).tool).toBe("arrange");
  await page.keyboard.press("Escape");
  await back();
  await op.press("Enter");
  expect((await store(page)).tool).toBe("arrange");
  await back();

  const at = await centre(page, Y_OP);
  await page.keyboard.down("Control");
  await page.mouse.move(at.x, at.y);
  await page.mouse.down();
  await page.mouse.move(at.x + 40, at.y, { steps: 4 });
  await page.mouse.up();
  await page.keyboard.up("Control");
  const moved = await store(page);
  expect(moved.tool).toBe("tiles");
  expect(moved.moved).toBeGreaterThan(0);

  // Under Plan a node is still selected, and the tool remembered for Dependencies stays.
  await page.getByRole("button", { name: "Plan", exact: true }).click();
  await page.locator('.op-node[data-op="elementwise_Z"]').click();
  expect(await store(page)).toMatchObject({ tool: "tiles", op: "elementwise_Z" });
});

test("an Alt-click where nothing is drawn draws nothing", async ({ page }) => {
  const at = await centre(page, Y_CARD);
  await page.keyboard.down("Alt");
  await page.mouse.click(at.x, at.y);
  await page.keyboard.up("Alt");
  expect((await store(page)).tiles).toBe(0);
});

test("folding tensors after a group fold keeps what the reader moved", async ({ page }) => {
  await runSource(page, "X = Tensor(16, 32)\nW = Tensor(32, 32)\na = relu(X)\nb = reshape(a, [32, 16])\n" +
    "c = permute_dims(b, [1, 0])\nd = matmul(c, W)\ne = relu(d)\nf = abs(e)\n");
  const state = () => page.evaluate(() => {
    const s = (window as unknown as { __TILECONE__: { getState(): {
      nodeOffsets: Record<string, { dx: number; dy: number }>; placementOffsets: object; arrangement: { folded: string[] } } } }).__TILECONE__.getState();
    return { f: s.nodeOffsets["t:f"], held: Object.keys(s.placementOffsets).length, folded: s.arrangement.folded };
  });
  await act(page, "setNodeOffsets", { "t:f": { dx: 60, dy: 300 } });
  await act(page, "createOperationGroup", ["matmul_d", "elementwise_e"], "G");
  await expect(page.locator(".group-frame")).toHaveCount(1);
  await act(page, "toggleOperationGroup", "matmul_d");
  await expect.poll(async () => (await state()).held).toBeGreaterThan(0);
  await act(page, "setFolded", ["b", "c"]);
  expect(await state()).toMatchObject({ f: { dx: 60, dy: 300 }, held: 0, folded: ["b", "c"] });
});

test("tidy has nothing to do on a generated layout with a framed group", async ({ page }) => {
  await act(page, "createOperationGroup", ["elementwise_Y", "elementwise_Z"], "G");
  await expect(page.locator(".group-frame")).toHaveCount(1);
  await act(page, "resetNodeLayout");
  await expect(page.getByRole("button", { name: "tidy", exact: true })).toBeDisabled();
});

test("a gap made by moving the first card back stays closed when tensors fold after tidy", async ({ page }) => {
  await runSource(page, "X = Tensor(16, 32)\nW = Tensor(32, 32)\na = relu(X)\nb = reshape(a, [32, 16])\n" +
    "c = permute_dims(b, [1, 0])\nd = matmul(c, W)\n");
  const along = () => page.evaluate(() => {
    const s = (window as unknown as { __TILECONE__: { getState(): {
      nodeOffsets: Record<string, { dx: number; dy: number }>; arrangement: { direction: string } } } }).__TILECONE__.getState();
    return { direction: s.arrangement.direction, x: s.nodeOffsets["t:X"] ?? { dx: 0, dy: 0 } };
  });
  const { direction } = await along();
  await act(page, "setNodeOffsets", { "t:X": direction === "LR" ? { dx: -500, dy: 0 } : { dx: 0, dy: -500 } });
  await page.getByRole("button", { name: "tidy", exact: true }).click();
  await act(page, "setFolded", ["b"]);
  const { x } = await along();
  expect(Math.abs(x.dx) + Math.abs(x.dy)).toBeLessThan(1);
  await expect(page.getByRole("button", { name: "tidy", exact: true })).toBeDisabled();
});
