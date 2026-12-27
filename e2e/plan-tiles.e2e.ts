import type { State } from "../src/state/types";
import { act, expect, runSource, snapshot, test } from "./fixtures";

const source = `M = 96
K = 80
N = 72
A = Tensor(M, K)
B = Tensor(K, N)
Y = matmul(A, B)`;

test("a plan starts with explicit independent tile axes, without a canvas gesture", async ({ page }) => {
  await runSource(page, source);
  await act(page, "setInspectorTab", "plan");
  await page.getByText("tile tensor", { exact: true }).click();
  await expect(page.getByLabel("tensor to tile")).toHaveValue("Y");
  await page.getByLabel("new Y tile M", { exact: true }).fill("24");
  await page.getByLabel("new Y tile N", { exact: true }).fill("40");
  expect((await snapshot(page)).planTiles).toEqual({});
  await page.getByRole("button", { name: "tile", exact: true }).click();
  await expect.poll(async () => (await snapshot(page)).planTiles).toEqual({ Y: [24, 40] });
  await expect(page.getByRole("group", { name: "Y tile", exact: true })).toBeVisible();
  const m = page.getByLabel("Y tile M", { exact: true });
  await m.fill("13");
  await m.press("Enter");
  await expect.poll(async () => (await snapshot(page)).planTiles.Y).toEqual([13, 40]);
  const n = page.getByLabel("Y tile N", { exact: true });
  await n.fill("27");
  await n.press("Escape");
  await expect(n).toHaveValue("40");
  await n.fill("0");
  await n.press("Enter");
  await expect(n).toHaveAttribute("aria-invalid", "true");
  expect((await snapshot(page)).planTiles.Y).toEqual([13, 40]);
});

test("a small drag inside a short edge cell keeps the full plan tile", async ({ page }) => {
  await act(page, "setAxisTile", "M", 24);
  await act(page, "setInspectorTab", "plan");
  const canvas = page.locator('[data-tensor="C"] canvas').first();
  await expect(canvas).toBeVisible();
  const bounds = (await canvas.boundingBox())!;
  const x = bounds.x + bounds.width * 0.275;
  const y = bounds.y + bounds.height * 0.96;
  await page.mouse.move(x, y);
  await page.mouse.down();
  await page.mouse.move(x, y + 2);
  await page.mouse.up();
  await expect.poll(async () => (await snapshot(page)).planTiles.C).toEqual([24, 16]);
  expect((await snapshot(page)).planTask?.coord[0]).toBe(10);
});

test("the studied tensor takes any tile on the canvas, what it reads follows, and a replay ends on retiling", async ({ page }) => {
  await runSource(page, source.replace("Y = matmul(A, B)", "C = matmul(A, B)\nY = relu(C)"));
  // A first division on the canvas tiles C as a follower of Y.
  await act(page, "setPlanTileAt", "Y", [24, 40], [0, 0]);
  await act(page, "setInspectorTab", "plan");
  expect((await snapshot(page)).planLinks).toEqual({ C: "Y" });
  const onCanvas = page.getByLabel("Y tile N on the canvas", { exact: true });
  await expect(onCanvas).toHaveValue("40");
  await onCanvas.fill("37");
  await onCanvas.press("Enter");
  expect((await snapshot(page)).planTiles).toEqual({ Y: [24, 37], C: [24, 37] });
  await page.getByRole("button", { name: "replay", exact: true }).click();
  await expect.poll(async () => (await snapshot(page)).replayPlayback).not.toBeNull();
  const m = page.getByLabel("Y tile M", { exact: true });
  await m.fill("13");
  await m.press("Enter");
  await expect.poll(() => page.evaluate(() => {
    const s = (window as unknown as { __TILECONE__: { getState(): State } }).__TILECONE__.getState();
    return s.replayPlayback === null || s.replayPlayback.exiting;
  })).toBe(true);
  expect((await snapshot(page)).planTiles.Y).toEqual([13, 37]);
});

test("a narrow workspace keeps canvas space and source focus without changing panel preferences", async ({ page }) => {
  const sourceField = page.getByLabel("graph source", { exact: true });
  const panels = () => page.evaluate(() => {
    const s = (window as unknown as { __TILECONE__: { getState(): State } }).__TILECONE__.getState();
    return { width: s.panelW, collapsed: s.panelCollapsed };
  });
  const before = await panels();
  await sourceField.focus();
  await page.setViewportSize({ width: 760, height: 800 });
  await expect(sourceField).toBeFocused();
  await expect.poll(async () => (await page.locator(".graph-canvas").boundingBox())?.width ?? 0).toBeGreaterThanOrEqual(300);
  expect(await panels()).toEqual(before);
  await page.setViewportSize({ width: 1280, height: 800 });
  await expect(sourceField).toBeFocused();
  expect(await panels()).toEqual(before);
  await page.setViewportSize({ width: 760, height: 800 });
  await act(page, "setPanelWidth", "right", 560);
  const separator = page.getByRole("separator", { name: "tiles panel width", exact: true });
  const drawn = (await page.locator(".panel-frame.right").boundingBox())!.width;
  await separator.focus();
  await separator.press("ArrowRight");
  await expect.poll(async () => (await page.locator(".panel-frame.right").boundingBox())!.width).toBeLessThan(drawn);
  await expect(page.getByRole("separator", { name: "source panel width", exact: true })).toBeHidden();
});

test("tile creation handles scalar and rank-four tensors and resets on graph replacement", async ({ page }) => {
  await runSource(page, "X = Tensor()\nY = relu(X)");
  await act(page, "setInspectorTab", "plan");
  await page.getByText("tile tensor", { exact: true }).click();
  await expect(page.getByRole("group", { name: "new Y tile", exact: true }).getByRole("spinbutton")).toHaveCount(0);
  await page.getByRole("button", { name: "tile", exact: true }).click();
  await expect.poll(async () => (await snapshot(page)).planTiles.Y).toEqual([]);
  await runSource(page, "X = Tensor(batch=2, head=4, seq=32, dim=64)\nY = relu(X)");
  await act(page, "setInspectorTab", "plan");
  const summary = page.getByText("tile tensor", { exact: true });
  const details = page.locator("details.plan-add-tensor");
  if (!(await details.evaluate((element) => (element as HTMLDetailsElement).open))) await summary.click();
  for (const [axis, value] of Object.entries({ batch: "1", head: "3", seq: "11", dim: "17" })) {
    await page.getByLabel(`new Y tile ${axis}`, { exact: true }).fill(value);
  }
  await page.getByRole("button", { name: "tile", exact: true }).click();
  await expect.poll(async () => (await snapshot(page)).planTiles.Y).toEqual([1, 3, 11, 17]);
});

test("a reverse drag inspects the press while the tooltip follows the Plan outline", async ({ page }) => {
  await act(page, "setAxisTile", "M", 24);
  await act(page, "setSnapToGrid", false);
  await act(page, "setInspectorTab", "plan");
  const card = page.locator('[data-tensor="C"]');
  const tooltip = card.locator(".tc-tooltip");
  const canvas = card.locator("canvas").first();
  await expect(canvas).toBeVisible();
  const bounds = (await canvas.boundingBox())!;
  const move = (row: number) => page.mouse.move(bounds.x + bounds.width * 0.275, bounds.y + bounds.height * row / 256);
  await move(247);
  await expect(tooltip).toHaveText("(240:256, 64:80)");
  await page.mouse.down();
  await move(233);
  await expect(tooltip).toHaveText("(216:256, 64:80)");
  await page.mouse.up();
  await expect.poll(async () => (await snapshot(page)).planTiles.C).toEqual([40, 16]);
  expect((await snapshot(page)).planTask?.coord).toEqual([6, 4]);
  // The cursor now rests over task 5, while the inspector stays on task 6.
  await expect(tooltip).toHaveText("(200:240, 64:80)");
  await move(247);
  await expect(tooltip).toHaveText("(240:256, 64:80)");
});

test("a producer tile set by hand stays fixed until it is asked to follow again", async ({ page }) => {
  await runSource(page, `M = 128
K = 32
N = 64
A = Tensor(M, K)
B = Tensor(K, N)
H = matmul(A, B)
Y = relu(H)`);
  await act(page, "setInspectorTab", "plan");
  const studied = page.getByLabel("Y tile M on the canvas", { exact: true });
  const setY = async (value: string) => {
    await studied.fill(value);
    await studied.press("Enter");
    await expect.poll(async () => (await snapshot(page)).planTiles.Y?.[0]).toBe(Number(value));
  };
  await setY("64");
  const row = page.locator(".plan-list li").filter({ has: page.locator("code", { hasText: /^H$/ }) });
  await expect(row.locator(".plan-ownership")).toHaveText("follows Y");
  expect((await snapshot(page)).planTiles.H?.[0]).toBe(64);

  const h = page.getByLabel("H tile M", { exact: true });
  await h.fill("8");
  await h.press("Enter");
  await expect(row.locator(".plan-ownership")).toHaveText("fixed");
  await setY("8");
  await setY("32");
  expect((await snapshot(page)).planTiles.H?.[0]).toBe(8);

  await row.getByRole("button", { name: "make H follow Y" }).click();
  await expect(row.locator(".plan-ownership")).toHaveText("follows Y");
  await expect.poll(async () => (await snapshot(page)).planTiles.H?.[0]).toBe(32);
  expect((await snapshot(page)).planLinks).toEqual({ H: "Y" });

  await row.getByRole("button", { name: "fuse H into its consumers" }).click();
  const fused = page.locator(".plan-fused li").filter({ has: page.locator("code", { hasText: /^H$/ }) });
  await expect(fused.locator(".plan-ownership")).toHaveText("fused");
  await fused.getByRole("button", { name: "make H follow Y" }).click();
  await expect.poll(async () => (await snapshot(page)).planLinks).toEqual({ H: "Y" });
});

test("plan tiles step through stops that keep a valid plan, in the panel and the form", async ({ page }) => {
  await runSource(page, source);
  await act(page, "setInspectorTab", "plan");
  await page.getByText("tile tensor", { exact: true }).click();
  const draft = page.getByLabel("new Y tile M", { exact: true });
  await draft.fill("20");
  await draft.press("ArrowUp");
  await expect(draft).toHaveValue("24");
  await page.getByRole("button", { name: "increase new Y tile M" }).click();
  await expect(draft).toHaveValue("32");
  expect((await snapshot(page)).planTiles).toEqual({});
  await page.getByRole("button", { name: "tile", exact: true }).click();
  await expect.poll(async () => (await snapshot(page)).planTiles.Y?.[0]).toBe(32);

  const m = page.getByLabel("Y tile M", { exact: true });
  await m.focus();
  await page.keyboard.press("ArrowUp");
  await expect.poll(async () => (await snapshot(page)).planTiles.Y?.[0]).toBe(48);
  await page.keyboard.press("End");
  await expect.poll(async () => (await snapshot(page)).planTiles.Y?.[0]).toBe(96);
  await expect(page.getByRole("button", { name: "increase Y tile M", exact: true })).toBeDisabled();
});

test("a kept plan can restore just the tile ownership", async ({ page }) => {
  await runSource(page, "X = Tensor(32, 32)\nH = relu(X)\nY = relu(H)");
  await act(page, "setInspectorTab", "plan");
  await act(page, "setPlanTileAt", "Y", [16, 16], [20, 20]);
  const keep = page.getByRole("button", { name: "keep", exact: true });
  const restore = page.getByRole("button", { name: "restore", exact: true });
  await keep.click();
  await expect(restore).toBeDisabled();
  await page.getByRole("button", { name: "fix H tile" }).click();
  await expect(keep).toBeDisabled();
  await expect(page.locator(".plan-change")).toContainText("different tile ownership");
  await restore.click();
  await expect(restore).toBeDisabled();
  await expect(page.getByRole("button", { name: "fix H tile" })).toBeVisible();
  expect((await snapshot(page)).planTask).toEqual({ tensorId: "Y", coord: [1, 1] });
  await act(page, "undoWorkspace");
  await expect(restore).toBeEnabled();
  await expect(page.getByRole("button", { name: "make H follow Y" })).toBeVisible();
});
