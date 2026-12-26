import { act, expect, runSource, test } from "./fixtures";

test("the Plan grid disclosure stays inside the canvas when the HUD wraps", async ({ page }) => {
  await act(page, "setInspectorTab", "plan");
  await page.locator(".grid-popover > summary").click();
  const panel = page.locator(".grid-popover-panel");
  for (const width of [1280, 760, 1000]) {
    await page.setViewportSize({ width, height: 800 });
    await expect.poll(async () => {
      const canvas = (await page.locator(".graph-canvas").boundingBox())!;
      const box = (await panel.boundingBox())!;
      return box.x >= canvas.x && box.x + box.width <= canvas.x + canvas.width;
    }).toBe(true);
    await expect(page.getByLabel("grid tile for M", { exact: true })).toBeInViewport({ ratio: 1 });
    await expect(page.getByLabel("new tile grid size", { exact: true })).toBeInViewport({ ratio: 1 });
  }
  const field = page.getByLabel("grid tile for M", { exact: true });
  await field.fill("24");
  await field.press("Enter");
  await expect(field).toHaveValue("24");
});

test("the axes list scrolls without zooming the graph, including at its edge", async ({ page }) => {
  const names = Array.from({ length: 16 }, (_, index) => `D${index}`);
  await runSource(page, names.map((name) => `${name} = 64`).join("\n") + "\n" +
    names.map((name, index) => `X${index} = Tensor(${name}, 32)`).join("\n") + "\nY = relu(X0)\n");
  await page.locator(".grid-popover > summary").click();
  const list = page.locator(".size-tiles");
  const graph = page.locator(".graph-inner");
  const transform = await graph.evaluate((element) => (element as HTMLElement).style.transform);
  await list.hover();
  await page.mouse.wheel(0, -600);
  // Wheel delivery is asynchronous. Wait for the next rendered frame before
  // comparing the viewport, then scroll toward the last field.
  await page.evaluate(() => new Promise<void>((resolve) => requestAnimationFrame(() => requestAnimationFrame(() => resolve()))));
  expect(await graph.evaluate((element) => (element as HTMLElement).style.transform)).toBe(transform);
  await page.mouse.wheel(0, 600);
  await expect.poll(() => list.evaluate((element) => element.scrollTop)).toBeGreaterThan(0);
  const last = page.getByLabel("grid tile for D15", { exact: true });
  await expect(last).toBeInViewport({ ratio: 1 });
  await last.fill("7");
  await last.press("Enter");
  await list.hover();
  await page.mouse.wheel(0, 600);
  await page.evaluate(() => new Promise<void>((resolve) => requestAnimationFrame(() => requestAnimationFrame(() => resolve()))));
  expect(await graph.evaluate((element) => (element as HTMLElement).style.transform)).toBe(transform);
});

test("Ctrl+wheel over the grid popover zooms neither the page nor the graph", async ({ page }) => {
  await page.locator(".grid-popover > summary").click();
  const graph = page.locator(".graph-inner");
  const transform = await graph.evaluate((element) => (element as HTMLElement).style.transform);
  // A cancelled event is what stops the browser's page zoom. A plain wheel stays
  // uncancelled, so the list still scrolls.
  const cancelled = (ctrlKey: boolean) => page.locator(".size-tiles").evaluate((element, ctrl) =>
    !element.dispatchEvent(new WheelEvent("wheel", { deltaY: 40, ctrlKey: ctrl, bubbles: true, cancelable: true })), ctrlKey);
  expect(await cancelled(true)).toBe(true);
  expect(await cancelled(false)).toBe(false);
  await page.evaluate(() => new Promise<void>((resolve) => requestAnimationFrame(() => requestAnimationFrame(() => resolve()))));
  expect(await graph.evaluate((element) => (element as HTMLElement).style.transform)).toBe(transform);
});

test("the Plan view draws no grid box once every produced tensor is tiled", async ({ page }) => {
  await act(page, "setInspectorTab", "plan");
  await expect(page.getByText("New tile grid", { exact: true })).toBeVisible();
  await act(page, "setPlanTile", "C", [64, 64]);
  await expect(page.locator(".grid-controls")).toHaveCount(0);
  await act(page, "setPlanTile", "C", null);
  await expect(page.getByText("New tile grid", { exact: true })).toBeVisible();
});
