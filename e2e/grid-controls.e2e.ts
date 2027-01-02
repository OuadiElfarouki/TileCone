import { act, expect, runSource, snapshot, test } from "./fixtures";

test("the axes panel stays inside the canvas when the HUD wraps", async ({ page }) => {
  for (const width of [1280, 760, 1000]) {
    await page.setViewportSize({ width, height: 800 });
    await page.locator(".grid-popover > summary").click();
    const canvas = (await page.locator(".graph-canvas").boundingBox())!;
    const box = (await page.locator(".grid-popover-panel").boundingBox())!;
    expect(box.x).toBeGreaterThanOrEqual(canvas.x);
    expect(box.x + box.width).toBeLessThanOrEqual(canvas.x + canvas.width);
    await expect(page.getByLabel("grid tile for M", { exact: true })).toBeInViewport({ ratio: 1 });
    await page.keyboard.press("Escape");
  }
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

test("Plan sets the tile of the studied tensor alone, starting from the graph's result", async ({ page }) => {
  await act(page, "setInspectorTab", "plan");
  await expect(page.locator(".grid-popover")).toHaveCount(0);
  const m = page.getByLabel("C tile M on the canvas", { exact: true });
  await expect(m).toHaveValue("16");
  await m.fill("100");
  await m.press("Enter");
  const planned = await snapshot(page);
  expect(planned.planTiles).toEqual({ C: [100, 16] });
  expect(planned.planTask).toEqual({ tensorId: "C", coord: [0, 0] });
  // The canvas and the panel edit one tile.
  await expect(page.getByLabel("C tile M", { exact: true })).toHaveValue("100");
});

test("a grid tile steps through powers of two and divisors, within its axis", async ({ page }) => {
  await runSource(page, "S = 77\nX = Tensor(S, S)\nY = relu(X)");
  await act(page, "setAxisTile", "S", 4);
  await page.locator(".grid-popover > summary").click();
  const field = page.getByLabel("grid tile for S", { exact: true });
  const up = page.getByRole("button", { name: "increase grid tile for S" });
  const down = page.getByRole("button", { name: "decrease grid tile for S" });
  const tile = async () => (await snapshot(page)).axisTiles.S;
  await expect(field).toHaveAttribute("aria-valuemax", "77");
  await expect(page.locator(".size-tile .tile-extent-of")).toHaveText("of 77");
  await field.focus();
  await page.keyboard.press("ArrowUp");
  await expect.poll(tile).toBe(7);
  await page.keyboard.press("ArrowUp");
  await expect.poll(tile).toBe(8);
  await up.click();
  await expect.poll(tile).toBe(11);
  await down.click();
  await expect.poll(tile).toBe(8);
  await field.focus();
  await page.keyboard.press("End");
  await expect.poll(tile).toBe(77);
  await expect(up).toBeDisabled();
  await page.keyboard.press("Home");
  await expect.poll(tile).toBe(1);
  await expect(down).toBeDisabled();
  // Typing reaches any extent within the axis, and nothing past it.
  await field.fill("5");
  await field.press("Enter");
  await expect.poll(tile).toBe(5);
  await page.keyboard.press("ArrowUp");
  await expect.poll(tile).toBe(7);
  await field.fill("78");
  await field.press("Enter");
  await expect(field).toHaveAttribute("aria-invalid", "true");
  expect(await tile()).toBe(7);
});

test("steps pressed in quick succession each move from the last", async ({ page }) => {
  await runSource(page, "S = 77\nX = Tensor(S, S)\nY = relu(X)");
  await act(page, "setAxisTile", "S", 4);
  await page.locator(".grid-popover > summary").click();
  // The next key arrives as soon as the tile has changed, before the browser runs another task.
  await page.getByLabel("grid tile for S", { exact: true }).evaluate(async (field) => {
    for (let press = 0; press < 3; press++) {
      field.dispatchEvent(new KeyboardEvent("keydown", { key: "ArrowUp", bubbles: true, cancelable: true }));
      for (let turn = 0; turn < 10; turn++) await Promise.resolve();
    }
  });
  await expect.poll(async () => (await snapshot(page)).axisTiles.S).toBe(11);
});

test("a step on a row that follows the slider keeps the tile as that size's own", async ({ page }) => {
  await page.locator(".grid-popover > summary").click();
  const field = page.getByLabel("grid tile for M", { exact: true });
  const before = Number(await field.inputValue());
  await page.getByRole("button", { name: "increase grid tile for M" }).click();
  await expect.poll(async () => (await snapshot(page)).axisTiles.M).toBeGreaterThan(before);
  await expect(page.getByRole("button", { name: "return M to the slider" })).toBeVisible();
});

test("a card's grid dialog steps its fields and applies them together", async ({ page }) => {
  await page.getByRole("button", { name: "arrange", exact: true }).click();
  await page.locator('.tensor-card[data-tensor="C"]').click({ button: "right" });
  await page.getByText("set this card's grid…", { exact: true }).click();
  const m = page.getByLabel("grid extent on M", { exact: true });
  await m.fill("24");
  await m.press("ArrowUp");
  await expect(m).toHaveValue("32");
  await page.getByRole("button", { name: "decrease grid extent on M" }).click();
  await page.getByRole("button", { name: "decrease grid extent on M" }).click();
  await expect(m).toHaveValue("8");
  expect((await snapshot(page)).viewCfgs.C?.tile).toBeUndefined();
  await page.getByRole("button", { name: "apply", exact: true }).click();
  await expect.poll(async () => (await snapshot(page)).viewCfgs.C?.tile?.[0]).toBe(8);
});
