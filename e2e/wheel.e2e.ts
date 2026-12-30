import type { Page } from "@playwright/test";
import { expect, runSource, test } from "./fixtures";

/* The canvas zooms on the wheel, and Ctrl+wheel (a trackpad pinch) is also the
   browser's page zoom. Only a real page shows whether the default was stopped:
   React's root wheel listener is passive, where stopping it does nothing. */
const SOURCE = "X = Tensor(8, 16, dtype=float32)\nY = relu(X)\nZ = exp(Y)\n";

const transform = (page: Page) => page.locator(".graph-inner").evaluate((el) => (el as HTMLElement).style.transform);

/** Record, for each wheel event from here on, whether its default was stopped. */
async function watchWheel(page: Page): Promise<() => Promise<boolean[]>> {
  await page.evaluate(() => {
    const seen: boolean[] = [];
    Object.assign(window, { __wheel: seen });
    window.addEventListener("wheel", (e) => seen.push(e.defaultPrevented));
  });
  return () => page.evaluate(() => (window as unknown as { __wheel: boolean[] }).__wheel);
}

test("the wheel zooms the graph and not the page, with and without Ctrl", async ({ page }) => {
  await runSource(page, SOURCE);
  const canvas = (await page.locator(".graph-canvas").boundingBox())!;
  const stopped = await watchWheel(page);
  await page.mouse.move(canvas.x + canvas.width / 2, canvas.y + canvas.height / 2);
  const before = await transform(page);
  await page.mouse.wheel(0, -120);
  await expect.poll(() => transform(page)).not.toBe(before);
  const zoomed = await transform(page);
  await page.keyboard.down("Control");
  await page.mouse.wheel(0, -120);
  await page.keyboard.up("Control");
  await expect.poll(() => transform(page)).not.toBe(zoomed);
  expect(await stopped()).toEqual([true, true]);
});

test("a wheel inside a card's menu leaves the graph where it is", async ({ page }) => {
  await runSource(page, SOURCE);
  await page.getByRole("button", { name: "arrange", exact: true }).click();
  await page.locator('.tensor-card[data-tensor="Y"]').click({ button: "right" });
  const menu = (await page.locator(".options-menu").boundingBox())!;
  const seen = await watchWheel(page);
  const before = await transform(page);
  await page.mouse.move(menu.x + menu.width / 2, menu.y + menu.height / 2);
  await page.mouse.wheel(0, -120);
  await expect.poll(async () => (await seen()).length).toBe(1);
  expect(await transform(page)).toBe(before);
});
