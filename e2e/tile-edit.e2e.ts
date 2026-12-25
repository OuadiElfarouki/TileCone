import type { State } from "../src/state/types";
import { act, expect, snapshot, test } from "./fixtures";

const region = (...pairs: [number, number][]) => ({ boxes: [pairs.map(([lo, hi]) => ({ lo, hi }))], exact: true, reasons: [] });

test("editing a tile says what it changed, until undo or another tile", async ({ page }) => {
  const row = (name: string) => page.locator(".cone-row").filter({ has: page.locator("b").getByText(name, { exact: true }) });
  const mark = (name: string) => row(name).locator(".tile-change");
  const range = page.getByLabel("selection range for tile 1 on C", { exact: true });
  const cost = page.locator(".kv").first();
  await act(page, "clearSelection");
  await act(page, "setSelection", "C", region([64, 128], [0, 64]));
  await expect(row("B")).toBeVisible();
  await expect(page.locator(".tile-change")).toHaveCount(0);
  const before = await row("B").boundingBox();

  await range.fill("[64:128, 0:128]");
  await range.press("Enter");
  await expect(page.getByText("was [64:128, 0:64]", { exact: true })).toBeVisible();
  await expect(mark("A")).toHaveText("unchanged");
  await expect(mark("B")).toHaveText("+64.0 KB");
  await expect(cost).toContainText("+4.19M 8.39M");
  await expect(page.getByRole("button", { name: "128 uses per element, was 64 · 64.0 KB" })).toBeVisible();
  // The marks sit on the rows' own lines: the rows keep their height, and move
  // by the one line that says what the tile was.
  const after = await row("B").boundingBox();
  expect(after!.height).toBe(before!.height);
  expect(after!.y - before!.y).toBeLessThan(24);

  // Both inputs still read without scrolling at the two sizes the panel is held to.
  for (const size of [{ width: 1280, height: 800 }, { width: 760, height: 800 }]) {
    await page.setViewportSize(size);
    for (const name of ["A", "B"]) await expect(row(name).locator(".cone-expr")).toBeInViewport({ ratio: 1 });
  }

  // An arrow key moves the tile, which reads as many bytes and not the same ones.
  await range.press("Escape");
  await page.evaluate(() => (document.activeElement as HTMLElement | null)?.blur());
  await page.keyboard.press("ArrowRight");
  const moved = (await snapshot(page)).parts[0].box[1];
  expect(moved.hi - moved.lo).toBe(128);
  expect(moved.lo).toBeGreaterThan(0);
  await expect(page.getByText("was [64:128, 0:128]", { exact: true })).toBeVisible();
  await expect(mark("B")).toHaveText(/^\+(\d+\.0 KB) −\1$/);
  await expect(cost).toContainText("±0 8.39M");

  // Undo goes back to the edit before it, and past the first there is none.
  await page.keyboard.press("Control+z");
  await expect(page.getByText("was [64:128, 0:64]", { exact: true })).toBeVisible();
  await expect(mark("B")).toHaveText("+64.0 KB");
  await page.keyboard.press("Control+z");
  await expect(page.locator(".tile-change, .box-was")).toHaveCount(0);

  await range.fill("[64:128, 0:128]");
  await range.press("Enter");
  await expect(mark("B")).toHaveText("+64.0 KB");
  await act(page, "setSelection", "C", region([128, 192], [0, 64]));
  await expect(page.locator(".tile-change, .box-was")).toHaveCount(0);
});

test("a drag on a tensor that has a tile adds one, as the canvas says", async ({ page }) => {
  await act(page, "clearSelection");
  await act(page, "setSelection", "C", region([64, 128], [0, 64]));
  await expect(page.getByText("drag on a tensor to add a tile · Alt-drag cuts it · arrow keys move it", { exact: true })).toBeVisible();
  const card = page.locator('[data-tensor-id="C"] canvas').first();
  const frame = (await card.boundingBox())!;
  const drag = async (alt: boolean) => {
    if (alt) await page.keyboard.down("Alt");
    await page.mouse.move(frame.x + frame.width * 0.55, frame.y + frame.height * 0.55);
    await page.mouse.down();
    await page.mouse.move(frame.x + frame.width * 0.9, frame.y + frame.height * 0.9, { steps: 4 });
    await page.mouse.up();
    if (alt) await page.keyboard.up("Alt");
  };
  const tiles = () => page.evaluate(() =>
    (window as unknown as { __TILECONE__: { getState(): State } }).__TILECONE__.getState().selection!.parts.length);
  await drag(false);
  expect(await tiles()).toBe(2);
  await drag(true);
  expect(await tiles()).toBe(1);
});
