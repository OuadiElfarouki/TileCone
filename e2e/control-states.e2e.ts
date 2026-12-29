import type { Locator, Page } from "@playwright/test";
import { act, expect, runSource, snapshot, test } from "./fixtures";

const style = (target: Locator, property: string) =>
  target.evaluate((element, name) => getComputedStyle(element).getPropertyValue(name), property);

const cursorOver = (page: Page, tensor: string) => style(page.locator(`[data-tensor="${tensor}"] .tc-front`), "cursor");

test("a disabled button is faded and does not answer the pointer", async ({ page }) => {
  await act(page, "setInspectorTab", "plan");
  const move = page.getByRole("button", { name: "arrange", exact: true });
  await expect(move).toBeDisabled();
  const border = await style(move, "border-top-color");
  await move.hover({ force: true });
  expect(await style(move, "border-top-color")).toBe(border);
  expect(await style(move, "cursor")).toBe("default");
  expect(Number(await style(move, "opacity"))).toBeCloseTo(0.4);
});

test("a held button looks pressed, and an option in force wears the toggle's frame", async ({ page }) => {
  const fit = page.getByRole("button", { name: "fit", exact: true });
  await fit.hover();
  const hovered = await style(fit, "background-color");
  await page.mouse.down();
  expect(await style(fit, "background-color")).not.toBe(hovered);
  await page.mouse.up();
  const snap = page.getByRole("button", { name: "snap", exact: true });
  const reading = page.locator('.shape-reading [aria-pressed="true"]');
  await expect(snap).toHaveAttribute("aria-pressed", "true");
  expect(await style(reading, "box-shadow")).toBe(await style(snap, "box-shadow"));
});

test("the axes panel closes on Escape and on a press elsewhere", async ({ page }) => {
  const trigger = page.locator(".grid-popover > summary");
  const panel = page.locator(".grid-popover-panel");
  await trigger.click();
  await expect(panel).toBeVisible();
  // A field being edited takes the first Escape, and the panel the next.
  const field = page.getByLabel("grid tile for M", { exact: true });
  await field.fill("24");
  await field.press("Escape");
  await expect(field).not.toBeFocused();
  await expect(panel).toBeVisible();
  await page.keyboard.press("Escape");
  await expect(panel).toBeHidden();
  await expect(trigger).toBeFocused();
  expect((await snapshot(page)).axisTiles).toEqual({});

  for (const elsewhere of [page.locator('[data-tensor="C"] .tc-front'), page.locator(".brand"), page.locator(".view-mode-hint")]) {
    await trigger.click();
    await expect(panel).toBeVisible();
    const box = (await elsewhere.boundingBox())!;
    await page.mouse.click(box.x + box.width / 2, box.y + box.height / 2);
    await expect(panel).toBeHidden();
  }
});

test("Escape in a parameter field puts back the value it had", async ({ page }) => {
  const field = page.locator("#param-M");
  const source = page.getByLabel("graph source", { exact: true });
  const before = await source.inputValue();
  await field.fill("77");
  await expect(source).toHaveValue(/M = 77/);
  await field.press("Escape");
  await expect(field).toHaveValue("256");
  await expect(field).not.toBeFocused();
  await expect(source).toHaveValue(before);
});

test("the cursor over a node says what a press does", async ({ page }) => {
  await runSource(page, "X = Tensor(64, 32)\nY = relu(X)\n");
  expect(await cursorOver(page, "X")).toBe("crosshair");
  await act(page, "setInspectorTab", "plan");
  expect(await cursorOver(page, "X")).toBe("default");
  expect(await cursorOver(page, "Y")).toBe("crosshair");
  await act(page, "setPlanTile", "Y", [16, 16]);
  await expect.poll(() => cursorOver(page, "Y")).toBe("pointer");

  await act(page, "setInspectorTab", "selection");
  await page.getByRole("button", { name: "arrange", exact: true }).click();
  const card = page.locator('.card-slot[data-tensor="Y"], .card-slot:has([data-tensor="Y"])').first();
  await expect.poll(() => style(card, "cursor")).toBe("grab");
  const box = (await card.boundingBox())!;
  await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2);
  await page.mouse.down();
  await page.mouse.move(box.x + box.width / 2 + 30, box.y + box.height / 2 + 10, { steps: 4 });
  await expect.poll(() => style(card, "cursor")).toBe("grabbing");
  await page.mouse.up();
});
