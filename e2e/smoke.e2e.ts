import { EXAMPLES } from "../src/examples";
import { act, expect, snapshot, test } from "./fixtures";

test("the app builds its starting graph in a real browser", async ({ page }) => {
  const s = await snapshot(page);
  expect(s.built).toBe(true);
  await expect(page.getByLabel("graph source", { exact: true })).toBeVisible();
});

test("an enlarged name leaves the over-approximation mark uncovered", async ({ page }) => {
  // The mixture-of-experts step reads its expert weights through an index, so they are marked.
  await act(page, "loadExampleAsync", EXAMPLES.findIndex((e) => e.name === "MoE expert dispatch"));
  const marks = page.locator(".overview-name .tc-approx");
  await expect(marks).toHaveCount(2);
  await page.getByRole("button", { name: "fit", exact: true }).click();
  // Fitted, then two steps in: both marked cards are at the graph's edge and leave the window beyond that.
  for (let step = 0; step < 3; step++) {
    await expect.poll(() => marks.last().evaluate((mark) => {
      const { x, y, width, height } = mark.getBoundingClientRect();
      return document.elementFromPoint(x + width / 2, y + height / 2) === mark;
    })).toBe(true);
    await page.getByTitle("zoom in", { exact: true }).click();
  }
});
