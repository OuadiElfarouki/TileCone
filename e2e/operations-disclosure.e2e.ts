import { expect, runSource, test } from "./fixtures";

test("operations opens by keyboard and continues to probe the graph", async ({ page }) => {
  await runSource(page, "A = Tensor(8, 8)\nB = Tensor(8, 8)\nY = matmul(A, B)\n");
  const disclosure = page.locator("details.operations-section");
  const summary = disclosure.locator("summary");
  const row = disclosure.locator(".operation-row").first();
  await expect(disclosure).not.toHaveAttribute("open");
  await expect(row).toBeHidden();
  await summary.focus();
  await summary.press("Enter");
  await expect(disclosure).toHaveAttribute("open", "");
  await expect(row).toBeVisible();
  await row.click();
  await expect(page.getByText("What it needs", { exact: true })).toBeVisible();
  await summary.focus();
  await summary.press("Enter");
  await expect(row).toBeHidden();
  await expect(summary).toBeFocused();
});
