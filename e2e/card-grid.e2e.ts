import { expect, runSource, snapshot, test } from "./fixtures";

test("the card grid can be edited when one axis is empty", async ({ page }) => {
  await runSource(page, "X = Tensor(3, 32)\nE = X[0:0, :]\nY = relu(E)\n");
  await page.getByRole("button", { name: "arrange", exact: true }).click();
  await page.locator('.tensor-card[data-tensor="E"]').click({ button: "right" });
  await page.getByText("set this card's grid…", { exact: true }).click();
  const dialog = page.getByRole("dialog", { name: "grid for E" });
  const inputs = dialog.locator("input");
  await expect(inputs.nth(0)).toBeDisabled();
  await expect(inputs.nth(0)).toHaveValue("1");
  await expect(dialog.getByText("empty", { exact: true })).toBeVisible();
  await expect(inputs.nth(1)).toBeFocused();
  await inputs.nth(1).fill("8");
  await dialog.getByRole("button", { name: "apply" }).click();
  await expect(dialog).toHaveCount(0);
  expect((await snapshot(page)).viewCfgs.E.tile).toEqual([1, 8]);
});
