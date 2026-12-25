import type { Page } from "@playwright/test";
import { act, expect, runSource, snapshot, test } from "./fixtures";

const SOURCE = `M = 16
N = 16
K = 128
E = M * N
A = Tensor(M, K, dtype=float16)
B = Tensor(K, N, dtype=float16)
C = matmul(A, B)
D = reshape(C, [E])
D2 = add(D, D)
`;

/** Press the D2 card's canvas at a fraction of its width: the Plan view
 * inspects the task under the press. */
async function pressTask(page: Page, fraction: number) {
  const canvas = page.locator('.tensor-card[data-tensor="D2"] canvas').first();
  const box = (await canvas.boundingBox())!;
  await page.mouse.click(box.x + box.width * fraction, box.y + box.height / 2);
}

const controls = (page: Page) => page.getByRole("group", { name: "replay controls" });

test.beforeEach(async ({ page }) => {
  await runSource(page, SOURCE);
  await page.locator("#view-plan").click();
  // The plan from the report: D2 and D in tiles of 16, C fused into D's tasks.
  // A first tiling also tiles the operands it computes, so C is fused after.
  await act(page, "setPlanTileAt", "D", [16], [0]);
  await act(page, "setPlanTileAt", "D2", [16], [128]);
  await page.getByRole("button", { name: "fuse C into its consumers" }).click();
  await expect.poll(async () => Object.keys((await snapshot(page)).planTiles).sort()).toEqual(["D", "D2"]);
  await expect.poll(async () => (await snapshot(page)).planTask).toEqual({ tensorId: "D2", coord: [8] });
});

test("a replay steps the producers at depth 2 and stops when the inspected task changes", async ({ page }) => {
  await page.getByRole("group", { name: "replay depth" }).getByRole("button", { name: "2" }).click();
  // The depth names what a step visits; the producers are named once found.
  await expect(page.getByText("steps through producer tasks 1 level up")).toBeVisible();
  await page.getByRole("button", { name: "replay", exact: true }).click();
  await expect(controls(page)).toBeVisible();
  await expect(page.getByText("steps through D tasks 1 level up")).toBeVisible();
  await expect(page.getByText(/D2 \(\d+\) ← D \(\d+\) · \d+ of 16/)).toBeVisible();

  // Mid-playback, inspect another task from the card.
  await pressTask(page, 15.5 / 16);
  await expect.poll(async () => (await snapshot(page)).planTask).toEqual({ tensorId: "D2", coord: [15] });
  await expect(controls(page)).toHaveCount(0);

  // A new replay is about the new task, and runs to its end.
  await page.getByRole("button", { name: "replay", exact: true }).click();
  await expect(controls(page)).toBeVisible();
  await expect(page.getByText(/· 16 of 16/)).toBeVisible({ timeout: 15_000 });
});

test("clearing the plan's tiling mid-replay retires it without an error", async ({ page }) => {
  await page.getByRole("button", { name: "replay", exact: true }).click();
  await expect(controls(page)).toBeVisible();
  await act(page, "setPlanTileAt", "D2", [32], [0]);
  await expect(controls(page)).toHaveCount(0);
});

/* On the button that starts the replay, or on the transport's buttons after a
   press, Space toggles the walk and does not press the button again, which
   would restart the replay. */
test("Space pauses and resumes a replay, from the button that started it", async ({ page }) => {
  const replayButton = page.getByRole("button", { name: "replay", exact: true });
  await replayButton.click();
  await expect(controls(page).getByRole("button", { name: "pause" })).toBeVisible();
  // It is disabled while the frames are prepared, which drops focus; a
  // keyboard reader who tabs back to it is the case that would restart.
  await replayButton.focus();
  await expect(replayButton).toBeFocused();

  await page.keyboard.press("Space");
  await expect(controls(page).getByRole("button", { name: "play", exact: true })).toBeVisible();
  const held = (await snapshot(page)).replayPlayback!;
  expect(held.paused).toBe(true);
  await page.waitForTimeout(400);
  expect((await snapshot(page)).replayPlayback!.visited).toBe(held.visited);

  await page.keyboard.press("Space");
  await expect(controls(page).getByRole("button", { name: "pause" })).toBeVisible();
  await expect.poll(async () => (await snapshot(page)).replayPlayback!.visited).toBeGreaterThan(held.visited);

  // From a focused transport button, one press is one toggle.
  const pause = controls(page).getByRole("button", { name: "pause" });
  await pause.focus();
  await page.keyboard.press("Space");
  // The transport keeps focus through the swap, so the next press continues from it.
  await expect(controls(page).getByRole("button", { name: "play", exact: true })).toBeFocused();
  const before = (await snapshot(page)).replayPlayback!.visited;
  await page.keyboard.press("Space");
  await expect(controls(page).getByRole("button", { name: "pause" })).toBeVisible();
  await page.keyboard.press("Space");
  await expect(controls(page).getByRole("button", { name: "play", exact: true })).toBeVisible();
  expect((await snapshot(page)).replayPlayback!.visited).toBeGreaterThanOrEqual(before);
});

/* A replay of a batched family leaves the plane a slice card draws. The cards
   turn with it, a press or a slider hands one back to the reader, and clearing
   returns every card to the slice it was on. */
test("slice cards turn with the replay and return when it clears", async ({ page }) => {
  await runSource(page, `A = Tensor(batch=2, head=4, m=200, k=64, dtype=float16)
W = Tensor(batch=2, head=4, k=64, n=128, dtype=float16)
C = matmul(A, W)
`);
  for (const id of ["A", "W", "C"]) await act(page, "setViewCfg", id, { projection: false });
  await act(page, "setPlanTileAt", "C", [1, 1, 64, 64], [0, 0, 0, 0]);
  const slider = (id: string, axis: string) =>
    page.locator(`.tensor-card[data-tensor="${id}"]`).getByLabel(`${axis} slice index`);
  const replayButton = page.getByRole("button", { name: "replay", exact: true });
  const position = page.getByRole("slider", { name: "replay task" });
  await replayButton.click();
  // Playing carries every card off head 0 without a slider being touched.
  for (const id of ["A", "W", "C"]) await expect(slider(id, "head")).not.toHaveValue("0");
  await page.keyboard.press("Space");
  await expect(controls(page).getByRole("button", { name: "play", exact: true })).toBeVisible();

  // Task 45 of 64 is batch 1, head 1. Eight tasks share a slice.
  await position.fill("45");
  for (const id of ["A", "W", "C"]) {
    await expect(slider(id, "batch")).toHaveValue("1");
    await expect(slider(id, "head")).toHaveValue("1");
  }
  expect((await snapshot(page)).viewCfgs.C.sliders).toEqual([0, 0, 0, 0]);

  // Playing on, the reader takes C's card: the walk stops, and A holds the run.
  await controls(page).getByRole("button", { name: "play", exact: true }).click();
  await slider("C", "head").fill("0");
  await expect(controls(page).getByRole("button", { name: "play", exact: true })).toBeVisible();
  await expect(slider("C", "head")).toHaveValue("0");
  await expect(slider("A", "batch")).toHaveValue("1");
  await controls(page).getByRole("button", { name: "next task" }).click();
  await expect(slider("C", "head")).not.toHaveValue("0");

  // Clearing gives A back its own slice, and C the one chosen on it.
  await controls(page).getByRole("button", { name: "clear replay" }).click();
  await expect(controls(page)).toHaveCount(0);
  await expect(slider("A", "batch")).toHaveValue("0");
  await expect(slider("C", "batch")).toHaveValue("1");
  await expect(slider("C", "head")).toHaveValue("0");

  // A press inspects the task of the slice on screen, which stays on screen.
  await replayButton.click();
  await position.fill("61");
  await expect(slider("C", "head")).toHaveValue("3");
  const canvas = (await page.locator('.tensor-card[data-tensor="C"] canvas.tc-front').boundingBox())!;
  await page.mouse.click(canvas.x + canvas.width * 0.75, canvas.y + 4);
  await expect.poll(async () => (await snapshot(page)).planTask).toEqual({ tensorId: "C", coord: [1, 3, 0, 1] });
  await expect(controls(page)).toHaveCount(0);
  await expect(slider("C", "batch")).toHaveValue("1");
  await expect(slider("C", "head")).toHaveValue("3");
});

test("a replay can be kept to the slice on screen", async ({ page }) => {
  await runSource(page, `A = Tensor(batch=2, head=4, m=200, k=64, dtype=float16)
W = Tensor(batch=2, head=4, k=64, n=128, dtype=float16)
C = matmul(A, W)
`);
  for (const id of ["A", "W", "C"]) await act(page, "setViewCfg", id, { projection: false });
  await act(page, "setPlanTileAt", "C", [1, 1, 64, 64], [0, 0, 0, 0]);
  const slider = (id: string, axis: string) =>
    page.locator(`.tensor-card[data-tensor="${id}"]`).getByLabel(`${axis} slice index`);
  const position = page.getByRole("slider", { name: "replay task" });
  const only = controls(page).getByRole("button", { name: "this slice" });
  await page.getByRole("button", { name: "replay", exact: true }).click();
  await position.fill("45"); // batch 1, head 1, the fifth of its eight tasks
  await only.click();
  await expect(only).toHaveAttribute("aria-pressed", "true");
  await expect(controls(page)).toContainText("Task C (1, 1, 2, 0) · 5 of 8");

  // Playing to the end stays on the slice.
  await controls(page).getByRole("button", { name: "play", exact: true }).click();
  await expect(controls(page)).toContainText("8 of 8");
  for (const id of ["A", "W", "C"]) await expect(slider(id, "head")).toHaveValue("1");

  // The family's slider moves the replay, and the operands go with it.
  await slider("C", "head").fill("3");
  await expect(controls(page)).toContainText("Task C (1, 3, 3, 1) · 8 of 8");
  for (const id of ["A", "W"]) await expect(slider(id, "head")).toHaveValue("3");

  await only.click();
  await expect(controls(page)).toContainText("Task C (1, 3, 3, 1) · 64 of 64");
});

test("the slices to replay are chosen before it starts", async ({ page }) => {
  await runSource(page, `X = Tensor(batch=2, head=4, m=128, n=128)
Y = relu(X)
`);
  await act(page, "setPlanTileAt", "Y", [1, 1, 64, 64], [0, 0, 0, 0]);
  await act(page, "setViewCfg", "Y", { projection: true });
  const slices = page.getByRole("group", { name: "replay slices" });
  const only = slices.getByRole("button", { name: "this slice" });
  // A projected card shows every slice, so there is none to keep to.
  await expect(only).toBeDisabled();
  await expect(slices).toContainText("Y's card is not in slice");
  await act(page, "setViewCfg", "Y", { projection: false, sliders: [1, 2, 0, 0] });
  await only.click();
  await expect(slices).toContainText("Y at batch 1, head 2");
  await page.getByRole("button", { name: "replay", exact: true }).click();
  await expect(controls(page)).toContainText("Task Y (1, 2, 1, 1) · 4 of 4");
  await expect(controls(page).getByRole("button", { name: "this slice" })).toHaveAttribute("aria-pressed", "true");
  await slices.getByRole("button", { name: "all" }).click();
  await expect(controls(page)).toContainText("28 of 32");
});
