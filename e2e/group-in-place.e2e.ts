import type { Page } from "@playwright/test";
import { EXAMPLES } from "../src/examples";
import { act, expect, test } from "./fixtures";

/* Group edits change only the group on the canvas (canvas_grouping.md, "Folding
   and unfolding in place"): grouping draws the frame where the members are,
   folding puts the group's node where its frame was, unfolding opens the frame
   where the node was, and undo gives back the earlier picture exactly. */

const Q = ["einsum_Qp", "reshape_Q4", "permute_dims_Qh"];
const GROUP = `n:group:${Q[0]}`;
const frame = (page: Page, key: string) => page.locator(`.group-frame[data-group="${key}"]`);
const groupNode = (page: Page) => page.locator(`.group-node[data-group="${Q[0]}"]`);
const card = (page: Page, id: string) => page.locator(`.card-slot[data-tensor-id="${id}"]`);

type Box = { x: number; y: number; width: number; height: number };

/**
 * Every drawn node's box, the frames' and the group node's included, relative to
 * the card of Wo, far from the group, which no edit here moves: a viewport change does not count.
 */
const drawn = (page: Page) => page.evaluate(() => {
  const reference = document.querySelector<HTMLElement>('.card-slot[data-tensor-id="Wo"]')!.getBoundingClientRect();
  const boxes: Record<string, { x: number; y: number; width: number; height: number }> = {};
  for (const element of document.querySelectorAll<HTMLElement>(
    ".graph-inner .op-node, .graph-inner .card-slot[data-tensor-id], .graph-inner .group-frame")) {
    const { x, y, width, height } = element.getBoundingClientRect();
    const key = element.classList.contains("group-frame") ? `frame:${element.dataset.group}`
      : element.dataset.group !== undefined ? `n:group:${element.dataset.group}`
      : element.dataset.op !== undefined ? `n:${element.dataset.op}` : `t:${element.dataset.tensorId}`;
    boxes[key] = { x: x - reference.x, y: y - reference.y, width, height };
  }
  return boxes;
});

/** The layer's transform: the viewport. */
const view = (page: Page) => page.locator(".graph-inner").evaluate((element) => (element as HTMLElement).style.transform);

const centre = (box: Box) => ({ x: box.x + box.width / 2, y: box.y + box.height / 2 });
const same = (a: Box, b: Box) =>
  Math.abs(a.x - b.x) < 1 && Math.abs(a.y - b.y) < 1 && Math.abs(a.width - b.width) < 1 && Math.abs(a.height - b.height) < 1;

/** The keys whose box differs between two pictures, among those drawn in both. */
const moved = (before: Record<string, Box>, after: Record<string, Box>, except: readonly string[] = []) =>
  Object.keys(before).filter((key) => !except.includes(key) && after[key] && !same(before[key], after[key]));

async function openAttention(page: Page) {
  await act(page, "loadExampleAsync", EXAMPLES.findIndex((e) => e.name === "Multi-head attention"));
  await expect(page.getByRole("button", { name: "8 folded" })).toBeVisible();
  // Every tensor shown, so the members are separate nodes and their cards are drawn.
  await page.getByRole("button", { name: "8 folded" }).click();
  await expect(card(page, "Qp")).toHaveCount(1);
}

/** Waits for the frame and the drawn picture to settle after an edit. */
async function settled(page: Page) {
  let last = await drawn(page);
  await expect.poll(async () => {
    const now = await drawn(page);
    const still = Object.keys(now).length === Object.keys(last).length && !moved(last, now).length;
    last = now;
    return still;
  }, { intervals: [120, 120, 120, 200, 300] }).toBe(true);
  return last;
}

test.describe("with reduced motion", () => {
  test.beforeEach(async ({ page }) => {
    await page.emulateMedia({ reducedMotion: "reduce" });
    await openAttention(page);
  });

  test("grouping, folding, unfolding and ungrouping change only the group, and undo restores the picture", async ({ page }) => {
    const start = await settled(page);
    const startView = await view(page);

    // (a) Grouping draws the frame around the members where they are.
    await act(page, "createOperationGroup", Q, "Q");
    await expect(frame(page, Q[0])).toHaveCount(1);
    const grouped = await settled(page);
    expect(moved(start, grouped)).toEqual([]);
    const outline = grouped[`frame:${Q[0]}`];
    for (const key of ["n:einsum_Qp", "n:reshape_Q4", "n:permute_dims_Qh", "t:Qp", "t:Q4"]) {
      const box = grouped[key];
      expect(box.x >= outline.x && box.x + box.width <= outline.x + outline.width, key).toBe(true);
    }

    // (b, g) Folding leaves every other node and the view where they were, and
    // centres the group's node where the frame was.
    await act(page, "toggleOperationGroup", Q[0]);
    await expect(groupNode(page)).toHaveCount(1);
    const foldedPicture = await settled(page);
    // Wq, which only the folded group reads, is drawn smaller about its centre.
    expect(moved(grouped, foldedPicture)).toEqual(["t:Wq"]);
    const weight = foldedPicture["t:Wq"];
    expect(weight.height).toBeLessThan(grouped["t:Wq"].height);
    expect(Math.abs(centre(weight).x - centre(grouped["t:Wq"]).x)).toBeLessThan(1);
    expect(Math.abs(centre(weight).y - centre(grouped["t:Wq"]).y)).toBeLessThan(1);
    const at = centre(foldedPicture[GROUP]);
    expect(Math.abs(at.x - centre(outline).x)).toBeLessThan(1);
    expect(Math.abs(at.y - centre(outline).y)).toBeLessThan(1);
    expect(await view(page)).toBe(startView);

    // (d) Undo after the fold gives back exactly the picture before it.
    await act(page, "undoWorkspace");
    await expect(frame(page, Q[0])).toHaveCount(1);
    const undone = await settled(page);
    expect(moved(grouped, undone)).toEqual([]);
    expect(same(undone[`frame:${Q[0]}`], outline)).toBe(true);

    // (c, g) Unfolding opens the frame where it was, centred on the node, and far nodes stay.
    await act(page, "toggleOperationGroup", Q[0]);
    await expect(groupNode(page)).toHaveCount(1);
    const refolded = await settled(page);
    await act(page, "toggleOperationGroup", Q[0]);
    await expect(frame(page, Q[0])).toHaveCount(1);
    const reopened = await settled(page);
    const opened = reopened[`frame:${Q[0]}`];
    expect(Math.abs(centre(opened).x - centre(refolded[GROUP]).x)).toBeLessThan(1);
    expect(Math.abs(centre(opened).y - centre(refolded[GROUP]).y)).toBeLessThan(1);
    expect(Math.abs(centre(opened).x - centre(outline).x)).toBeLessThan(1);
    const far = Object.keys(refolded).filter((key) => key !== GROUP &&
      Math.abs(centre(refolded[key]).x - centre(opened).x) > opened.width / 2 + 300);
    expect(far.length).toBeGreaterThan(0);
    expect(moved(refolded, reopened).filter((key) => far.includes(key))).toEqual([]);
    expect(await view(page)).toBe(startView);

    // (e) Ungrouping an unfolded group moves nothing.
    await act(page, "ungroupOperations", Q[0]);
    await expect(frame(page, Q[0])).toHaveCount(0);
    const ungrouped = await settled(page);
    expect(moved(reopened, ungrouped)).toEqual([]);
  });

  test("ungrouping a folded group opens its operations where its node was", async ({ page }) => {
    await act(page, "createOperationGroup", Q, "Q");
    await act(page, "toggleOperationGroup", Q[0]);
    await expect(groupNode(page)).toHaveCount(1);
    const foldedPicture = await settled(page);
    await act(page, "ungroupOperations", Q[0]);
    await expect(groupNode(page)).toHaveCount(0);
    const after = await settled(page);
    const members = ["n:einsum_Qp", "n:reshape_Q4", "n:permute_dims_Qh", "t:Qp", "t:Q4"];
    const left = Math.min(...members.map((key) => after[key].x));
    const right = Math.max(...members.map((key) => after[key].x + after[key].width));
    expect(Math.abs((left + right) / 2 - centre(foldedPicture[GROUP]).x)).toBeLessThan(1);
  });

  // (f) With reduced motion the placement is final as soon as it is drawn.
  test("an unfold is drawn at its final positions at once", async ({ page }) => {
    await act(page, "createOperationGroup", Q, "Q");
    await act(page, "toggleOperationGroup", Q[0]);
    await expect(groupNode(page)).toHaveCount(1);
    await settled(page);
    await act(page, "toggleOperationGroup", Q[0]);
    await expect(frame(page, Q[0])).toHaveCount(1);
    const first = await drawn(page);
    await page.waitForTimeout(400);
    expect(moved(first, await drawn(page))).toEqual([]);
  });
});

// (f) Without reduced motion the members glide out of the node and settle within about 300 ms.
test("an unfold animates, then settles at its placement", async ({ page }) => {
  await openAttention(page);
  await act(page, "createOperationGroup", Q, "Q");
  await act(page, "toggleOperationGroup", Q[0]);
  await expect(groupNode(page)).toHaveCount(1);
  await settled(page);
  const startView = await view(page);
  await act(page, "toggleOperationGroup", Q[0]);
  await expect(frame(page, Q[0])).toHaveCount(1);
  const first = await drawn(page);
  await page.waitForTimeout(300);
  const final = await drawn(page);
  expect(moved(first, final).length).toBeGreaterThan(0);
  await page.waitForTimeout(200);
  expect(moved(final, await drawn(page))).toEqual([]);
  expect(await view(page)).toBe(startView);
});

test("folding and unfolding from the canvas menu hand focus to the group's other handle", async ({ page }) => {
  await page.emulateMedia({ reducedMotion: "reduce" });
  await openAttention(page);
  await act(page, "createOperationGroup", Q, "Q");
  await expect(frame(page, Q[0])).toHaveCount(1);
  const label = page.locator(`.group-frame-label[data-group="${Q[0]}"]`);
  await label.focus();
  await page.keyboard.press("Shift+F10");
  await page.getByRole("menuitem", { name: "Fold on canvas" }).click();
  await expect(groupNode(page)).toBeFocused();
  await page.keyboard.press("Shift+F10");
  await page.getByRole("menuitem", { name: "Unfold on canvas" }).click();
  await expect(label).toBeFocused();
});
