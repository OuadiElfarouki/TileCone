import type { Page } from "@playwright/test";
import { EXAMPLES } from "../src/examples";
import { act, expect, test } from "./fixtures";

const store = (page: Page) => page.evaluate(() => {
  const s = (window as unknown as {
    __TILECONE__: { getState(): { selectedOp: string | null; selectedGroup: string | null } };
  }).__TILECONE__.getState();
  return { selectedOp: s.selectedOp, selectedGroup: s.selectedGroup };
});
const card = (page: Page, id: string) => page.locator(`.card-slot[data-tensor-id="${id}"]`);
const groupNode = (page: Page) => page.locator(".group-node");

test("a collapsed group is one node on the canvas that a tile reaches without opening it", async ({ page }) => {
  await act(page, "loadExampleAsync", EXAMPLES.findIndex((e) => e.name === "Multi-head attention"));
  await expect(page.getByRole("button", { name: "8 folded" })).toBeVisible();
  // Grouping refuses operations drawn as one fold node: each member is drawn apart first.
  await act(page, "setFolded", []);
  await expect(page.locator('.card-slot[data-tensor-id="Qp"]')).toHaveCount(1);
  await act(page, "createOperationGroup", ["einsum_Qp", "reshape_Q4", "permute_dims_Qh"], "Q projection");
  await act(page, "toggleOperationGroup", "einsum_Qp");

  await expect(groupNode(page)).toHaveCount(1);
  await expect(groupNode(page)).toHaveAttribute("aria-label", /^Q projection group, 3 operations, folded/);
  // Zoomed in, the node holds its name and its operation count.
  await act(page, "setFocusNode", { kind: "op", id: "reshape_Q4" });
  for (let step = 0; step < 9; step++) await page.getByTitle("zoom in", { exact: true }).click();
  await act(page, "setFocusNode", { kind: "op", id: "reshape_Q4" });
  await expect(groupNode(page)).toContainText("Q projection");
  await expect(groupNode(page)).toContainText("3 ops");
  await expect(card(page, "Qp")).toHaveCount(0);
  await expect(card(page, "Q4")).toHaveCount(0);

  // A member selected elsewhere marks the node apart from the group being selected.
  await act(page, "setSelectedOp", "reshape_Q4");
  await expect(groupNode(page)).toHaveClass(/\bcontains-selected\b/);
  await expect(groupNode(page)).not.toHaveClass(/(^|\s)selected\b/);
  await expect(groupNode(page)).toHaveAttribute("aria-label", /contains the selected operation$/);

  await groupNode(page).click();
  expect(await store(page)).toEqual({ selectedOp: null, selectedGroup: "einsum_Qp" });
  await expect(groupNode(page)).toHaveClass(/(^|\s)selected\b/);
  await expect(groupNode(page)).not.toHaveClass(/\bcontains-selected\b/);
  // `O` and the focus button frame the selected group.
  await expect(page.getByRole("button", { name: "focus", exact: true }))
    .toHaveAttribute("title", /^zoom to the Q projection group /);

  // Out's tile reaches Qp and Q4 backward; the group stays a box and says so.
  await act(page, "setSelection", "Out",
    { boxes: [[{ lo: 0, hi: 1 }, { lo: 0, hi: 8 }, { lo: 0, hi: 128 }]], exact: true, reasons: [] }, "replace");
  await expect(groupNode(page).locator(".group-count")).toHaveText("3 ops · 2 hidden active");
  await expect(groupNode(page)).toHaveAttribute("aria-label", /, 2 active hidden tensors/);
  await expect(groupNode(page)).toHaveAttribute("title", /Qp {2}backward dependency/);
  await expect(card(page, "Qp")).toHaveCount(0);

  // A double-click is not a way to expand: only the menus are, and the node draws no control.
  await groupNode(page).dblclick();
  await expect(groupNode(page)).toHaveCount(1);
  await expect(groupNode(page).getByRole("button")).toHaveCount(0);
  await groupNode(page).click({ button: "right" });
  await page.getByRole("menuitem", { name: "Unfold on canvas" }).click();
  await expect(groupNode(page)).toHaveCount(0);
  await page.keyboard.press("Control+z");
  await expect(groupNode(page)).toHaveCount(1);
  await expect(card(page, "Qp")).toHaveCount(0);
});

/** A point on the canvas that no node or control covers, so a press there is a background click. */
const emptyCanvasPoint = (page: Page) => page.evaluate(() => {
  const canvas = document.querySelector(".graph-canvas")!.getBoundingClientRect();
  for (let y = canvas.top + 60; y < canvas.bottom - 60; y += 15)
    for (let x = canvas.left + 10; x < canvas.right - 10; x += 15) {
      const hit = document.elementFromPoint(x, y);
      if (hit && hit.closest(".graph-canvas") && !hit.closest(".card-slot, .op-node, .graph-hud, .view-mode-bar")) return { x, y };
    }
  return null;
});

/** Whether a card lies wholly within the canvas, as the viewport shows it. */
const inView = (page: Page, id: string) => page.evaluate((tensorId) => {
  const canvas = document.querySelector(".graph-canvas")!.getBoundingClientRect();
  const card = document.querySelector(`.card-slot[data-tensor-id="${tensorId}"]`)?.getBoundingClientRect();
  return !!card && card.left >= canvas.left && card.right <= canvas.right &&
    card.top >= canvas.top && card.bottom <= canvas.bottom;
}, id);

const OUT_TILE = { boxes: [[{ lo: 0, hi: 1 }, { lo: 0, hi: 8 }, { lo: 0, hi: 128 }]], exact: true, reasons: [] };

test("a collapsed group keeps its active hidden count at the fitted zoom, and its menu unfolds it", async ({ page }) => {
  await act(page, "loadExampleAsync", EXAMPLES.findIndex((e) => e.name === "Multi-head attention"));
  await expect(page.getByRole("button", { name: "8 folded" })).toBeVisible();
  // Grouping refuses operations drawn as one fold node: each member is drawn apart first.
  await act(page, "setFolded", []);
  await expect(page.locator('.card-slot[data-tensor-id="Qp"]')).toHaveCount(1);
  await act(page, "createOperationGroup", ["einsum_Qp", "reshape_Q4", "permute_dims_Qh"], "Q projection");
  await act(page, "toggleOperationGroup", "einsum_Qp");
  await act(page, "setSelection", "Out", OUT_TILE, "replace");
  await page.getByTitle(/^fit the whole graph/).click();

  // The accessible name always carries the count; a drawn label carries it before the name.
  await expect(groupNode(page)).toHaveAttribute("aria-label", /, 2 active hidden tensors/);
  if (await groupNode(page).locator(".group-text").count())
    await expect(groupNode(page).locator(".group-text")).toContainText(/2 (hidden )?active/);

  // A click on empty canvas lets the group go, as it does a selected operation.
  await groupNode(page).click();
  expect((await store(page)).selectedGroup).toBe("einsum_Qp");
  const point = await emptyCanvasPoint(page);
  expect(point).not.toBeNull();
  await page.mouse.click(point!.x, point!.y);
  expect(await store(page)).toEqual({ selectedOp: null, selectedGroup: null });

  // Unfolding from the menu does not select the group.
  await groupNode(page).click({ button: "right" });
  await page.getByRole("menuitem", { name: "Unfold on canvas" }).click();
  await expect(groupNode(page)).toHaveCount(0);
  expect((await store(page)).selectedGroup).toBeNull();
});

test("focus on an expanded group frames all of its members", async ({ page }) => {
  await act(page, "loadExampleAsync", EXAMPLES.findIndex((e) => e.name === "Multi-head attention"));
  await page.getByRole("button", { name: "8 folded" }).click();
  await expect(card(page, "Qp")).toHaveCount(1);
  await act(page, "createOperationGroup", ["einsum_Qp", "reshape_Q4", "permute_dims_Qh"], "Q projection");
  // Zoomed in on another part of the graph, neither end of the group is in view.
  await act(page, "setFocusNode", { kind: "tensor", id: "Out" });
  for (let step = 0; step < 8; step++) await page.getByTitle("zoom in", { exact: true }).click();
  await act(page, "setFocusNode", { kind: "tensor", id: "Out" });
  await expect.poll(() => inView(page, "Qp")).toBe(false);

  await act(page, "setSelectedGroup", "einsum_Qp");
  await page.keyboard.press("o");
  await expect.poll(async () => await inView(page, "Qp") && await inView(page, "Qh")).toBe(true);
  await expect.poll(() => inView(page, "Q4")).toBe(true);
});

test("renaming a collapsed group leaves the other cards where they were", async ({ page }) => {
  await act(page, "loadExampleAsync", EXAMPLES.findIndex((e) => e.name === "Multi-head attention"));
  await expect(page.getByRole("button", { name: "8 folded" })).toBeVisible();
  // Grouping refuses operations drawn as one fold node: each member is drawn apart first.
  await act(page, "setFolded", []);
  await expect(page.locator('.card-slot[data-tensor-id="Qp"]')).toHaveCount(1);
  await act(page, "createOperationGroup", ["einsum_Qp", "reshape_Q4", "permute_dims_Qh"], "Q");
  await act(page, "toggleOperationGroup", "einsum_Qp");
  await expect(groupNode(page)).toBeVisible();
  // Positions relative to one card and in units of its width, so a view that
  // refits to the wider node does not count as a move.
  const placement = () => page.evaluate(() => {
    const cards = [...document.querySelectorAll<HTMLElement>(".card-slot[data-tensor-id]")];
    const origin = cards[0].getBoundingClientRect();
    return cards.map((card) => {
      const box = card.getBoundingClientRect();
      return [card.dataset.tensorId,
        Math.round(10 * (box.x - origin.x) / origin.width), Math.round(10 * (box.y - origin.y) / origin.width)];
    });
  });
  const before = await placement();
  await act(page, "renameOperationGroup", "einsum_Qp", "Query projection of every head");
  await expect(groupNode(page)).toHaveAttribute("aria-label", /^Query projection of every head group/);
  await expect.poll(placement).toEqual(before);
});
