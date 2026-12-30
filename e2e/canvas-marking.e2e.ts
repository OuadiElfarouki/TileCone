import type { Page } from "@playwright/test";
import { EXAMPLES } from "../src/examples";
import { act, expect, snapshot, test } from "./fixtures";

type Groups = { name: string; nodeIds: string[]; collapsed: boolean }[];
const store = (page: Page) => page.evaluate(() => {
  const s = (window as unknown as {
    __TILECONE__: { getState(): {
      operationGroups: Groups; selectedOp: string | null; selectedGroup: string | null; operationMarks: { ids: string[] };
    } };
  }).__TILECONE__.getState();
  return JSON.parse(JSON.stringify({
    groups: s.operationGroups, selectedOp: s.selectedOp, selectedGroup: s.selectedGroup, marks: s.operationMarks.ids,
  })) as { groups: Groups; selectedOp: string | null; selectedGroup: string | null; marks: string[] };
});
const marks = async (page: Page) => [...(await store(page)).marks].sort();

const node = (page: Page, id: string) => page.locator(`.op-node[data-op="${id}"]`);
const groupNode = (page: Page) => page.locator(".group-node");
const card = (page: Page, id: string) => page.locator(`.card-slot[data-tensor-id="${id}"]`);
const row = (page: Page, id: string) => page.locator(`.operation-list .operation-row[data-node-id="${id}"]`);
const menu = (page: Page) => page.getByRole("menu", { name: "operation options" });
const item = (page: Page, name: string) => menu(page).getByRole("menuitem", { name, exact: true });
/* Near the node's corner, clear of the fold count and the substitute button,
   which own their presses. */
const corner = { x: 3, y: 3 };
const Q = ["einsum_Qp", "permute_dims_Qh", "reshape_Q4"];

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

async function open(page: Page) {
  await act(page, "loadExampleAsync", EXAMPLES.findIndex((e) => e.name === "Multi-head attention"));
  await expect.poll(async () => (await snapshot(page)).draftText).toContain("H = 4");
  await page.locator("details.operations-section > summary").click();
  await expect(row(page, "einsum_Out")).toBeVisible();
}

test("operations are marked on the canvas as in the list, and the marks preview the group", async ({ page }) => {
  await open(page);
  // Unfolded, each operation of the Q projection is a node of its own.
  await act(page, "setFolded", []);
  await expect(node(page, "einsum_Qp")).toBeVisible();

  // A plain click probes and clears the marks; the first Ctrl/Cmd-click after it marks both.
  await act(page, "markOperations", ["einsum_Scores"], false);
  await node(page, "einsum_Qp").click({ position: corner });
  expect(await store(page)).toMatchObject({ selectedOp: "einsum_Qp", marks: [] });
  await node(page, "reshape_Q4").click({ position: corner, modifiers: ["ControlOrMeta"] });
  expect(await marks(page)).toEqual(["einsum_Qp", "reshape_Q4"]);
  expect((await store(page)).selectedOp).toBe("einsum_Qp");
  await expect(node(page, "einsum_Qp")).toHaveClass(/\bmarked\b/);
  await expect(node(page, "reshape_Q4")).toHaveAttribute("aria-label", /, marked$/);
  // The list shows the same marks.
  await expect(row(page, "einsum_Qp")).toHaveClass(/\brange-selected\b/);
  await expect(row(page, "reshape_Q4")).toHaveClass(/\brange-selected\b/);
  await expect(row(page, "permute_dims_Qh")).not.toHaveClass(/\brange-selected\b/);
  // As a group, Qp and Q4 would fold Qp away; Q4 is read by Qh, outside.
  await expect(card(page, "Qp")).toHaveClass(/\bfold-preview\b/);
  await expect(card(page, "Q4")).not.toHaveClass(/\bfold-preview\b/);
  await node(page, "permute_dims_Qh").click({ position: corner, modifiers: ["ControlOrMeta"] });
  await expect(card(page, "Q4")).toHaveClass(/\bfold-preview\b/);
  await expect(card(page, "Qh")).not.toHaveClass(/\bfold-preview\b/);
  // Ctrl/Cmd-click again unmarks.
  await node(page, "permute_dims_Qh").click({ position: corner, modifiers: ["ControlOrMeta"] });
  expect(await marks(page)).toEqual(["einsum_Qp", "reshape_Q4"]);

  // A Ctrl/Cmd press that moves is a move: it marks nothing and probes nothing.
  const before = (await snapshot(page)).nodeOffsets;
  const box = (await node(page, "einsum_Scores").boundingBox())!;
  await page.keyboard.down("ControlOrMeta");
  await page.mouse.move(box.x + 3, box.y + 3);
  await page.mouse.down();
  await page.mouse.move(box.x + 3, box.y + 40, { steps: 5 });
  await page.mouse.up();
  await page.keyboard.up("ControlOrMeta");
  await expect.poll(async () => (await snapshot(page)).nodeOffsets).not.toEqual(before);
  expect(await marks(page)).toEqual(["einsum_Qp", "reshape_Q4"]);
  expect((await store(page)).selectedOp).toBe("einsum_Qp");

  // Escape lets go of the marks and keeps the probe.
  await page.keyboard.press("Escape");
  expect(await store(page)).toMatchObject({ selectedOp: "einsum_Qp", marks: [] });
  await expect(page.locator(".op-node.marked")).toHaveCount(0);

  // Shift-click marks the operations on a path from the anchor, the operation
  // clicked or marked last: from Qp to Qh it is the Q projection.
  await node(page, "einsum_Qp").click({ position: corner });
  await node(page, "permute_dims_Qh").click({ position: corner, modifiers: ["Shift"] });
  expect(await marks(page)).toEqual(Q);
  expect((await store(page)).selectedOp).toBe("einsum_Qp");
  await expect(row(page, "permute_dims_Qh")).toHaveClass(/\brange-selected\b/);

  // A click on empty canvas lets go of the marks and the probe.
  const point = (await emptyCanvasPoint(page))!;
  await page.mouse.click(point.x, point.y);
  expect(await store(page)).toMatchObject({ selectedOp: null, marks: [] });

  // Qp and Scores cannot form a group: Q4 and Qh lie between them and say so.
  await node(page, "einsum_Qp").click({ position: corner, modifiers: ["ControlOrMeta"] });
  await node(page, "einsum_Scores").click({ position: corner, modifiers: ["ControlOrMeta"] });
  for (const id of ["reshape_Q4", "permute_dims_Qh"]) {
    await expect(node(page, id)).toHaveClass(/\bin-the-way\b/);
    await expect(node(page, id)).toHaveAttribute("aria-label", /lies between the marked operations/);
  }
  await expect(node(page, "einsum_Qp")).not.toHaveClass(/\bin-the-way\b/);
  await expect(page.locator(".card-slot.fold-preview")).toHaveCount(0);
  // Right-click on a marked node opens the menu for all the marks.
  await node(page, "einsum_Scores").click({ position: corner, button: "right" });
  await expect(item(page, "Group")).toHaveAttribute("aria-disabled", "true");
  await item(page, "Group").hover();
  await expect(page.getByRole("tooltip")).toContainText("Q4");
  await page.keyboard.press("Escape");
  await expect(menu(page)).toHaveCount(0);
  expect(await marks(page)).toEqual(["einsum_Qp", "einsum_Scores"]);

  // Right-click on an unmarked node opens its menu without marking it: one operation cannot form a group.
  await node(page, "softmax_P").click({ position: corner, button: "right" });
  await expect(item(page, "Group")).toHaveAttribute("aria-disabled", "true");
  await expect(page.getByRole("tooltip")).toHaveCount(0);
  await item(page, "Group").hover();
  await expect(page.getByRole("tooltip")).toHaveText("Select at least two operations to group.");
  await expect(node(page, "softmax_P")).not.toHaveClass(/\bmarked\b/);
  expect(await marks(page)).toEqual(["einsum_Qp", "einsum_Scores"]);
  await page.keyboard.press("Escape");
  await page.keyboard.press("Escape");
  expect(await marks(page)).toEqual([]);

  // Marks made in the list show on the canvas.
  await row(page, "einsum_Qp").click({ modifiers: ["ControlOrMeta"] });
  await row(page, "reshape_Q4").click({ modifiers: ["ControlOrMeta"] });
  await row(page, "permute_dims_Qh").click({ modifiers: ["ControlOrMeta"] });
  for (const id of Q) await expect(node(page, id)).toHaveClass(/\bmarked\b/);

  // Group from the canvas menu makes the group and clears the marks.
  const history = (await snapshot(page)).history;
  await node(page, "reshape_Q4").click({ position: corner, button: "right" });
  await expect(item(page, "Group")).not.toHaveAttribute("aria-disabled", /.*/);
  await item(page, "Group").click();
  expect((await store(page)).groups).toEqual([{ name: "Group 1", nodeIds: ["einsum_Qp", "reshape_Q4", "permute_dims_Qh"], collapsed: false }]);
  expect(await marks(page)).toEqual([]);
  await expect.poll(async () => (await snapshot(page)).history).toBe(history + 1);
  // The marks are exactly the unfolded group: the preview shows what Fold on canvas would hide.
  await node(page, "einsum_Qp").click({ position: corner, modifiers: ["ControlOrMeta"] });
  await node(page, "permute_dims_Qh").click({ position: corner, modifiers: ["Shift"] });
  expect(await marks(page)).toEqual(Q);
  await expect(card(page, "Qp")).toHaveClass(/\bfold-preview\b/);
  await expect(card(page, "Q4")).toHaveClass(/\bfold-preview\b/);
});

test("the keyboard marks and opens the menu on a focused node", async ({ page }) => {
  await open(page);
  await act(page, "setFolded", []);
  await act(page, "setSelectedOp", null);
  await node(page, "einsum_Scores").focus();
  await page.keyboard.press("ControlOrMeta+Enter");
  expect(await marks(page)).toEqual(["einsum_Scores"]);
  await expect(node(page, "einsum_Scores")).toHaveAttribute("aria-keyshortcuts", /Shift\+F10/);
  expect((await store(page)).selectedOp).toBeNull();
  await node(page, "softmax_P").focus();
  await page.keyboard.press("Shift+Enter");
  expect(await marks(page)).toEqual(["einsum_Scores", "softmax_P"]);
  await page.keyboard.press("Shift+F10");
  await expect(menu(page)).toBeVisible();
  await expect(item(page, "Group")).not.toHaveAttribute("aria-disabled", /.*/);
  await page.keyboard.press("Escape");
  await expect(menu(page)).toHaveCount(0);
  await expect(node(page, "softmax_P")).toBeFocused();
  // A plain Enter probes and clears the marks.
  await page.keyboard.press("Enter");
  expect(await store(page)).toMatchObject({ selectedOp: "softmax_P", marks: [] });

  // A right-click opens the node's menu and marks nothing, so the list does not
  // scroll to its row.
  await page.setViewportSize({ width: 1280, height: 480 });
  await page.getByRole("button", { name: "fit", exact: true }).click();
  const panel = page.locator(".side-panel-scroll");
  await panel.evaluate((element) => { element.scrollTop = 0; });
  await expect(row(page, "einsum_Out")).not.toBeInViewport();
  await node(page, "einsum_Out").click({ button: "right" });
  await page.evaluate(() => new Promise((done) => requestAnimationFrame(() => requestAnimationFrame(done))));
  await expect(menu(page)).toBeVisible();
  await expect(item(page, "Group")).toHaveAttribute("aria-disabled", "true");
  expect(await marks(page)).toEqual([]);
  expect(await panel.evaluate((element) => element.scrollTop)).toBe(0);
});

test("a fold node and a folded group mark everything they stand for", async ({ page }) => {
  await open(page);
  await act(page, "setSelectedOp", null);
  // By default the Q projection is folded into Qh's node.
  await expect(node(page, "permute_dims_Qh")).toHaveAttribute("aria-label", /with 2 folded/);
  await node(page, "permute_dims_Qh").click({ position: corner, modifiers: ["ControlOrMeta"] });
  expect(await marks(page)).toEqual(Q);
  await expect(node(page, "permute_dims_Qh")).toHaveClass(/\bmarked\b/);
  for (const id of Q) await expect(row(page, id)).toHaveClass(/\brange-selected\b/);
  // Marked row by row in the list, the fold node is partly marked.
  await row(page, "einsum_Qp").click({ modifiers: ["ControlOrMeta"] });
  await expect(node(page, "permute_dims_Qh")).toHaveClass(/\bmarked-some\b/);
  await expect(node(page, "permute_dims_Qh")).toHaveAttribute("aria-label", /, partly marked$/);
  await page.keyboard.press("Escape");

  // A folded group node toggles its members' marks, and keeps the selection out of it.
  // Grouping refuses operations drawn as one fold node: each member is drawn apart first.
  await act(page, "setFolded", []);
  await expect(page.locator('.card-slot[data-tensor-id="Qp"]')).toHaveCount(1);
  await act(page, "createOperationGroup", ["einsum_Qp", "reshape_Q4", "permute_dims_Qh"], "Q projection");
  await act(page, "toggleOperationGroup", "einsum_Qp");
  await expect(groupNode(page)).toHaveCount(1);
  await groupNode(page).click({ position: corner, modifiers: ["ControlOrMeta"] });
  expect(await marks(page)).toEqual(Q);
  await expect(groupNode(page)).toHaveClass(/\bmarked\b/);
  expect((await store(page)).selectedGroup).toBeNull();
  await groupNode(page).click({ position: corner, modifiers: ["ControlOrMeta"] });
  expect(await marks(page)).toEqual([]);
  // A plain click selects the group and leaves the marks.
  await act(page, "markOperations", ["einsum_Scores"], false);
  await groupNode(page).click({ position: corner });
  expect(await store(page)).toMatchObject({ selectedGroup: "einsum_Qp", marks: ["einsum_Scores"] });

  // A group's menu acts on the group and leaves the marks, as on its header.
  await groupNode(page).click({ position: corner, button: "right" });
  expect((await store(page)).marks).toEqual(["einsum_Scores"]);
  // Rename group from the canvas menu edits the name on the node.
  await item(page, "Rename group").click();
  const field = groupNode(page).getByLabel("Group name");
  await expect(field).toBeFocused();
  await expect(field).toHaveValue("Q projection");
  await field.fill("Queries");
  await field.press("Enter");
  await expect(field).toHaveCount(0);
  expect((await store(page)).groups[0].name).toBe("Queries");
  await expect(groupNode(page)).toHaveAttribute("aria-label", /^Queries group/);
  // Escape in the field keeps the old name.
  await groupNode(page).click({ position: corner, button: "right" });
  await item(page, "Rename group").click();
  await groupNode(page).getByLabel("Group name").fill("Other");
  await groupNode(page).getByLabel("Group name").press("Escape");
  expect((await store(page)).groups[0].name).toBe("Queries");
});
