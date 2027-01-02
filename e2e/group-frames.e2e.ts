import type { Page } from "@playwright/test";
import { EXAMPLES } from "../src/examples";
import { act, expect, runSource, snapshot, test } from "./fixtures";

type Groups = { name: string; nodeIds: string[]; collapsed: boolean }[];
const store = (page: Page) => page.evaluate(() => {
  const s = (window as unknown as {
    __TILECONE__: { getState(): {
      operationGroups: Groups; selectedGroup: string | null; operationMarks: { ids: string[] }; selection: unknown;
    } };
  }).__TILECONE__.getState();
  return JSON.parse(JSON.stringify({
    groups: s.operationGroups, selectedGroup: s.selectedGroup, marks: s.operationMarks.ids, selection: s.selection ?? null,
  })) as { groups: Groups; selectedGroup: string | null; marks: string[]; selection: unknown };
});

const node = (page: Page, id: string) => page.locator(`.op-node[data-op="${id}"]`);
const card = (page: Page, id: string) => page.locator(`.card-slot[data-tensor-id="${id}"]`);
const frame = (page: Page, key: string) => page.locator(`.group-frame[data-group="${key}"]`);
const label = (page: Page, key: string) => page.locator(`.group-frame-label[data-group="${key}"]`);
const menu = (page: Page) => page.getByRole("menu", { name: "operation options" });
const item = (page: Page, name: string) => menu(page).getByRole("menuitem", { name, exact: true });
const corner = { x: 3, y: 3 };
const Q = ["einsum_Qp", "reshape_Q4", "permute_dims_Qh"];

/**
 * Clicks a frame's label through the mouse at its box on screen: the label sits in
 * the scaled graph layer, where a locator's click reported the layer as covering it.
 */
async function clickLabel(page: Page, key: string, options: { button?: "right"; modifiers?: ("ControlOrMeta" | "Shift")[] } = {}) {
  const box = (await label(page, key).boundingBox())!;
  for (const modifier of options.modifiers ?? []) await page.keyboard.down(modifier);
  await page.mouse.click(box.x + box.width - 3, box.y + box.height / 2, { button: options.button ?? "left" });
  for (const modifier of options.modifiers ?? []) await page.keyboard.up(modifier);
}

type Box = { x: number; y: number; width: number; height: number };
const within = (inner: Box, outer: Box) =>
  inner.x >= outer.x - 1 && inner.y >= outer.y - 1 &&
  inner.x + inner.width <= outer.x + outer.width + 1 && inner.y + inner.height <= outer.y + outer.height + 1;
const overlap = (a: Box, b: Box) =>
  a.x < b.x + b.width - 1 && b.x < a.x + a.width - 1 && a.y < b.y + b.height - 1 && b.y < a.y + a.height - 1;

/** Every drawn node's box, keyed as `n:<op>` or `t:<tensor>`. */
const drawn = (page: Page) => page.evaluate(() => Object.fromEntries(
  [...document.querySelectorAll<HTMLElement>(".graph-inner .op-node[data-op], .graph-inner .card-slot[data-tensor-id]")]
    .map((element) => {
      const { x, y, width, height } = element.getBoundingClientRect();
      const key = element.dataset.op !== undefined ? `n:${element.dataset.op}` : `t:${element.dataset.tensorId}`;
      return [key, { x, y, width, height }];
    })));

/** The frame holds exactly `members` among the drawn nodes: they are inside it, the rest clear of it. */
async function expectFrameHolds(page: Page, key: string, members: readonly string[]) {
  const outline = (await frame(page, key).boundingBox())!;
  const boxes = await drawn(page);
  for (const member of members) expect(within(boxes[member], outline), `${member} inside`).toBe(true);
  for (const [other, box] of Object.entries(boxes))
    if (!members.includes(other)) expect(overlap(box, outline), `${other} outside`).toBe(false);
}

async function openAttention(page: Page) {
  await act(page, "loadExampleAsync", EXAMPLES.findIndex((e) => e.name === "Multi-head attention"));
  await expect(page.getByRole("button", { name: "8 folded" })).toBeVisible();
  // Unfolded through the layout control, so the cards inside the frame are drawn.
  await page.getByRole("button", { name: "8 folded" }).click();
  await expect(card(page, "Qp")).toHaveCount(1);
  await page.locator("details.operations-section > summary").click();
}

test("an unfolded group is drawn in a labelled frame that holds its operations and inner tensors", async ({ page }) => {
  await openAttention(page);
  await act(page, "createOperationGroup", Q, "Q projection");
  await expect(frame(page, Q[0])).toHaveCount(1);
  await expect(label(page, Q[0])).toHaveAttribute("aria-label", "Q projection group, 3 operations, unfolded");
  await expectFrameHolds(page, Q[0], ["n:einsum_Qp", "n:reshape_Q4", "n:permute_dims_Qh", "t:Qp", "t:Q4"]);
  const boxes = await drawn(page);
  for (const outside of ["t:X", "t:Wq", "t:Qh"]) expect(boxes[outside], outside).toBeDefined();

  // A click on the label selects the group, as its sidebar header shows.
  await clickLabel(page, Q[0]);
  expect((await store(page)).selectedGroup).toBe(Q[0]);
  await expect(page.locator(".operation-group.selected")).toHaveCount(1);
  await expect(frame(page, Q[0])).toHaveClass(/\bselected\b/);
  await expect(label(page, Q[0])).toHaveAttribute("aria-label", /, selected$/);

  // Ctrl/Cmd-click toggles the members' marks and leaves the selection.
  await clickLabel(page, Q[0], { modifiers: ["ControlOrMeta"] });
  expect([...(await store(page)).marks].sort()).toEqual([...Q].sort());
  await expect(frame(page, Q[0])).toHaveClass(/\bmarked\b/);
  for (const id of Q) await expect(node(page, id)).toHaveClass(/\bmarked\b/);
  await clickLabel(page, Q[0], { modifiers: ["ControlOrMeta"] });
  expect((await store(page)).marks).toEqual([]);
  expect((await store(page)).selectedGroup).toBe(Q[0]);

  // Right-click, Rename group: the name is edited in place on the label.
  await clickLabel(page, Q[0], { button: "right" });
  await item(page, "Rename group").click();
  const field = label(page, Q[0]).getByLabel("Group name");
  await expect(field).toBeFocused();
  await expect(field).toHaveValue("Q projection");
  await field.fill("Queries");
  await field.press("Enter");
  await expect(field).toHaveCount(0);
  expect((await store(page)).groups[0].name).toBe("Queries");
  await expect(label(page, Q[0])).toHaveAttribute("aria-label", /^Queries group/);
  await expect(label(page, Q[0])).toBeFocused();

  // The menu folds the group into one node; undo brings the frame back.
  const history = (await snapshot(page)).history;
  await expect(label(page, Q[0]).getByRole("button")).toHaveCount(0);
  await clickLabel(page, Q[0], { button: "right" });
  await item(page, "Fold on canvas").click();
  await expect(frame(page, Q[0])).toHaveCount(0);
  await expect(page.locator(".group-node")).toHaveCount(1);
  await expect.poll(async () => (await snapshot(page)).history).toBe(history + 1);
  await act(page, "undoWorkspace");
  await expect(page.locator(".group-node")).toHaveCount(0);
  await expect(frame(page, Q[0])).toHaveCount(1);
  await expectFrameHolds(page, Q[0], ["n:einsum_Qp", "n:reshape_Q4", "n:permute_dims_Qh", "t:Qp", "t:Q4"]);
});

test("Group chosen on the canvas opens the new frame's name", async ({ page }) => {
  await openAttention(page);
  await node(page, "einsum_Qp").click({ position: corner, modifiers: ["ControlOrMeta"] });
  await node(page, "permute_dims_Qh").click({ position: corner, modifiers: ["Shift"] });
  expect([...(await store(page)).marks].sort()).toEqual([...Q].sort());
  await node(page, "reshape_Q4").click({ position: corner, button: "right" });
  await item(page, "Group").click();
  const field = label(page, Q[0]).getByLabel("Group name");
  await expect(field).toBeFocused();
  await field.fill("Q");
  await field.press("Enter");
  expect((await store(page)).groups).toEqual([{ name: "Q", nodeIds: Q, collapsed: false }]);
  await expect(label(page, Q[0])).toHaveAttribute("aria-label", /^Q group, 3 operations, unfolded/);
});

test("a frame follows a moved member, keeps outside nodes out and lets cards take tiles", async ({ page }) => {
  await openAttention(page);
  await act(page, "createOperationGroup", Q, "Q projection");
  await expect(frame(page, Q[0])).toHaveCount(1);
  const members = ["n:einsum_Qp", "n:reshape_Q4", "n:permute_dims_Qh", "t:Qp", "t:Q4"];
  const before = (await frame(page, Q[0]).boundingBox())!;

  // A Ctrl/Cmd-drag of a member moves it; the frame grows to hold it.
  const box = (await node(page, "einsum_Qp").boundingBox())!;
  const offsets = (await snapshot(page)).nodeOffsets;
  await page.keyboard.down("ControlOrMeta");
  await page.mouse.move(box.x + 3, box.y + 3);
  await page.mouse.down();
  await page.mouse.move(box.x + 3, box.y + 3 + before.height, { steps: 8 });
  await page.mouse.up();
  await page.keyboard.up("ControlOrMeta");
  await expect.poll(async () => (await snapshot(page)).nodeOffsets).not.toEqual(offsets);
  const after = (await frame(page, Q[0]).boundingBox())!;
  expect(after.height).toBeGreaterThan(before.height);
  await expectFrameHolds(page, Q[0], members);

  // The frame's body takes no press: a drag on Qp's card inside it draws a tile.
  await act(page, "clearSelection");
  expect((await store(page)).selection).toBeNull();
  const grid = (await card(page, "Qp").locator("canvas").first().boundingBox())!;
  await page.mouse.move(grid.x + grid.width * 0.3, grid.y + grid.height * 0.3);
  await page.mouse.down();
  await page.mouse.move(grid.x + grid.width * 0.7, grid.y + grid.height * 0.7, { steps: 4 });
  await page.mouse.up();
  await expect.poll(async () => (await store(page)).selection).not.toBeNull();
});

test("a small graph's group is framed around its operations and the tensor between them", async ({ page }) => {
  await act(page, "loadExampleAsync", EXAMPLES.findIndex((e) => e.name === "Layernorm + residual"));
  const ops = await page.evaluate(() => [...document.querySelectorAll<HTMLElement>(".op-node[data-op]")].map((e) => e.dataset.op!));
  expect(ops).toHaveLength(2);
  const [first, second] = ops.sort((a, b) => (a.startsWith("layer_norm") ? -1 : b.startsWith("layer_norm") ? 1 : 0));
  await act(page, "createOperationGroup", [first, second], "Block");
  await expect(frame(page, first)).toHaveCount(1);
  await expectFrameHolds(page, first, [`n:${first}`, `n:${second}`, "t:H"]);
  // The keyboard selects and marks on a focused label.
  await label(page, first).focus();
  await page.keyboard.press("Enter");
  expect((await store(page)).selectedGroup).toBe(first);
  await page.keyboard.press("ControlOrMeta+Enter");
  expect([...(await store(page)).marks].sort()).toEqual([first, second].sort());
  await page.keyboard.press("Shift+F10");
  await expect(menu(page)).toBeVisible();
  await expect(item(page, "Fold on canvas")).toBeVisible();
  await page.keyboard.press("Escape");
});

test("a longer sequence moves a group as one, and no operation outside it", async ({ page }) => {
  await openAttention(page);
  await act(page, "createOperationGroup", Q, "Q projection");
  await expect(frame(page, Q[0])).toHaveCount(1);
  const before = await drawn(page);
  const source = (await snapshot(page)).dslText;
  await runSource(page, source.replace("S = 128", "S = 512"));
  await expect.poll(async () => (await drawn(page))["t:Qh"].height).not.toBe(before["t:Qh"].height);
  await expectFrameHolds(page, Q[0], ["n:einsum_Qp", "n:reshape_Q4", "n:permute_dims_Qh", "t:Qp", "t:Q4"]);
  // Operations keep their size, so only the group, whose cards grew, gives way.
  const after = await drawn(page);
  const moved = (key: string) => [after[key].x - before[key].x, after[key].y - before[key].y].map(Math.round);
  const operations = Object.keys(before).filter((key) => key.startsWith("n:"));
  const members = Q.map((id) => `n:${id}`);
  expect(operations.filter((key) => !members.includes(key) && moved(key).some((by) => Math.abs(by) > 1))).toEqual([]);
  for (const member of members) expect(moved(member)).toEqual(moved(members[0]));
});
