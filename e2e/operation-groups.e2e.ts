import type { Page } from "@playwright/test";
import { EXAMPLES } from "../src/examples";
import { act, expect, snapshot, test } from "./fixtures";

type Groups = { name: string; nodeIds: string[]; collapsed: boolean }[];
type Stored = { groups: Groups; selectedOp: string | null; selectedGroup: string | null; marks: string[] };
const store = (page: Page) => page.evaluate(() => {
  const s = (window as unknown as {
    __TILECONE__: { getState(): {
      operationGroups: Groups; selectedOp: string | null; selectedGroup: string | null; operationMarks: { ids: string[] };
    } };
  }).__TILECONE__.getState();
  return JSON.parse(JSON.stringify({
    groups: s.operationGroups, selectedOp: s.selectedOp, selectedGroup: s.selectedGroup, marks: s.operationMarks.ids,
  })) as Stored;
});
// The marks live in the store, shared with the canvas; the list only shows them.
const marks = async (page: Page) => [...(await store(page)).marks].sort();

const list = (page: Page) => page.locator(".operation-list");
const row = (page: Page, id: string) => list(page).locator(`.operation-row[data-node-id="${id}"]`);
const marked = (page: Page) => list(page).locator(".operation-row.range-selected");
const menu = (page: Page) => page.getByRole("menu", { name: "operation options" });
const item = (page: Page, name: string) => menu(page).getByRole("menuitem", { name, exact: true });
// A group's header holds two buttons: the arrow that collapses it and the name that selects it.
const heading = (page: Page, name: string) => list(page).locator(".operation-group-heading", { hasText: name });
const arrow = (page: Page, name: string) => heading(page, name).locator(".operation-group-disclosure");
const label = (page: Page, name: string) => heading(page, name).locator(".operation-group-label");

test("operations marked with Ctrl-click form a named group that undo and Escape treat correctly", async ({ page }) => {
  await act(page, "loadExampleAsync", EXAMPLES.findIndex((e) => e.name === "Multi-head attention"));
  await expect.poll(async () => (await snapshot(page)).draftText).toContain("H = 4");
  await page.locator("details.operations-section > summary").click();
  await expect(row(page, "einsum_Qp")).toBeVisible();

  // As in file managers, a plain click chooses a row and the Ctrl-clicks after it
  // add to that row: click Qp, Ctrl-click Q4 and Qh, and the Q projection is marked.
  await row(page, "einsum_Qp").click();
  await expect.poll(async () => (await store(page)).selectedOp).toBe("einsum_Qp");
  await expect(marked(page)).toHaveCount(0);
  for (const id of ["reshape_Q4", "permute_dims_Qh"])
    await row(page, id).click({ modifiers: ["ControlOrMeta"] });
  await expect(marked(page)).toHaveCount(3);
  expect(await marks(page)).toEqual(["einsum_Qp", "permute_dims_Qh", "reshape_Q4"]);
  await expect(row(page, "einsum_Qp")).toHaveAttribute("aria-description", "marked for grouping");
  await expect(row(page, "einsum_Scores")).not.toHaveAttribute("aria-description", /.*/);

  // Group: the header opens for renaming with the default name.
  const history = (await snapshot(page)).history;
  await row(page, "reshape_Q4").click({ button: "right" });
  await expect(item(page, "Group")).not.toHaveAttribute("aria-disabled", /.*/);
  await expect(item(page, "Ungroup")).toHaveAttribute("aria-disabled", "true");
  await item(page, "Group").click();
  const name = list(page).getByLabel("Group name");
  await expect(name).toBeFocused();
  await expect(name).toHaveValue("Group 1");
  await name.fill("Q projection");
  await name.press("Enter");
  await expect(label(page, "Q projection")).toBeFocused();
  await expect(arrow(page, "Q projection")).toHaveAttribute("aria-expanded", "true");
  await expect(marked(page)).toHaveCount(0);
  // One entry from creating the group and one from renaming it, the blur after Enter adding none.
  await expect.poll(async () => (await snapshot(page)).history).toBe(history + 2);
  expect((await store(page)).groups).toEqual([
    { name: "Q projection", nodeIds: ["einsum_Qp", "reshape_Q4", "permute_dims_Qh"], collapsed: false },
  ]);

  // Collapsing redraws the group as one box on the canvas, so it is an undo step
  // of its own, undone before the rename.
  await arrow(page, "Q projection").click();
  await expect(row(page, "einsum_Qp")).toHaveCount(0);
  await expect.poll(async () => (await snapshot(page)).history).toBe(history + 3);
  await page.keyboard.press("Control+z");
  await expect.poll(async () => (await store(page)).groups).toEqual([
    { name: "Q projection", nodeIds: ["einsum_Qp", "reshape_Q4", "permute_dims_Qh"], collapsed: false },
  ]);
  await expect(row(page, "einsum_Qp")).toBeVisible();
  await page.keyboard.press("Control+z");
  await expect.poll(async () => (await store(page)).groups).toEqual([
    { name: "Group 1", nodeIds: ["einsum_Qp", "reshape_Q4", "permute_dims_Qh"], collapsed: false },
  ]);
  await page.keyboard.press("Control+z");
  await expect.poll(async () => (await store(page)).groups).toEqual([]);

  // Qp and Scores are linked only through Q4 and Qh, so they cannot form a group.
  await row(page, "einsum_Qp").click({ modifiers: ["ControlOrMeta"] });
  await row(page, "einsum_Scores").click({ modifiers: ["ControlOrMeta"] });
  await row(page, "einsum_Scores").click({ button: "right" });
  await expect(item(page, "Group")).toHaveAttribute("aria-disabled", "true");
  // The reason is said on trying the entry, not as a line of the menu.
  const refusal = page.getByRole("tooltip");
  await expect(refusal).toHaveCount(0);
  await expect(menu(page).locator(".options-info")).toHaveCount(0);
  await item(page, "Group").hover();
  await expect(refusal).toContainText("Q4");
  await expect(refusal).toContainText("Qh");
  await item(page, "Rename group").hover();
  await expect(refusal).toHaveText("Select operations from one group");
  // The keyboard reads it by walking to the entry.
  await page.mouse.move(0, 0);
  await expect(refusal).toHaveCount(0);
  await page.keyboard.press("Home");
  await page.keyboard.press("ArrowDown");
  await page.keyboard.press("ArrowUp");
  await expect(refusal).toContainText("Q4");
  await page.keyboard.press("Escape");
  await expect(menu(page)).toHaveCount(0);
  await page.keyboard.press("Escape");
  await expect(marked(page)).toHaveCount(0);

  // Shift-click marks the operations on a path between the anchor and the
  // clicked one: the Q projection, not the K and V rows the list interleaves.
  await row(page, "einsum_Qp").click();
  await row(page, "permute_dims_Qh").click({ modifiers: ["Shift"] });
  const order = await list(page).locator(".operation-row").evaluateAll((rows) => rows.map((r) => (r as HTMLElement).dataset.nodeId ?? ""));
  const q = ["einsum_Qp", "reshape_Q4", "permute_dims_Qh"];
  const interleaved = order.slice(order.indexOf("einsum_Qp"), order.indexOf("permute_dims_Qh") + 1).filter((id) => !q.includes(id));
  expect(interleaved.length).toBeGreaterThan(0);
  await expect(marked(page)).toHaveCount(3);
  expect(await marks(page)).toEqual(["einsum_Qp", "permute_dims_Qh", "reshape_Q4"]);
  for (const id of interleaved) await expect(row(page, id)).not.toHaveClass(/range-selected/);
  // Ctrl/Cmd+Shift adds a second range from the same anchor; Shift alone replaces.
  await row(page, "einsum_Scores").click({ modifiers: ["Shift", "ControlOrMeta"] });
  expect(await marks(page)).toEqual(["einsum_Qp", "einsum_Scores", "permute_dims_Qh", "reshape_Q4"]);
  await row(page, "reshape_Q4").click({ modifiers: ["Shift"] });
  expect(await marks(page)).toEqual(["einsum_Qp", "reshape_Q4"]);
  // Shift+Enter on a focused row is the keyboard's Shift-click.
  await row(page, "permute_dims_Qh").focus();
  await page.keyboard.press("Shift+Enter");
  expect(await marks(page)).toEqual(["einsum_Qp", "permute_dims_Qh", "reshape_Q4"]);
  expect((await store(page)).selectedOp).toBe("einsum_Qp");

  // Escape closes the menu first, then clears the marks, and leaves the probed operation.
  await row(page, "reshape_Q4").click({ button: "right" });
  await expect(menu(page)).toBeVisible();
  await page.keyboard.press("Escape");
  await expect(menu(page)).toHaveCount(0);
  await expect(marked(page)).toHaveCount(3);
  await page.keyboard.press("Escape");
  await expect(marked(page)).toHaveCount(0);
  expect(await marks(page)).toEqual([]);
  expect((await store(page)).selectedOp).toBe("einsum_Qp");
  // The next Escape lets go of the probe.
  await page.keyboard.press("Escape");
  await expect.poll(async () => (await store(page)).selectedOp).toBeNull();

  // One press does one thing: with the Arrange tool on, Escape first lets go of the
  // marks and keeps the tool, then puts the tool back.
  await act(page, "setCanvasTool", "arrange");
  await act(page, "toggleOperationMarks", ["einsum_Qp", "reshape_Q4"]);
  await page.keyboard.press("Escape");
  expect(await marks(page)).toEqual([]);
  expect(await page.evaluate(() => (window as unknown as { __TILECONE__: { getState(): { canvasTool: string } } })
    .__TILECONE__.getState().canvasTool)).toBe("arrange");
  await page.keyboard.press("Escape");
  await expect.poll(() => page.evaluate(() => (window as unknown as { __TILECONE__: { getState(): { canvasTool: string } } })
    .__TILECONE__.getState().canvasTool)).toBe("tiles");
});

test("a group's name marks its members, and its header shows how many are marked", async ({ page }) => {
  await act(page, "loadExampleAsync", EXAMPLES.findIndex((e) => e.name === "Multi-head attention"));
  await expect.poll(async () => (await snapshot(page)).draftText).toContain("H = 4");
  await page.locator("details.operations-section > summary").click();
  const members = ["einsum_Qp", "reshape_Q4", "permute_dims_Qh"];
  // Grouping refuses operations drawn as one fold node: each member is drawn apart first.
  await act(page, "setFolded", []);
  await expect(page.locator('.card-slot[data-tensor-id="Qp"]')).toHaveCount(1);
  await act(page, "createOperationGroup", members, "Q projection");
  await expect(heading(page, "Q projection")).toBeVisible();

  // Ctrl/Cmd-click on the name toggles every member and leaves the group unselected.
  await label(page, "Q projection").click({ modifiers: ["ControlOrMeta"] });
  expect(await marks(page)).toEqual([...members].sort());
  await expect(heading(page, "Q projection")).toHaveAttribute("data-marked", "all");
  expect((await store(page)).selectedGroup).toBeNull();
  await label(page, "Q projection").click({ modifiers: ["ControlOrMeta"] });
  expect(await marks(page)).toEqual([]);
  await expect(heading(page, "Q projection")).not.toHaveAttribute("data-marked", /.*/);

  // A member marked on its own leaves the header partly marked.
  await row(page, "reshape_Q4").click({ modifiers: ["ControlOrMeta"] });
  await expect(heading(page, "Q projection")).toHaveAttribute("data-marked", "some");
  // Shift-click on the name marks the operations between the anchor and the members.
  await row(page, "einsum_Scores").click();
  await label(page, "Q projection").click({ modifiers: ["Shift"] });
  expect(await marks(page)).toEqual(["einsum_Qp", "einsum_Scores", "permute_dims_Qh", "reshape_Q4"]);
  await expect(heading(page, "Q projection")).toHaveAttribute("data-marked", "all");

  // Folding drops the members' marks, which a folded group could not show apart.
  await arrow(page, "Q projection").click();
  expect(await marks(page)).toEqual(["einsum_Scores"]);
  await expect(heading(page, "Q projection")).not.toHaveAttribute("data-marked", /.*/);

  // Marks made elsewhere are scrolled into view in the panel, on the folded header for a member.
  const panel = page.locator(".side-panel-scroll");
  await page.setViewportSize({ width: 1280, height: 480 });
  await panel.evaluate((element) => { element.scrollTop = 0; });
  await expect(heading(page, "Q projection")).not.toBeInViewport();
  await act(page, "markOperations", ["reshape_Q4"], false);
  await expect(heading(page, "Q projection")).toHaveAttribute("data-marked", "all");
  await expect(heading(page, "Q projection")).toBeInViewport();
  await expect(arrow(page, "Q projection")).toHaveAttribute("aria-expanded", "false");
});

test("an operation chosen on the canvas leaves its collapsed group closed and shows its header", async ({ page }) => {
  await act(page, "loadExampleAsync", EXAMPLES.findIndex((e) => e.name === "Multi-head attention"));
  await expect.poll(async () => (await snapshot(page)).draftText).toContain("H = 4");
  await page.locator("details.operations-section > summary").click();
  const members = ["einsum_Qp", "reshape_Q4", "permute_dims_Qh"];
  // Grouping refuses operations drawn as one fold node: each member is drawn apart first.
  await act(page, "setFolded", []);
  await expect(page.locator('.card-slot[data-tensor-id="Qp"]')).toHaveCount(1);
  await act(page, "createOperationGroup", members, "Q projection");
  const group = list(page).locator(".operation-group", { has: page.locator(".operation-group-heading", { hasText: "Q projection" }) });
  await arrow(page, "Q projection").click();
  await expect(arrow(page, "Q projection")).toHaveAttribute("aria-expanded", "false");
  await expect(row(page, "reshape_Q4")).toHaveCount(0);

  // The canvas and tile edits choose an operation through the store's selected
  // operation. A collapsed group stays closed; its header is lit and shown instead.
  await act(page, "setSelectedOp", "reshape_Q4");
  await expect(group).toHaveClass(/\bcontains-selected\b/);
  await expect(group).not.toHaveClass(/(^|\s)selected\b/);
  await expect(label(page, "Q projection")).toHaveAttribute("aria-label", /contains selected operation/);
  await expect(heading(page, "Q projection")).toBeInViewport();
  await page.waitForTimeout(100);
  await expect(arrow(page, "Q projection")).toHaveAttribute("aria-expanded", "false");
  await expect(row(page, "reshape_Q4")).toHaveCount(0);

  // Clicking the name selects the group as a whole, in place of the operation.
  await label(page, "Q projection").click();
  await expect.poll(async () => (await store(page)).selectedGroup).toBe("einsum_Qp");
  expect((await store(page)).selectedOp).toBeNull();
  await expect(label(page, "Q projection")).toHaveAttribute("aria-current", "true");
  await expect(arrow(page, "Q projection")).toHaveAttribute("aria-expanded", "false");

  // The group's menu folds and unfolds it, as the arrow does; probing a
  // member then selects that operation.
  await label(page, "Q projection").click({ button: "right" });
  await expect(item(page, "Fold on canvas")).toHaveCount(0);
  await item(page, "Unfold on canvas").click();
  await expect(arrow(page, "Q projection")).toHaveAttribute("aria-expanded", "true");
  await label(page, "Q projection").click({ button: "right" });
  await item(page, "Fold on canvas").click();
  await expect(arrow(page, "Q projection")).toHaveAttribute("aria-expanded", "false");
  await expect(page.locator(".group-node")).toHaveCount(1);
  await page.keyboard.press("Control+z");
  await expect(arrow(page, "Q projection")).toHaveAttribute("aria-expanded", "true");
  await row(page, "reshape_Q4").click();
  await expect.poll(async () => (await store(page)).selectedOp).toBe("reshape_Q4");
  expect((await store(page)).selectedGroup).toBeNull();
  await expect(row(page, "reshape_Q4")).toHaveClass(/\bselected\b/);
});
