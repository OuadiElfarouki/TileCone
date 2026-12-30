import type { Page } from "@playwright/test";
import { EXAMPLES } from "../src/examples";
import { act, expect, snapshot, test } from "./fixtures";

type Box = { x: number; y: number; width: number; height: number };
type Offsets = Record<string, { dx: number; dy: number }>;

const store = (page: Page) => page.evaluate(() => {
  const s = (window as unknown as {
    __TILECONE__: { getState(): {
      selectedOp: string | null; selectedGroup: string | null; operationMarks: { ids: string[] }; nodeOffsets: Offsets;
    } };
  }).__TILECONE__.getState();
  return JSON.parse(JSON.stringify({
    selectedOp: s.selectedOp, selectedGroup: s.selectedGroup, marks: s.operationMarks.ids, offsets: s.nodeOffsets,
  })) as { selectedOp: string | null; selectedGroup: string | null; marks: string[]; offsets: Offsets };
});
const marks = async (page: Page) => [...(await store(page)).marks].sort();

const node = (page: Page, id: string) => page.locator(`.op-node[data-op="${id}"]`);
const card = (page: Page, id: string) => page.locator(`.card-slot[data-tensor-id="${id}"]`);
const frame = (page: Page, key: string) => page.locator(`.group-frame[data-group="${key}"]`);
const label = (page: Page, key: string) => page.locator(`.group-frame-label[data-group="${key}"]`);
const corner = { x: 3, y: 3 };
const Q = ["einsum_Qp", "reshape_Q4", "permute_dims_Qh"];

/** The view's scale: screen px per world px. */
const viewScale = (page: Page) => page.evaluate(() => {
  const inner = document.querySelector<HTMLElement>(".graph-inner")!;
  return new DOMMatrix(getComputedStyle(inner).transform).a;
});

/** Every drawn node's box, keyed as `n:<op>` or `t:<tensor>`. */
const drawn = (page: Page) => page.evaluate(() => Object.fromEntries(
  [...document.querySelectorAll<HTMLElement>(".graph-inner .op-node[data-op], .graph-inner .card-slot[data-tensor-id]")]
    .map((element) => {
      const { x, y, width, height } = element.getBoundingClientRect();
      const key = element.dataset.op !== undefined ? `n:${element.dataset.op}` : `t:${element.dataset.tensorId}`;
      return [key, { x, y, width, height }];
    }))) as Promise<Record<string, Box>>;

const overlap = (a: Box, b: Box) =>
  a.x < b.x + b.width - 1 && b.x < a.x + a.width - 1 && a.y < b.y + b.height - 1 && b.y < a.y + a.height - 1;

/** A Ctrl/Cmd-drag from `from` by `by` screen px, in steps, as a reader's hand would. */
async function ctrlDrag(page: Page, from: { x: number; y: number }, by: { x: number; y: number }) {
  await page.keyboard.down("ControlOrMeta");
  await page.mouse.move(from.x, from.y);
  await page.mouse.down();
  await page.mouse.move(from.x + by.x, from.y + by.y, { steps: 10 });
  await page.mouse.up();
  await page.keyboard.up("ControlOrMeta");
}

/** A point on empty canvas within `reach` px up and to the left of `box`, so a press there is a background press. */
const emptyNear = (page: Page, box: Box, reach = 80) => page.evaluate(({ box, reach }) => {
  for (let d = 6; d <= reach; d += 4)
    for (const [x, y] of [[box.x - d, box.y - d], [box.x - d, box.y + box.height / 2], [box.x + box.width / 2, box.y - d]]) {
      const hit = document.elementFromPoint(x, y);
      if (hit && hit.closest(".graph-canvas") && !hit.closest(".card-slot, .op-node, .group-frame-label, .graph-hud, .view-mode-bar"))
        return { x, y };
    }
  return null;
}, { box, reach });

/** The stored offsets once a placement in progress has written them: two reads apart that agree. */
async function settled(page: Page): Promise<Offsets> {
  let last = JSON.stringify((await store(page)).offsets);
  for (let tries = 0; tries < 20; tries++) {
    await page.waitForTimeout(150);
    const now = JSON.stringify((await store(page)).offsets);
    if (now === last) return JSON.parse(now) as Offsets;
    last = now;
  }
  throw new Error("offsets did not settle");
}

async function openAttention(page: Page, unfold = true) {
  await act(page, "loadExampleAsync", EXAMPLES.findIndex((e) => e.name === "Multi-head attention"));
  await expect.poll(async () => (await snapshot(page)).draftText).toContain("H = 4");
  if (!unfold) return;
  await act(page, "setFolded", []);
  await expect(card(page, "Qp")).toHaveCount(1);
}

test("a member's move stops where its frame would cover another node, and what is stored is what is drawn", async ({ page }) => {
  await openAttention(page);
  await act(page, "createOperationGroup", Q, "Q projection");
  await expect(frame(page, Q[0])).toHaveCount(1);
  const k = await viewScale(page);
  const before = (await drawn(page))["n:einsum_Qp"];
  // Unfolding carried the drawn placement over as offsets, so the move is measured from Qp's.
  const was = (await store(page)).offsets["n:einsum_Qp"] ?? { dx: 0, dy: 0 };
  // Far enough that the frame, following Qp, would reach other nodes.
  const outline = (await frame(page, Q[0]).boundingBox())!;
  await ctrlDrag(page, { x: before.x + corner.x, y: before.y + corner.y }, { x: 0, y: outline.height * 3 });
  await expect.poll(async () => (await store(page)).offsets["n:einsum_Qp"]).not.toEqual(was);

  const after = (await drawn(page))["n:einsum_Qp"];
  const stored = (await store(page)).offsets["n:einsum_Qp"];
  // The stored offset is the drawn displacement: nothing is stored that the scene then undraws.
  expect(Math.abs((after.y - before.y) - (stored.dy - was.dy) * k)).toBeLessThan(1);
  expect(Math.abs((after.x - before.x) - (stored.dx - was.dx) * k)).toBeLessThan(1);
  // No node outside the group lies under its frame.
  const members = ["n:einsum_Qp", "n:reshape_Q4", "n:permute_dims_Qh", "t:Qp", "t:Q4"];
  const grown = (await frame(page, Q[0]).boundingBox())!;
  for (const [key, box] of Object.entries(await drawn(page)))
    if (!members.includes(key)) expect(overlap(box, grown), `${key} outside`).toBe(false);
});

test("a frame's label moves the whole group as one undo step", async ({ page }) => {
  await openAttention(page);
  await act(page, "createOperationGroup", Q, "Q projection");
  await expect(frame(page, Q[0])).toHaveCount(1);
  const history = (await snapshot(page)).history;
  const before = await drawn(page);
  const at = (await label(page, Q[0]).boundingBox())!;
  await ctrlDrag(page, { x: at.x + at.width - 3, y: at.y + at.height / 2 }, { x: 0, y: -12 });

  const after = await drawn(page);
  const members = ["n:einsum_Qp", "n:reshape_Q4", "n:permute_dims_Qh", "t:Qp", "t:Q4"];
  const shift = after["n:einsum_Qp"].y - before["n:einsum_Qp"].y;
  expect(shift).toBeLessThan(0);
  for (const key of members) expect(Math.abs(after[key].y - before[key].y - shift), key).toBeLessThan(1);
  expect(Math.abs(after["n:einsum_Scores"].y - before["n:einsum_Scores"].y)).toBeLessThan(1);
  expect((await snapshot(page)).history).toBe(history + 1);
  // Moving the group did not select or mark anything.
  expect(await store(page)).toMatchObject({ selectedGroup: null, marks: [] });

  await act(page, "undoWorkspace");
  await expect.poll(async () => (await drawn(page))["n:einsum_Qp"]).toEqual(before["n:einsum_Qp"]);
});

const cursorAt = (page: Page, at: { x: number; y: number }) =>
  page.evaluate(({ x, y }) => getComputedStyle(document.elementFromPoint(x, y)!).cursor, at);

test("a group's label is held as a node is, and its drag ends on release even when Shift is pressed during it", async ({ page }) => {
  await openAttention(page);
  await act(page, "createOperationGroup", Q, "Q projection");
  await expect(frame(page, Q[0])).toHaveCount(1);
  await act(page, "setCanvasTool", "arrange");
  const history = (await snapshot(page)).history;
  // The open hand closes at the press, on the frame's label as on an operation.
  for (const handle of [node(page, "einsum_Scores"), label(page, Q[0])]) {
    const box = (await handle.boundingBox())!;
    const at = { x: box.x + 3, y: box.y + box.height / 2 };
    await page.mouse.move(at.x, at.y);
    expect(await cursorAt(page, at)).toBe("grab");
    await page.mouse.down();
    await expect.poll(() => cursorAt(page, at)).toBe("grabbing");
    await page.mouse.up();
    await expect.poll(() => cursorAt(page, at)).toBe("grab");
  }
  const box = (await label(page, Q[0]).boundingBox())!;
  const from = { x: box.x + 3, y: box.y + box.height / 2 };
  await page.mouse.move(from.x, from.y);
  await page.mouse.down();
  await page.mouse.move(from.x, from.y - 6, { steps: 3 });
  await page.keyboard.down("Shift");
  await page.mouse.move(from.x, from.y - 12, { steps: 3 });
  await page.mouse.up();
  await page.keyboard.up("Shift");

  await expect(frame(page, Q[0])).not.toHaveClass(/\bmoving\b/);
  expect(await page.evaluate(() =>
    (window as unknown as { __TILECONE__: { getState(): { dragging: boolean } } }).__TILECONE__.getState().dragging)).toBe(false);
  await expect.poll(async () => (await snapshot(page)).history).toBe(history + 1);
});

test("a frame's empty area is canvas under Arrange: it pans and selects nothing", async ({ page }) => {
  await openAttention(page);
  await act(page, "createOperationGroup", Q, "Q projection");
  await expect(frame(page, Q[0])).toHaveCount(1);
  await act(page, "setCanvasTool", "arrange");
  // A point inside the frame that no node, label or connector covers.
  const inside = await page.evaluate((key) => {
    const box = document.querySelector<HTMLElement>(`.group-frame[data-group="${key}"]`)!.getBoundingClientRect();
    for (let y = box.bottom - 3; y > box.top; y -= 3)
      for (let x = box.left + 3; x < box.right; x += 3) {
        const hit = document.elementFromPoint(x, y);
        if (hit?.closest(".graph-canvas") && !hit.closest(".card-slot, .op-node, .group-frame-label, .graph-hud, .view-mode-bar")) return { x, y };
      }
    return null;
  }, Q[0]);
  expect(inside).not.toBeNull();
  const history = (await snapshot(page)).history;
  const transform = () => page.locator(".graph-inner").evaluate((element: HTMLElement) => element.style.transform);
  await page.mouse.click(inside!.x, inside!.y);
  expect((await store(page)).selectedGroup).toBeNull();
  const before = await transform();
  await page.mouse.move(inside!.x, inside!.y);
  await page.mouse.down();
  await page.mouse.move(inside!.x + 30, inside!.y, { steps: 3 });
  await page.mouse.up();
  await expect.poll(transform).not.toBe(before);
  expect((await snapshot(page)).history).toBe(history);
  expect((await store(page)).selectedGroup).toBeNull();
});

test("a drag on a marked node moves the marked set and the tensors its group would hide", async ({ page }) => {
  await openAttention(page);
  await node(page, "einsum_Qp").click({ position: corner, modifiers: ["ControlOrMeta"] });
  await node(page, "reshape_Q4").click({ position: corner, modifiers: ["ControlOrMeta"] });
  expect(await marks(page)).toEqual(["einsum_Qp", "reshape_Q4"]);
  const history = (await snapshot(page)).history;
  const before = await drawn(page);
  const from = before["n:reshape_Q4"];
  await ctrlDrag(page, { x: from.x + corner.x, y: from.y + corner.y }, { x: 0, y: -10 });

  const after = await drawn(page);
  const shift = after["n:reshape_Q4"].y - before["n:reshape_Q4"].y;
  expect(shift).toBeLessThan(0);
  // The two marked operations and Qp, which a group of them would hide, move together.
  for (const key of ["n:einsum_Qp", "n:reshape_Q4", "t:Qp"]) expect(Math.abs(after[key].y - before[key].y - shift), key).toBeLessThan(1);
  // What is not marked stays, and the marks stay as they were.
  for (const key of ["n:permute_dims_Qh", "t:Q4"]) expect(Math.abs(after[key].y - before[key].y), key).toBeLessThan(1);
  expect(await marks(page)).toEqual(["einsum_Qp", "reshape_Q4"]);
  expect((await snapshot(page)).history).toBe(history + 1);
});

test("a tensor the marks would hide moves the marked set, and its menu offers both", async ({ page }) => {
  await openAttention(page);
  await node(page, "einsum_Qp").click({ position: corner, modifiers: ["ControlOrMeta"] });
  await node(page, "reshape_Q4").click({ position: corner, modifiers: ["ControlOrMeta"] });
  await expect(card(page, "Qp")).toHaveClass(/fold-preview/);
  const before = await drawn(page);
  const from = before["t:Qp"];
  await ctrlDrag(page, { x: from.x + corner.x, y: from.y + corner.y }, { x: 0, y: -10 });

  const after = await drawn(page);
  const shift = after["t:Qp"].y - before["t:Qp"].y;
  expect(shift).toBeLessThan(0);
  for (const key of ["n:einsum_Qp", "n:reshape_Q4", "t:Qp"]) expect(Math.abs(after[key].y - before[key].y - shift), key).toBeLessThan(1);
  for (const key of ["n:permute_dims_Qh", "t:Q4"]) expect(Math.abs(after[key].y - before[key].y), key).toBeLessThan(1);

  // Its menu offers what the marks do, then what the tensor itself does.
  await card(page, "Qp").click({ button: "right", position: corner });
  const menu = page.getByRole("menu", { name: "Qp view" });
  await expect(menu.locator(".options-info").first()).toHaveText("2 operations marked");
  await expect(menu.getByRole("menuitem").first()).toHaveText("Group");
  await expect(menu.getByRole("menuitem", { name: "resize card" })).toBeVisible();
  await expect(menu.getByRole("menuitem", { name: "Ungroup" })).toHaveCount(0);
  expect(await marks(page)).toEqual(["einsum_Qp", "reshape_Q4"]);
  // A tensor outside the marks keeps its own menu.
  await page.keyboard.press("Escape");
  await card(page, "Q4").click({ button: "right", position: corner });
  const own = page.getByRole("menu", { name: "Q4 view" });
  await expect(own).toBeVisible();
  await expect(own.getByRole("menuitem", { name: "Group", exact: true })).toHaveCount(0);
  await page.keyboard.press("Escape");
  // Group, chosen from the tensor, groups the marks.
  await card(page, "Qp").click({ button: "right", position: corner });
  await menu.getByRole("menuitem", { name: "Group", exact: true }).click();
  await expect(frame(page, "einsum_Qp")).toHaveCount(1);
  await expect(label(page, "einsum_Qp").getByLabel("Group name")).toBeFocused();
});

test("Shift-drag on empty canvas marks the operations it touches, and Escape cancels it", async ({ page }) => {
  await openAttention(page);
  const target = (await drawn(page))["n:einsum_Qp"];
  const start = await emptyNear(page, target);
  expect(start).not.toBeNull();
  const end = { x: target.x + target.width / 2, y: target.y + target.height / 2 };

  // Escape before the release leaves the marks as they were.
  await act(page, "markOperations", ["einsum_Scores"], false);
  await page.keyboard.down("Shift");
  await page.mouse.move(start!.x, start!.y);
  await page.mouse.down();
  await page.mouse.move(end.x, end.y, { steps: 6 });
  await expect(page.locator(".mark-rect")).toHaveCount(1);
  await page.keyboard.press("Escape");
  await page.mouse.up();
  await page.keyboard.up("Shift");
  await expect(page.locator(".mark-rect")).toHaveCount(0);
  expect(await marks(page)).toEqual(["einsum_Scores"]);

  // Released, it replaces the marks with what it touched, and pans nothing.
  const offsets = (await store(page)).offsets;
  const k = await viewScale(page);
  await page.keyboard.down("Shift");
  await page.mouse.move(start!.x, start!.y);
  await page.mouse.down();
  await page.mouse.move(end.x, end.y, { steps: 6 });
  await page.mouse.up();
  await page.keyboard.up("Shift");
  const marked = await marks(page);
  expect(marked).toContain("einsum_Qp");
  expect(marked).not.toContain("einsum_Scores");
  expect((await drawn(page))["n:einsum_Qp"]).toEqual(target);
  expect(await viewScale(page)).toBe(k);
  expect((await store(page)).offsets).toEqual(offsets);
});

test("arrow keys move a folded group under the Arrange tool and keep the group selected", async ({ page }) => {
  await openAttention(page);
  await act(page, "createOperationGroup", Q, "Q projection");
  await act(page, "toggleOperationGroup", Q[0]);
  const group = page.locator(".group-node");
  await expect(group).toHaveCount(1);
  await act(page, "setCanvasTool", "arrange");
  // Folding places the group in place, which stores the other nodes' offsets; wait for it to settle.
  const before = await settled(page);
  await group.focus();
  await page.keyboard.press("ArrowDown");
  expect(await store(page)).toMatchObject({ selectedGroup: Q[0], selectedOp: null });
  const after = (await store(page)).offsets;
  const changed = Object.keys(after).filter((key) => JSON.stringify(after[key]) !== JSON.stringify(before[key]));
  expect(changed).toEqual(["n:group:einsum_Qp"]);
  expect(after["n:group:einsum_Qp"].dy).toBeGreaterThan(before["n:group:einsum_Qp"]?.dy ?? 0);
  await expect(group).toBeFocused();
});

test("a plain click seeds what the node shows, and a click away drops the seed", async ({ page }) => {
  await openAttention(page, false);
  await act(page, "setSelectedOp", null);
  // By default the Q projection is folded into Qh's node: the seed is all three.
  await expect(node(page, "permute_dims_Qh")).toHaveAttribute("aria-label", /with 2 folded/);
  await node(page, "permute_dims_Qh").click({ position: corner });
  await node(page, "einsum_Scores").click({ position: corner, modifiers: ["ControlOrMeta"] });
  expect(await marks(page)).toEqual([...Q, "einsum_Scores"].sort());

  // Plain click, click away, Ctrl/Cmd-click: the dismissed operation is not marked.
  await node(page, "einsum_Scores").click({ position: corner });
  const away = await emptyNear(page, (await drawn(page))["n:einsum_Scores"]);
  expect(away).not.toBeNull();
  await page.mouse.click(away!.x, away!.y);
  expect(await store(page)).toMatchObject({ selectedOp: null, marks: [] });
  await node(page, "permute_dims_Qh").click({ position: corner, modifiers: ["ControlOrMeta"] });
  expect(await marks(page)).toEqual([...Q].sort());
});

test("a move starts from where the scene draws a node, even one drawn back out of a frame", async ({ page }) => {
  await openAttention(page);
  await act(page, "createOperationGroup", Q, "Q projection");
  await expect(frame(page, Q[0])).toHaveCount(1);
  // Store an outside node's offset on top of Qp, as an offset carried from another
  // arrangement can be: the scene draws it, and the frame's members, where the layout put them.
  const offsets = await settled(page);
  const drawnBefore = await drawn(page);
  const k = await viewScale(page);
  const qp = drawnBefore["n:einsum_Qp"], scores = drawnBefore["n:einsum_Scores"];
  const was = offsets["n:einsum_Scores"] ?? { dx: 0, dy: 0 };
  await act(page, "setNodeOffsets", {
    "n:einsum_Scores": { dx: was.dx + (qp.x - scores.x) / k, dy: was.dy + (qp.y - scores.y) / k },
  });
  await expect.poll(async () => (await drawn(page))["n:einsum_Scores"]).not.toEqual(drawnBefore["n:einsum_Scores"]);
  const repaired = await drawn(page);
  expect(overlap(repaired["n:einsum_Scores"], (await frame(page, Q[0]).boundingBox())!)).toBe(false);

  // The label's move follows the pointer from what is drawn, and keeps following it.
  const history = (await snapshot(page)).history;
  const at = (await label(page, Q[0]).boundingBox())!;
  await ctrlDrag(page, { x: at.x + at.width - 3, y: at.y + at.height / 2 }, { x: 0, y: -10 });
  const moved = await drawn(page);
  const shift = moved["n:einsum_Qp"].y - repaired["n:einsum_Qp"].y;
  expect(shift).toBeLessThan(0);
  for (const key of ["n:reshape_Q4", "n:permute_dims_Qh", "t:Qp", "t:Q4"])
    expect(Math.abs(moved[key].y - repaired[key].y - shift), key).toBeLessThan(1);
  // Nothing else on screen moved.
  expect(moved["n:einsum_Scores"]).toEqual(repaired["n:einsum_Scores"]);
  expect((await snapshot(page)).history).toBe(history + 1);
  // A second move goes on from there: the stale offset no longer draws the group back.
  const again = (await label(page, Q[0]).boundingBox())!;
  await ctrlDrag(page, { x: again.x + again.width - 3, y: again.y + again.height / 2 }, { x: 0, y: 10 });
  const next = await drawn(page);
  expect(next["n:einsum_Qp"].y - moved["n:einsum_Qp"].y).toBeGreaterThan(5);
  // Undo twice gives back the picture before the moves.
  await act(page, "undoWorkspace");
  await act(page, "undoWorkspace");
  await expect.poll(async () => (await drawn(page))["n:einsum_Qp"]).toEqual(repaired["n:einsum_Qp"]);
  expect((await drawn(page))["n:einsum_Scores"]).toEqual(repaired["n:einsum_Scores"]);
});
