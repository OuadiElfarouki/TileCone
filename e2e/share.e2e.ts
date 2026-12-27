import { decodeWorkspace, encodeWorkspace } from "../src/state/share";
import { EXAMPLES } from "../src/examples";
import type { Page } from "@playwright/test";
import { act, expect, runSource, snapshot, test } from "./fixtures";

const SOURCE = "M = 16\nN = 32\nX = Tensor(M, N, dtype=float16)\nY = relu(X)\nZ = exp(Y)\n";
const region = (rows: [number, number], cols: [number, number]) => ({
  boxes: [[{ lo: rows[0], hi: rows[1] }, { lo: cols[0], hi: cols[1] }]], exact: true, reasons: [],
});

test("a shared link restores the source, tiles with their colours, and card sizes in a fresh browser", async ({ page, browser, context }) => {
  await runSource(page, SOURCE);
  await act(page, "setSelection", "Y", region([0, 4], [0, 4]), "replace");
  await act(page, "setSelection", "Y", region([4, 8], [0, 4]), "union");
  await act(page, "setSelection", "Y", region([8, 12], [0, 4]), "union");
  // Removing the middle tile leaves a gap in the colours, which must survive.
  await act(page, "deleteBox", 1);
  await act(page, "setCardScale", "Z", 1.5);
  const shared = await snapshot(page);
  expect(shared.parts.map((p) => p.hue)).toEqual([0, 2]);

  await context.grantPermissions(["clipboard-read", "clipboard-write"]);
  await page.locator("button.share-btn").click();
  const link = await page.evaluate(() => navigator.clipboard.readText());
  expect(link).toContain("#s=");

  // A new context has no autosave to fall back on: only the link can restore this.
  const fresh = await browser.newContext({ viewport: { width: 1440, height: 900 } });
  const other = await fresh.newPage();
  const problems: string[] = [];
  other.on("pageerror", (error) => problems.push(error.message));
  await other.goto(link);
  await expect.poll(async () => (await snapshot(other)).dslText, { timeout: 15_000 }).toBe(SOURCE);
  const restored = await snapshot(other);
  expect(restored.parts).toEqual(shared.parts);
  expect(restored.viewCfgs.Z.scale).toBe(1.5);
  expect(restored.nodeOffsets).toEqual(shared.nodeOffsets);
  expect(problems).toEqual([]);
  await fresh.close();
});

test("an older link without colour slots restores its tiles in order", async ({ page, context }) => {
  await runSource(page, SOURCE);
  await act(page, "setSelection", "Y", region([0, 4], [0, 4]), "replace");
  await act(page, "setSelection", "Y", region([8, 12], [0, 4]), "union");
  await act(page, "deleteBox", 0);
  await act(page, "setSelection", "Y", region([4, 8], [0, 4]), "union");
  expect((await snapshot(page)).parts.map((p) => p.hue)).toEqual([1, 0]);
  await context.grantPermissions(["clipboard-read", "clipboard-write"]);
  await page.locator("button.share-btn").click();
  const link = new URL(await page.evaluate(() => navigator.clipboard.readText()));
  // The same link as a version written before tiles carried colour slots.
  const current = decodeWorkspace(link.hash)!;
  link.hash = `s=${encodeWorkspace({ ...current, sel: current.sel!.map(({ t, box }) => ({ t, box })) })}`;
  // A hash-only change does not reload the page, so leave it first. Autosave
  // would bring back slots [1, 0]; slots given in order show the link won.
  await page.goto("about:blank");
  await page.goto(link.toString());
  await expect.poll(async () => (await snapshot(page)).parts.map((p) => p.hue), { timeout: 15_000 }).toEqual([0, 1]);
});

test("a workspace too long for a link copies nothing and offers the workspace file", async ({ page, context }) => {
  const comment = Array.from({ length: 120 }, (_, i) => `# note ${i}: ${"abcdefghij".repeat(5)}`).join("\n");
  await runSource(page, `${comment}\n${SOURCE}`);
  await context.grantPermissions(["clipboard-read", "clipboard-write"]);
  await page.evaluate(() => navigator.clipboard.writeText("before"));
  await page.locator("button.share-btn").click();
  const notice = page.locator(".share-notice");
  await expect(notice).toContainText("Nothing was copied");
  expect(await page.evaluate(() => navigator.clipboard.readText())).toBe("before");
  const download = page.waitForEvent("download");
  await notice.getByRole("button", { name: "download workspace" }).click();
  expect((await download).suggestedFilename()).toBe("tilecone-workspace.json");
  await expect(notice).toHaveCount(0);
});

test("a link whose source does not compile says so and opens the source in the editor", async ({ page, browser }) => {
  await runSource(page, SOURCE);
  const hash = await page.evaluate(async () => {
    const share = await import(/* @vite-ignore */ "/src/state/share.ts" as string);
    const s = (window as unknown as { __TILECONE__: { getState(): object } }).__TILECONE__.getState();
    return share.encodeWorkspace({ ...share.workspaceToLink(s), dsl: "A = Tensor(4, 4)\nB = relux(A)\n", sel: null }) as string;
  });
  const fresh = await browser.newContext({ viewport: { width: 1440, height: 900 } });
  const other = await fresh.newPage();
  await other.goto(`/#s=${hash}`);
  const notice = other.locator(".workspace-notice");
  await expect(notice).toContainText("The link could not be restored: line 2:");
  await expect(notice).toContainText("The canvas shows an example.");
  await expect(other.getByLabel("graph source", { exact: true })).toHaveValue(/relux/);
  await expect(other.locator("#source-status")).toContainText("relux");

  // A link cut short in transit carries no source to show.
  const cut = await browser.newContext();
  const third = await cut.newPage();
  await third.goto(`/#s=${hash.slice(0, -25)}`);
  await expect(third.locator(".workspace-notice")).toContainText("The link could not be read");
  await cut.close();
  await fresh.close();
});

test("the same tiling with different chunks survives sharing and restore", async ({ page, browser, context }) => {
  await page.getByRole("button", { name: "plan with this tile" }).click();
  const keep = page.getByRole("button", { name: "keep", exact: true });
  await keep.click();
  const chunk = page.getByLabel("C chunk along K");
  await chunk.fill("256");
  await chunk.press("Enter");
  await expect(page.locator(".plan-compare")).toContainText("128.0 KBover");
  await expect(page.locator(".plan-change")).toContainText(
    "sets C's K chunk all → 256. Largest step shrinks from 128.0 KB to 64.0 KB, now within the 99.0 KB budget.");
  await expect(page.locator(".plan-steps-figures")).toContainText("64.0 KBwithin");
  await keep.click();
  await context.grantPermissions(["clipboard-read", "clipboard-write"]);
  await page.locator("button.share-btn").click();
  const link = await page.evaluate(() => navigator.clipboard.readText());
  const other = await browser.newPage();
  try {
    await other.goto(link);
    const restore = other.getByRole("button", { name: "restore", exact: true });
    await restore.first().click();
    await expect(other.getByLabel("C chunk along K")).toHaveValue("all");
    await restore.last().click();
    await expect(other.getByLabel("C chunk along K")).toHaveValue("256");
  } finally {
    await other.close();
  }
});

test("moved cards return to where they were in a graph laid out downwards, and in a link from before that", async ({ page }) => {
  const long = "X = Tensor(8, 256, dtype=float32)\n" +
    Array.from({ length: 6 }, (_, i) => `T${i} = relu(${i ? `T${i - 1}` : "X"})\n`).join("");
  const places = (target: Page) => target.locator(".card-slot").evaluateAll((cards) =>
    cards.map((card) => [card.getAttribute("data-tensor-id"), (card as HTMLElement).style.left, (card as HTMLElement).style.top]));
  const open = async (link: ReturnType<typeof decodeWorkspace>) => {
    await page.goto("about:blank");
    await page.goto(`/#s=${encodeWorkspace(link!)}`);
    await expect.poll(async () => (await snapshot(page)).nodeOffsets, { timeout: 15_000 }).toEqual({ "t:T2": { dx: 300, dy: 10 } });
    await expect(page.locator(".card-slot")).toHaveCount(7);
  };
  await runSource(page, long);
  await expect(page.locator(".card-slot")).toHaveCount(7);
  await act(page, "setNodeOffset", "t:T2", { dx: 300, dy: 10 });
  const link = { dsl: long, dir: "both" as const, sel: null, pos: { "t:T2": [300, 10] as [number, number] } };
  await expect(page.locator('[data-tensor-id="T2"].card-slot')).toBeVisible();
  const down = await places(page);
  const tops = down.map(([, , top]) => parseFloat(top!));
  expect(Math.max(...tops) - Math.min(...tops)).toBeGreaterThan(400);

  await open({ ...link, flow: "TB" });
  expect(await places(page)).toEqual(down);

  await open(link);
  const across = (await places(page)).filter(([id]) => id !== "T2").map(([, , top]) => parseFloat(top!));
  expect(Math.max(...across) - Math.min(...across)).toBeLessThan(5);
});

test("a size edit keeps the direction of the cards it leaves in place, and so does reopening", async ({ page }) => {
  await act(page, "loadExampleAsync", EXAMPLES.findIndex((e) => e.name === "SwiGLU feed-forward"));
  await expect.poll(async () => (await snapshot(page)).layoutDirection).toBe("TB");
  const wide = (await snapshot(page)).dslText.replace("S = 128", "S = 512");
  await runSource(page, wide);
  expect((await snapshot(page)).layoutDirection).toBe("TB");
  await expect.poll(async () => (await snapshot(page)).placedDirection).toBe("TB");
  // Built on its own, the wide graph would be laid out left to right.
  await act(page, "applyDSLAsync", wide);
  await expect.poll(async () => (await snapshot(page)).layoutDirection).toBe("LR");
});
