import type { Page } from "@playwright/test";
import { act, expect, snapshot, test } from "./fixtures";

const source = "tests/fixtures/pytorch/multi_head.tc";

async function openFile(page: Page, contents: string | number[] | number) {
  await page.getByLabel("open workspace file").evaluate((input: HTMLInputElement, data) => {
    const bytes = typeof data === "string" ? data : Array.isArray(data) ? Uint8Array.from(data) : new Uint8Array(data);
    const transfer = new DataTransfer();
    transfer.items.add(new File([bytes], "graph.tc"));
    input.files = transfer.files;
    input.dispatchEvent(new Event("change", { bubbles: true }));
  }, contents);
}

test("open a PyTorch source file on its output and recover the same tile on reload", async ({ page }) => {
  await act(page, "setInspectorTab", "plan");
  const picker = page.waitForEvent("filechooser");
  await page.getByRole("button", { name: "open", exact: true }).press("Enter");
  const chooser = await picker;
  expect(await chooser.element().getAttribute("accept")).toContain(".tc");
  await chooser.setFiles(source);
  await expect(page.getByText("Source opened.", { exact: true })).toBeVisible();
  const opened = await snapshot(page);
  expect(opened.dslText).toContain("add_4 = add(linear_4, out_bias)");
  expect(opened.draftText).toBe(opened.dslText);
  expect(opened.parts).toHaveLength(1);
  expect(opened.parts[0].tensorId).toBe("add_4");
  expect(opened.arrangement?.folded).toHaveLength(17);
  await expect(page.getByText("What it needs", { exact: true })).toBeVisible();
  for (const id of ["permute_dims_1", "permute_dims_2", "permute_dims_3"])
    await expect(page.locator(`.card-slot[data-tensor-id="${id}"]`)).toBeVisible();
  await expect.poll(() => page.evaluate(() => localStorage.getItem("tilecone.workspace.v1"))).toContain("add_4");
  await page.reload();
  await expect.poll(async () => (await snapshot(page)).parts).toEqual(opened.parts);
  expect((await snapshot(page)).dslText).toBe(opened.dslText);
});

test("bad source files leave the graph, draft and tiles intact and allow retry", async ({ page }) => {
  await page.getByLabel("graph source", { exact: true }).fill("unrun draft");
  const before = await snapshot(page);
  for (const [input, diagnostic] of [
    ["X = Tensor(4)\nY = relux(X)", /relux/],
    ["  ", /empty/],
    [[255], /UTF-8/],
    [4 * 1024 * 1024 + 1, /4 MB/],
  ] as [string | number[] | number, RegExp][]) {
    await openFile(page, input);
    await expect(page.locator(".workspace-file-message")).toHaveText(diagnostic);
    expect(await snapshot(page)).toEqual(before);
  }
  await openFile(page, "X = Tensor(4)\nY = relu(X)");
  await expect.poll(async () => (await snapshot(page)).parts[0]?.tensorId).toBe("Y");
});

test("editing while a source file is being read cancels opening it", async ({ page }) => {
  const before = await snapshot(page);
  await page.evaluate(() => {
    const read = File.prototype.arrayBuffer;
    File.prototype.arrayBuffer = async function () {
      await new Promise<void>(resolve => window.addEventListener("finish-read", () => resolve(), { once: true }));
      return read.call(this);
    };
  });
  await page.getByLabel("open workspace file").setInputFiles(source);
  await page.getByLabel("graph source", { exact: true }).fill("newer draft");
  await page.evaluate(() => window.dispatchEvent(new Event("finish-read")));
  await expect(page.locator(".workspace-file-message")).toContainText("workspace changed");
  expect((await snapshot(page)).dslText).toBe(before.dslText);
  expect((await snapshot(page)).draftText).toBe("newer draft");
});
