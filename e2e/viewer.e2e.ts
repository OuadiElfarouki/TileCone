import { expect, test, type Page } from "@playwright/test";
import { build } from "vite";

/*
 * The page that `tilecone.show` puts in a notebook, built from the current
 * source. The dev server has no part in it, so these journeys read the screen
 * and not the store. The Python side is in `python/tests/test_show.py`.
 */

/** What VS Code lets a notebook's output load, read from its 1.107 sources. */
const NOTEBOOK_POLICY = "default-src 'none'; script-src 'unsafe-inline' 'unsafe-eval'; style-src 'unsafe-inline'; " +
  "img-src https: http: data:; font-src https:; connect-src https:; child-src https: data:;";

let viewer: string;
test.beforeAll(async () => {
  // In memory, so that a journey never replaces the page that the package holds.
  const built = await build({ configFile: "viewer.config.ts", logLevel: "error", build: { write: false } });
  const [file] = (built as Extract<typeof built, { output: unknown }>).output as unknown as { fileName: string; source: string }[];
  expect(file.fileName).toBe("viewer.html");
  viewer = file.source;
});

/** The page as `_show.page` writes it. */
type Group = { name: string; operations: string[] };
const pageOf = (dsl: string, groups: Group[] = []) =>
  viewer.replace("__TILECONE_PROGRAM__", () => JSON.stringify({ dsl, groups }).replace(/</g, "\\u003c"));
const attribute = (text: string) => text.replace(/&/g, "&amp;").replace(/"/g, "&quot;");

async function openNotebook(page: Page, ...programs: string[]): Promise<string[]> {
  const problems: string[] = [];
  page.on("pageerror", (error) => problems.push(error.message));
  page.on("console", (message) => { if (message.type() === "error") problems.push(message.text()); });
  const frames = programs.map((dsl) => `<iframe sandbox="allow-scripts allow-downloads" allow="clipboard-write" ` +
    `style="width: 100%; height: 640px; border: 0" srcdoc="${attribute(pageOf(dsl))}"></iframe>`);
  await page.route("http://notebook.test/", (route) => route.fulfill({
    contentType: "text/html; charset=utf-8", headers: { "content-security-policy": NOTEBOOK_POLICY },
    body: `<!doctype html><textarea aria-label="next cell" autofocus></textarea>${frames.join("")}`,
  }));
  await page.goto("http://notebook.test/");
  return problems;
}

test("a notebook output shows an exported program with a tile on its output", async ({ page, request }) => {
  await page.setViewportSize({ width: 1100, height: 760 });
  const problems = await openNotebook(page, await (await request.get("/tests/fixtures/pytorch/multi_head.tc")).text());
  const app = page.frameLocator("iframe");
  await expect(app.locator('.card-slot[data-tensor-id="add_4"]')).toBeVisible();
  await expect(app.getByText("What it needs", { exact: true })).toBeVisible();
  // Its source is closed, and one press away.
  await expect(app.getByLabel("graph source", { exact: true })).toHaveCount(0);
  // Typing in the notebook goes on while the output starts.
  await page.keyboard.type("x = 1");
  await expect(page.getByLabel("next cell")).toHaveValue("x = 1");

  // The Plan view asks the Workers, which this policy allows from `data:` only.
  await app.getByRole("button", { name: "Plan", exact: true }).click();
  await app.getByRole("button", { name: "Plans within the budget" }).click();
  await app.getByRole("button", { name: "every fusion choice" }).click();
  await expect(app.getByRole("table", { name: "plans within the budget" })).toBeVisible();

  await app.getByRole("button", { name: "source", exact: true }).click();
  await expect(app.getByLabel("graph source", { exact: true })).toHaveValue(/add_4 = add\(linear_4, out_bias\)/);
  await expect(app.getByText(/autosave|saved locally/)).toHaveCount(0);
  await expect(app.getByRole("button", { name: "share", exact: true })).toHaveCount(0);
  const download = page.waitForEvent("download");
  await app.getByRole("button", { name: "export", exact: true }).click();
  expect((await download).suggestedFilename()).toBe("tilecone-workspace.json");
  expect(problems).toEqual([]);
});

test("the submodules of a long block start folded under their names", async ({ page, request }) => {
  const fixture = async (file: string) => (await request.get(`/tests/fixtures/pytorch/${file}`)).text();
  const { groups } = JSON.parse(await fixture("block.json")) as { groups: Group[] };
  const body = pageOf(await fixture("block.tc"), groups);
  await page.route("http://page.test/", (route) => route.fulfill({ contentType: "text/html; charset=utf-8", body }));
  await page.goto("http://page.test/");
  const node = (name: string) => page.getByRole("group", { name: new RegExp(`^${name} group, .* folded`) });
  await expect(node("attn")).toBeVisible();
  await expect(node("mlp")).toBeVisible();
  await expect(page.locator(".card-slot")).toHaveCount(15);
  // Zoomed out to fit, the names are whole.
  for (const [name, text] of [["attn", "attn · 21 active"], ["mlp", "mlp · 6 active"]]) {
    const label = node(name).locator(".group-name");
    await expect(label).toHaveText(text);
    expect(await label.evaluate((element) => element.scrollWidth <= element.clientWidth)).toBe(true);
  }
  // A weight that only a folded group reads is small, and the lengths of a card do not depend on the zoom.
  const grid = (id: string) => page.locator(`.card-slot[data-tensor-id="${id}"] .tc-canvas-wrap canvas`).first()
    .evaluate((element: HTMLElement) => ({ w: element.offsetWidth, h: element.offsetHeight }));
  for (const id of ["attn_qkv_weight", "mlp_fc_weight", "mlp_proj_weight"]) {
    const { w, h } = await grid(id);
    expect(Math.max(w, h), id).toBeLessThanOrEqual(90);
  }
  // From here on they are ordinary groups.
  await node("mlp").click({ button: "right" });
  await page.getByRole("menuitem", { name: "Unfold on canvas" }).click();
  await expect(node("mlp")).toHaveCount(0);
  await expect(page.locator('.card-slot[data-tensor-id="gelu_1"]')).toBeVisible();
  await expect(node("attn")).toBeVisible();
  // Its weight is back on the scale of the tensor it multiplies: the axis of 64 has one length.
  await expect.poll(async () => (await grid("mlp_fc_weight")).w).toBe((await grid("layer_norm_2")).w);
  expect((await grid("mlp_fc_weight")).h).toBeGreaterThan(90);
  const { w, h } = await grid("attn_qkv_weight");
  expect(Math.max(w, h)).toBeLessThanOrEqual(90);
});

test("a tile of a causal block needs the rows up to its own", async ({ page, request }) => {
  const open = async (name: string) => {
    const fixture = async (file: string) => (await request.get(`/tests/fixtures/pytorch/${file}`)).text();
    const { groups } = JSON.parse(await fixture(`${name}.json`)) as { groups: Group[] };
    const body = pageOf(await fixture(`${name}.tc`), groups);
    await page.route("http://page.test/", (route) => route.fulfill({ contentType: "text/html; charset=utf-8", body }));
    await page.goto("http://page.test/");
    await expect(page.getByText("What it needs", { exact: true })).toBeVisible();
  };
  // The page opens with a tile of the first 4 of 16 rows. Without a mask it needs all 16.
  await open("block");
  await expect(page.getByText("[0, 0:16, 0:64]", { exact: true }).first()).toBeVisible();
  await page.unroute("http://page.test/");
  await open("causal_block");
  await expect(page.getByText("[0, 0:4, 0:64]", { exact: true }).first()).toBeVisible();
  await expect(page.getByText("[0, 0:16, 0:64]", { exact: true })).toHaveCount(0);
  // The scores have no card and no bytes, which the note and the Plan view say.
  await page.getByRole("button", { name: "show 2 more" }).click();
  await page.getByText(/needs axis 2 of permute_dims_2 and permute_dims_3 up to its last row \(0:4 of 16\)/).click();
  await expect(page.getByText(/no figure counts their bytes/)).toBeVisible();
  await page.getByRole("button", { name: "plan with this tile" }).click();
  await expect(page.getByText("without the scores of causal attention", { exact: true })).toBeVisible();
  const line = page.getByText("A step's bytes are without the scores of causal attention, which a kernel needs room for too.");
  await expect(line).toHaveCount(0);
  await page.getByRole("button", { name: "keep", exact: true }).click();
  await expect(line).toHaveCount(1);
  await page.getByRole("button", { name: "Plans within the budget" }).click();
  await page.getByRole("button", { name: "these tensors" }).click();
  await expect(line).toHaveCount(2);
  // A task of `add_3` has the attention fused behind its own contraction, and its step says so too.
  await page.locator('.card-slot[data-tensor-id="add_3"] canvas').first().click();
  await page.getByRole("button", { name: "Steps", exact: true }).click();
  const step = page.locator("p", { hasText: "this step reads" });
  await expect(step).toBeVisible();
  await expect(step).toContainText("without the scores of causal attention");
});

test("a short module starts framed, and a second call has its own group", async ({ page }) => {
  // What the exporter writes for `mlp(x) * 2`, then for `mlp(mlp(x) * 2)`, which is long enough to fold.
  const once = ["x = Tensor(8, 16)", "a = Parameter(32, 16)", "b = Parameter(16, 32)",
    "linear_1 = linear(x, a)", "relu_1 = relu(linear_1)", "linear_2 = linear(relu_1, b)", "mul_1 = multiply(linear_2, 2)"];
  const twice = [...once, "linear_3 = linear(mul_1, a)", "relu_2 = relu(linear_3)", "linear_4 = linear(relu_2, b)"];
  const first = { name: "mlp", operations: ["linear_1", "relu_1", "linear_2"] };
  const second = { name: "mlp (2)", operations: ["linear_3", "relu_2", "linear_4"] };
  const bodies = [pageOf(`${once.join("\n")}\n`, [first]), pageOf(`${twice.join("\n")}\n`, [first, second])];
  await page.route("http://page.test/*", (route) =>
    route.fulfill({ contentType: "text/html; charset=utf-8", body: bodies[Number(route.request().url().slice(-1))] }));
  const folded = page.getByRole("group", { name: /^mlp.* group, .* folded/ });

  await page.goto("http://page.test/0");
  await expect(page.locator(".group-frame-label")).toHaveText([/^mlp/]);
  await expect(page.locator('.card-slot[data-tensor-id="relu_1"]')).toBeVisible();
  await expect(folded).toHaveCount(0);

  await page.goto("http://page.test/1");
  await expect(folded).toHaveText([/^mlp\s*3 ops/, /^mlp \(2\)\s*3 ops/]);
  await expect(page.locator(".group-frame-label")).toHaveCount(0);
});

test("two outputs of one notebook keep their own programs", async ({ page }) => {
  const problems = await openNotebook(page, "X = Tensor(4)\nY = relu(X)\n", "A = Tensor(6)\nB = exp(A)  # </script>\n");
  await expect(page.frameLocator("iframe >> nth=0").locator('.card-slot[data-tensor-id="Y"]')).toBeVisible();
  await expect(page.frameLocator("iframe >> nth=1").locator('.card-slot[data-tensor-id="B"]')).toBeVisible();
  expect(problems).toEqual([]);
});

test("an edit while the page still builds keeps its program", async ({ page }) => {
  // As many operations as an export may have, which takes a second or two to arrange.
  const dsl = ["A = Tensor(64, 64)", "x0 = relu(A)",
    ...Array.from({ length: 63 }, (_, i) => `x${i + 1} = add(x${i}, A)`)].join("\n") + "\n";
  await page.route("http://page.test/", (route) =>
    route.fulfill({ contentType: "text/html; charset=utf-8", body: pageOf(dsl) }));
  await page.goto("http://page.test/");
  await page.getByRole("button", { name: "source", exact: true }).click();
  const editor = page.getByLabel("graph source", { exact: true });
  await expect(page.locator(".canvas-empty")).toHaveText("loading…");
  await editor.press("Control+End");
  await editor.pressSequentially("y = exp(x63)");
  await expect(page.locator(".canvas-empty")).toHaveText("no graph yet · run the source");
  await expect(editor).toHaveValue(`${dsl}y = exp(x63)`);
  await editor.press("Control+Enter");
  await expect(page.locator('.card-slot[data-tensor-id="y"]')).toBeVisible();
});

test("a browser that cannot unpack the page says so", async ({ page }) => {
  await page.addInitScript(() => { Reflect.deleteProperty(window, "DecompressionStream"); });
  await page.route("http://page.test/", (route) =>
    route.fulfill({ contentType: "text/html; charset=utf-8", body: pageOf("X = Tensor(4)\nY = relu(X)\n") }));
  await page.goto("http://page.test/");
  await expect(page.locator("body")).toContainText("TileCone could not start: DecompressionStream");
});

test("a saved page opens on its own and leaves the app's saved work alone", async ({ page }) => {
  await page.addInitScript(() => localStorage.setItem("tilecone.workspace.recovery", "{}"));
  await page.route("http://page.test/", (route) =>
    route.fulfill({ contentType: "text/html; charset=utf-8", body: pageOf("X = Tensor(4)\nY = relu(X)\n") }));
  await page.goto("http://page.test/");
  await expect(page.locator('.card-slot[data-tensor-id="Y"]')).toBeVisible();
  await page.getByRole("button", { name: "source", exact: true }).click();
  await expect(page.getByRole("button", { name: "export", exact: true })).toBeVisible();
  await expect(page.getByRole("button", { name: "recover", exact: true })).toHaveCount(0);
  expect(await page.evaluate(() => Object.keys(localStorage).filter((key) => key.startsWith("tilecone.workspace"))))
    .toEqual(["tilecone.workspace.recovery"]);
});
