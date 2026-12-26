import { describe, expect, it, vi } from "vitest";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { Inspector } from "../../../src/components/inspector/Inspector";
import { coneGroups } from "../../../src/components/inspector/cones";
import { reuseDisclosure } from "../../../src/components/inspector/operand-reuse";
import { EXAMPLES } from "../../../src/examples/index";
import { useStore } from "../../../src/state/store";
import type { TensorReadout } from "../../../src/core/metrics";

// Static-render tests read the live test store rather than Zustand's initial
// server snapshot. Actions and all derivation logic remain the real implementation.
vi.mock("../../../src/state/store", async (importOriginal) => {
  const actual = await importOriginal<typeof import("../../../src/state/store")>();
  return { ...actual, useStore: Object.assign(
    (selector: (state: ReturnType<typeof actual.useStore.getState>) => unknown) => selector(actual.useStore.getState()),
    actual.useStore
  ) };
});

const attention = () => {
  useStore.getState().applyDSL(EXAMPLES.find((example) => example.name === "Multi-head attention")!.dsl);
  return renderToStaticMarkup(createElement(Inspector));
};

describe("the Dependencies panel's reading order", () => {
  it("leads with dependencies and folds long groups before cost and constraints", () => {
    const html = attention();
    const at = (text: string) => {
      const index = html.indexOf(text);
      expect(index, text).toBeGreaterThanOrEqual(0);
      return index;
    };
    expect(at("Cost to compute")).toBeLessThan(at("Dependency notes"));
    expect(at("Dependency notes")).toBeLessThan(at("Operand reuse"));
    expect(at("What it needs")).toBeLessThan(at("Cost to compute"));
    expect(at("more tensors")).toBeLessThan(at("Cost to compute"));
    expect(at("What it needs")).toBeLessThan(at("What it feeds"));
  });

  it("lists the backward cone's graph inputs before its intermediates", () => {
    const html = attention();
    expect(html.indexOf("Graph inputs")).toBeGreaterThan(html.indexOf("What it needs"));
    expect(html.indexOf("Graph inputs")).toBeLessThan(html.indexOf("Intermediates"));
    expect(html.indexOf("<b>Wo</b>")).toBeLessThan(html.indexOf("Intermediates"));
    expect(html.indexOf("<b>Scores</b>")).toBeGreaterThan(html.indexOf("Intermediates"));
  });

  it("offers the constraint the summary leaves out, softmax among them", () => {
    const html = attention();
    expect(html).toContain("4 of 5 constraints");
    expect(html).toContain("show 1 more");
    // The summary leaves it out; the flag on its tensor row still names it.
    expect(html).not.toContain("softmax normalises Scores");
  });
});

describe("the Plan panel's reading order", () => {
  it("puts what the task reads before the tiling, and folds what follows the comparison", () => {
    useStore.getState().applyDSL(EXAMPLES.find((example) => example.name === "Experiment: fusion and recomputation")!.dsl);
    const html = renderToStaticMarkup(createElement(Inspector));
    const order = ["Task Y (1, 0)", "Reads", "Tiled tensors", "whole plan", "Steps", "Computed in this task",
      "Upstream, to the inputs", "Operand reuse in this task", "Across all 4 Y tasks", "Plans within the budget"]
      .map((text) => html.indexOf(text));
    expect(order.every((at) => at >= 0)).toBe(true);
    expect(order).toEqual([...order].sort((a, b) => a - b));
    expect(html.match(/class="fold-toggle" aria-expanded="false"/g)).toHaveLength(6);
    expect(html).not.toContain('class="fold-toggle" aria-expanded="true"');
    // The replay starts from the closed section's heading.
    expect(html).toMatch(/Across all 4 Y tasks[^]*?>replay<\/button>[^]*?class="fold-body" hidden/);
  });
});

describe("a compact summary on a layer", () => {
  it("states each constraint in one line, its full account behind it", () => {
    const html = attention();
    expect(html).toContain("<b>einsum</b>Kp contracts emb=128 in full (also Qp and Vp)</summary>");
    expect(html).toContain("<b>einsum</b>Out contracts emb=128 in full</summary>");
    // The account is still in the page, inside the closed disclosure.
    expect(html).toMatch(/<details><summary>[^]*?<\/summary><p>Out contracts emb=128 in full\. One tile of Out/);
  });

  it("opens operand reuse on its total when many operands are reused", () => {
    const html = attention();
    expect(html).toContain("show all</button>");
    expect(html).toMatch(/9 operands of 7 operations reuse\s+elements, up to 128 uses per element/);
    expect(html).not.toContain("Used once:");
  });
});

describe("operand reuse disclosure", () => {
  it("never leaves a section collapsed without the control to open it", () => {
    for (const rows of [0, 2, 4, 5, 9])
      for (const lit of [false, true])
        for (const expanded of [false, true]) {
          const { open, toggle } = reuseDisclosure(rows, lit, expanded);
          if (!open) expect(toggle).toBe(true);
        }
  });

  it("opens a short list whatever was chosen on a long one", () => {
    expect(reuseDisclosure(3, false, false).open).toBe(true);
  });

  it("keeps a list holding the lit lens open, with nothing offering to close it", () => {
    expect(reuseDisclosure(9, true, false)).toEqual({ open: true, toggle: false });
  });
});

describe("cone row groups", () => {
  const row = (tensorId: string, isInput: boolean) => ({ tensorId, isInput }) as TensorReadout;

  it("splits a backward cone into graph inputs, then intermediates, keeping order", () => {
    const groups = coneGroups("backward", [row("T1", false), row("X", true), row("T2", false), row("W", true)]);
    expect(groups.map((group) => [group.title, group.rows.map((r) => r.tensorId)])).toEqual([
      ["Graph inputs", ["X", "W"]],
      ["Intermediates", ["T1", "T2"]],
    ]);
  });

  it("leaves a cone with one kind of row, and the forward cone, ungrouped", () => {
    expect(coneGroups("backward", [row("X", true), row("W", true)])).toEqual([
      { title: null, rows: [row("X", true), row("W", true)] },
    ]);
    const forward = [row("Y", false), row("Z", false)];
    expect(coneGroups("forward", forward)).toEqual([{ title: null, rows: forward }]);
  });
});
