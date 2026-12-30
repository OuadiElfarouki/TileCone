import { beforeEach, describe, expect, it, vi } from "vitest";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { ViewModeBar } from "../../../src/components/chrome/ViewModeBar";
import { canStartGraphPan } from "../../../src/components/graph/useGraphViewport";
import { useStore } from "../../../src/state/store";
import { canvasHint } from "../../../src/view/workspace";

// Static renders observe the live test store, as the other chrome contracts do.
vi.mock("../../../src/state/store", async (importOriginal) => {
  const actual = await importOriginal<typeof import("../../../src/state/store")>();
  return { ...actual, useStore: Object.assign(
    (selector: (state: ReturnType<typeof actual.useStore.getState>) => unknown) =>
      selector(actual.useStore.getState()),
    actual.useStore
  ) };
});

const S = () => useStore.getState();
const render = () => renderToStaticMarkup(createElement(ViewModeBar));

beforeEach(() => {
  S().applyDSL("A = Tensor(8, 8)\nB = Tensor(8, 8)\nC = matmul(A, B)\n");
  S().setInspectorTab("dependencies");
  S().setCanvasTool("tiles");
});

/* One gesture, two meanings: the canvas has to say which is in force. */
describe("what a press on the canvas does", () => {
  const hint = (state: Partial<Parameters<typeof canvasHint>[0]>) =>
    canvasHint({ inspectorTab: "dependencies", canvasTool: "tiles", planTiled: false, groupable: true, ...state });

  it("draws tiles in the Dependencies view, and moves nodes under Arrange", () => {
    expect(hint({})).toBe("drag on a tensor to add a tile · Alt-drag cuts it · arrow keys move it");
    expect(hint({ canvasTool: "arrange" })).toBe("drag a node to move it · Esc returns to tiles · Ctrl/Cmd-click marks operations to group");
    expect(hint({ canvasTool: "arrange", groupable: false })).toBe("drag a node to move it · Esc returns to tiles");
  });

  it("divides tensors in the Plan view, and inspects tasks once there are any", () => {
    expect(hint({ inspectorTab: "plan" })).toBe(
      "drag on a produced tensor to divide it into tasks, or click it to use the drawn grid"
    );
    expect(hint({ inspectorTab: "plan", planTiled: true })).toBe(
      "click a tile to inspect its task · drag on an untiled tensor to divide it"
    );
  });

  it("ignores a remembered Arrange in the Plan view, which has only Tiles", () => {
    expect(hint({ inspectorTab: "plan", canvasTool: "arrange" })).toBe(hint({ inspectorTab: "plan" }));
  });
});

describe("the view switch on the canvas", () => {
  it("presses the view in force and states its gesture", () => {
    const html = render();
    expect(html).toContain('id="view-dependencies" aria-pressed="true"');
    expect(html).toContain('id="view-plan" aria-pressed="false"');
    expect(html).toContain("drag on a tensor to add a tile");
  });

  it("follows the store into the Plan view and its tiling", () => {
    S().setInspectorTab("plan");
    expect(render()).toContain('id="view-plan" aria-pressed="true"');
    expect(render()).toContain("drag on a produced tensor to divide it into tasks");
    S().setPlanTile("C", [4, 4]);
    expect(render()).toContain("click a tile to inspect its task");
  });

  it("is buttons in a labelled group, not a tab list claiming arrow navigation", () => {
    const html = render();
    expect(html).toContain('role="group" aria-label="view (P)"');
    expect(html).not.toContain('role="tab"');
    expect(html).not.toContain('role="tablist"');
  });

  /* The switch takes presses on the canvas, so the canvas must not start a pan
     under it; the hint beside it is text over the graph and takes none. */
  it("takes its own presses rather than panning the canvas", () => {
    const pressed = (selectorMatch: string) => ({
      closest: (selector: string) => (selector.includes(selectorMatch) ? {} : null),
    });
    expect(canStartGraphPan(pressed(".view-mode-switch"))).toBe(false);
    expect(render()).toContain('class="view-mode-switch"');
  });
});

describe("the tool switch", () => {
  const button = (label: string) => render().match(new RegExp(`<button[^>]*>${label}</button>`))![0];

  it("presses the tool in force", () => {
    expect(button("tiles")).toContain('aria-pressed="true"');
    expect(button("arrange")).toContain('aria-pressed="false"');
    S().setCanvasTool("arrange");
    expect(button("tiles")).toContain('aria-pressed="false"');
    expect(button("arrange")).toContain('aria-pressed="true"');
  });

  it("offers only Tiles in the Plan view, and keeps the remembered tool", () => {
    S().setCanvasTool("arrange");
    S().setInspectorTab("plan");
    expect(button("tiles")).toContain('aria-pressed="true"');
    expect(button("arrange")).toContain('disabled=""');
    expect(button("arrange")).toContain("switch to Dependencies to arrange them");
    S().setInspectorTab("dependencies");
    expect(button("arrange")).toContain('aria-pressed="true"');
  });
});
