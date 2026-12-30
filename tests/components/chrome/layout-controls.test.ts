import { beforeEach, describe, expect, it, vi } from "vitest";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { LayoutControls } from "../../../src/components/chrome/LayoutControls";
import { moveModifierKey } from "../../../src/components/hooks/useMoveModifier";
import { useStore } from "../../../src/state/store";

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
const onResetLayout = vi.fn();
const render = (foldable = 0, folded: number | null = null, onTidyLayout: (() => void) | null = null) =>
  renderToStaticMarkup(createElement(LayoutControls,
    { onResetLayout, onTidyLayout, onToggleFolds: vi.fn(), foldable, folded }));
/** One button's markup, by its text. */
const button = (html: string, text: string) => html.match(new RegExp(`<button[^>]*>${text}</button>`))![0];

beforeEach(() => {
  S().applyDSL("X = Tensor(8)\nY = relu(X)\n");
  S().setCanvasTool("tiles");
});

describe("the layout group", () => {
  /* The canvas owns this control, so it has to keep taking the pointer while the
     graph behind it pans: `.layout-controls` is a pan blocker by class name. */
  it("carries the class the canvas hit-test excludes from panning", () => {
    expect(render()).toContain('class="layout-controls"');
  });
});

/* The Plan view divides and inspects tasks on the arrangement as it stands.
   Reset and tidy stay in place, unavailable, with the reason on them. */
describe("the layout group in the Plan view", () => {
  it("is unavailable, and says why", () => {
    const tidy = vi.fn();
    S().setNodeOffset("t:X", { dx: 30, dy: 0 });
    S().commitNodeMove("t:X", { dx: 0, dy: 0 });
    S().setInspectorTab("plan");
    for (const name of ["reset", "tidy"]) {
      expect(button(render(0, null, tidy), name)).toContain('disabled=""');
      expect(button(render(0, null, tidy), name)).toContain("switch to Dependencies to move them");
    }

    S().setInspectorTab("dependencies");
    expect(render(0, null, tidy)).not.toContain("disabled");
  });
});

describe("closing empty space", () => {
  it("offers tidy only where there is some to close, and says so otherwise", () => {
    expect(button(render(0, null, vi.fn()), "tidy")).not.toContain("disabled");
    expect(button(render(), "tidy")).toContain('disabled=""');
    expect(button(render(), "tidy")).toContain("no empty space to close");
  });
});

describe("restoring generated placement", () => {
  it("offers reset only once something has been moved", () => {
    expect(button(render(), "reset")).toContain("disabled");

    S().setNodeOffset("t:X", { dx: 30, dy: 0 });
    S().commitNodeMove("t:X", { dx: 0, dy: 0 });
    expect(button(render(), "reset")).not.toContain("disabled");
  });

  it("offers reset for a card moved back from where a placement held it", () => {
    S().carryPlacement({ "t:X": { dx: 30, dy: 0 } });
    S().setNodeOffset("t:X", { dx: 0, dy: 0 });
    expect(S().nodeOffsets).toEqual({});
    expect(button(render(), "reset")).not.toContain("disabled");
  });
});

/* Borrowing Arrange for one drag is the common way to move a node, so
   the group says how, in the key that works on this platform. */
describe("the move modifier hint", () => {
  it("names the modifier under Tiles", () => {
    expect(render()).toMatch(/<span class="layout-hint"[^>]*>(Ctrl|⌘)-drag moves<\/span>/);
  });

  it("is gone under Arrange and in the Plan view, where it does not apply", () => {
    S().setCanvasTool("arrange");
    expect(render()).not.toContain("layout-hint");
    S().setCanvasTool("tiles");
    S().setInspectorTab("plan");
    expect(render()).not.toContain("layout-hint");
    S().setInspectorTab("dependencies");
  });

  it("says ⌘ on Apple platforms and Ctrl elsewhere", () => {
    expect(moveModifierKey({ platform: "MacIntel" })).toBe("⌘");
    expect(moveModifierKey({ userAgent: "Mozilla/5.0 (iPad; CPU OS 17_0 like Mac OS X)" })).toBe("⌘");
    expect(moveModifierKey({ platform: "Linux x86_64" })).toBe("Ctrl");
    expect(moveModifierKey({ platform: "Win32" })).toBe("Ctrl");
    expect(moveModifierKey(undefined)).toBe("Ctrl");
  });

  it("offers folding only where something can fold, and says how much is hidden", () => {
    expect(render()).not.toMatch(/>(fold \d+|\d+ folded)<\/button>/);
    expect(render(17)).toContain(">fold 17</button>");
    expect(render(17, 13)).toMatch(/aria-pressed="true"[^>]*>13 folded<\/button>/);
    // Every folded tensor has a tile: none is hidden, and the choice still stands.
    expect(render(17, 0)).toMatch(/aria-pressed="true"[^>]*>0 folded<\/button>/);
  });
});
