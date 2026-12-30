import { describe, expect, it } from "vitest";
import { opensTensorMenu, pressGesture, type PressTarget } from "../../src/view/canvas-gestures";
import type { CanvasTool, InspectorTab } from "../../src/view/workspace";

const press = (tool: CanvasTool, target: PressTarget, held = "", tab: InspectorTab = "dependencies") => {
  const { click, drag, add } = pressGesture({ canvasTool: tool, inspectorTab: tab }, target, {
    ctrlKey: held.includes("ctrl"), metaKey: held.includes("cmd"), shiftKey: held.includes("shift"), altKey: held.includes("alt"),
  });
  return `${click} / ${drag}${add ? " +" : ""}`;
};

describe("what a press on the canvas does", () => {
  it.each([
    // target, keys, under Tiles, under Arrange
    ["tensor", "", "tile / tile", "null / move"],
    ["tensor", "alt", "cut / cut", "null / move"],
    ["tensor", "shift", "tile / tile", "null / move"],
    ["tensor", "ctrl", "null / move", "null / move"],
    ["operation", "", "select / null", "select / move"],
    ["operation", "ctrl", "toggle / move", "toggle / move"],
    ["operation", "cmd", "toggle / move", "toggle / move"],
    ["operation", "shift", "range / null", "range / move"],
    ["operation", "ctrl shift", "range / move +", "range / move +"],
    ["background", "", "dismiss / pan", "dismiss / pan"],
    ["background", "shift", "null / rectangle", "null / rectangle"],
    ["background", "ctrl shift", "null / rectangle +", "null / rectangle +"],
  ] as const)("%s with [%s]", (target, held, tiles, arrange) => {
    expect(press("tiles", target, held)).toBe(tiles);
    expect(press("arrange", target, held)).toBe(arrange);
  });

  it("moves nothing in the Plan view, whichever tool is remembered", () => {
    for (const tool of ["tiles", "arrange"] as const) {
      for (const target of ["tensor", "operation", "background"] as const)
        for (const held of ["", "ctrl", "cmd", "shift", "alt", "ctrl shift"])
          expect(press(tool, target, held, "plan")).not.toContain("move");
      expect(press(tool, "tensor", "", "plan")).toBe("task / task");
      expect(press(tool, "operation", "ctrl", "plan")).toBe("toggle / null");
    }
  });

  it("never edits a tile and the arrangement with one press", () => {
    for (const held of ["", "ctrl", "shift", "alt"]) {
      expect(press("arrange", "tensor", held)).not.toMatch(/tile|cut/);
      for (const target of ["operation", "background"] as const)
        expect(press("tiles", target, held)).not.toMatch(/tile|cut/);
    }
  });

  it("opens a tensor's menu wherever a press on it does not draw", () => {
    expect(opensTensorMenu({ canvasTool: "tiles", inspectorTab: "dependencies" })).toBe(false);
    expect(opensTensorMenu({ canvasTool: "arrange", inspectorTab: "dependencies" })).toBe(true);
    for (const canvasTool of ["tiles", "arrange"] as const) expect(opensTensorMenu({ canvasTool, inspectorTab: "plan" })).toBe(true);
  });
});
