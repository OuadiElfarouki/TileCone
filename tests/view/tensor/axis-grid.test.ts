import { beforeEach, describe, expect, it } from "vitest";
import { useStore } from "../../../src/state/store";
import { decodeWorkspace, encodeWorkspace, linkToRestore, workspaceToLink } from "../../../src/state/share";
import { sameSavedWorkspace } from "../../../src/state/workspace-document";
import { canvasTile, gridSizes, namedSizes, sliderPlanes } from "../../../src/view/tensor/axis-grid";
import { gridGeometry } from "../../../src/view/tensor/grid";
import { cardGridMenu } from "../../../src/view/tensor/menus";
import { defaultPlanTile } from "../../../src/view/tensor/seeds";
import { gridTileLabel } from "../../../src/view/tensor/tiling";
import { box, fromBox } from "../../../src/core/region";

const S = () => useStore.getState();
const tile = (id: string) => canvasTile(S().resolved!, id, S());
const GEMM = "M = 256\nN = 256\nK = 512\nA = Tensor(M, K)\nB = Tensor(K, N)\nC = matmul(A, B)\n";

beforeEach(() => {
  S().applyDSL(GEMM);
  S().setGridTile(null);
  S().clearAxisTiles();
});

describe("a grid tile for a named size", () => {
  it("holds on every tensor with that size and nowhere else", () => {
    S().setAxisTile("M", 64);
    expect(tile("A")).toEqual([64, 32]);
    expect(tile("C")).toEqual([64, 16]); // N is 256 as well, and is not M
    expect(tile("B")).toEqual([32, 16]);
  });

  it("outranks the slider, and returns to it when cleared", () => {
    S().setAxisTile("M", 64);
    S().setGridTile(8);
    expect(tile("C")).toEqual([64, 8]);
    S().setAxisTile("M", null);
    expect(tile("C")).toEqual([8, 8]);
  });

  it("is taken as typed, up to the whole axis", () => {
    S().setAxisTile("M", 24);
    expect(tile("A")[0]).toBe(24);
    S().setAxisTile("M", 1000);
    expect(tile("A")[0]).toBe(256);
    for (const bad of [0, -4, 1.5, NaN]) S().setAxisTile("M", bad);
    expect(S().axisTiles.M).toBe(1000);
  });

  it("drives arrow steps and a new plan's tile, and moves no selection", () => {
    S().setSelection("C", fromBox(box([0, 64], [0, 16])), "replace");
    S().setSnapToGrid(true);
    S().setAxisTile("M", 64);
    expect(S().selection!.parts[0].box).toEqual(box([0, 64], [0, 16]));
    S().nudgeSelection(0, 1);
    expect(S().selection!.parts[0].box[0]).toEqual({ lo: 64, hi: 128 });
    expect(defaultPlanTile(S().resolved!, "C", S())).toEqual([64, 16]);
  });

  it("yields to a card's own grid", () => {
    S().setAxisTile("M", 64);
    S().setTensorTile("C", [32, 32]);
    expect(S().viewCfgs.C.tile).toEqual([32, 32]);
    expect(sliderPlanes(S().resolved!, S().viewCfgs, S().axisTiles)).toEqual([{ rows: 1, cols: 512 }, { rows: 512, cols: 256 }]);
  });
});

describe("which axes are one size", () => {
  it("joins spellings the algebra proves equal, under the shortest", () => {
    S().applyDSL("H = 4\nD = 8\nE = H*D\nX = Tensor(E, D*H)\nY = Tensor(H*D, D)\nZ = matmul(X, Y)\n");
    const names = namedSizes(S().resolved!);
    expect([names.get("E"), names.get("D*H"), names.get("H*D"), names.get("D")]).toEqual(["E", "E", "E", "D"]);
    S().setAxisTile("E", 16);
    expect(tile("X")).toEqual([16, 16]);
    expect(tile("Y")[0]).toBe(16);
  });

  it("offers the sizes a card draws, and leaves out literals and axes of one", () => {
    const sizes = () => gridSizes(S().resolved!, S().viewCfgs, S().axisTiles).map((s) => s.size);
    expect(sizes()).toEqual(["M", "K", "N"]);
    S().applyDSL("B = 1\nH = 4\nS = 64\nX = Tensor(H, B, S, 32)\nY = relu(X)\n");
    expect(sizes()).toEqual(["S"]); // H is hidden, B has one element, 32 has no name
    S().setAxisTile("H", 2); // chosen while drawn elsewhere: listed, so it can be cleared
    expect(sizes()).toEqual(["H", "S"]);
  });

  it("leaves a chosen size out of what auto says it settled on", () => {
    const label = () => gridTileLabel(null, sliderPlanes(S().resolved!, S().viewCfgs, S().axisTiles));
    expect(label()).toBe("auto · 16–32");
    S().setAxisTile("K", 128);
    expect(label()).toBe("auto · 16");
    S().setAxisTile("M", 64);
    S().setAxisTile("N", 64);
    expect(label()).toBe("auto");
  });
});

describe("the lifetime of a size's tile", () => {
  it("survives a change of sizes, and ends with another graph", () => {
    S().setAxisTile("M", 64);
    S().applyDSL(GEMM.replace("M = 256", "M = 512"));
    expect(S().axisTiles).toEqual({ M: 64 });
    S().applyDSL("M = 256\nX = Tensor(M, 8)\nY = relu(X)\n");
    expect(S().axisTiles).toEqual({});
  });

  it("travels in a link, and is absent from one that has none", () => {
    expect(workspaceToLink(S())).not.toHaveProperty("gridAxes");
    const before = S();
    S().setAxisTile("M", 64);
    expect(sameSavedWorkspace(before, S())).toBe(false);
    const link = decodeWorkspace(`#s=${encodeWorkspace(workspaceToLink(S()))}`)!;
    expect(link.gridAxes).toEqual({ M: 64 });
    S().clearAxisTiles();
    expect(S().restoreWorkspace(linkToRestore(link))).toBe(true);
    expect(S().axisTiles).toEqual({ M: 64 });
  });

  it("refuses a malformed tile and leaves out a size the graph lacks", () => {
    const link = workspaceToLink(S());
    for (const gridAxes of [{ M: 0 }, { M: "64" }, { M: 1.5 }, { "": 4 }, [64], 64, null])
      expect(decodeWorkspace(`#s=${encodeWorkspace({ ...link, gridAxes } as never)}`)).toBeNull();
    expect(S().restoreWorkspace(linkToRestore({ ...link, gridAxes: { M: 32, Q: 8 } }))).toBe(true);
    expect(S().axisTiles).toEqual({ M: 32 });
  });
});

describe("a tile that does not divide its axis", () => {
  it("is drawn at its own length, so the lines fall where tiles end", () => {
    const geom = gridGeometry([256, 256], { sliders: [0, 0], projection: true }, [24, 64], 1);
    expect(geom.cellH).toBeCloseTo(geom.panelH * (24 / 256), 9);
    expect(geom.cellW).toBeCloseTo(geom.panelW * (64 / 256), 9);
    expect(geom.tileRows).toBe(11);
  });
});

describe("the card's own grid in its menu", () => {
  const disabled = (...args: Parameters<typeof cardGridMenu>) =>
    cardGridMenu(...args).map((entry) => entry.kind === "action" && entry.disabled);
  it("offers setting, and resetting once there is something to reset", () => {
    expect(disabled(true, false, false)).toEqual([false, true]);
    expect(disabled(true, true, false)).toEqual([false, false]);
    expect(disabled(true, true, true)).toEqual([true, true]); // the plan's tiles are drawn
    expect(disabled(false, false, false)).toEqual([true, true]);
  });
});
