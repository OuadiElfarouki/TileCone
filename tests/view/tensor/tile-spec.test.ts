import { displayTile } from "../../../src/view/tensor/tiling";
import { beforeEach, describe, expect, it } from "vitest";
import { box, fromBox } from "../../../src/core/region";
import { boxColor } from "../../../src/view/palette";
import { buildLayers } from "../../../src/view/tensor/layers";
import { gridGeometry } from "../../../src/view/tensor/grid";
import { decodeWorkspace, encodeWorkspace, type WorkspaceLink } from "../../../src/state/share";
import { useStore } from "../../../src/state/store";
import {
  gestureTile,
  lastTileExtent,
  seedTile,
  tileCount,
  tilePosition,
  tileSpanAt,
} from "../../../src/view/tensor/tile-spec";
import { defaultPlanTile, startingTiles } from "../../../src/view/tensor/seeds";
import { planGesture, selectionBoxFromDrag } from "../../../src/view/tensor/gesture";

const S = () => useStore.getState();

/* [B, H, S, D] with a sequence length the tile does not divide, so boundary
   tiles are exercised as well as ordinary ones. */
const DSL = "B = 2\nH = 8\nL = 200\nD = 128\nX = Tensor(B, H, L, D, dtype=float16)\nY = relu(X)\n";
const SHAPE = [2, 8, 200, 128];
const TILE = [1, 2, 64, 128];

describe("tile arithmetic", () => {
  it("clips the last tile of an axis the tile does not divide", () => {
    expect(tileCount(200, 64)).toBe(4);
    expect(lastTileExtent(200, 64)).toBe(8);
    expect(lastTileExtent(256, 64)).toBe(64);
    expect(tileSpanAt(199, 64, 200)).toEqual({ lo: 192, hi: 200 });
  });

  it("recognises a shortened last tile as a tile of the lattice", () => {
    expect(tilePosition({ lo: 192, hi: 200 }, 64, 200)).toEqual({ coord: 3, last: 3, count: 4, aligned: true, whole: true });
    expect(tilePosition({ lo: 100, hi: 164 }, 64, 200)).toMatchObject({ aligned: false, whole: false });
    // Several whole tiles: a run, not a tile.
    expect(tilePosition({ lo: 64, hi: 200 }, 64, 200)).toMatchObject({ coord: 1, last: 3, aligned: false, whole: true });
  });
});

describe("the tile a gesture takes", () => {
  it("falls back to the canvas behaviour without a tile of the tensor's own", () => {
    expect(gestureTile(SHAPE, { projection: true }, [16, 16, 16, 16])).toEqual([2, 8, 16, 16]);
    expect(gestureTile(SHAPE, { projection: false }, [16, 16, 16, 16])).toEqual([1, 1, 16, 16]);
    expect(seedTile(SHAPE, undefined, [16, 16, 16, 16])).toEqual([1, 1, 16, 16]);
  });

  it("uses the tensor's own tile on every axis, whatever the view mode", () => {
    for (const projection of [true, false]) {
      expect(gestureTile(SHAPE, { projection, tile: TILE }, [16, 16, 16, 16])).toEqual(TILE);
      expect(seedTile(SHAPE, { tile: TILE }, [16, 16, 16, 16])).toEqual(TILE);
    }
  });

  it("draws a rectangular lattice and snaps a drag to it", () => {
    const cfg = { projection: true, sliders: [0, 5, 0, 0], tile: TILE };
    const geom = gridGeometry(SHAPE, cfg, displayTile(SHAPE, null), 1);
    expect([geom.rowTile, geom.colTile]).toEqual([64, 128]);
    expect([geom.tileRows, geom.tileCols]).toEqual([4, 1]);
    // One cell in the third row band: the hidden axes take the tile holding
    // the position, not the whole axis, because the tile names that extent.
    const picked = selectionBoxFromDrag(SHAPE, cfg, geom, { r0: 130, c0: 3, r1: 130, c1: 3 }, true);
    expect(picked).toEqual(box([0, 1], [4, 6], [128, 192], [0, 128]));
  });

  it("gives the boundary tile its actual extent", () => {
    const cfg = { projection: false, sliders: [1, 7, 0, 0], tile: TILE };
    const geom = gridGeometry(SHAPE, cfg, displayTile(SHAPE, null), 1);
    const picked = selectionBoxFromDrag(SHAPE, cfg, geom, { r0: 199, c0: 0, r1: 199, c1: 0 }, true);
    expect(picked).toEqual(box([1, 2], [6, 8], [192, 200], [0, 128]));
  });

  it("divides a plan at the drawn visible extents and the tensor's tile on the rest", () => {
    const cfg = { projection: true, sliders: [0, 0, 0, 0], tile: TILE };
    const geom = gridGeometry(SHAPE, cfg, displayTile(SHAPE, null), 1);
    const gesture = planGesture(SHAPE, cfg, geom, { r0: 0, c0: 0, r1: 100, c1: 5 }, false);
    if (gesture.kind !== "divide") throw new Error(gesture.kind);
    expect(gesture.tile).toEqual([1, 2, 128, 128]);
  });
});

describe("a tensor's tile in the workspace", () => {
  beforeEach(() => {
    S().applyDSL(DSL);
    S().setSelection("X", { boxes: [box([0, 1], [0, 8], [0, 16], [0, 16])], exact: true, reasons: [] }, "replace");
  });

  it("refits the inspected tile and leaves the tile out of undo", () => {
    S().setTensorTile("X", TILE, 0);
    expect(S().viewCfgs.X.tile).toEqual(TILE);
    expect(S().selection!.parts[0].box).toEqual(box([0, 1], [0, 2], [0, 64], [0, 128]));
    S().undoWorkspace();
    expect(S().selection!.parts[0].box).toEqual(box([0, 1], [0, 8], [0, 16], [0, 16]));
    // A gesture setting, like snap and detail.
    expect(S().viewCfgs.X.tile).toEqual(TILE);
  });

  it("refuses a tile that does not fit the tensor", () => {
    S().setTensorTile("X", [1, 2, 64], 0);
    S().setTensorTile("X", [1, 9, 64, 128], 0);
    S().setTensorTile("X", [0, 2, 64, 128], 0);
    expect(S().viewCfgs.X.tile).toBeUndefined();
  });

  it("seeds starter tiles and plan divisions from the tensor's tile", () => {
    S().setTensorTile("Y", TILE);
    expect(defaultPlanTile(S().resolved!, "Y", S(), S().viewCfgs)).toEqual(TILE);
    const [output] = startingTiles(S().resolved!, S(), S().viewCfgs);
    expect(output.box).toEqual(box([0, 1], [0, 2], [0, 64], [0, 128]));
  });

  it("makes the output visible on a small or folded graph, without changing the previous tensor", () => {
    S().applyDSL(`${DSL}Z = relu(Y)\n`);
    const grid = { gridTile: 1, axisTiles: {} };
    const large = { width: 500, height: 400, folded: [] };
    const small = { width: 2000, height: 700, folded: [] };
    const folded = { ...large, folded: ["Y"] };
    const normal = startingTiles(S().resolved!, grid, {}, large);
    const narrow = startingTiles(S().resolved!, grid, {}, small);
    const compact = startingTiles(S().resolved!, grid, {}, folded);
    expect(normal[0].box).toEqual(box([0, 1], [0, 1], [0, 1], [0, 1]));
    expect(narrow[0].box).toEqual(box([0, 1], [0, 1], [0, 50], [0, 32]));
    expect(compact[0].box).toEqual(narrow[0].box);
    expect(narrow[1]).toEqual(normal[1]);
  });

  it("respects chosen axes and an explicit output tile on a small graph", () => {
    const grid = { gridTile: 1, axisTiles: {} };
    const small = { width: 2000, height: 700, folded: [] };
    const cfg = { sliders: [0, 0, 0, 0], projection: true, axes: [1, 2] as [number, number] };
    const [output] = startingTiles(S().resolved!, grid, { Y: cfg }, small);
    expect(output.box).toEqual(box([0, 1], [0, 2], [0, 50], [0, 1]));
    const [explicit] = startingTiles(S().resolved!, grid, { Y: { ...cfg, tile: TILE } }, small);
    expect(explicit.box).toEqual(box([0, 1], [0, 2], [0, 64], [0, 128]));
  });

  it("keeps scalar and degenerate output boxes valid on a small graph", () => {
    const grid = { gridTile: 1, axisTiles: {} };
    const small = { width: 2000, height: 700, folded: [] };
    S().applyDSL("X = Tensor(dtype=float32)\nY = relu(X)");
    expect(startingTiles(S().resolved!, grid, {}, small)[0].box).toEqual(box());
    S().applyDSL("X = Tensor(1, 8, dtype=float32)\nY = relu(X)");
    expect(startingTiles(S().resolved!, grid, {}, small)[0].box).toEqual(box([0, 1], [0, 2]));
  });

  it("clears on reset and survives a share link", () => {
    S().setTensorTile("X", TILE);
    const link: WorkspaceLink = {
      dsl: DSL, dir: "both", tile: 0, sel: null, views: { X: S().viewCfgs.X },
    };
    const decoded = decodeWorkspace(`#s=${encodeWorkspace(link)}`)!;
    S().setTensorTile("X", null);
    expect(S().viewCfgs.X.tile).toBeUndefined();
    expect(S().restoreWorkspace({
      dsl: DSL, direction: "both", gridTile: null, snapToGrid: true, axisMode: "symbolic",
      parts: null, viewCfgs: decoded.views,
    })).toBe(true);
    expect(S().viewCfgs.X.tile).toEqual(TILE);
    expect(decodeWorkspace(`#s=${encodeWorkspace({ ...link, views: { X: { ...link.views!.X, tile: [1.5] } } })}`)).toBeNull();
  });
});

/* Drawn lines thin out when zoomed out, so the card outlines the box a click
   would take; the rubber band replaces it while a drag is under way. */
describe("the hover outline", () => {
  const base = {
    tensorId: "X", dark: false, direction: "backward" as const, isSelected: false, parts: [], partCount: 1,
    perBox: null, hiddenBoxes: new Set<number>(), focusedBox: null,
    back: undefined, fwd: undefined, prev: undefined, prevForward: undefined, entangled: undefined, showEntangled: false,
  };
  const hover = fromBox(box([0, 8], [0, 2]));

  it("outlines the box a click would take, unfilled, in the next tile's hue", () => {
    const layers = buildLayers({ ...base, dragRegion: null, hoverRegion: hover });
    expect(layers).toEqual([{ region: hover, color: boxColor(1, false), alpha: 0, hatch: false, outline: true }]);
  });

  it("gives way to the rubber band while a drag is under way", () => {
    const drag = fromBox(box([0, 16], [0, 4]));
    const layers = buildLayers({ ...base, dragRegion: drag, hoverRegion: hover });
    expect(layers.map((layer) => layer.region)).toEqual([drag]);
  });
});
