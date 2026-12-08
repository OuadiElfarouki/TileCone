import { describe, expect, it } from "vitest";
import { convOp, poolOp } from "../../../src/core/ops/conv";
import { DEFAULT_LIMITS } from "../../../src/core/ops/limits";
import type { OpCtx } from "../../../src/core/ops/types";
import type { Box, Region } from "../../../src/core/region";
import type { Tally } from "../../../src/core/tally";

/*
 * Literal outputs of the conv and pool mappings on strided, dilated, padded and
 * grouped windows, once enumerated and once past the enumeration cap. The
 * corpus checks these against brute force for soundness; this file pins the
 * exact boxes, flags and reasons, so a restructuring of the per-axis mapping
 * cannot change what is drawn or which over-approximations are marked.
 */

const TIGHT = { ...DEFAULT_LIMITS, stridedEnum: 3, tallyPieces: 64 };

const b = (...pairs: [number, number][]): Box => pairs.map(([lo, hi]) => ({ lo, hi }));
const boxes = (r: Region) => r.boxes.map((x) => x.map((i) => [i.lo, i.hi]));
const pieces = (t: Tally) => t.pieces.map((p) => [p.box.map((i) => [i.lo, i.hi]), p.count]);

describe("conv: stride 3, dilation 2, pad 1, two groups", () => {
  const attrs = { stride: [3], pads: [[1, 0]], dilation: [2], groups: 2, spatialRank: 1 };
  const x = [1, 4, 12];
  const w = [4, 2, 2];
  const ctx = (limits?: typeof TIGHT): OpCtx => ({
    inShapes: [x, w],
    outShapes: [convOp.inferShapes([x, w], attrs)[0]],
    attrs,
    limits,
  });

  it("infers the output shape", () => expect(ctx().outShapes[0]).toEqual([1, 4, 4]));

  it("backward enumerates the gaps, and widens past the cap", () => {
    const out = b([0, 1], [1, 3], [1, 3]);
    const [xs, ws] = convOp.backward(0, out, ctx());
    expect(boxes(xs)).toEqual([
      [[0, 1], [0, 4], [2, 3]],
      [[0, 1], [0, 4], [4, 6]],
      [[0, 1], [0, 4], [7, 8]],
    ]);
    expect([xs.exact, xs.reasons]).toEqual([true, []]);
    expect(boxes(ws)).toEqual([[[1, 3], [0, 2], [0, 2]]]);

    const [xt, wt] = convOp.backward(0, out, ctx(TIGHT));
    expect(boxes(xt)).toEqual([[[0, 1], [0, 4], [2, 8]]]);
    expect([xt.exact, xt.reasons]).toEqual([false, ["strided conv"]]);
    expect([boxes(wt), wt.exact]).toEqual([[[[1, 3], [0, 2], [0, 2]]], true]);
  });

  it("forward marks the dilated span past the cap", () => {
    const inBox = b([0, 1], [2, 3], [2, 6]);
    const [ys] = convOp.forward(0, inBox, ctx());
    expect([boxes(ys), ys.exact]).toEqual([[[[0, 1], [2, 4], [1, 3]]], true]);
    const [yt] = convOp.forward(0, inBox, ctx(TIGHT));
    expect([boxes(yt), yt.exact, yt.reasons]).toEqual([
      [[[0, 1], [2, 4], [1, 3]]],
      false,
      ["strided conv"],
    ]);
  });

  it("multiplicity counts each tap once, and bounds the count past the cap", () => {
    const out = b([0, 1], [1, 3], [0, 3]);
    const ms = convOp.multiplicity!(0, out, 0, ctx());
    expect(pieces(ms)).toEqual([
      [[[0, 1], [0, 4], [1, 3]], 1],
      [[[0, 1], [0, 4], [4, 6]], 1],
      [[[0, 1], [0, 4], [7, 8]], 1],
    ]);
    expect([ms.exact, ms.reasons]).toEqual([true, []]);
    const mt = convOp.multiplicity!(0, out, 0, ctx(TIGHT));
    expect(pieces(mt)).toEqual([
      [[[0, 1], [0, 4], [0, 1]], 1],
      [[[0, 1], [0, 4], [1, 6]], 2],
      [[[0, 1], [0, 4], [6, 8]], 1],
    ]);
    expect([mt.exact, mt.reasons]).toEqual([false, ["strided conv"]]);
  });

  it("coaccess keeps groups apart in both directions", () => {
    const wBox = b([0, 3], [0, 1], [1, 2]);
    const xs = convOp.coaccess!(1, wBox, 0, ctx());
    expect(boxes(xs)).toEqual([
      [[0, 1], [0, 1], [1, 2]],
      [[0, 1], [0, 1], [4, 5]],
      [[0, 1], [0, 1], [7, 8]],
      [[0, 1], [0, 1], [10, 11]],
      [[0, 1], [2, 3], [1, 2]],
      [[0, 1], [2, 3], [4, 5]],
      [[0, 1], [2, 3], [7, 8]],
      [[0, 1], [2, 3], [10, 11]],
    ]);
    expect(xs.exact).toBe(true);
    const xt = convOp.coaccess!(1, wBox, 0, ctx(TIGHT));
    expect(boxes(xt)).toEqual([
      [[0, 1], [0, 1], [1, 11]],
      [[0, 1], [2, 3], [1, 11]],
    ]);
    expect([xt.exact, xt.reasons]).toEqual([false, ["strided conv"]]);

    const ws = convOp.coaccess!(0, b([0, 1], [1, 3], [4, 6]), 1, ctx(TIGHT));
    expect(boxes(ws)).toEqual([
      [[0, 2], [1, 2], [0, 2]],
      [[2, 4], [0, 1], [0, 2]],
    ]);
    expect(ws.exact).toBe(true);
  });
});

describe("pool: 2x2 window, stride 3x1, dilation 2x1, padded width", () => {
  const attrs = {
    kind: "max",
    kernelShape: [2, 2],
    stride: [3, 1],
    pads: [[0, 0], [1, 1]],
    dilation: [2, 1],
    spatialRank: 2,
  };
  const x = [1, 2, 10, 4];
  const ctx = (limits?: typeof TIGHT): OpCtx => ({
    inShapes: [x],
    outShapes: [poolOp.inferShapes([x], attrs)[0]],
    attrs,
    limits,
  });

  it("infers the output shape", () => expect(ctx().outShapes[0]).toEqual([1, 2, 3, 5]));

  it("backward, with its own reason past the cap", () => {
    const out = b([0, 1], [1, 2], [0, 2], [0, 2]);
    const [s] = poolOp.backward(0, out, ctx());
    expect(boxes(s)).toEqual([
      [[0, 1], [1, 2], [0, 1], [0, 2]],
      [[0, 1], [1, 2], [2, 4], [0, 2]],
      [[0, 1], [1, 2], [5, 6], [0, 2]],
    ]);
    expect(s.exact).toBe(true);
    const [t] = poolOp.backward(0, out, ctx(TIGHT));
    expect([boxes(t), t.exact, t.reasons]).toEqual([
      [[[0, 1], [1, 2], [0, 6], [0, 2]]],
      false,
      ["strided pool"],
    ]);
  });

  it("forward", () => {
    const inBox = b([0, 1], [0, 1], [2, 7], [1, 2]);
    const [s] = poolOp.forward(0, inBox, ctx());
    expect([boxes(s), s.exact]).toEqual([[[[0, 1], [0, 1], [0, 3], [1, 3]]], true]);
    const [t] = poolOp.forward(0, inBox, ctx(TIGHT));
    expect([boxes(t), t.exact, t.reasons]).toEqual([
      [[[0, 1], [0, 1], [0, 3], [1, 3]]],
      false,
      ["strided pool"],
    ]);
  });

  it("multiplicity", () => {
    const out = b([0, 1], [0, 1], [0, 2], [1, 3]);
    const s = poolOp.multiplicity!(0, out, 0, ctx());
    expect(pieces(s)).toEqual([
      [[[0, 1], [0, 1], [0, 1], [0, 1]], 1],
      [[[0, 1], [0, 1], [0, 1], [1, 2]], 2],
      [[[0, 1], [0, 1], [0, 1], [2, 3]], 1],
      [[[0, 1], [0, 1], [2, 4], [0, 1]], 1],
      [[[0, 1], [0, 1], [2, 4], [1, 2]], 2],
      [[[0, 1], [0, 1], [2, 4], [2, 3]], 1],
      [[[0, 1], [0, 1], [5, 6], [0, 1]], 1],
      [[[0, 1], [0, 1], [5, 6], [1, 2]], 2],
      [[[0, 1], [0, 1], [5, 6], [2, 3]], 1],
    ]);
    expect(s.exact).toBe(true);
    const t = poolOp.multiplicity!(0, out, 0, ctx(TIGHT));
    expect(pieces(t)).toEqual([
      [[[0, 1], [0, 1], [0, 2], [0, 1]], 1],
      [[[0, 1], [0, 1], [0, 2], [1, 2]], 2],
      [[[0, 1], [0, 1], [0, 2], [2, 3]], 1],
      [[[0, 1], [0, 1], [2, 4], [0, 1]], 2],
      [[[0, 1], [0, 1], [2, 4], [1, 2]], 4],
      [[[0, 1], [0, 1], [2, 4], [2, 3]], 2],
      [[[0, 1], [0, 1], [4, 6], [0, 1]], 1],
      [[[0, 1], [0, 1], [4, 6], [1, 2]], 2],
      [[[0, 1], [0, 1], [4, 6], [2, 3]], 1],
    ]);
    expect([t.exact, t.reasons]).toEqual([false, ["strided pool"]]);
  });
});
