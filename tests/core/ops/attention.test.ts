import { describe, expect, it } from "vitest";
import { computeMetrics } from "../../../src/core/metrics";
import { coneFindings } from "../../../src/core/notes";
import { attentionOp } from "../../../src/core/ops/attention";
import { opLabel } from "../../../src/core/ops/index";
import type { OpCtx } from "../../../src/core/ops/types";
import { propagateBackward } from "../../../src/core/propagate";
import { box, canonicalize, fromBox, type Region } from "../../../src/core/region";
import { compileDSL, tryCompileDSL } from "../../../src/parse/compiler";
import { tallyAt } from "../../corpus/oracle";

const causal = "Y = scaled_dot_product_attention(Q, K, V, is_causal=true)\n";
const declared = (q: string, k: string, v: string) => `Q = Tensor(${q})\nK = Tensor(${k})\nV = Tensor(${v})\n`;
const demand = (source: string, region: Region) => {
  const { resolved } = compileDSL(source);
  return { resolved, back: propagateBackward(resolved, { tensorId: "Y", region }) };
};
const flops = (source: string, region: Region) => {
  const { resolved, back } = demand(source, region);
  return computeMetrics(resolved, back).flops;
};

/* The regions, read counts and adjointness are checked element by element in `tests/corpus`. */
describe("causal attention", () => {
  const model = declared("8, 1024, 64", "8, 1024, 64", "8, 1024, 64");

  it("needs the keys and values up to the tile's last row, exactly", () => {
    const { back } = demand(model + causal, fromBox(box([2, 3], [512, 576], [0, 16])));
    const region = (id: string) => back.tensors.get(id)!.region;
    expect(region("Q")).toMatchObject({ exact: true, boxes: [box([2, 3], [512, 576], [0, 64])] });
    expect(region("K")).toMatchObject({ exact: true, boxes: [box([2, 3], [0, 576], [0, 64])] });
    expect(region("V")).toMatchObject({ exact: true, boxes: [box([2, 3], [0, 576], [0, 16])] });
  });

  it("costs in each row what attention without a mask costs over the keys that the row sees", () => {
    for (const row of [1, 2, 5]) {
      const keys = Math.min(row + 1, 4), tile = (at: number) => fromBox(box([0, 2], [at, at + 1], [1, 3]));
      const unmasked = `${declared("2, 1, 3", `2, ${keys}, 3`, `2, ${keys}, 5`)}T = permute_dims(K, [0, 2, 1])
S = matmul(Q, T)\nM = multiply(S, 0.5)\nP = softmax(M, axis=-1)\nY = matmul(P, V)\n`;
      expect(flops(declared("2, 6, 3", "2, 4, 3", "2, 4, 5") + causal, tile(row))).toEqual(flops(unmasked, tile(0)));
    }
  });

  it("adds nothing in a sum of one key or one feature", () => {
    const pair = declared("1, 3", "1, 3", "1, 2"), all = fromBox(box([0, 1], [0, 2]));
    const unmasked = `${pair}T = permute_dims(K, [1, 0])\nS = matmul(Q, T)\nM = multiply(S, 0.5)\nP = softmax(M, axis=-1)\nY = matmul(P, V)\n`;
    expect(flops(pair + causal, all)).toEqual(flops(unmasked, all));
  });

  it("needs nothing of the query when there are no keys", () => {
    const ctx: OpCtx = { inShapes: [[4, 3], [0, 3], [0, 2]], outShapes: [[4, 2]], attrs: { is_causal: true } } as OpCtx;
    const all = box([0, 4], [0, 2]);
    for (const region of attentionOp.backward(0, all, ctx)) expect(region.boxes.every((b) => b.some((I) => I.hi <= I.lo))).toBe(true);
    expect(attentionOp.multiplicity!(0, all, 0, ctx).pieces).toEqual([]);
    expect(attentionOp.forward(0, box([0, 4], [0, 3]), ctx)[0].boxes).toEqual([]);
  });

  it("counts the scores of a row once for all its features", () => {
    const source = declared("4, 3", "4, 3", "4, 6") + causal;
    const split = canonicalize({ boxes: [box([1, 3], [0, 2]), box([2, 4], [4, 6])], exact: true, reasons: [] });
    // Rows 1 to 3 see 2, 3 and 4 keys. A pair costs 2*3 for the score, 1 for the scale and 8 for the softmax.
    expect(flops(source, split).value).toBe(15 * (2 + 3 + 4) + 2 * (2 * 2 + 3 * 4 + 4 * 2));
  });

  it("groups the read counts past the budget, upwards", () => {
    const ctx: OpCtx = { inShapes: [[40, 2], [30, 2], [30, 3]], outShapes: [[40, 3]], attrs: { is_causal: true }, limits: { tallyPieces: 4 } as OpCtx["limits"] };
    const tally = attentionOp.multiplicity!(0, box([10, 40], [0, 2]), 2, ctx);
    expect(tally).toMatchObject({ exact: false, reasons: ["multiplicity cap"] });
    expect(tally.pieces.length).toBeLessThanOrEqual(4);
    for (let key = 0; key < 30; key++) expect(tallyAt(tally, [key, 1])).toBeGreaterThanOrEqual(40 - Math.max(10, key));
    expect(tallyAt(tally, [30, 1])).toBe(0);
  });

  it("carries names and dimensions, the features from the value", () => {
    const { resolved } = compileDSL(`T = 8\nD = 4\nQ = Tensor(batch=2, seq=T, emb=D)\nK = Tensor(batch=2, keys=T, emb=D)\nV = Tensor(batch=2, keys=T, out=3)\n${causal}`);
    expect(resolved.tensors.Y.resolved).toEqual([2, 8, 3]);
    expect(resolved.tensors.Y.axisNames).toEqual(["batch", "seq", "out"]);
    expect(opLabel(resolved.nodes[0])).toBe("causal attention");
  });

  it("says in its note what it needs, and that no figure holds the scores", () => {
    const { resolved, back } = demand(model + causal, fromBox(box([0, 1], [0, 64], [0, 64])));
    const { notes, flags } = coneFindings(resolved, back);
    expect(notes[0].summary).toBe("Y needs axis 1 of K and V up to its last row (0:64 of 1024)");
    expect(notes[0].text).toContain("no figure counts their bytes");
    expect([...flags.keys()].sort()).toEqual(["K", "V"]);
    const all = demand("X = Tensor(16, 8)\nY = scaled_dot_product_attention(X, X, X, is_causal=true)\n", fromBox(box([8, 16], [0, 8])));
    expect(coneFindings(all.resolved, all.back).notes[0].summary).toBe("Y needs axis 0 of X up to its last row (all 16)");
  });

  it("refuses other forms, and says what to write", () => {
    const message = (source: string) => {
      const result = tryCompileDSL(source);
      return result.ok ? "" : result.diagnostics[0].message;
    };
    for (const call of ["Q, K, V", "Q, K, V, is_causal=false"])
      expect(message(`${declared("4, 3", "4, 3", "4, 2")}Y = scaled_dot_product_attention(${call})\n`)).toContain("write attention without a mask as matmul, softmax and matmul");
    expect(message(declared("4, 3", "4, 5", "4, 2") + causal)).toContain("query axis 1 and key axis 1 must be equal, got 3 and 5");
    expect(message(declared("4, 3", "5, 3", "4, 2") + causal)).toContain("key axis 0 and value axis 0 must be equal, got 5 and 4");
    expect(message(declared("2, 4, 3", "3, 4, 3", "2, 4, 2") + causal)).toContain("query axis 0 and key axis 0 must be equal, got 2 and 3");
    expect(message(declared("2, 4, 3", "4, 3", "4, 2") + causal)).toContain("one rank of at least 2, got 3, 2, 2");
  });
});
