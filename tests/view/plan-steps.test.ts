import { describe, expect, it } from "vitest";
import { compileDSL } from "../../src/parse/compiler";
import { fitChunks } from "../../src/core/plan/chunking";
import { DEFAULT_PLAN_LIMITS } from "../../src/core/plan/limits";
import { tilePlan, type StepSpec } from "../../src/core/plan/plan";
import { stagingOf, type Staged } from "../../src/core/plan/steps";
import { formatBytes } from "../../src/view/format";
import {
  accumulatorChoices, chunkFitText, defaultOrder, formatBudgetBytes, parseBudgetBytes, parseBytes, parseChunk, parseOrder,
  reducedAxisNames, withAccumulator, withChunk, withOrder,
} from "../../src/view/plan-steps";

const names = (src: string, tensorId: string, tile: number[]) => {
  const plan = tilePlan(compileDSL(src).resolved, { [tensorId]: tile });
  return reducedAxisNames(plan, stagingOf(plan, tensorId) as Staged);
};

describe("what a reduced axis is called", () => {
  it("is the name the source gave it on an operand", () => {
    expect(names(`X = Tensor(batch=2, seq=8, emb=16)\nW = Parameter(emb=16, out=4)\nY = einsum("bse,ef->bsf", X, W)`, "Y", [1, 4, 2])).toEqual(["emb"]);
  });

  it("is the symbol that sizes it, where it has no name", () => {
    expect(names(`M = 4\nK = 8\nA = Tensor(M, K)\nB = Tensor(K, 6)\nC = matmul(A, B)`, "C", [2, 3])).toEqual(["K"]);
  });

  it("is the operation's own label where the source wrote only a number", () => {
    expect(names(`A = Tensor(4, 8)\nB = Tensor(8, 6)\nC = matmul(A, B)`, "C", [2, 3])).toEqual(["k"]);
  });

  it("falls back to labels for axes whose preferred names are the same", () => {
    // Both reduced axes are sized by N, so the symbol names neither.
    expect(names(`N = 4\nA = Tensor(3, N, N)\nB = Tensor(N, N, 5)\nC = einsum("ijk,jkl->il", A, B)`, "C", [3, 5])).toEqual(["j", "k"]);
  });

  it("round-trips the order when a preferred name collides with a fallback label", () => {
    const graph = compileDSL(`k = 3\nN = 4\nA = Tensor(k, N, N)\nB = Tensor(k, N, N)\nY = einsum("jkl,jkl->", A, B)`).resolved;
    for (const order of [["j", "k", "l"], ["l", "k", "j"]]) {
      const plan = tilePlan(graph, { Y: [] }, { Y: { order } });
      const staging = stagingOf(plan, "Y") as Staged;
      const displayed = reducedAxisNames(plan, staging);
      expect(displayed).toEqual(order);
      expect(parseOrder(displayed.join(", "), staging, displayed)).toEqual(order);
      expect(parseOrder([...displayed].reverse().join(", "), staging, displayed)).toEqual([...order].reverse());
    }
  });
});

describe("a chunk as typed", () => {
  it("is a whole number within the axis, or the whole axis", () => {
    expect(parseChunk("32", 512)).toBe(32);
    expect(parseChunk(" 1 ", 512)).toBe(1);
    for (const whole of ["", "all", "ALL", "whole", "512"]) expect(parseChunk(whole, 512)).toBe("whole");
    for (const bad of ["0", "513", "-4", "3.5", "k", "32 64"]) expect(parseChunk(bad, 512)).toBeNull();
  });

  it("sets or clears one axis of a declaration and keeps the rest", () => {
    expect(withChunk(undefined, "k", 32)).toEqual({ chunk: { k: 32 } });
    expect(withChunk({ chunk: { k: 32 } }, "k", "whole")).toBeNull();
    expect(withChunk({ chunk: { j: 2, k: 32 } }, "k", "whole")).toEqual({ chunk: { j: 2 } });
    expect(withChunk({ chunk: { k: 32 }, accumulator: "f16", order: ["k"] }, "k", "whole")).toEqual({ accumulator: "f16", order: ["k"] });
    expect(withChunk({ accumulator: "f16" }, "k", 8)).toEqual({ chunk: { k: 8 }, accumulator: "f16" });
  });
});

describe("a byte count as typed", () => {
  it("reads binary units and bare counts", () => {
    expect(parseBytes("99 KB")).toBe(99 * 1024);
    expect(parseBytes("99KiB")).toBe(99 * 1024);
    expect(parseBytes("1.5 mb")).toBe(1.5 * 1024 * 1024);
    expect(parseBytes("4096")).toBe(4096);
    expect(parseBytes(" 4096 B ")).toBe(4096);
    for (const bad of ["", "0", "-1 KB", "99 XB", "KB", "1e3", "0.2"]) expect(parseBytes(bad)).toBeNull();
  });

  it("reads back what the panel prints", () => {
    for (const n of [512, 4096, 16384, 99 * 1024, 3 << 20]) expect(parseBytes(formatBytes(n))).toBe(n);
  });

  it("keeps arbitrary budget counts exact when edited or left unchanged", () => {
    for (const n of [99999, 100001, 123456789, 512, 99 * 1024, 1.5, 1e21]) {
      expect(parseBudgetBytes(formatBudgetBytes(n), n)).toBe(n);
    }
    expect(formatBudgetBytes(99999)).toBe("99999 B");
    expect(formatBudgetBytes(99 * 1024)).toBe("99.0 KB");
    expect(parseBudgetBytes("1.5 MB", 99999)).toBe(1.5 * 1024 * 1024);
    expect(parseBudgetBytes("invalid", 99999)).toBeNull();
  });
});

describe("a loop order and an accumulator dtype as declared", () => {
  const src = 'A = Tensor(batch=2, rows=3, cols=4, dtype=float16)\nB = Tensor(3, 4, 5, dtype=float16)\nC = einsum("ijk,jkl->il", A, B)';
  const plan = tilePlan(compileDSL(src).resolved, { C: [1, 2] });
  const staging = stagingOf(plan, "C") as Staged;
  const names = reducedAxisNames(plan, staging);

  it("reads an order by shown name or loop label, each axis once", () => {
    expect(names).toEqual(["rows", "cols"]);
    expect(defaultOrder(staging)).toEqual(["j", "k"]);
    expect(parseOrder("cols, rows", staging, names)).toEqual(["k", "j"]);
    expect(parseOrder(" k  j ", staging, names)).toEqual(["k", "j"]);
    for (const bad of ["", "rows", "rows rows", "rows, l", "rows cols k"]) expect(parseOrder(bad, staging, names)).toBeNull();
  });

  it("declares nothing for the operation's own order and the default accumulator", () => {
    const chunked = { chunk: { j: 1 } };
    expect(withOrder(chunked, ["k", "j"], staging)).toEqual({ chunk: { j: 1 }, order: ["k", "j"] });
    expect(withOrder({ order: ["k", "j"] }, ["j", "k"], staging)).toBeNull();
    expect(accumulatorChoices(plan, staging)).toEqual(["f32", "f16", "bf16", "f8"]);
    expect(withAccumulator(chunked, "f16", plan, staging)).toEqual({ chunk: { j: 1 }, accumulator: "f16" });
    expect(withAccumulator({ accumulator: "f16" }, "f32", plan, staging)).toBeNull();
    // Every declaration these build is one the engine accepts.
    for (const spec of [withOrder(chunked, ["k", "j"], staging)!, withAccumulator(chunked, "f16", plan, staging)!])
      expect(stagingOf(tilePlan(plan.graph, { C: [1, 2] }, { C: spec }), "C").staged).toBe(true);
  });
});

describe("what to do about a step over the budget, in words", () => {
  const said = (src: string, tile: number[], stepBytes: number, spec?: StepSpec, limits = DEFAULT_PLAN_LIMITS) => {
    const plan = tilePlan(compileDSL(src).resolved, { C: tile }, spec ? { C: spec } : {});
    const staging = stagingOf(plan, "C") as Staged;
    return chunkFitText(fitChunks(plan, "C", stepBytes, { limits })!, staging, reducedAxisNames(plan, staging));
  };
  const GEMM = "K = 8\nA = Tensor(4, K, dtype=float16)\nB = Tensor(K, 6, dtype=float16)\nC = matmul(A, B)";
  const TWO = 'A = Tensor(x=2, p=4, q=8, dtype=float16)\nB = Tensor(p=4, q=8, y=2, dtype=float16)\nC = einsum("xpq,pqy->xy", A, B)';

  it("names the chunk as the chunk field does, with the largest step it gives", () => {
    expect(said(GEMM, [2, 2], 32)).toBe("chunk K 4 fits: 2 steps of up to 32 B");
    // An axis the source never named has no name beside its field either.
    expect(said(GEMM.replace("K = 8\n", "").replace(/K/g, "8"), [2, 2], 32)).toBe("chunk 4 fits: 2 steps of up to 32 B");
    // Steps differ in size where the chunk leaves a tail or the last tile is smaller.
    expect(said(GEMM.replace("K = 8", "K = 7"), [3, 4], 56)).toBe("chunk K 4 fits: 2 steps of up to 56 B");
  });

  it("names only the axes whose chunk would change", () => {
    expect(said(TWO, [1, 1], 64)).toBe("chunk q 4 fits: 2 steps of up to 64 B");
    // p is declared at 1 and would go back to all; q is declared at 6.
    expect(said(TWO, [1, 1], 64, { chunk: { p: 1, q: 6 } })).toBe("chunk p all, q 4 fits: 2 steps of up to 64 B");
  });

  it("says that none fits only where that is proven, and suggests nothing unmeasured", () => {
    expect(said(GEMM, [4, 6], 19)).toBe("no chunk fits: at chunk 1 a step still reads 20 B");
    // The diagonal is covered by 600 elements of A, a marked superset; B adds one row.
    const diagonal = 'A = Tensor(300, 300, 4, dtype=float16)\nB = Tensor(4, 2, dtype=float16)\nC = einsum("iik,kj->ij", A, B)';
    expect(said(diagonal, [300, 2], 1024)).toBe("no chunk is known to fit: at chunk 1 a step reads ≤\u202f1.2 KB");
  });

  it("says what was not checked rather than that nothing fits", () => {
    const fused = "X = Tensor(4, 4, dtype=float16)\nW = Tensor(4, 8, dtype=float16)\nV = Tensor(8, 4, dtype=float16)\nH = matmul(X, W)\nC = matmul(H, V)";
    expect(said(fused, [1, 1], 48, undefined, { ...DEFAULT_PLAN_LIMITS, payloadEvaluations: 16 }))
      .toBe("chunks not all checked: the next would take 16 tasks of 2 steps to measure");
  });
});
