import { describe, expect, it } from "vitest";
import { resolveGraph } from "../../../src/core/graph";
import { propagateBackward } from "../../../src/core/propagate";
import { checkGraph, G, rng, randInt, randomGraph } from "../../corpus/harness";
import { einsumBackward } from "../../../src/core/ops/einsum";
import { fromBox, box, count, full } from "../../../src/core/region";
import { getOp } from "../../../src/core/ops/index";
import { compileDSL } from "../../../src/parse/compiler";
import { coneMetrics } from "../../corpus/queries";

describe("reduction FLOPs", () => {
  // Two outputs, each reducing five elements.
  it.each([
    ["sum", 2 * 5],
    ["prod", 2 * 5],
    ["max", 2 * 5],
    ["min", 2 * 5],
    ["mean", 2 * (5 + 1)], // and a division
    ["logsumexp", 2 * (7 * 5 + 5)], // max, subtract, exp (4) and sum; then log (4) and add
  ])("%s", (fn, flops) => {
    const g = resolveGraph(G({ X: [2, 5] }, [["n", "reduce", ["X"], ["Y"], { fn, axes: [1], keepdim: false }]]));
    expect(coneMetrics(g, "Y", full([2])).flops).toMatchObject({ value: flops, status: "exact" });
  });
});

describe("shape inference (known-good table)", () => {
  const cases: [string, ReturnType<typeof G>, Record<string, number[]>][] = [
    [
      "matmul",
      G({ A: [3, 4], B: [4, 5] }, [["n", "matmul", ["A", "B"], ["C"]]]),
      { C: [3, 5] },
    ],
    [
      "einsum bhqd,bhkd->bhqk",
      G({ Q: [2, 2, 3, 4], K: [2, 2, 5, 4] }, [
        ["n", "einsum", ["Q", "K"], ["S"], { equation: "bhqd,bhkd->bhqk" }],
      ]),
      { S: [2, 2, 3, 5] },
    ],
    [
      "reduce keepdim",
      G({ X: [2, 3, 4] }, [["n", "reduce", ["X"], ["Y"], { fn: "sum", axes: [1], keepdim: true }]]),
      { Y: [2, 1, 4] },
    ],
    [
      "reduce nokeep",
      G({ X: [2, 3, 4] }, [["n", "reduce", ["X"], ["Y"], { fn: "max", axes: [-1, 0], keepdim: false }]]),
      { Y: [3] },
    ],
    [
      "conv2d",
      G({ X: [1, 4, 8, 8], W: [6, 2, 3, 3] }, [
        ["n", "conv", ["X", "W"], ["Y"], { stride: [2, 2], pads: [[1, 1], [1, 1]], dilation: [1, 1], groups: 2 }],
      ]),
      { Y: [1, 6, 4, 4] },
    ],
    [
      "pad reflect",
      G({ X: [4, 5] }, [["n", "pad", ["X"], ["Y"], { pads: [[1, 2], [0, 3]], mode: "reflect" }]]),
      { Y: [7, 8] },
    ],
    [
      "slice strided",
      G({ X: [10] }, [["n", "slice", ["X"], ["Y"], { starts: [1], stops: [10], steps: [3] }]]),
      { Y: [3] },
    ],
    [
      "reshape",
      G({ X: [2, 3, 4] }, [["n", "reshape", ["X"], ["Y"], { shape: [6, 4] }]]),
      { Y: [6, 4] },
    ],
  ];
  for (const [name, graph, expected] of cases) {
    it(name, () => {
      const g = resolveGraph(graph);
      for (const [tid, sh] of Object.entries(expected)) expect(g.tensors[tid].resolved).toEqual(sh);
    });
  }
});

describe("oracle corpus: single ops", () => {
  it("einsum matmul", () =>
    checkGraph(G({ A: [3, 4], B: [4, 5] }, [["n", "matmul", ["A", "B"], ["C"]]])));

  it("einsum bmm", () =>
    checkGraph(G({ A: [2, 3, 4], B: [2, 4, 3] }, [["n", "matmul", ["A", "B"], ["C"]]])));

  it("einsum outer + trace + transpose", () => {
    checkGraph(G({ a: [4], b: [5] }, [["n", "einsum", ["a", "b"], ["o"], { equation: "i,j->ij" }]]));
    checkGraph(G({ M: [4, 4] }, [["n", "einsum", ["M"], ["t"], { equation: "ii->" }]]));
    checkGraph(G({ M: [3, 5] }, [["n", "einsum", ["M"], ["T"], { equation: "ij->ji" }]]));
  });

  it("einsum diagonal (repeated labels)", () => {
    checkGraph(G({ M: [5, 5] }, [["n", "einsum", ["M"], ["d"], { equation: "ii->i" }]]));
    checkGraph(
      G({ M: [4, 4, 3] }, [["n", "einsum", ["M"], ["d"], { equation: "iij->ij" }]])
    );
    checkGraph(
      G({ A: [3, 3], B: [3, 4] }, [["n", "einsum", ["A", "B"], ["C"], { equation: "ii,ik->k" }]])
    );
  });

  it("elementwise with broadcasting", () => {
    checkGraph(G({ A: [3, 4], B: [3, 4] }, [["n", "elementwise", ["A", "B"], ["C"], { fn: "add" }]]));
    checkGraph(G({ A: [3, 4], B: [1, 4] }, [["n", "elementwise", ["A", "B"], ["C"], { fn: "multiply" }]]));
    checkGraph(G({ A: [2, 3, 4], B: [4] }, [["n", "elementwise", ["A", "B"], ["C"], { fn: "add" }]]));
    checkGraph(G({ A: [2, 1, 4], B: [1, 3, 1] }, [["n", "elementwise", ["A", "B"], ["C"], { fn: "add" }]]));
    // A rank-2 operand trailing-aligned against rank 4: how an attention mask
    // reaches [B, H, Q, K].
    checkGraph(G({ A: [2, 2, 3, 4], B: [3, 4] }, [["n", "elementwise", ["A", "B"], ["C"], { fn: "add" }]]));
    // Rank 0 on either side, and on both. The offset arithmetic in the
    // broadcast box mappings is at its most degenerate here.
    checkGraph(G({ A: [2, 3], s: [] }, [["n", "elementwise", ["A", "s"], ["C"], { fn: "multiply" }]]));
    checkGraph(G({ s: [], A: [2, 3, 2] }, [["n", "elementwise", ["s", "A"], ["C"], { fn: "add" }]]));
    checkGraph(G({ s: [], t: [] }, [["n", "elementwise", ["s", "t"], ["C"], { fn: "add" }]]));
  });

  it("reduce variants", () => {
    for (const keepdim of [true, false])
      for (const axes of [[0], [1], [0, 2], [-1]])
        checkGraph(
          G({ X: [3, 4, 2] }, [["n", "reduce", ["X"], ["Y"], { fn: "sum", axes, keepdim }]])
        );
  });

  it("softmax", () => {
    checkGraph(G({ X: [3, 5] }, [["n", "softmax", ["X"], ["Y"], { axis: -1 }]]));
    checkGraph(G({ X: [3, 5, 2] }, [["n", "softmax", ["X"], ["Y"], { axis: 1 }]]));
  });

  it("normalize", () => {
    checkGraph(
      G({ X: [3, 4], W: [4], B: [4] }, [
        ["n", "normalize", ["X", "W", "B"], ["Y"], { kind: "layer_norm", axes: [-1], hasWeight: true, hasBias: true }],
      ])
    );
    checkGraph(
      G({ X: [2, 3, 4], W: [4] }, [
        ["n", "normalize", ["X", "W"], ["Y"], { kind: "rms_norm", axes: [2], hasWeight: true, hasBias: false }],
      ])
    );
    checkGraph(
      G({ X: [2, 3, 4] }, [
        ["n", "normalize", ["X"], ["Y"], { kind: "layer_norm", axes: [1, 2], hasWeight: false, hasBias: false }],
      ])
    );
  });

  it("transpose", () => {
    checkGraph(G({ X: [3, 4] }, [["n", "permute_dims", ["X"], ["Y"], { perm: [1, 0] }]]));
    checkGraph(G({ X: [2, 3, 4] }, [["n", "permute_dims", ["X"], ["Y"], { perm: [2, 0, 1] }]]));
  });

  it("slice incl. strided", () => {
    checkGraph(G({ X: [8] }, [["n", "slice", ["X"], ["Y"], { starts: [2], stops: [8], steps: [1] }]]));
    checkGraph(G({ X: [10] }, [["n", "slice", ["X"], ["Y"], { starts: [1], stops: [10], steps: [3] }]]));
    checkGraph(
      G({ X: [7, 9] }, [["n", "slice", ["X"], ["Y"], { starts: [1, 0], stops: [6, 9], steps: [2, 4] }]])
    );
  });

  it("pad all modes", () => {
    for (const mode of ["constant", "reflect", "edge"] as const)
      checkGraph(
        G({ X: [5, 4] }, [["n", "pad", ["X"], ["Y"], { pads: [[2, 1], [1, 3]], mode }]])
      );
  });

  it("concat / split", () => {
    checkGraph(
      G({ A: [2, 3], B: [4, 3], C: [1, 3] }, [["n", "concat", ["A", "B", "C"], ["Y"], { axis: 0 }]])
    );
    checkGraph(
      G({ X: [6, 3] }, [["n", "split", ["X"], ["Y0", "Y1", "Y2"], { axis: 0, sizes: [2, 3, 1] }]])
    );
  });

  it("expand", () => {
    checkGraph(G({ X: [1, 4] }, [["n", "broadcast_to", ["X"], ["Y"], { shape: [3, 4] }]]));
    checkGraph(G({ X: [3, 1] }, [["n", "broadcast_to", ["X"], ["Y"], { shape: [2, 3, 5] }]]));
  });

  it("conv variants", () => {
    // stride <= kernel (contiguous), stride > kernel (gaps), dilation > 1
    checkGraph(
      G({ X: [1, 2, 8], W: [3, 2, 3] }, [
        ["n", "conv", ["X", "W"], ["Y"], { stride: [2], pads: [[1, 1]], dilation: [1], groups: 1 }],
      ])
    );
    checkGraph(
      G({ X: [1, 1, 9], W: [2, 1, 2] }, [
        ["n", "conv", ["X", "W"], ["Y"], { stride: [3], pads: [[0, 0]], dilation: [1], groups: 1 }],
      ])
    );
    checkGraph(
      G({ X: [1, 2, 9], W: [2, 1, 3] }, [
        ["n", "conv", ["X", "W"], ["Y"], { stride: [1], pads: [[2, 2]], dilation: [2], groups: 2 }],
      ])
    );
    checkGraph(
      G({ X: [2, 2, 5, 5], W: [4, 1, 3, 3] }, [
        ["n", "conv", ["X", "W"], ["Y"], { stride: [2, 1], pads: [[1, 1], [1, 1]], dilation: [1, 1], groups: 2 }],
      ]),
      { perTensorElementCap: 12 }
    );
  });

  it("pool", () => {
    checkGraph(
      G({ X: [1, 2, 8, 6] }, [
        ["n", "pool", ["X"], ["Y"], { kind: "max", kernelShape: [2, 3], stride: [2, 2], pads: [[0, 0], [1, 1]] }],
      ]),
      { perTensorElementCap: 12 }
    );
  });

  it("cumsum both directions", () => {
    checkGraph(G({ X: [6] }, [["n", "cumulative_sum", ["X"], ["Y"], { axis: 0, reverse: false }]]));
    checkGraph(G({ X: [4, 5] }, [["n", "cumulative_sum", ["X"], ["Y"], { axis: 1, reverse: true }]]));
  });

  it("gather with concrete indices", () => {
    const axis0 = G({ D: [6, 3], I: [4] }, [
      ["n", "take", ["D", "I"], ["Y"], { axis: 0, indexValues: [5, 0, 2, 2] }],
    ]);
    axis0.tensors.I.dtype = "i32";
    checkGraph(axis0);

    const axis1 = G({ D: [2, 5], I: [3] }, [
      ["n", "take", ["D", "I"], ["Y"], { axis: 1, indexValues: [4, 4, 1] }],
    ]);
    axis1.tensors.I.dtype = "i32";
    checkGraph(axis1);
  });

  it("identity family", () => {
    checkGraph(G({ X: [3, 4] }, [["n", "identity", ["X"], ["Y"]]]));
    checkGraph(G({ X: [3, 4] }, [["n", "astype", ["X"], ["Y"], { dtype: "f16" }]]));
  });
});

describe("inexact fallbacks are marked and are supersets", () => {
  it("large diagonal einsum coarsens the staircase, marked and still a superset", () => {
    const ctx = {
      inShapes: [[1000, 1000]],
      outShapes: [[1000]],
      attrs: { equation: "ii->i" },
    };
    const [r] = einsumBackward("ii->i", box([0, 1000]), ctx);
    expect(r.exact).toBe(false);
    expect(r.reasons).toContain("diagonal einsum");
    // Superset: every diagonal cell is still covered by some box.
    const covers = (i: number) =>
      r.boxes.some((b) => i >= b[0].lo && i < b[0].hi && i >= b[1].lo && i < b[1].hi);
    for (let i = 0; i < 1000; i++) expect(covers(i), `diagonal cell ${i}`).toBe(true);
    // But blocks along the diagonal, not the whole square it used to report.
    expect(count(r)).toBeGreaterThanOrEqual(1000);
    expect(count(r)).toBeLessThan(1000 * 1000 / 100);
  });

  it("data-dependent gather is full + inexact", () => {
    const graph = G(
      { D: [6, 3], I: [4] },
      [["n", "take", ["D", "I"], ["Y"], { axis: 0 }]]
    );
    graph.tensors.I.dtype = "i32";
    const g = resolveGraph(graph);
    const res = propagateBackward(g, { tensorId: "Y", region: fromBox(box([0, 1], [0, 1])) });
    const d = res.tensors.get("D")!;
    expect(d.region.exact).toBe(false);
    expect(d.region.reasons).toContain("data-dependent index");
    expect(count(d.region)).toBe(6); // full axis 0, single column
  });
});

describe("oracle corpus: random composed graphs with diamonds", () => {
  it("random 5-15 node graphs", () => {
    const r = rng(2024);
    for (let trial = 0; trial < 24; trial++) {
      const graph = randomGraph(r, randInt(r, 5, 16));
      checkGraph(graph, { perTensorElementCap: 8, boxSelections: 1, seed: trial });
    }
  });

  /* The same generator with the fallback thresholds lowered, so composed
     graphs take the conservative branches as well as the exact ones. A cone
     that passes through two widened regions is where an over-approximation
     could plausibly be mishandled, and nothing else composes them. */
  it("random graphs under tight fallback thresholds", () => {
    const r = rng(31337);
    for (let trial = 0; trial < 24; trial++) {
      const graph = randomGraph(r, randInt(r, 5, 16));
      checkGraph(graph, {
        perTensorElementCap: 6,
        boxSelections: 1,
        seed: trial,
        limits: { stridedEnum: 2, diagEnum: 2, reshapeRuns: 1, maxBoxes: 2, tallyPieces: 2 },
      });
    }
  });
});

/**
 * FLOP counts for the equation as written. The cases that matter are the ones
 * where a term drops out: an outer product only multiplies, a reduction only
 * adds, a transpose does neither.
 */
describe("einsum FLOPs count the fused contraction", () => {
  const perElement = (equation: string, inShapes: number[][], outShape: number[]) => {
    const spec = getOp("einsum")!;
    return spec.flopsPerElement!(0, { inShapes, outShapes: [outShape], attrs: { equation } });
  };

  it("charges the conventional 2K for a matmul", () => {
    expect(perElement("mk,kn->mn", [[3, 8], [8, 5]], [3, 5])).toBe(2 * 8);
  });

  it("charges one multiply for an outer product, which accumulates nothing", () => {
    // Two operands but no contracted axis: 2*(n-1)*positions used to say 2.
    expect(perElement("i,j->ij", [[4], [5]], [4, 5])).toBe(1);
  });

  it("charges three per position for a fused three-operand contraction", () => {
    // Two multiplies and one add, not the four the old form charged.
    expect(perElement("ij,jk,kl->il", [[2, 3], [3, 4], [4, 5]], [2, 5])).toBe(3 * (3 * 4));
  });

  it("charges only adds for a reduction", () => {
    expect(perElement("ij->i", [[4, 7]], [4])).toBe(7);
  });

  it("charges nothing for a transpose", () => {
    expect(perElement("ij->ji", [[4, 5]], [5, 4])).toBe(0);
  });

  it("prices a written pairwise decomposition below the fused equation", () => {
    // The point of leaving the fused count alone: the cheaper program is the
    // one the author writes, and then the graph says so.
    const fused = compileDSL(`A = Tensor(64, 64)
B = Tensor(64, 64)
C = Tensor(64, 64)
D = einsum("ij,jk,kl->il", A, B, C)
`);
    const pairwise = compileDSL(`A = Tensor(64, 64)
B = Tensor(64, 64)
C = Tensor(64, 64)
T = einsum("ij,jk->ik", A, B)
D = einsum("ik,kl->il", T, C)
`);
    const flopsOf = (p: ReturnType<typeof compileDSL>) =>
      coneMetrics(p.resolved, "D", full(p.resolved.tensors.D.resolved!)).flops.value!;
    expect(flopsOf(pairwise)).toBeLessThan(flopsOf(fused));
  });
});
