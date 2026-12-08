/**
 * Entanglement, against brute-force truth.
 *
 * The relation is "combined in the same term", which the oracle's terms state
 * directly, so the check has the same shape as every other correctness test
 * here: exact means equal to the enumerated truth, inexact means a superset of
 * it. What makes this one worth writing carefully is that it is easy to compute
 * something plausible and looser - the composition of `forward` and `backward`
 * is exactly that, and it is what the fallback deliberately does.
 */

import { describe, expect, it } from "vitest";
import { resolveGraph, shapesOf } from "../../src/core/graph";
import { coaccessWithin, entangledWith } from "../../src/core/entangle";
import { box, count, fromBox } from "../../src/core/region";
import { compileDSL } from "../../src/parse/compiler";
import { G, randInt, rng } from "../corpus/harness";
import { oracleDeps } from "../corpus/op-oracles";
import { regionToFlatSet, truthEntangled } from "../corpus/oracle";
import { downstreamCone, entangledAt, upstreamCone } from "../corpus/queries";

/** Check every (fromSlot, otherSlot) pairing of a one-node graph. */
function checkEntanglement(graph: ReturnType<typeof G>, nodeId = "n", trials = 12) {
  const g = resolveGraph(graph);
  const node = g.topo.find((n) => n.id === nodeId)!;
  const shapes = shapesOf(g, node.inputs);
  const r = rng(99);
  let asserted = 0;

  for (let fromSlot = 0; fromSlot < node.inputs.length; fromSlot++) {
    for (let k = 0; k < trials; k++) {
      const sel = fromBox(
        shapes[fromSlot].map((e) => {
          const lo = randInt(r, 0, e);
          return { lo, hi: randInt(r, lo + 1, e + 1) };
        })
      );
      const results = entangledWith(g, node.inputs[fromSlot], sel).filter(
        (e) => e.nodeId === nodeId && e.fromSlot === fromSlot
      );
      for (let otherSlot = 0; otherSlot < node.inputs.length; otherSlot++) {
        if (otherSlot === fromSlot) continue;
        const entry = results.find((candidate) => candidate.slot === otherSlot);
        const truth = truthEntangled(g, nodeId, fromSlot, otherSlot, sel);
        const got = entry
          ? regionToFlatSet(entry.region, shapes[otherSlot])
          : new Set<number>();
        for (const f of truth)
          expect(got.has(f), `slot ${fromSlot}->${otherSlot}: missing ${f}`).toBe(true);
        if (!entry || entry.region.exact) expect(got).toEqual(truth);
        asserted++;
      }
    }
  }
  expect(asserted, "no entanglement was produced to assert on").toBeGreaterThan(0);
}

describe("einsum entanglement matches brute force", () => {
  it("matmul", () =>
    checkEntanglement(G({ A: [5, 4], B: [4, 6] }, [["n", "matmul", ["A", "B"], ["C"]]])));

  it("batched matmul", () =>
    checkEntanglement(G({ A: [2, 3, 4], B: [2, 4, 3] }, [["n", "matmul", ["A", "B"], ["C"]]])));

  it("attention scores: a shared batch and head, contracted depth", () =>
    checkEntanglement(
      G({ Q: [1, 2, 4, 3], K: [1, 2, 5, 3] }, [
        ["n", "einsum", ["Q", "K"], ["S"], { equation: "bhqd,bhkd->bhqk" }],
      ])
    ));

  it("outer product, which shares no label at all", () =>
    checkEntanglement(
      G({ a: [4], b: [5] }, [["n", "einsum", ["a", "b"], ["o"], { equation: "i,j->ij" }]])
    ));

  it("a diagonal operand", () =>
    checkEntanglement(
      G({ M: [4, 4], B: [4, 3] }, [
        ["n", "einsum", ["M", "B"], ["C"], { equation: "ii,ik->k" }],
      ])
    ));

  it("three operands", () =>
    checkEntanglement(
      G({ A: [2, 3], B: [3, 4], C: [4, 2] }, [
        ["n", "einsum", ["A", "B", "C"], ["D"], { equation: "ij,jk,kl->il" }],
      ])
    ));

  it("one tensor in two slots", () =>
    checkEntanglement(G({ A: [4, 4] }, [["n", "matmul", ["A", "A"], ["C"]]])));
});

describe("elementwise entanglement matches brute force", () => {
  it("equal shapes", () =>
    checkEntanglement(
      G({ A: [4, 5], B: [4, 5] }, [["n", "elementwise", ["A", "B"], ["C"], { fn: "add" }]])
    ));

  it("a broadcast axis", () =>
    checkEntanglement(
      G({ A: [4, 5], B: [4, 1] }, [["n", "elementwise", ["A", "B"], ["C"], { fn: "multiply" }]])
    ));

  it("unequal ranks", () =>
    checkEntanglement(
      G({ A: [2, 3, 4], B: [3, 4] }, [
        ["n", "elementwise", ["A", "B"], ["C"], { fn: "add" }],
      ])
    ));

  it("three operands", () =>
    checkEntanglement(
      G({ A: [3, 4], B: [3, 4], C: [3, 4] }, [
        ["n", "elementwise", ["A", "B", "C"], ["D"], { fn: "add" }],
      ])
    ));
});

describe("entanglement is not the composition of the other two relations", () => {
  const program = () =>
    compileDSL("A = Tensor(8, 8)\nB = Tensor(8, 8)\nC = matmul(A, B)\n");

  it("is strictly tighter than forward-then-backward on a matmul", () => {
    const p = program();
    const sel = fromBox(box([0, 4], [0, 4]));

    const [entangled] = entangledAt(p.resolved, "A", sel);
    expect(entangled.tensorId).toBe("B");
    // A[m, 0:4] is multiplied only by B[0:4, n]: the first four rows, all cols.
    expect(entangled.region.boxes).toEqual([box([0, 4], [0, 8])]);
    expect(entangled.region.exact).toBe(true);

    // The composition reaches every element of B, because every C[m,n] in the
    // band really does read all of B. Correct, and a different question.
    const down = downstreamCone(p.resolved, "A", sel).tensors.get("C")!.region;
    const composed = upstreamCone(p.resolved, "C", down).tensors.get("B")!.region;
    expect(count(composed)).toBe(64);
    expect(count(entangled.region)).toBe(32);
  });

  it("agrees with the composition where the relation is the identity", () => {
    const p = compileDSL("A = Tensor(8, 8)\nB = Tensor(8, 8)\nC = add(A, B)\n");
    const sel = fromBox(box([0, 4], [0, 4]));
    const [entangled] = entangledAt(p.resolved, "A", sel);
    const down = downstreamCone(p.resolved, "A", sel).tensors.get("C")!.region;
    const composed = upstreamCone(p.resolved, "C", down).tensors.get("B")!.region;
    expect(count(entangled.region)).toBe(count(composed));
  });
});

describe("the shape of the answer", () => {
  it("reports each slot pairing separately when one tensor fills two slots", () => {
    const p = compileDSL("A = Tensor(6, 6)\nC = matmul(A, A)\n");
    const results = entangledAt(p.resolved, "A", fromBox(box([0, 2], [0, 6])));
    expect(results).toHaveLength(2);
    // As the left operand the band meets rows; as the right operand, columns.
    // Merging them would report their union as though it were either.
    const bySlot = Object.fromEntries(results.map((e) => [e.fromSlot, e.region.boxes]));
    expect(bySlot[0]).toEqual([box([0, 6], [0, 6])]);
    expect(bySlot[1]).toEqual([box([0, 6], [0, 2])]);
  });

  it("never entangles a slot with itself", () => {
    const p = compileDSL("A = Tensor(4, 4)\nC = matmul(A, A)\n");
    for (const e of entangledAt(p.resolved, "A", fromBox(box([0, 2], [0, 2]))))
      expect(e.slot).not.toBe(e.fromSlot);
  });

  it("returns nothing for a tensor no multi-input node reads", () => {
    const p = compileDSL("A = Tensor(4, 4)\nB = relu(A)\n");
    expect(entangledAt(p.resolved, "A", fromBox(box([0, 2], [0, 2])))).toEqual([]);
  });

  it("returns nothing for an empty selection", () => {
    const p = compileDSL("A = Tensor(4, 4)\nB = Tensor(4, 4)\nC = add(A, B)\n");
    expect(
      entangledAt(p.resolved, "A", { boxes: [], exact: true, reasons: [] })
    ).toEqual([]);
  });

  it("rejects a selection that does not fit the tensor", () => {
    const p = compileDSL("A = Tensor(4, 4)\nB = Tensor(4, 4)\nC = add(A, B)\n");
    expect(() => entangledAt(p.resolved, "A", fromBox(box([0, 99], [0, 2])))).toThrow();
  });
});

describe("conv entanglement matches brute force", () => {
  it("plain 1D", () =>
    checkEntanglement(
      G({ X: [1, 2, 7], W: [2, 2, 3] }, [
        ["n", "conv", ["X", "W"], ["Y"], { stride: [1], pads: [[0, 0]], dilation: [1], groups: 1 }],
      ])
    ));

  it("padded, so some terms read a weight and no activation", () =>
    checkEntanglement(
      G({ X: [1, 1, 6], W: [2, 1, 3] }, [
        ["n", "conv", ["X", "W"], ["Y"], { stride: [1], pads: [[2, 2]], dilation: [1], groups: 1 }],
      ])
    ));

  it("grouped: a channel only ever meets its own group", () =>
    checkEntanglement(
      G({ X: [1, 4, 6], W: [4, 2, 3] }, [
        ["n", "conv", ["X", "W"], ["Y"], { stride: [1], pads: [[0, 0]], dilation: [1], groups: 2 }],
      ])
    ));

  it("strided and dilated", () =>
    checkEntanglement(
      G({ X: [1, 2, 9], W: [2, 2, 2] }, [
        ["n", "conv", ["X", "W"], ["Y"], { stride: [2], pads: [[1, 1]], dilation: [2], groups: 1 }],
      ])
    ));

  it("2D", () =>
    checkEntanglement(
      G({ X: [1, 2, 5, 4], W: [2, 2, 3, 2] }, [
        [
          "n",
          "conv",
          ["X", "W"],
          ["Y"],
          { stride: [1, 1], pads: [[1, 1], [0, 0]], dilation: [1, 1], groups: 1 },
        ],
      ]),
      "n",
      8
    ));

  /* Which taps can reach a position is the halo read backwards, and it is the
     one part of conv entanglement random boxes are poor at exercising: only a
     selection near an edge excludes a tap. Named cases rather than trusting the
     fuzzer to stumble on them. */
  it.each([
    ["the first position, reachable only by the first tap", 0, 1, [0, 1]],
    ["the last two, out of the first tap's reach", 5, 7, [1, 3]],
    ["the very last, reachable only by the last tap", 6, 7, [2, 3]],
    ["the whole axis, reachable by every tap", 0, 7, [0, 3]],
  ])("excludes taps that cannot reach: %s", (_label, lo, hi, expected) => {
    // X of 7, kernel 3, stride 1, no padding: 5 output positions, so tap k
    // covers input positions [k, k+5).
    const p = compileDSL(
      "X = Tensor(1, 1, 7)\nW = Parameter(1, 1, 3)\n" +
        "Y = conv1d(X, W)\n"
    );
    const [e] = entangledAt(p.resolved, "X", fromBox(box([0, 1], [0, 1], [lo, hi])));
    expect(e.region.exact).toBe(true);
    expect(e.region.boxes.map((b) => [b[2].lo, b[2].hi])).toEqual([expected]);
  });

  it("names only the group's weights, not the whole filter bank", () => {
    // The property the channel handling exists for: with two groups, channel 0
    // of the activation meets output channels 0..1 and nothing above them.
    const p = compileDSL(
      "X = Tensor(1, 4, 6)\nW = Parameter(4, 2, 3)\n" +
        "Y = conv1d(X, W, groups=2)\n"
    );
    const [e] = entangledAt(p.resolved, "X", fromBox(box([0, 1], [0, 1], [0, 6])));
    expect(e.tensorId).toBe("W");
    expect(e.region.exact).toBe(true);
    for (const b of e.region.boxes) expect(b[0].hi).toBeLessThanOrEqual(2);
  });
});

describe("concat and gather", () => {
  it("concat combines nothing: its operands sit side by side", () => {
    const p = compileDSL("A = Tensor(2, 3)\nB = Tensor(4, 3)\nC = concat([A, B], axis=0)\n");
    // Not "unknown" and not a bound: genuinely empty, which says a kernel can
    // write the two pieces independently.
    expect(entangledAt(p.resolved, "A", fromBox(box([0, 2], [0, 3])))).toEqual([]);
  });

  it("gather pairs each index with the row it names", () => {
    const graph = G({ D: [6, 3], I: [4] }, [
      ["n", "take", ["D", "I"], ["Y"], { axis: 0, indexValues: [5, 0, 2, 2] }],
    ]);
    graph.tensors.I.dtype = "i32";
    checkEntanglement(graph);
  });

  it("gather names the positions that select a block of rows", () => {
    const p = compileDSL(
      "D = Tensor(6, 3)\nI = Tensor(4, dtype=int32)\n" +
        "Y = take(D, I, axis=0, index_values=[5, 0, 2, 2])\n"
    );
    // Rows 2..3 are named by positions 2 and 3 only.
    const [e] = entangledAt(p.resolved, "D", fromBox(box([2, 4], [0, 3])));
    expect(e.tensorId).toBe("I");
    expect(e.region.boxes).toEqual([box([2, 4])]);
  });
});

describe("operations without the hook fall back, and say so", () => {
  it("normalize composes forward and backward, marked inexact", () => {
    const p = compileDSL("X = Tensor(2, 4)\nW = Parameter(4)\nY = layer_norm(X, W)\n");
    const [entangled] = entangledAt(p.resolved, "X", fromBox(box([0, 1], [0, 2])));
    expect(entangled.tensorId).toBe("W");
    expect(entangled.region.exact).toBe(false);
    expect(entangled.region.reasons).toContain("composed from forward and backward");
  });

  it("the fallback is still a superset of the truth", () => {
    // normalize has no coaccess hook, so this reaches the composed fallback;
    // the reason on the result says so. Weight to bias is the pairing where the
    // fallback is not the whole operand: weight element j is combined only with
    // bias element j, through the outputs that read both. Every bias element
    // the oracle pairs with the selected weights must be in the result.
    const g = resolveGraph(
      G({ X: [2, 3, 4], W: [4], B: [4] }, [
        ["n", "normalize", ["X", "W", "B"], ["Y"], { kind: "layer_norm", axes: [2], hasWeight: true, hasBias: true }],
      ])
    );
    const deps = oracleDeps("normalize");
    const ctx = {
      inShapes: shapesOf(g, g.topo[0].inputs),
      outShapes: shapesOf(g, g.topo[0].outputs),
      attrs: g.topo[0].attrs,
    };
    const sel = fromBox(box([1, 3]));
    const entangled = entangledWith(g, "W", sel).find((e) => e.tensorId === "B")!;
    expect(entangled.region.exact).toBe(false);
    expect(entangled.region.reasons).toContain("composed from forward and backward");
    const got = regionToFlatSet(entangled.region, ctx.inShapes[2]);
    expect(got.size).toBeLessThan(ctx.inShapes[2][0]);
    const outShape = ctx.outShapes[0];
    const n = outShape.reduce((a, b) => a * b, 1);
    let paired = 0;
    for (let f = 0; f < n; f++) {
      const idx = [
        Math.floor(f / (outShape[1] * outShape[2])),
        Math.floor(f / outShape[2]) % outShape[1],
        f % outShape[2],
      ];
      const [, weights, biases] = deps(0, idx, ctx);
      if (!weights.some((w) => w[0] >= 1 && w[0] < 3)) continue;
      for (const b of biases) {
        paired++;
        expect(got.has(b[0]), `bias ${b} missing from the bound`).toBe(true);
      }
    }
    expect(paired).toBeGreaterThan(0);
  });
});

/* Restricted to one task's outputs: exact where the operation says the meet is
   the set (`coaccessSeparable`), a superset everywhere. */
function checkWithin(graph: ReturnType<typeof G>, expectExact: boolean, trials = 24) {
  const g = resolveGraph(graph);
  const node = g.topo.find((n) => n.id === "n")!;
  const shapes = shapesOf(g, node.inputs);
  const outShape = g.tensors[node.outputs[0]].resolved!;
  const r = rng(7);
  const randomBox = (shape: number[]) => fromBox(shape.map((e) => {
    const lo = randInt(r, 0, e);
    return { lo, hi: randInt(r, lo + 1, e + 1) };
  }));
  let exactSeen = 0;
  for (let k = 0; k < trials; k++)
    for (let fromSlot = 0; fromSlot < node.inputs.length; fromSlot++)
      for (let otherSlot = 0; otherSlot < node.inputs.length; otherSlot++) {
        if (otherSlot === fromSlot) continue;
        // Two boxes, so a pairing that mixes one box's meet with another's
        // outputs would show up.
        const block = { boxes: [...randomBox(shapes[fromSlot]).boxes, ...randomBox(shapes[fromSlot]).boxes], exact: true, reasons: [] };
        const outputs = randomBox(outShape);
        const truth = truthEntangled(g, "n", fromSlot, otherSlot, block, outputs);
        const got = coaccessWithin(g, "n", fromSlot, block, otherSlot, outputs);
        const set = got ? regionToFlatSet(got, shapes[otherSlot]) : new Set<number>();
        for (const f of truth) expect(set.has(f), `missing ${f}`).toBe(true);
        if (!got || got.exact) { expect(set).toEqual(truth); exactSeen++; }
      }
  if (expectExact) expect(exactSeen).toBe(trials * node.inputs.length * (node.inputs.length - 1));
}

describe("entanglement within one task's outputs matches brute force", () => {
  it("pairs each box of a block on its own", () => {
    const g = resolveGraph(G({ A: [2, 2], B: [2, 2] }, [["n", "matmul", ["A", "B"], ["C"]]]));
    // A[0,0] meets B[0,0] within C[0,0]; A[1,1] reaches no output there.
    const block = { boxes: [box([0, 1], [0, 1]), box([1, 2], [1, 2])], exact: true, reasons: [] };
    const got = coaccessWithin(g, "n", 0, block, 1, fromBox(box([0, 1], [0, 1])))!;
    expect(got).toMatchObject({ boxes: [box([0, 1], [0, 1])], exact: true });
  });

  it("matmul, exactly", () =>
    checkWithin(G({ A: [5, 6], B: [6, 4] }, [["n", "matmul", ["A", "B"], ["C"]]]), true));
  it("attention scores, exactly", () =>
    checkWithin(G({ Q: [2, 3, 4], K: [2, 5, 4] }, [["n", "einsum", ["Q", "K"], ["S"], { equation: "bqd,bkd->bqk" }]]), true));
  it("a convolution, never a subset, and a bound wherever it is looser", () =>
    checkWithin(G({ X: [1, 2, 6, 6], W: [3, 2, 3, 3] }, [["n", "conv", ["X", "W"], ["Y"],
      { stride: [1, 1], pads: [[1, 1], [1, 1]], dilation: [1, 1], groups: 1 }]]), false, 8));
  it("a broadcast elementwise, exactly", () =>
    checkWithin(G({ X: [4, 5], Y: [1, 5] }, [["n", "elementwise", ["X", "Y"], ["Z"], { fn: "add" }]]), true));
});
