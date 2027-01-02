import { describe, expect, it } from "vitest";
import { ExecutionError, executeQuery } from "../../src/core/executor";
import { box, count, fromBox, full } from "../../src/core/region";
import { compileDSL } from "../../src/parse/compiler";
import { coneMetrics, downstreamCone, entangledAt, upstreamCone } from "../corpus/queries";

const gemm = () =>
  compileDSL(`A = Tensor(4, 6, dtype=float16)
B = Tensor(6, 5, dtype=float16)
C = matmul(A, B)
`);

describe("checked queries", () => {
  it("defaults to an upstream query", () => {
    const program = gemm();
    const result = executeQuery(program.resolved, {
      tensorId: "C",
      region: fromBox(box([1, 3], [2, 4])),
    });

    expect(result.direction).toBe("backward");
    expect(result.forward).toBeNull();
    expect(result.backward?.tensors.get("A")?.region.boxes).toEqual([
      box([1, 3], [0, 6]),
    ]);
    expect(result.backward?.tensors.get("B")?.region.boxes).toEqual([
      box([0, 6], [2, 4]),
    ]);
  });

  it("can execute both directions in one checked query", () => {
    const program = gemm();
    const result = executeQuery(program.resolved, {
      tensorId: "A",
      region: fromBox(box([1, 2], [0, 6])),
      direction: "both",
    });

    expect(result.backward?.tensors.has("A")).toBe(true);
    expect(result.forward?.tensors.get("C")?.region.boxes).toEqual([
      box([1, 2], [0, 5]),
    ]);
  });

  it("answers upstream, downstream, and metrics for one region", () => {
    const { resolved } = gemm();
    const region = fromBox(box([0, 1], [0, 1]));

    expect(upstreamCone(resolved, "C", region).direction).toBe("backward");
    expect(downstreamCone(resolved, "C", region).direction).toBe("forward");
    const m = coneMetrics(resolved, "C", region);
    expect(m.flops.value).toBe(12);
    expect(m.inputBytes.value).toBe(24);
    expect(m.outputBytes.value).toBe(2);
    // An exact cone over modelled operations: every figure is a count, so none
    // of them carries a qualifier.
    expect([m.flops.status, m.inputBytes.status, m.outputBytes.status]).toEqual([
      "exact", "exact", "exact",
    ]);
  });

  it("counts the shared prefix work required by a partial scan selection", () => {
    const { resolved } = compileDSL(`X = Tensor(128, dtype=float32)
Y = cumulative_sum(X, axis=0)
`);
    const region = {
      boxes: [box([3, 4]), box([127, 128])],
      exact: true,
      reasons: [],
    };

    expect(coneMetrics(resolved, "Y", region).flops.value!).toBe(128);
  });

  it("charges overlapping output boxes once without constructing a partition", () => {
    const { resolved } = compileDSL(`A = Tensor(512, 512, dtype=float16)
B = Tensor(512, 512, dtype=float16)
C = matmul(A, B)
`);
    const region = {
      boxes: Array.from({ length: 32 }, (_, i) => [
        box([i * 3, i * 3 + 2], [0, 512]),
        box([0, 512], [i * 3, i * 3 + 2]),
      ]).flat(),
      exact: true,
      reasons: [],
    };

    expect(coneMetrics(resolved, "C", region).flops.value!).toBe(count(region) * 2 * 512);
  });

  it("uses inferred cast dtypes for output and intermediate byte metrics", () => {
    const { resolved } = compileDSL(`X = Tensor(4, dtype=float32)
Y = astype(X, float8)
Z = astype(Y, float16)
`);
    const region = fromBox(box([0, 4]));

    const onY = coneMetrics(resolved, "Y", region);
    expect([onY.inputBytes.value, onY.intermediateBytes.value, onY.outputBytes.value])
      .toEqual([16, 0, 4]);
    const onZ = coneMetrics(resolved, "Z", region);
    expect([onZ.inputBytes.value, onZ.intermediateBytes.value, onZ.outputBytes.value])
      .toEqual([16, 4, 8]);
  });

  it("leaves views out of intermediate bytes, since they share their input's storage", () => {
    const tile = fromBox(box([0, 32], [0, 32]));
    const plain = compileDSL("A = Tensor(256, 512, dtype=float16)\nB = Tensor(512, 256, dtype=float16)\nC = matmul(A, B)\n");
    const transposed = compileDSL(
      "A = Tensor(256, 512, dtype=float16)\nW = Tensor(256, 512, dtype=float16)\nWt = permute_dims(W, [1, 0])\nC = matmul(A, Wt)\n"
    );
    const bytes = (m: ReturnType<typeof coneMetrics>) => [m.inputBytes.value, m.intermediateBytes.value, m.outputBytes.value];
    expect(bytes(coneMetrics(transposed.resolved, "C", tile))).toEqual(bytes(coneMetrics(plain.resolved, "C", tile)));
    // The view keeps its row, with the region the tile reads through it.
    expect(coneMetrics(transposed.resolved, "C", tile).tensors.map((row) => row.name)).toContain("Wt");

    // A broadcast bias counts the 32 values the tile reads, not its broadcast size.
    const bias = compileDSL("X = Tensor(64, 256, dtype=float16)\nb = Tensor(256, dtype=float16)\nbb = broadcast_to(b, [64, 256])\nY = add(X, bb)\n");
    expect(bytes(coneMetrics(bias.resolved, "Y", tile))).toEqual([2048 + 64, 0, 2048]);

    // A reshape that has to copy is computed storage, and counts.
    const copied = compileDSL("X = Tensor(4, 6, dtype=float16)\nT = permute_dims(X, [1, 0])\nR = reshape(T, [24])\nY = relu(R)\n");
    expect(coneMetrics(copied.resolved, "Y", fromBox(box([0, 24]))).intermediateBytes.value).toBe(48);
  });

  it("rejects unknown tensors with a stable error code", () => {
    const { resolved } = gemm();
    expect(() => upstreamCone(resolved, "Missing", fromBox(box([0, 1])))).toThrowError(
      expect.objectContaining<Partial<ExecutionError>>({ code: "EXEC_UNKNOWN_TENSOR" })
    );
  });

  it("validates the direction at the runtime boundary", () => {
    const program = gemm();
    expect(() =>
      executeQuery(program.resolved, {
        tensorId: "C",
        region: fromBox(box([0, 1], [0, 1])),
        direction: "sideways" as "backward",
      })
    ).toThrowError(expect.objectContaining<Partial<ExecutionError>>({ code: "EXEC_DIRECTION" }));
  });

  it("rejects region rank mismatches before propagation", () => {
    const { resolved } = gemm();
    expect(() => upstreamCone(resolved, "C", fromBox(box([0, 1])))).toThrowError(
      expect.objectContaining<Partial<ExecutionError>>({ code: "EXEC_REGION_RANK" })
    );
  });

  it("rejects non-integral, reversed, and out-of-bounds intervals", () => {
    const { resolved } = gemm();
    for (const region of [
      { boxes: [box([0.5, 1], [0, 1])], exact: true, reasons: [] },
      { boxes: [box([2, 1], [0, 1])], exact: true, reasons: [] },
      { boxes: [box([0, 5], [0, 1])], exact: true, reasons: [] },
    ]) {
      expect(() => upstreamCone(resolved, "C", region)).toThrowError(
        expect.objectContaining<Partial<ExecutionError>>({ code: "EXEC_REGION_BOUNDS" })
      );
    }
  });

  it("requires an explanation for an inexact selection", () => {
    const { resolved } = gemm();
    expect(() =>
      upstreamCone(resolved, "C", {
        boxes: [box([0, 1], [0, 1])],
        exact: false,
        reasons: [],
      })
    ).toThrowError(
      expect.objectContaining<Partial<ExecutionError>>({ code: "EXEC_REGION_PRECISION" })
    );
  });

  it("defensively copies and canonicalizes the selection", () => {
    const { resolved } = gemm();
    const region = {
      boxes: [
        [{ lo: 0, hi: 2 }, { lo: 0, hi: 1 }],
        [{ lo: 1, hi: 3 }, { lo: 0, hi: 1 }],
      ],
      exact: true,
      reasons: [] as string[],
    };
    const result = executeQuery(resolved, { tensorId: "C", region });

    region.boxes[0][0].lo = 99;
    expect(result.selection.region.boxes).toEqual([box([0, 3], [0, 1])]);
  });
});

describe("dependencies through empty intermediate tensors", () => {
  it("keeps singleton broadcasts into an empty output empty in both directions", () => {
    const { resolved } = compileDSL(`X = Tensor(3, 2)
E = X[0:0, :]
B = Tensor(1, 2)
S = Tensor()
Y = add(E, B, S)
Z = sum(Y, axis=0)
`);
    expect(resolved.tensors.Y.resolved).toEqual([0, 2]);
    const downstream = downstreamCone(resolved, "B", full([1, 2]));
    expect([...downstream.tensors.keys()]).toEqual(["B"]);
    expect([...upstreamCone(resolved, "Z", full([2])).tensors.keys()]).toEqual(["Z"]);
    expect(entangledAt(resolved, "B", full([1, 2]))).toEqual([]);
  });

  it.each([
    { shape: "Tensor(4)", equation: "ij,k->i", inputShape: [4], outputShape: [2] },
    { shape: "Tensor(4)", equation: "ij,k->", inputShape: [4], outputShape: [] },
    { shape: "Tensor()", equation: "ij,->i", inputShape: [], outputShape: [2] },
    { shape: "Tensor()", equation: "ij,->", inputShape: [], outputShape: [] },
  ])("reads no operands for zero terms in $equation", ({ shape, equation, inputShape, outputShape }) => {
    const { resolved } = compileDSL(`X = Tensor(2, 3)
E = X[:, 0:0]
B = ${shape}
Y = einsum("${equation}", E, B)
`);
    expect([...upstreamCone(resolved, "Y", full(outputShape)).tensors.keys()]).toEqual(["Y"]);
    expect([...downstreamCone(resolved, "B", full(inputShape)).tensors.keys()]).toEqual(["B"]);
    expect(entangledAt(resolved, "B", full(inputShape))).toEqual([]);
    expect(coneMetrics(resolved, "Y", full(outputShape)).inputBytes.value).toBe(0);
  });

  it("rejects edge padding that would need an element of an empty axis", () => {
    expect(() => compileDSL(`X = Tensor(3)
E = X[0:0]
Y = pad(E, [[1, 1]], mode=edge)
`)).toThrow("pad edge: cannot extend empty axis 0");
  });

  it("allows constant padding of an empty axis and an unextended empty edge axis", () => {
    const { resolved } = compileDSL(`X = Tensor(3)
E = X[0:0]
Y = pad(E, [[1, 1]], mode=constant)
Z = pad(E, [[0, 0]], mode=edge)
`);
    expect(resolved.tensors.Y.resolved).toEqual([2]);
    expect(resolved.tensors.Z.resolved).toEqual([0]);
    expect([...upstreamCone(resolved, "Y", full([2])).tensors.keys()]).toEqual(["Y"]);
  });
});

/**
 * Aggregate cost figures are measured over the cone's regions, so they inherit
 * any over-approximation in them. The per-tensor rows always said so; the
 * totals did not, which made them the one place a bound was printed as a count
 * - against the rule that an over-approximation is never presented as truth.
 */
describe("aggregate metrics carry their own exactness", () => {
  it("is exact, with no reasons, when every contributing region is", () => {
    const program = compileDSL("A = Tensor(8, 4)\nB = Tensor(4, 8)\nC = matmul(A, B)\n");
    const m = coneMetrics(program.resolved, "C", fromBox(box([0, 4], [0, 4])));
    expect(m.tensors.every((t) => t.exact)).toBe(true);
    expect(m.exact).toBe(true);
    expect(m.reasons).toEqual([]);
  });

  it("is inexact, and names why, when a contributing region was widened", () => {
    // A diagonal past the enumeration cap: the preimage becomes the whole
    // matrix rather than its diagonal, so every figure below is a bound.
    const program = compileDSL('M = Tensor(300, 300)\nd = einsum("ii->i", M)\n');
    const m = coneMetrics(program.resolved, "d", fromBox(box([0, 300])));
    expect(m.exact).toBe(false);
    expect(m.reasons).toContain("diagonal einsum");
    // Bounds, never understatements: the widened region can only add.
    const truth = 300 * 4; // 300 diagonal elements, fp32
    expect(m.inputBytes.value!).toBeGreaterThan(truth);
  });

  it("tracks the rows rather than being set independently", () => {
    const program = compileDSL('M = Tensor(300, 300)\nd = einsum("ii->i", M)\n');
    const m = coneMetrics(program.resolved, "d", fromBox(box([0, 300])));
    // The flag is derived, so it must agree with the rows it summarises, and
    // the reasons must be exactly those the inexact rows carry.
    expect(m.exact).toBe(m.tensors.every((t) => t.exact));
    expect(m.reasons).toEqual(
      [...new Set(m.tensors.filter((t) => !t.exact).flatMap((t) => t.reasons))].sort()
    );
  });
});
