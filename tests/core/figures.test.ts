/**
 * What a figure claims, and what it refuses to claim.
 *
 * Every number the cost panel prints is wrong in one of three ways or none, and
 * before this the panel had one word for all of them. A barrier contributes
 * zero FLOPs - the only honest answer for an operation nobody described - while
 * the mapped operations around it contribute upper bounds over widened regions.
 * Their sum was printed with `≤`, which says "no more than this" about a number
 * that is not an upper bound on anything.
 */

import { describe, expect, it } from "vitest";
import { compileDSL } from "../../src/parse/compiler";
import { computeMetrics, addFigures, differenceFigure, figure, maxFigures, ratioFigure, sumFigures } from "../../src/core/metrics";
import { formatFigure } from "../../src/view/format";
import { propagateBackward } from "../../src/core/propagate";
import { box, fromBox } from "../../src/core/region";
import { resolveGraph } from "../../src/core/graph";
import { parseGraphJSON } from "../../src/parse/json";

const metricsOf = (source: string, tensorId: string, region: ReturnType<typeof fromBox>) => {
  const { resolved } = compileDSL(source);
  return computeMetrics(resolved, propagateBackward(resolved, { tensorId, region }));
};

/** An exact chain: modelled operations, no widening anywhere. */
const EXACT = `X = Tensor(8, dtype=float32)
Y = relu(X)
Z = relu(Y)
`;

/** The same chain with one operation nobody described in the middle. */
const BARRIER = `X = Tensor(8, dtype=float32)
H = opaque(X, op="Resize", shapes=[[8]])
Z = relu(H)
`;

describe("the figure algebra", () => {
  it("keeps the weaker claim when figures are summed", () => {
    const exact = figure(10, "exact");
    const upper = figure(5, "upper", ["widened"]);
    expect(addFigures(exact, upper)).toMatchObject({ value: 15, status: "upper" });
    expect(addFigures(exact, exact)).toMatchObject({ value: 20, status: "exact" });
  });

  /* Not a looser bound: an unknown quantity added to a known one gives a sum
     nobody can place, so the total loses its number rather than keeping the
     half that happened to be measurable. */
  it("combines bound directions for sums and differences", () => {
    const exact = figure(10, "exact"), lower = figure(5, "lower"), upper = figure(3, "upper");
    expect(addFigures(lower, lower).status).toBe("lower");
    expect(addFigures(lower, upper).status).toBe("approximate");
    expect(addFigures(lower, figure(1, "approximate")).status).toBe("approximate");
    expect(differenceFigure(exact, upper).status).toBe("lower");
    expect(differenceFigure(exact, lower).status).toBe("upper");
    expect(differenceFigure(lower, upper).status).toBe("lower");
    expect(differenceFigure(upper, lower).status).toBe("upper");
    expect(differenceFigure(lower, lower).status).toBe("approximate");
    expect(differenceFigure(upper, upper).status).toBe("approximate");
    expect(differenceFigure(exact, figure(0, "unknown")).value).toBeNull();
    expect(ratioFigure(lower, figure(0, "exact")).status).toBe("approximate");
    expect(formatFigure(lower, String)).toBe("≥ 5");
  });

  it("loses the number entirely when an unknown is summed in", () => {
    const sum = addFigures(figure(10, "exact"), figure(0, "unknown", ["unknown work in Resize"]));
    expect(sum.value).toBeNull();
    expect(sum.status).toBe("unknown");
    expect(sum.reasons).toContain("unknown work in Resize");
  });

  it("sums an empty list to an exact zero", () => {
    expect(sumFigures([])).toMatchObject({ value: 0, status: "exact" });
  });

  /* A ratio has no direction even when both its parts do. Widening a region
     raises the numerator and the denominator at once, so the quotient can land
     either side of the truth - which is what `approximate` means, and what an
     inherited `upper` would have misstated. */
  it("makes a ratio of two bounds approximate rather than upper", () => {
    const ratio = ratioFigure(figure(10, "upper", ["a"]), figure(5, "upper", ["b"]));
    expect(ratio).toMatchObject({ value: 2, status: "approximate" });
    expect(ratio.reasons).toEqual(["a", "b"]);
  });

  it("has no ratio at all when its numerator is unknown", () => {
    const ratio = ratioFigure(figure(0, "unknown", ["unknown work in Resize"]), figure(5, "exact"));
    expect(ratio.value).toBeNull();
    expect(ratio.status).toBe("unknown");
  });

  it("stays exact when both sides are", () => {
    expect(ratioFigure(figure(10, "exact"), figure(4, "exact"))).toMatchObject({
      value: 2.5,
      status: "exact",
    });
  });
});

/* The largest task's work is a maximum over tasks, and a maximum keeps a
   direction only when every input bounds its own value the same way. */
describe("the maximum of figures", () => {
  it("is an exact zero for no figures", () => {
    expect(maxFigures([])).toEqual(figure(0, "exact"));
  });

  it("stays exact when every input is", () => {
    expect(maxFigures([figure(3, "exact"), figure(7, "exact"), figure(5, "exact")])).toEqual(figure(7, "exact"));
  });

  it("is an upper bound when the inputs are exact or upper", () => {
    expect(maxFigures([figure(9, "exact"), figure(4, "upper", ["widened"])])).toEqual(figure(9, "upper", ["widened"]));
  });

  it("is a lower bound when the inputs are exact or lower", () => {
    expect(maxFigures([figure(2, "lower", ["partial"]), figure(6, "exact")])).toEqual(figure(6, "lower", ["partial"]));
  });

  it("has no direction when upper and lower bounds mix, or any input is approximate", () => {
    expect(maxFigures([figure(2, "lower"), figure(6, "upper")])).toMatchObject({ value: 6, status: "approximate" });
    expect(maxFigures([figure(8, "exact"), figure(1, "approximate")])).toMatchObject({ value: 8, status: "approximate" });
    expect(maxFigures([figure(8, "upper"), figure(1, "approximate")])).toMatchObject({ value: 8, status: "approximate" });
  });

  it("loses the number when any input is unknown", () => {
    expect(maxFigures([figure(8, "exact", ["a"]), figure(0, "unknown", ["b"])])).toEqual(figure(0, "unknown", ["a", "b"]));
  });

  it("keeps every input's reasons once, in the order figure() gives them", () => {
    const max = maxFigures([figure(1, "upper", ["c", "a"]), figure(2, "upper", ["b", "a"])]);
    expect(max.reasons).toEqual(["a", "b", "c"]);
  });
});

describe("cost figures over a real cone", () => {
  it("marks the bytes of a region the caller bounded as upper, with the reason", () => {
    const { executor } = compileDSL("X = Tensor(8, dtype=float16)\nY = relu(X)\n");
    const metrics = executor.metrics("Y", {
      boxes: [box([0, 4])],
      exact: false,
      reasons: ["caller bound"],
    });
    expect(metrics.outputBytes).toMatchObject({ value: 8, status: "upper" });
    expect(metrics.inputBytes).toMatchObject({ value: 8, status: "upper" });
    expect(metrics.inputBytes.reasons).toContain("caller bound");
  });

  it("marks bytes held in a widened canonical dtype as an upper bound", () => {
    const resolved = resolveGraph(
      parseGraphJSON(
        JSON.stringify({
          nodes: [],
          tensors: {
            X: {
              id: "X",
              name: "X",
              shape: [8],
              dtype: "i32",
              dtypeWidening: {
                from: "uint16",
                note: "held as int32: two bytes per element becomes four",
              },
            },
          },
          params: {},
        })
      )
    );
    const m = computeMetrics(
      resolved,
      propagateBackward(resolved, { tensorId: "X", region: fromBox(box([0, 4])) })
    );

    expect(m.inputBytes).toMatchObject({ value: 16, status: "upper" });
    expect(m.inputBytes.reasons).toEqual([
      "held as int32: two bytes per element becomes four",
    ]);
    expect(m.tensors[0].exact).toBe(true);
    expect(m.tensors[0].byteFigure.status).toBe("upper");
  });

  it("calls every figure a count when nothing was widened", () => {
    const m = metricsOf(EXACT, "Z", fromBox(box([0, 4])));
    for (const f of [m.flops, m.inputBytes, m.intermediateBytes, m.outputBytes])
      expect(f.status).toBe("exact");
    expect(m.exact).toBe(true);
    expect(m.reasons).toEqual([]);
  });

  /* The failure this whole item exists to fix. Everything downstream of a
     barrier is still measurable in bytes - the shapes are known - so those
     figures stay bounds. Only the arithmetic is missing, and it is missing
     completely rather than approximately. */
  it("refuses a FLOP total across a barrier while keeping the byte bounds", () => {
    const m = metricsOf(BARRIER, "Z", fromBox(box([0, 4])));

    expect(m.flops.value).toBeNull();
    expect(m.flops.status).toBe("unknown");
    expect(m.flops.reasons).toEqual(["unknown work in Resize"]);

    // Bytes are still known: a barrier declares its shapes, which is what makes
    // it safe. They are bounds because the region through it was widened.
    expect(m.inputBytes.value).toBe(8 * 4);
    expect(m.inputBytes.status).toBe("upper");
    expect(m.outputBytes.value).toBe(4 * 4);
  });

  /* A figure is qualified by the regions it actually summed, not by whether
     anything anywhere in the readout was approximate. The old single flag put
     `≤` on figures that were counts. */
  it("does not let one widened bucket qualify a figure it never touched", () => {
    // The seed is the whole of Z, so the output row is exact; the cone reaches
    // X only through the barrier, so the input row is widened.
    const m = metricsOf(BARRIER, "Z", fromBox(box([0, 8])));
    expect(m.outputBytes.status).toBe("exact");
    expect(m.inputBytes.status).toBe("upper");
  });

  it("names the operation whose arithmetic is missing", () => {
    const m = metricsOf(
      `X = Tensor(8, dtype=float32)
H = opaque(X, op="Attention", domain="com.microsoft", shapes=[[8]])
Z = relu(H)
`,
      "Z",
      fromBox(box([0, 4]))
    );
    // The same words the card and the region's reasons use, so the figure can
    // be traced to the node responsible for it.
    expect(m.flops.reasons).toEqual(["unknown work in com.microsoft.Attention"]);
  });

  it("counts unknown nodes independently even when their labels are identical", () => {
    const m = metricsOf(
      `X = Tensor(8, dtype=float32)
A = opaque(X, op="Resize", shapes=[[8]], dtypes=[float32])
B = opaque(A, op="Resize", shapes=[[8]], dtypes=[float32])
Z = relu(B)
`,
      "Z",
      fromBox(box([0, 4]))
    );

    expect(m.unknownOperations).toBe(2);
    // Explanations remain deduplicated for readability; the count comes from
    // node identity rather than pretending reasons and operations are the same.
    expect(m.flops.reasons).toEqual(["unknown work in Resize"]);
  });

  it("still counts FLOPs for an exact cone that never reaches the barrier", () => {
    // H is produced by the barrier, but a cone rooted at H itself crosses no
    // operation on the way: nothing unknown was summed.
    const m = metricsOf(BARRIER, "X", fromBox(box([0, 8])));
    expect(m.flops.value).toBe(0);
    expect(m.flops.status).toBe("exact");
  });
});
