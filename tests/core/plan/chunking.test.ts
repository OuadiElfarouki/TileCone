/**
 * The chunks that bring a tensor's steps within a byte limit, against brute force: every
 * power-of-two chunking of small programs, each measured over every task and every step. The
 * sweep must pick the same chunks at the same tile, since both follow one rule.
 */

import { describe, expect, it } from "vitest";
import { compileDSL } from "../../../src/parse/compiler";
import type { ResolvedGraph } from "../../../src/core/graph";
import { extentOptions, fitChunks, searchChunkings } from "../../../src/core/plan/chunking";
import { DEFAULT_PLAN_LIMITS } from "../../../src/core/plan/limits";
import { tilePlan, type StepSpec } from "../../../src/core/plan/plan";
import { familyPayload, stagingOf, stepPayload, stepsOf, taskSteps, type Staged } from "../../../src/core/plan/steps";
import { sweepPlans } from "../../../src/core/plan/sweep";
import { tiles as tilesOf } from "../../../src/core/plan/tile-family";
import { randInt, rng } from "../../corpus/harness";

const graphOf = (src: string) => compileDSL(src).resolved;

const GEMM = `A = Tensor(6, 8, dtype=float16)
B = Tensor(8, 4, dtype=float16)
C = matmul(A, B)
`;
const FUSED = `X = Tensor(6, 4, dtype=float16)
W1 = Parameter(4, 8, dtype=float16)
W2 = Parameter(8, 6, dtype=float16)
H = matmul(X, W1)
C = matmul(H, W2)
`;
const RAGGED = `A = Tensor(7, 9, dtype=float16)
B = Tensor(9, 5, dtype=float16)
C = matmul(A, B)
`;
const TWO_AXES = `A = Tensor(4, 3, 5, dtype=float16)
B = Tensor(3, 5, 6, dtype=float16)
C = einsum("ijk,jkl->il", A, B)
`;
const SHARED = `A = Tensor(6, 6, dtype=float16)
C = matmul(A, A)
`;
const EPILOGUE = `A = Tensor(6, 8, dtype=float16)
B = Tensor(8, 4, dtype=float16)
Bias = Parameter(4, dtype=float16)
D = matmul(A, B)
E = add(D, Bias)
C = relu(E)
`;
// A later step reads more: the second half of k reaches the fused S.
const LATER_STEP = `A1 = Tensor(2, 4, dtype=float16)
P = Tensor(2, 4, dtype=float16)
Q = Tensor(2, 4, dtype=float16)
B = Tensor(8, 2, dtype=float16)
S = add(P, Q)
Ac = concat([A1, S], axis=1)
C = matmul(Ac, B)
`;

function cartesian<T>(lists: T[][]): T[][] {
  return lists.reduce<T[][]>((acc, list) => acc.flatMap((head) => list.map((item) => [...head, item])), [[]]);
}

/** The largest step of a plan's C over every task and every step, with no shortcut. */
function largestStep(graph: ResolvedGraph, tile: number[], spec: StepSpec): number {
  const plan = tilePlan(graph, { C: tile }, { C: spec });
  let largest = 0;
  for (const coord of tilesOf(plan.families.get("C")!)) {
    const steps = taskSteps(plan, { tensorId: "C", coord });
    if (!("staging" in steps)) throw new Error("unstaged");
    for (const step of stepsOf(plan, steps)) largest = Math.max(largest, stepPayload(plan, step).bytes.value!);
  }
  return largest;
}

describe("the chunks that fit a byte limit", () => {
  const programs: [string, string][] = [
    ["operands read directly", GEMM],
    ["a tail", RAGGED],
    ["a fused contraction", FUSED],
    ["two reduced axes", TWO_AXES],
    ["one tensor in both slots", SHARED],
    ["an epilogue", EPILOGUE],
    ["a later step that reads more", LATER_STEP],
  ];
  for (const [name, src] of programs)
    it(`${name}: are the fewest steps brute force finds, at every limit where that changes`, () => {
      const graph = graphOf(src);
      const shape = graph.tensors.C.resolved;
      for (const tile of cartesian(shape.map((n) => [...new Set([1, Math.ceil(n / 2), n])]))) {
        const { reduced } = stagingOf(tilePlan(graph, { C: tile }), "C") as Staged;
        const all = cartesian(reduced.map((axis) => extentOptions(axis.extent))).map((chunks) => ({
          steps: chunks.reduce((n, chunk, i) => n * Math.ceil(reduced[i].extent / chunk), 1),
          bytes: largestStep(graph, tile, { chunk: Object.fromEntries(chunks.map((chunk, i) => [reduced[i].label, chunk])) }),
        }));
        // And at one byte, where every step is over and the largest is still the one reported.
        for (const limit of new Set([1, ...all.flatMap(({ bytes }) => [bytes, bytes - 1])])) {
          const where = `tile ${tile.join("x")} at ${limit} B`;
          const fit = fitChunks(tilePlan(graph, { C: tile }), "C", limit);
          const within = all.filter(({ bytes }) => bytes <= limit).sort((a, b) => a.steps - b.steps || a.bytes - b.bytes);
          if (!within.length) {
            // Reported with the largest step the finest chunking has, not the first that failed.
            const finest = all.reduce((a, b) => (b.steps > a.steps ? b : a)).bytes;
            expect(fit, where).toMatchObject({ status: "none", bytes: { value: finest, status: "exact" } });
            continue;
          }
          expect(fit, where).toMatchObject({ status: "fits", steps: within[0].steps, bytes: { value: within[0].bytes, status: "exact" } });
          // The declaration is the chunking those figures describe, and the panel can show them.
          const { spec } = fit as { spec: StepSpec };
          expect(largestStep(graph, tile, spec), where).toBe(within[0].bytes);
          expect(familyPayload(tilePlan(graph, { C: tile }, { C: spec }), "C"), where)
            .toMatchObject({ status: "measured", stepsPerTask: within[0].steps, stepBytes: { value: within[0].bytes } });
        }
      }
    });

  it("are the ones the sweep gives the same tile", () => {
    for (const [name, src] of programs) {
      const graph = graphOf(src);
      let compared = 0;
      for (const stepBytes of [16, 40, 64, 100]) {
        for (const row of sweepPlans(graph, { budget: { stepBytes }, tiled: [["C"]] }).rows) {
          const fit = fitChunks(tilePlan(graph, row.tiles), "C", stepBytes);
          expect(fit).toMatchObject({ status: "fits", steps: row.perTensor.C.stepsPerTask, bytes: { value: row.perTensor.C.stepBytes } });
          expect((fit as { spec: StepSpec }).spec.chunk).toEqual(row.steps.C?.chunk ?? {});
          compared++;
        }
      }
      expect(compared, name).toBeGreaterThan(3);
    }
  });

  it("replace the declared chunks and keep the loop order and accumulator", () => {
    const graph = graphOf(TWO_AXES);
    const plan = tilePlan(graph, { C: [4, 6] }, { C: { chunk: { j: 1 }, order: ["k", "j"], accumulator: "f16" } });
    const whole = largestStep(graph, [4, 6], {});
    expect(fitChunks(plan, "C", whole)).toEqual({
      status: "fits", steps: 1, bytes: { value: whole, status: "exact", reasons: [] }, fewerUntried: false,
      spec: { chunk: {}, order: ["k", "j"], accumulator: "f16" },
    });
  });
});

describe("a tensor no chunk brings within the limit", () => {
  it("is told apart from one with no reduction to chunk", () => {
    // One element of k reads six rows of A and four columns of B.
    expect(fitChunks(tilePlan(graphOf(GEMM), { C: [6, 4] }), "C", 19)).toMatchObject({ status: "none", bytes: { value: 20 } });
    expect(fitChunks(tilePlan(graphOf(GEMM), { C: [6, 4] }), "C", 20)).toMatchObject({ status: "fits", steps: 8 });
    const softmax = graphOf("X = Tensor(4, 6, dtype=float16)\nC = softmax(X, axis=-1)\n");
    expect(fitChunks(tilePlan(softmax, { C: [2, 3] }), "C", 1)).toBeNull();
  });

  it("is called that where any step is proven over, though another is only bounded", () => {
    // Columns 0 to 3 of J come through a reshape in more runs than a region keeps, so those steps
    // are bounded. Columns 4 to 7 come from S, and a step there reads all of P: 300 x 64 elements,
    // with a column of Q and a row of V.
    const graph = graphOf(`X = Tensor(1200, dtype=float16)
R = reshape(X, [300, 4])
P = Tensor(300, 64, dtype=float16)
Q = Tensor(64, 4, dtype=float16)
V = Tensor(8, 2, dtype=float16)
S = matmul(P, Q)
J = concat([R, S], axis=1)
C = matmul(J, V)
`);
    const plan = tilePlan(graph, { C: [300, 2] });
    expect(fitChunks(plan, "C", 600)).toMatchObject({ status: "none", bytes: { value: 2 * (300 * 64 + 64 + 2), status: "exact" } });
  });

  it("is not called that where a step's reads are only bounded", () => {
    // A diagonal past its enumeration limit: A's read is a marked superset.
    const graph = graphOf(`A = Tensor(300, 300, 4, dtype=float16)
B = Tensor(4, 2, dtype=float16)
C = einsum("iik,kj->ij", A, B)
`);
    const plan = tilePlan(graph, { C: [300, 2] });
    const bound = stepBound(graph, 1);
    expect(fitChunks(plan, "C", bound - 1)).toMatchObject({ status: "bounded", bytes: { value: bound, status: "upper" } });
    // A bound within the limit does prove that the chunk fits.
    expect(fitChunks(plan, "C", bound)).toMatchObject({ status: "fits", steps: 4, bytes: { value: bound, status: "upper" } });
  });

  function stepBound(graph: ResolvedGraph, chunk: number): number {
    const payload = familyPayload(tilePlan(graph, { C: [300, 2] }, { C: { chunk: { k: chunk } } }), "C");
    if (payload.status !== "measured") throw new Error(payload.reason);
    expect(payload.stepBytes.status).toBe("upper");
    return payload.stepBytes.value!;
  }
});

describe("the work the search may do", () => {
  it("ends at a chunking whose largest step the plan could not show", () => {
    // 36 tasks: one step each is 36 evaluations, two are 72.
    const plan = tilePlan(graphOf(FUSED), { C: [1, 1] });
    const limits = { ...DEFAULT_PLAN_LIMITS, payloadEvaluations: 71 };
    const half = largestStep(graphOf(FUSED), [1, 1], { chunk: { k: 4 } });
    expect(fitChunks(plan, "C", half)).toMatchObject({ status: "fits", steps: 2 });
    expect(fitChunks(plan, "C", half, { limits })).toEqual({ status: "unchecked", reason: "the next would take 36 tasks of 2 steps to measure" });
    expect(familyPayload(tilePlan(graphOf(FUSED), { C: [1, 1] }, { C: { chunk: { k: 4 } } }), "C", { limits }).status).toBe("unmeasured");
  });

  it("is bounded over all the chunkings of several axes", () => {
    // Every step reaching S reads all of P whatever the chunk. Only the last element of k
    // does, and k is the outer loop, so each chunking fails after most of its steps.
    const graph = graphOf(`A1 = Tensor(2, 3, 7, dtype=float16)
P = Tensor(2, 64, dtype=float16)
Q = Tensor(64, 3, 1, dtype=float16)
S = einsum("iq,qjk->ijk", P, Q)
Ac = concat([A1, S], axis=2)
B = Tensor(3, 8, 2, dtype=float16)
C = einsum("ijk,jkl->il", Ac, B)
`);
    const plan = tilePlan(graph, { C: [2, 2] }, { C: { order: ["k", "j"] } });
    expect(fitChunks(plan, "C", 100)).toMatchObject({ status: "none" });
    // 24 evaluations allow the finest chunking on its own, but not after the others.
    expect(fitChunks(plan, "C", 100, { limits: { ...DEFAULT_PLAN_LIMITS, payloadEvaluations: 24 } }))
      .toEqual({ status: "unchecked", reason: "the next would take 1 task of 24 steps to measure" });
    // At one byte each chunking is left at its first step, which leaves room to measure the finest.
    expect(fitChunks(plan, "C", 1, { limits: { ...DEFAULT_PLAN_LIMITS, payloadEvaluations: 24 } })).toMatchObject({ status: "none" });
  });

  it("covers every chunking of one axis, each of them failing at its last step", () => {
    // Chunks 1, 2, 4, 8 and 9 of nine take 9, 5, 3, 2 and 1 steps: 20 in all for the finest's 9.
    const graph = graphOf(`A1 = Tensor(2, 8, dtype=float16)
P = Tensor(2, 64, dtype=float16)
Q = Tensor(64, 1, dtype=float16)
S = matmul(P, Q)
Ac = concat([A1, S], axis=1)
B = Tensor(9, 2, dtype=float16)
C = matmul(Ac, B)
`);
    const limits = { ...DEFAULT_PLAN_LIMITS, payloadEvaluations: 9 };
    expect(fitChunks(tilePlan(graph, { C: [2, 2] }), "C", 100, { limits })).toMatchObject({ status: "none" });
  });

  const VAST = 'A = Tensor(100000001)\nB = Tensor(100000003)\nC = einsum("i,j->", A, B)';

  it("stops at a chunking of more steps than a plan can declare", () => {
    const graph = graphOf(VAST);
    expect(() => stagingOf(tilePlan(graph, { C: [] }, { C: { chunk: { i: 1, j: 1 } } }), "C")).toThrow("safe integer range");
    // 28 chunks of each axis, so with room for 784 chunkings the list ends at one element of each.
    const limits = { ...DEFAULT_PLAN_LIMITS, sweepChunkings: 784 };
    expect(fitChunks(tilePlan(graph, { C: [] }), "C", 8, { limits }))
      .toEqual({ status: "unchecked", reason: "the rest take more steps than a plan can declare" });
  });

  it("names the cap where that is what left chunkings out", () => {
    const plan = tilePlan(graphOf(VAST), { C: [] });
    expect(fitChunks(plan, "C", 99 * 1024)).toMatchObject({ status: "fits", steps: 74517632, bytes: { value: 98304 }, fewerUntried: true });
    // The list ends at chunks of 4096. Those of 512 fit and are not tried, and one element of
    // each axis, which is, takes more steps than can be measured.
    expect(familyPayload(tilePlan(graphOf(VAST), { C: [] }, { C: { chunk: { i: 512, j: 512 } } }), "C"))
      .toMatchObject({ status: "measured", stepBytes: { value: 4096 } });
    expect(fitChunks(plan, "C", 4096)).toEqual({ status: "unchecked", reason: "there are more of them than are tried" });
  });

  it("says that a chunking left out may take fewer steps, where one does", () => {
    const graph = graphOf(`A = Tensor(64, 1024, dtype=float16)
B = Tensor(64, 64, 64, dtype=float16)
C = einsum("bx,bcd->x", A, B)
`);
    const fit = fitChunks(tilePlan(graph, { C: [1024] }), "C", 10240);
    expect(fit).toMatchObject({ status: "fits", steps: 128, fewerUntried: true });
    const fewer = tilePlan(graph, { C: [1024] }, { C: { chunk: { b: 1 } } });
    expect(familyPayload(fewer, "C")).toMatchObject({ status: "measured", stepsPerTask: 64, stepBytes: { value: 10240 } });
    // Here every chunking left out takes at least the 64 steps of one element of b or c.
    const sum = tilePlan(graphOf('A = Tensor(64, 64, 1024, dtype=float16)\nC = einsum("bcd->", A)\n'), { C: [] });
    expect(fitChunks(sum, "C", 4 << 20)).toMatchObject({ status: "fits", steps: 2, fewerUntried: false });
    expect(fitChunks(sum, "C", (8 << 20) / 64)).toMatchObject({ status: "fits", steps: 64, fewerUntried: false });
    expect(fitChunks(sum, "C", (8 << 20) / 128)).toMatchObject({ status: "fits", steps: 128, fewerUntried: true });
  });

  it("says so exactly where a chunking of fewer steps was never measured", () => {
    const seen = { some: 0, none: 0 };
    for (let seed = 0; seed < 600; seed++) {
      const r = rng(7300 + seed);
      const reduced = Array.from({ length: randInt(r, 1, 4) }, (_, axis) => {
        const extent = randInt(r, 1, 200);
        return { axis, label: `x${axis}`, extent, chunk: extent, count: 1 };
      });
      const all = cartesian(reduced.map((axis) => extentOptions(axis.extent)));
      const stepsOf = (chunks: readonly number[]) => chunks.reduce((n, chunk, i) => n * Math.ceil(reduced[i].extent / chunk), 1);
      const weights = reduced.map(() => randInt(r, 1, 9));
      const bytesOf = (chunks: readonly number[]) => chunks.reduce((n, chunk, i) => n + weights[i] * chunk, 0);
      const limit = randInt(r, 1, bytesOf(reduced.map((axis) => axis.extent)) + 1);
      const measured = new Set<string>();
      const found = searchChunkings(reduced, randInt(r, 1, 60), (chunks) => {
        measured.add(chunks.join());
        return bytesOf(chunks) <= limit ? bytesOf(chunks) : "over";
      });
      if (found.status !== "fits") continue;
      const untried = all.some((chunks) => stepsOf(chunks) < found.steps && !measured.has(chunks.join()));
      expect(found.fewerUntried, `seed ${seed}`).toBe(untried);
      seen[untried ? "some" : "none"]++;
    }
    expect(Math.min(seen.some, seen.none)).toBeGreaterThan(30);
  });

  it("does not call a tensor beyond help when only a chunking left out of the search fits", () => {
    const graph = graphOf(`A = Tensor(1, 64, 64, dtype=float16)
B = Tensor(64, 64, 64, dtype=float16)
D = Tensor(64, 1, dtype=float16)
C = einsum("abc,bcd,de->ae", A, B, D)
`);
    // One element of b and c with two of d reads 10 bytes; the capped list leaves chunk 1 of b and c out.
    expect(fitChunks(tilePlan(graph, { C: [1, 1] }), "C", 10))
      .toEqual({ status: "unchecked", reason: "there are more of them than are tried" });
    expect(fitChunks(tilePlan(graph, { C: [1, 1] }), "C", 5)).toMatchObject({ status: "none" });
  });
});
