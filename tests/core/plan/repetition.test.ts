import { describe, expect, it } from "vitest";
import { taskDemand, tilePlan } from "../../../src/core/plan/plan";
import { planReport } from "../../../src/core/plan/interfaces";
import { addedRepetition } from "../../../src/core/plan/repetition";
import { count, fromBox, intersect } from "../../../src/core/region";
import { compileDSL } from "../../../src/parse/compiler";

const plan = (dsl: string, tiles: Record<string, number[]>) => {
  const plan = tilePlan(compileDSL(dsl).resolved, tiles);
  return { plan, work: planReport(plan).total! };
};
const inputs = `A = Tensor(m=128, k=64)
B = Tensor(k=64, n=128)
`;
const left = `${inputs}W = Tensor(n=128, p=128)
H = matmul(A, B)
Y = matmul(H, W)
`;
const right = `${inputs}W = Tensor(p=128, m=128)
H = matmul(A, B)
Y = matmul(W, H)
`;

/** The plan of Y in one task, which repeats nothing. */
const wholeOf = (dsl: string) => {
  const { tensors } = compileDSL(dsl).resolved;
  return plan(dsl, { Y: tensors.Y.resolved });
};
const example = (dsl: string, tiles: Record<string, number[]>) => addedRepetition(plan(dsl, tiles), wholeOf(dsl));

describe("an example of repeated computation", () => {
  it("finds the axis that repeats work, whichever operand the fused tensor is", () => {
    expect(example(left, { Y: [64, 64] })).toMatchObject({ axis: 1, second: { coord: [0, 1] }, tensorId: "H" });
    expect(example(right, { Y: [64, 64] })).toMatchObject({ axis: 0, second: { coord: [1, 0] }, tensorId: "H" });
  });

  it("looks past tiled tensors that repeat nothing", () => {
    const chained = `${inputs}W = Tensor(n=128, p=128)
P = relu(A)
H = matmul(P, B)
Y = matmul(H, W)
`;
    expect(example(chained, { P: [64, 64], Y: [64, 64] })).toMatchObject({ tensorId: "H" });
  });

  it("names a slice both tasks compute, in a plan that does recompute", () => {
    const p = plan(right, { Y: [64, 64] });
    const { first, second, tensorId, box } = addedRepetition(p, wholeOf(right))!;
    for (const task of [first, second])
      expect(count(intersect(taskDemand(p.plan, task).tensors.get(tensorId)!.region, fromBox(box)))).toBe(count(fromBox(box)));
    expect(p.work.recomputed.value).toBeGreaterThan(0);
  });

  it("is null where nothing repeats, and never names a view", () => {
    expect(example(left, { Y: [64, 128] })).toBeNull();
    expect(example(left, { H: [64, 64], Y: [64, 64] })).toBeNull();
    const view = `A = Tensor(m=64, k=64)
W = Tensor(k=64, n=64)
T = permute_dims(A, [1, 0])
Y = matmul(T, W)
`;
    expect(example(view, { Y: [32, 32] })).toBeNull();
  });
});

describe("an example of what one plan repeats and another does not", () => {
  // Y's branch does far more work than Z's, so size alone would pick it.
  const branches = `${left}C = Tensor(16, 16)
D = Tensor(16, 16)
V = Tensor(16, 16)
G = matmul(C, D)
Z = matmul(G, V)
`;

  it("leaves out a branch both plans repeat alike", () => {
    const before = plan(branches, { Y: [64, 64], Z: [8, 16] });
    const after = plan(branches, { Y: [64, 64], Z: [8, 8] });
    expect(addedRepetition(after, before)).toMatchObject({ tensorId: "G", first: { tensorId: "Z" }, axis: 1 });
    expect(addedRepetition(before, after)).toBeNull();
    expect(addedRepetition(after, after)).toBeNull();
  });

  it("accepts a repetition the change made worse", () => {
    const before = plan(left, { Y: [64, 64] });
    const after = plan(left, { Y: [64, 32] });
    expect(addedRepetition(after, before)).toMatchObject({ tensorId: "H", axis: 1 });
    expect(addedRepetition(before, after)).toBeNull();
  });

  it("finds one when an intermediate stops being tiled", () => {
    const before = plan(left, { H: [64, 64], Y: [64, 64] });
    expect(addedRepetition(plan(left, { Y: [64, 64] }), before)).toMatchObject({ tensorId: "H" });
  });

  it("measures a region-dependent intermediate as each task computes it", () => {
    const dsl = `X = Tensor(4, 6)
P = softmax(X, axis=1)
W = Tensor(6, 8)
Y = matmul(P, W)
`;
    const before = plan(dsl, { Y: [4, 8] });
    const after = plan(dsl, { Y: [4, 4] });
    expect(before.work.recomputedByTensor.get("Y")?.get("P"))
      .toMatchObject({ value: 0, status: "exact" });
    expect(after.work.recomputedByTensor.get("Y")?.get("P"))
      .toMatchObject({ value: 192, status: "exact" });
    expect(addedRepetition(after, before)).toMatchObject({ tensorId: "P" });
  });

  it("gives none when a tensor's repetition moves to another family", () => {
    const shared = `${inputs}W = Tensor(n=128, p=128)
H = matmul(A, B)
Y = matmul(H, W)
Z = relu(H)
`;
    const before = plan(shared, { Y: [64, 64], Z: [128, 128] });
    const after = plan(shared, { Y: [64, 128], Z: [128, 128] });
    expect(addedRepetition(after, before)).toBeNull();
  });

  it("stays prompt when the shared slices are fragmented", () => {
    // Four fused tensors, each read as 240 separate rows: just under the box
    // limit, past which a region is coarsened and no longer exact.
    const strided = `A = Tensor(480, 64)
B = Tensor(64, 256)
${[0, 1, 2, 3].map((i) => `H${i} = matmul(A, B)
S${i} = H${i}[::2]
W${i} = Tensor(256, 256)
Y${i} = matmul(S${i}, W${i})
`).join("")}`;
    const make = (n: number) => plan(strided, Object.fromEntries([0, 1, 2, 3].map((i) => [`Y${i}`, [240, n]])));
    const [before, after] = [make(64), make(32)];
    const region = taskDemand(after.plan, { tensorId: "Y0", coord: [0, 0] }).tensors.get("H0")!.region;
    expect(region).toMatchObject({ exact: true });
    expect(region.boxes).toHaveLength(240);
    const start = performance.now();
    expect(addedRepetition(after, before)).toMatchObject({ tensorId: "H0" });
    // About 45 ms here; the bound is generous for slower machines.
    expect(performance.now() - start).toBeLessThan(1000);
  });
});
