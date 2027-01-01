/**
 * Steps of a task: the reduction divided along its reduced axes.
 *
 * Three kinds of check. Fixtures with figures worked by hand. Identities
 * against the plan as it was before steps existed: a task's steps together
 * read what the task reads, their terms cost what the contraction costs, and a
 * plan that declares nothing has one step per task. And a brute-force oracle:
 * the terms inside a step's box, followed pointwise to the plan's frontier,
 * read exactly what the step reports. The oracle takes the step's box as
 * given; that the boxes are the right ones rests on the identities and on the
 * step-order test, and a region past an enumeration limit is checked as a
 * marked superset in a test of its own.
 */

import { describe, expect, it } from "vitest";
import { compileDSL } from "../../../src/parse/compiler";
import { nodeById, shapesOf } from "../../../src/core/graph";
import { flopsOver } from "../../../src/core/metrics";
import { box, count, fromBox, canonicalize, unionOf, type Region } from "../../../src/core/region";
import { points, computeOracle, flatIndex } from "../../corpus/oracle";
import { oracleTerms } from "../../corpus/op-oracles";
import { tilePlan, taskDemand, type TilePlan, type TaskRef, type StepSpec } from "../../../src/core/plan/plan";
import { supplyOf } from "../../corpus/queries";
import { DEFAULT_PLAN_LIMITS } from "../../../src/core/plan/limits";
import { PlanError } from "../../../src/core/plan/tile-family";
import {
  budgetVerdict,
  computedInTask,
  computedInTasks,
  familyPayload,
  heldUncounted,
  payloadOf,
  checkStepDeclaration,
  checkSteps,
  stagingOf,
  stepOf,
  stepPayload,
  stepsOf,
  taskLargestStep,
  taskSteps,
  type Staged,
  type TaskSteps,
} from "../../../src/core/plan/steps";

const graphOf = (src: string) => compileDSL(src).resolved;

const GEMM = `M = 256
N = 256
K = 512
A = Tensor(M, K, dtype=float16)
B = Tensor(K, N, dtype=float16)
C = matmul(A, B)
`;

const staged = (plan: TilePlan, task: TaskRef): TaskSteps => {
  const steps = taskSteps(plan, task);
  if (!("staging" in steps)) throw new Error(`unstaged: ${steps.reason}`);
  return steps;
};

const code = (fn: () => unknown) => {
  try {
    fn();
  } catch (e) {
    return (e as PlanError).code;
  }
  return null;
};

const elements = (r: Region) => new Set([...points(r)].map((p) => p.join()));

describe("the GEMM fixture", () => {
  const plan = tilePlan(graphOf(GEMM), { C: [64, 64] }, { C: { chunk: { k: 32 } } });
  const task = { tensorId: "C", coord: [1, 0] };
  const steps = staged(plan, task);

  it("has sixteen steps and a 16 KiB float32 accumulator", () => {
    expect(steps.staging.steps).toBe(16);
    expect(steps.staging.reduced).toEqual([{ axis: 1, label: "k", extent: 512, chunk: 32, count: 16 }]);
    expect(steps.accumulator).toEqual({ dtype: "f32", elements: 4096, bytes: { value: 16384, status: "exact", reasons: [] } });
    expect(steps.epilogue).toEqual([]);
  });

  it("reads 4 KiB of each operand per step", () => {
    const step = stepOf(plan, steps, 3);
    expect(step.coord).toEqual([3]);
    expect(step.reads.map((r) => [r.tensorId, r.slot, r.region.boxes])).toEqual([
      ["A", 0, [box([64, 128], [96, 128])]],
      ["B", 1, [box([96, 128], [0, 64])]],
    ]);
    expect(step.needs).toEqual([]);
    const payload = stepPayload(plan, step);
    expect(payload.tensors.map((t) => [t.tensorId, t.bytes.value])).toEqual([["A", 4096], ["B", 4096]]);
    expect(payload.bytes).toMatchObject({ value: 8192, status: "exact" });
    expect(step.flops).toMatchObject({ value: 2 * 64 * 64 * 32, status: "exact" });
  });

  it("gives the last chunk of an axis the chunk does not divide what is left", () => {
    const ragged = tilePlan(graphOf(GEMM), { C: [64, 64] }, { C: { chunk: { k: 200 } } });
    const s = staged(ragged, task);
    expect(s.staging.steps).toBe(3);
    expect(stepOf(ragged, s, 2).box[1]).toEqual({ lo: 400, hi: 512 });
  });
});

describe("step arithmetic outside the safe integer range", () => {
  const graph = graphOf('A = Tensor(100000001)\nB = Tensor(100000003)\nY = einsum("i,j->", A, B)');
  const task = { tensorId: "Y", coord: [] };

  it("rejects a step count above the safe integer range", () => {
    const plan = tilePlan(graph, { Y: [] }, { Y: { chunk: { i: 1, j: 1 } } });
    expect(code(() => checkSteps(plan))).toBe("PLAN_STEPS");
    expect(() => taskSteps(plan, task)).toThrow(/step count.*safe integer range/);

    const largerChunks = tilePlan(graph, { Y: [] }, { Y: { chunk: { i: 2, j: 1 } } });
    const steps = staged(largerChunks, task);
    expect(steps.staging.steps).toBe(5000000250000003);
    expect(stepOf(largerChunks, steps, steps.staging.steps - 1).coord).toEqual([50000000, 100000002]);
    expect(checkStepDeclaration(largerChunks, "Y", plan.steps.get("Y")!)).toMatchObject({ code: "PLAN_STEPS" });
    expect(checkStepDeclaration(largerChunks, "Y", null)).toBeNull();
  });

  it("reports the same unknown FLOPs for a whole reduction and its single step", () => {
    const plan = tilePlan(graph, { Y: [] });
    const total = flopsOver(graph, taskDemand(plan, task).tensors).flops;
    expect(total).toMatchObject({ status: "unknown", value: null });
    expect(stepOf(plan, staged(plan, task), 0).flops).toEqual(total);
  });

  it("reports an accumulator larger than the safe byte range as unknown", () => {
    const wide = graphOf('A = Tensor(2251799813685249, 1, dtype=float16)\nB = Tensor(1, 1, dtype=float16)\nY = matmul(A, B)');
    const plan = tilePlan(wide, { Y: [2251799813685249, 1] });
    const steps = staged(plan, { tensorId: "Y", coord: [0, 0] });
    expect(steps.accumulator.bytes).toMatchObject({ status: "unknown", value: null });
    expect(familyPayload(plan, "Y")).toMatchObject({ accumulatorBytes: steps.accumulator.bytes });
  });
});

/** The identities every staged task must satisfy against the unstaged plan. */
function checkAgainstTask(plan: TilePlan, task: TaskRef) {
  const steps = staged(plan, task);
  const supply = supplyOf(plan, task);
  const all = [...stepsOf(plan, steps)];
  expect(all.length).toBe(steps.staging.steps);

  // Together, the steps and the epilogue read what the task reads.
  const stepReads = new Map<string, Region[]>();
  for (const read of [...all.flatMap((s) => s.reads), ...steps.epilogue])
    stepReads.set(read.tensorId, [...(stepReads.get(read.tensorId) ?? []), read.region]);
  const taskReads = new Map<string, Region[]>();
  for (const d of supply.demand)
    taskReads.set(d.tensorId, [...(taskReads.get(d.tensorId) ?? []), d.region]);
  expect([...stepReads.keys()].sort()).toEqual([...taskReads.keys()].sort());
  for (const [id, regions] of taskReads)
    expect(elements(unionOf(stepReads.get(id)!)), `reads of ${id}`).toEqual(elements(unionOf(regions)));

  // The steps' terms cost what the contraction costs over the tile, and the
  // rest of the task's work is counted once whichever step needs it.
  const contraction = new Map([[steps.staging.output, { region: fromBox(steps.outBox) }]]);
  const terms = all.reduce((n, s) => n + s.flops.value!, 0);
  expect(terms).toBe(flopsOver(plan.graph, contraction).flops.value);
  const rest = new Map([...supply.work].filter(([id]) => id !== steps.staging.output));
  expect(terms + flopsOver(plan.graph, rest).flops.value!).toBe(supply.flops.value);

  // What the steps need of each untiled tensor is what the task computes of it.
  const needs = new Map<string, Region[]>();
  for (const s of all)
    for (const n of s.needs) needs.set(n.tensorId, [...(needs.get(n.tensorId) ?? []), n.region]);
  for (const [id, regions] of needs)
    expect(elements(unionOf(regions)), `needs of ${id}`).toEqual(elements(supply.work.get(id)!.region));
  // Every tensor the task computes is the tile, the contraction's result, an
  // epilogue tensor, or something a step needs.
  const after = new Set([task.tensorId, steps.staging.output]);
  for (const id of steps.staging.epilogue) after.add(nodeById(plan.graph, id)!.outputs[0]);
  expect([...needs.keys()].sort()).toEqual([...supply.work.keys()].filter((id) => !after.has(id)).sort());
  // One row per operation, slot and tensor, as a task's demand has.
  for (const s of all) {
    const rows = s.reads.map((r) => `${r.node}/${r.slot}/${r.tensorId}`);
    expect(new Set(rows).size).toBe(rows.length);
  }
  return { steps, all, supply };
}

const SMALL = {
  permuted: `A = Tensor(6, 8, dtype=float16)
B = Tensor(8, 4, dtype=float16)
C = matmul(A, B)
Y = einsum("ij->ji", C)
`,
  permutedThenBias: `A = Tensor(6, 8, dtype=float16)
B = Tensor(8, 4, dtype=float16)
b = Parameter(6, dtype=float16)
C = matmul(A, B)
T = permute_dims(C, [1, 0])
S = add(T, b)
Y = relu(S)
`,
  sliced: `A = Tensor(6, 8, dtype=float16)
B = Tensor(8, 5, dtype=float16)
C = matmul(A, B)
Y = C[1:5, 2:]
`,
  stretched: `A = Tensor(1, 8, dtype=float16)
B = Tensor(8, 4, dtype=float16)
C = matmul(A, B)
Y = broadcast_to(C, [6, 4])
`,
  gemm: `A = Tensor(6, 8, dtype=float16)
B = Tensor(8, 4, dtype=float16)
C = matmul(A, B)
`,
  mlp: `X = Tensor(6, 4, dtype=float16)
W1 = Parameter(4, 8, dtype=float16)
W2 = Parameter(8, 6, dtype=float16)
H = matmul(X, W1)
Y = matmul(H, W2)
`,
  epilogue: `A = Tensor(6, 8, dtype=float16)
B = Tensor(8, 4, dtype=float16)
Bias = Parameter(4, dtype=float16)
C = matmul(A, B)
D = add(C, Bias)
E = relu(D)
Y = astype(E, float16)
`,
  prologue: `A = Tensor(6, 8, dtype=float16)
B = Tensor(4, 8, dtype=float16)
S = Parameter(8, dtype=float16)
Ap = relu(A)
Ar = multiply(Ap, S)
Bt = permute_dims(B, [1, 0])
C = matmul(Ar, Bt)
`,
  batched: `Q = Tensor(2, 3, 4, 5, dtype=float16)
Kt = Tensor(2, 3, 6, 5, dtype=float16)
Sc = einsum("bhqd,bhkd->bhqk", Q, Kt)
`,
  twoAxes: `A = Tensor(4, 3, 5, dtype=float16)
B = Tensor(3, 5, 6, dtype=float16)
C = einsum("ijk,jkl->il", A, B)
`,
  shared: `A = Tensor(6, 6, dtype=float16)
C = matmul(A, A)
`,
  sharedComputed: `X = Tensor(6, 6, dtype=float16)
H = relu(X)
C = matmul(H, H)
`,
  directAndBehind: `X = Tensor(6, 6, dtype=float16)
H = relu(X)
C = matmul(X, H)
`,
  diagonal: `A = Tensor(3, 3, 4, dtype=float16)
B = Tensor(4, 5, dtype=float16)
C = einsum("iik,kj->ij", A, B)
`,
  ragged: `A = Tensor(7, 9, dtype=float16)
B = Tensor(9, 5, dtype=float16)
C = matmul(A, B)
`,
};

describe("a plan that declares no steps", () => {
  for (const [name, src, tiles] of [
    ["gemm", SMALL.gemm, { C: [3, 2] }],
    ["mlp with H fused", SMALL.mlp, { Y: [3, 3] }],
    ["epilogue", SMALL.epilogue, { Y: [3, 2] }],
    ["prologue", SMALL.prologue, { C: [3, 2] }],
    ["one computed tensor in both slots", SMALL.sharedComputed, { C: [3, 2] }],
    ["a tensor read directly and behind a prologue", SMALL.directAndBehind, { C: [3, 2] }],
  ] as const)
    it(`${name}: one step per task, reading what the task reads`, () => {
      const plan = tilePlan(graphOf(src), tiles);
      const tensorId = Object.keys(tiles)[0];
      const { steps, all, supply } = checkAgainstTask(plan, { tensorId, coord: [1, 0] });
      expect(steps.staging.steps).toBe(1);
      expect(all.length).toBe(1);
      // The single step's reads are the task's own demand rows, less the epilogue's.
      const epilogue = new Set(steps.staging.epilogue);
      expect(all[0].reads).toEqual(supply.demand.filter((d) => !epilogue.has(d.node)).map(({ supplier: _s, ...d }) => d));
    });
});

describe("steps against the task they divide", () => {
  const cases: [string, string, Record<string, number[]>, Record<string, StepSpec>, TaskRef][] = [
    ["gemm", SMALL.gemm, { C: [3, 2] }, { C: { chunk: { k: 3 } } }, { tensorId: "C", coord: [1, 1] }],
    ["mlp with H fused", SMALL.mlp, { Y: [3, 3] }, { Y: { chunk: { k: 3 } } }, { tensorId: "Y", coord: [1, 0] }],
    ["mlp with H tiled", SMALL.mlp, { H: [3, 4], Y: [3, 3] }, { Y: { chunk: { k: 3 } }, H: { chunk: { k: 2 } } }, { tensorId: "Y", coord: [0, 1] }],
    ["epilogue", SMALL.epilogue, { Y: [3, 2] }, { Y: { chunk: { k: 5 } } }, { tensorId: "Y", coord: [1, 0] }],
    ["prologue and a view", SMALL.prologue, { C: [3, 2] }, { C: { chunk: { k: 3 } } }, { tensorId: "C", coord: [0, 1] }],
    ["batched", SMALL.batched, { Sc: [1, 2, 2, 3] }, { Sc: { chunk: { d: 2 } } }, { tensorId: "Sc", coord: [1, 0, 1, 1] }],
    ["two reduced axes", SMALL.twoAxes, { C: [2, 3] }, { C: { chunk: { j: 2, k: 2 } } }, { tensorId: "C", coord: [1, 1] }],
    ["two reduced axes, reordered", SMALL.twoAxes, { C: [2, 3] }, { C: { chunk: { j: 2, k: 2 }, order: ["k", "j"] } }, { tensorId: "C", coord: [0, 0] }],
    ["shared operand", SMALL.shared, { C: [3, 2] }, { C: { chunk: { k: 4 } } }, { tensorId: "C", coord: [1, 2] }],
    ["one computed tensor in both slots", SMALL.sharedComputed, { C: [3, 2] }, { C: { chunk: { k: 4 } } }, { tensorId: "C", coord: [1, 0] }],
    ["a tensor read directly and behind a prologue", SMALL.directAndBehind, { C: [3, 2] }, { C: { chunk: { k: 4 } } }, { tensorId: "C", coord: [0, 2] }],
    ["a diagonal operand", SMALL.diagonal, { C: [2, 2] }, { C: { chunk: { k: 3 } } }, { tensorId: "C", coord: [1, 2] }],
    ["ragged tiles and chunks, the last of each", SMALL.ragged, { C: [3, 2] }, { C: { chunk: { k: 4 } } }, { tensorId: "C", coord: [2, 2] }],
    ["epilogue, another task", SMALL.epilogue, { Y: [4, 3] }, { Y: { chunk: { k: 3 } } }, { tensorId: "Y", coord: [1, 1] }],
    ["a permuting equation after the contraction", SMALL.permuted, { Y: [3, 4] }, { Y: { chunk: { k: 3 } } }, { tensorId: "Y", coord: [1, 1] }],
    ["a permutation, then a bias and an activation", SMALL.permutedThenBias, { Y: [3, 4] }, { Y: { chunk: { k: 3 } } }, { tensorId: "Y", coord: [1, 0] }],
    ["a slice of the result", SMALL.sliced, { Y: [3, 2] }, { Y: { chunk: { k: 3 } } }, { tensorId: "Y", coord: [1, 1] }],
    ["a broadcast of the result", SMALL.stretched, { Y: [4, 3] }, { Y: { chunk: { k: 3 } } }, { tensorId: "Y", coord: [1, 1] }],
  ];

  for (const [name, src, tiles, specs, task] of cases)
    it(name, () => {
      const plan = tilePlan(graphOf(src), tiles, specs);
      checkSteps(plan);
      const { steps, all } = checkAgainstTask(plan, task);

      // Brute force: the terms in each step's box, followed pointwise to the
      // frontier, read exactly what the step reports.
      const g = plan.graph;
      const frontier = new Set(plan.frontier);
      const oracle = computeOracle(g, frontier);
      const node = nodeById(g, steps.staging.node)!;
      const terms = oracleTerms(node.op)!;
      const ctx = { inShapes: shapesOf(g, node.inputs), outShapes: shapesOf(g, node.outputs), attrs: node.attrs };
      const d = steps.staging.domain;
      const inBox = (index: number[], access: readonly number[], b: (typeof all)[0]["box"]) =>
        index.every((v, ax) => b[access[ax]].lo <= v && v < b[access[ax]].hi);

      for (const step of all) {
        const truth = new Map<string, Set<string>>();
        const add = (tensorId: string, key: string) => {
          if (!truth.has(tensorId)) truth.set(tensorId, new Set());
          truth.get(tensorId)!.add(key);
        };
        for (const out of points(fromBox(steps.outBox)))
          for (const term of terms(0, out, ctx)) {
            if (!term.every((index, slot) => inBox(index!, d.inputs[slot], step.box))) continue;
            term.forEach((index, slot) => {
              const tensorId = node.inputs[slot];
              if (frontier.has(tensorId)) return add(tensorId, index!.join());
              const shape = g.tensors[tensorId].resolved;
              for (const id of oracle.sets.get(tensorId)![flatIndex(index!, shape)]) {
                const owner = oracle.ownerOf(id);
                if (!frontier.has(owner.tensorId)) continue;
                const o = g.tensors[owner.tensorId].resolved;
                const idx: number[] = [];
                let f = owner.flat;
                for (let i = o.length - 1; i >= 0; i--) {
                  idx[i] = f % o[i];
                  f = Math.floor(f / o[i]);
                }
                add(owner.tensorId, idx.join());
              }
            });
          }
        const claimed = new Map<string, Region[]>();
        for (const read of step.reads)
          claimed.set(read.tensorId, [...(claimed.get(read.tensorId) ?? []), read.region]);
        expect([...claimed.keys()].sort(), `step ${step.index}`).toEqual([...truth.keys()].sort());
        for (const [id, regions] of claimed) {
          expect(regions.every((r) => r.exact)).toBe(true);
          expect(elements(unionOf(regions)), `step ${step.index} reads of ${id}`).toEqual(truth.get(id));
        }
        // The payload counts each element of a tensor once.
        for (const t of stepPayload(plan, step).tensors)
          expect(count(t.region)).toBe(truth.get(t.tensorId)!.size);
      }
    });
});

describe("step order", () => {
  const g = graphOf(SMALL.twoAxes);
  const coords = (order?: string[]) => {
    const plan = tilePlan(g, { C: [2, 3] }, { C: { chunk: { j: 2, k: 2 }, order } });
    const steps = staged(plan, { tensorId: "C", coord: [0, 0] });
    return [...stepsOf(plan, steps)].map((s) => [s.box[1], s.box[2]].map((I) => `${I.lo}:${I.hi}`).join(" "));
  };

  it("numbers steps with the last axis of the order fastest", () => {
    // j has extent 3 (chunks 0:2, 2:3) and k extent 5 (0:2, 2:4, 4:5).
    expect(coords()).toEqual(["0:2 0:2", "0:2 2:4", "0:2 4:5", "2:3 0:2", "2:3 2:4", "2:3 4:5"]);
    expect(coords(["k", "j"])).toEqual(["0:2 0:2", "2:3 0:2", "0:2 2:4", "2:3 2:4", "0:2 4:5", "2:3 4:5"]);
  });
});

describe("a diagonal past the enumeration limit", () => {
  it("is read as a marked superset, and its bytes as an upper bound", () => {
    const g = graphOf(`A = Tensor(300, 300, 4, dtype=float16)
B = Tensor(4, 2, dtype=float16)
C = einsum("iik,kj->ij", A, B)
`);
    const plan = tilePlan(g, { C: [300, 2] }, { C: { chunk: { k: 2 } } });
    const steps = staged(plan, { tensorId: "C", coord: [0, 0] });
    const step = stepOf(plan, steps, 1);
    const a = step.reads.find((r) => r.tensorId === "A")!;
    expect(a.region.exact).toBe(false);
    // Every diagonal element the step's terms read is inside the bound.
    const claimed = elements(a.region);
    for (let i = 0; i < 300; i++) for (const k of [2, 3]) expect(claimed.has(`${i},${i},${k}`)).toBe(true);
    expect(stepPayload(plan, step).bytes.status).toBe("upper");
    expect(step.flops.status).toBe("exact");
  });
});

describe("what a step of a fused contraction needs", () => {
  it("re-reads X's rows in every step, and a different block of W1", () => {
    const plan = tilePlan(graphOf(SMALL.mlp), { Y: [3, 3] }, { Y: { chunk: { k: 4 } } });
    const steps = staged(plan, { tensorId: "Y", coord: [1, 0] });
    const [first, second] = [...stepsOf(plan, steps)];
    const on = (s: typeof first, id: string) => canonicalize(unionOf(s.reads.filter((r) => r.tensorId === id).map((r) => r.region))).boxes;
    expect(on(first, "X")).toEqual([box([3, 6], [0, 4])]);
    expect(on(second, "X")).toEqual([box([3, 6], [0, 4])]);
    expect(on(first, "W1")).toEqual([box([0, 4], [0, 4])]);
    expect(on(second, "W1")).toEqual([box([0, 4], [4, 8])]);
    expect(on(first, "W2")).toEqual([box([0, 4], [0, 3])]);
    expect(first.needs).toEqual([{ tensorId: "H", region: fromBox(box([3, 6], [0, 4])) }]);
  });
});

describe("the epilogue", () => {
  const plan = tilePlan(graphOf(SMALL.epilogue), { Y: [3, 2] }, { Y: { chunk: { k: 4 } } });
  const steps = staged(plan, { tensorId: "Y", coord: [1, 1] });

  it("finds the contraction behind the cast, the activation and the bias", () => {
    const s = steps.staging as Staged;
    expect(s.output).toBe("C");
    expect(s.epilogue.map((id) => nodeById(plan.graph, id)!.outputs[0])).toEqual(["Y", "E", "D"]);
    expect(s.accumulator).toBe("f32");
    expect(steps.outBox).toEqual(box([3, 6], [2, 4]));
  });

  it("reads the bias once per task and in no step", () => {
    expect(steps.epilogue.map((r) => [r.tensorId, r.region.boxes])).toEqual([["Bias", [box([2, 4])]]]);
    for (const step of stepsOf(plan, steps))
      expect(step.reads.map((r) => r.tensorId)).toEqual(["A", "B"]);
  });
});

describe("the accumulator dtype", () => {
  it("follows an integer result and takes a declared dtype", () => {
    const ints = graphOf(`A = Tensor(4, 4, dtype=int32)
B = Tensor(4, 4, dtype=int32)
C = matmul(A, B)
`);
    expect((stagingOf(tilePlan(ints, { C: [2, 2] }), "C") as Staged).accumulator).toBe("i32");
    const plan = tilePlan(graphOf(SMALL.gemm), { C: [3, 2] }, { C: { accumulator: "f16" } });
    expect((stagingOf(plan, "C") as Staged).accumulator).toBe("f16");
    expect(staged(plan, { tensorId: "C", coord: [0, 0] }).accumulator.bytes.value).toBe(12);
  });

  it("must be a dtype, and the result's kind of number", () => {
    const g = graphOf(SMALL.gemm);
    const bad = (accumulator: string) =>
      code(() => checkSteps(tilePlan(g, { C: [3, 2] }, { C: { accumulator: accumulator as "f32" } })));
    expect(bad("float32")).toBe("PLAN_STEPS");
    expect(bad("bool")).toBe("PLAN_STEPS");
    expect(bad("i32")).toBe("PLAN_STEPS");
    expect(bad("f32")).toBeNull();
  });
});

describe("tensors without steps", () => {
  const scores = "the scores of causal attention";
  it("names what a task holds that no figure counts, also from an operation fused into it", () => {
    const { resolved } = compileDSL("X = Tensor(8, 4)\nW = Parameter(4, 4)\nA = scaled_dot_product_attention(X, X, X, is_causal=true)\nY = linear(A, W)\nZ = relu(Y)\n");
    const held = (plan: TilePlan, id: string) => heldUncounted(resolved, computedInTasks(plan, id));
    const fused = tilePlan(resolved, { Z: [2, 4] }), split = tilePlan(resolved, { A: [2, 4], Z: [2, 4] });
    expect(held(fused, "Z")).toBe(scores);
    expect(held(split, "A")).toBe(scores);
    expect(held(split, "Z")).toBe("");
    // The contraction's step needs the attention behind it.
    const steps = taskSteps(fused, { tensorId: "Z", coord: [0, 0] }) as TaskSteps;
    expect(heldUncounted(resolved, stepOf(fused, steps, 0).needs.map((need) => need.tensorId))).toBe(scores);
  });

  it("leaves out of one task what only the others hold", () => {
    const graph = graphOf("X = Tensor(8, 4)\nA = scaled_dot_product_attention(X, X, X, is_causal=true)\nZ = concat([A, X], axis=0)\n");
    const plan = tilePlan(graph, { Z: [8, 4] });
    const held = (row: number) => heldUncounted(graph, computedInTask(plan, { tensorId: "Z", coord: [row, 0] }));
    expect([held(0), held(1)]).toEqual([scores, ""]);
  });

  it("names the operation that is not a contraction", () => {
    const g = graphOf(`X = Tensor(4, 6, dtype=float16)
P = softmax(X, axis=-1)
`);
    const s = stagingOf(tilePlan(g, { P: [2, 3] }), "P");
    expect(s).toEqual({ staged: false, tensorId: "P", reason: "P is computed by softmax, which is not a contraction" });
    expect(taskSteps(tilePlan(g, { P: [2, 3] }), { tensorId: "P", coord: [0, 0] })).toEqual(s);
  });

  it("walks through a view of the result to the contraction, and takes one box of it", () => {
    const permuted = tilePlan(graphOf(SMALL.permuted), { Y: [3, 4] }, { Y: { chunk: { k: 4 } } });
    expect(stagingOf(permuted, "Y")).toMatchObject({ staged: true, output: "C", epilogue: [expect.any(String)], steps: 2 });
    // Tile (1, 1) of Y is rows 4:6 of C's columns 3:4, transposed.
    expect(staged(permuted, { tensorId: "Y", coord: [1, 1] })).toMatchObject({
      outBox: [{ lo: 4, hi: 6 }, { lo: 3, hi: 4 }],
      accumulator: { elements: 2 },
    });
    const sliced = tilePlan(graphOf(SMALL.sliced), { Y: [3, 2] });
    expect(staged(sliced, { tensorId: "Y", coord: [1, 1] }).outBox).toEqual([{ lo: 4, hi: 5 }, { lo: 4, hi: 5 }]);
    // Every row of the broadcast is the one row of C: each task's accumulator is its columns of it.
    const stretched = tilePlan(graphOf(SMALL.stretched), { Y: [4, 3] });
    expect(staged(stretched, { tensorId: "Y", coord: [1, 0] })).toMatchObject({ outBox: [{ lo: 0, hi: 1 }, { lo: 0, hi: 3 }], accumulator: { elements: 3 } });
  });

  it("stops at movement that does not read one box per box, and at an equation that only multiplies", () => {
    const base = "A = Tensor(4, 6, dtype=float16)\nB = Tensor(6, 4, dtype=float16)\nC = matmul(A, B)\n";
    const reasonOf = (line: string, tile: number[]) => {
      const s = stagingOf(tilePlan(graphOf(base + line), { Y: tile }), "Y");
      return s.staged ? "staged" : s.reason;
    };
    expect(reasonOf("Y = C[::2, :]\n", [1, 2])).toBe("Y is computed by slice, which is not a contraction");
    expect(reasonOf("Y = reshape(C, [2, 8])\n", [1, 4])).toBe("Y is computed by reshape, which is not a contraction");
    expect(reasonOf('Y = einsum("ii->i", C)\n', [2])).toBe("Y is computed by einsum, which reduces no axis");
    expect(reasonOf('v = Tensor(3, dtype=float16)\nY = einsum("ij,k->ijk", C, v)\n', [2, 2, 3])).toBe("Y is computed by einsum, which reduces no axis");
  });

  it("names two computed operands meeting, and an epilogue with nothing behind it", () => {
    const two = graphOf(`A = Tensor(4, 4, dtype=float16)
B = Tensor(4, 4, dtype=float16)
C = matmul(A, B)
D = matmul(B, A)
Y = add(C, D)
`);
    expect(stagingOf(tilePlan(two, { Y: [2, 2] }), "Y")).toMatchObject({ staged: false, reason: "add combines C and D, each computed in the task" });
    // With C and D tiled, Y's own tasks only add.
    expect(stagingOf(tilePlan(two, { C: [2, 2], D: [2, 2], Y: [2, 2] }), "Y")).toMatchObject({ staged: false, reason: "no contraction is fused into the tasks of Y" });
    // With D tiled, C is the contraction and D is read by the epilogue.
    const one = tilePlan(two, { D: [2, 2], Y: [2, 2] });
    expect(stagingOf(one, "Y")).toMatchObject({ staged: true, output: "C" });
    expect(staged(one, { tensorId: "Y", coord: [0, 1] }).epilogue.map((r) => r.tensorId)).toEqual(["D"]);
  });
});

describe("step declarations the graph does not support", () => {
  const g = graphOf(SMALL.gemm);
  const bad = (spec: StepSpec) => code(() => checkSteps(tilePlan(g, { C: [3, 2] }, { C: spec })));

  it("are refused with PLAN_STEPS", () => {
    expect(bad({ chunk: { z: 2 } })).toBe("PLAN_STEPS");
    expect(bad({ chunk: { m: 2 } })).toBe("PLAN_STEPS");
    expect(bad({ chunk: { k: 0 } })).toBe("PLAN_STEPS");
    expect(bad({ chunk: { k: 9 } })).toBe("PLAN_STEPS");
    expect(bad({ chunk: { k: 2.5 } })).toBe("PLAN_STEPS");
    expect(bad({ order: [] })).toBe("PLAN_STEPS");
    expect(bad({ order: ["k", "k"] })).toBe("PLAN_STEPS");
    expect(bad({ chunk: { k: 8 }, order: ["k"] })).toBeNull();
  });

  it("are refused on a tensor that is not tiled or has no contraction", () => {
    expect(code(() => tilePlan(g, {}, { C: { chunk: { k: 2 } } }))).toBe("PLAN_UNPLANNED");
    const soft = graphOf(`X = Tensor(4, 6, dtype=float16)
P = softmax(X, axis=-1)
`);
    expect(code(() => checkSteps(tilePlan(soft, { P: [2, 3] }, { P: { chunk: { k: 2 } } })))).toBe("PLAN_STEPS");
    // A declaration that declares nothing is not one.
    expect(code(() => checkSteps(tilePlan(soft, { P: [2, 3] }, { P: { chunk: {}, order: [] } })))).toBeNull();
    const plan = tilePlan(g, { C: [3, 2] });
    expect(() => taskSteps(plan, { tensorId: "C", coord: [0, 0] }, taskDemand(plan, { tensorId: "C", coord: [1, 0] }))).toThrow(/another task/);
    expect(code(() => stepOf(tilePlan(g, { C: [3, 2] }), staged(tilePlan(g, { C: [3, 2] }), { tensorId: "C", coord: [0, 0] }), 1))).toBe("PLAN_STEPS");
  });
});

describe("a family's largest step", () => {
  /** The largest payload over every task and every step, and the largest
   * accumulator, with no shortcut. */
  const brute = (plan: TilePlan, tensorId: string) => {
    let stepBytes = 0;
    let accumulatorBytes = 0;
    const family = plan.families.get(tensorId)!;
    for (const coord of points(fromBox(family.grid.map((n) => ({ lo: 0, hi: n }))))) {
      const task = { tensorId, coord };
      const steps = taskSteps(plan, task);
      if (!("staging" in steps)) {
        stepBytes = Math.max(stepBytes, payloadOf(plan, taskDemand(plan, task).crossings).bytes.value!);
        continue;
      }
      accumulatorBytes = Math.max(accumulatorBytes, steps.accumulator.bytes.value!);
      for (const step of stepsOf(plan, steps)) stepBytes = Math.max(stepBytes, stepPayload(plan, step).bytes.value!);
    }
    return { stepBytes, accumulatorBytes };
  };

  const cases: [string, string, Record<string, number[]>, Record<string, StepSpec>, string][] = [
    ["operands read directly, ragged", SMALL.ragged, { C: [3, 2] }, { C: { chunk: { k: 4 } } }, "C"],
    ["a fused contraction", SMALL.mlp, { Y: [3, 3] }, { Y: { chunk: { k: 3 } } }, "Y"],
    ["one computed tensor in both slots", SMALL.sharedComputed, { C: [3, 2] }, { C: { chunk: { k: 4 } } }, "C"],
    ["a diagonal operand", SMALL.diagonal, { C: [2, 2] }, { C: { chunk: { k: 3 } } }, "C"],
    ["an epilogue", SMALL.epilogue, { Y: [4, 3] }, { Y: { chunk: { k: 3 } } }, "Y"],
    ["a slice of the result", SMALL.sliced, { Y: [3, 2] }, { Y: { chunk: { k: 3 } } }, "Y"],
    ["a broadcast of the result", SMALL.stretched, { Y: [4, 3] }, { Y: { chunk: { k: 3 } } }, "Y"],
    ["a permuted result", SMALL.permuted, { Y: [3, 4] }, { Y: { chunk: { k: 3 } } }, "Y"],
  ];
  for (const [name, src, tiles, specs, tensorId] of cases)
    it(`${name}: is the largest over every task and step`, () => {
      const plan = tilePlan(graphOf(src), tiles, specs);
      const payload = familyPayload(plan, tensorId);
      expect(payload.status).toBe("measured");
      if (payload.status !== "measured") return;
      const truth = brute(plan, tensorId);
      expect(payload.stepBytes).toMatchObject({ value: truth.stepBytes, status: "exact" });
      expect(payload.accumulatorBytes).toMatchObject({ value: truth.accumulatorBytes, status: "exact" });
      expect(payload.stepsPerTask).toBe((stagingOf(plan, tensorId) as Staged).steps);
    });

  it("is the largest whole demand for a tensor without steps", () => {
    const g = graphOf(`X = Tensor(4, 6, dtype=float16)\nP = softmax(X, axis=-1)\n`);
    const plan = tilePlan(g, { P: [2, 3] });
    expect(familyPayload(plan, "P")).toMatchObject({ status: "measured", staged: false, stepsPerTask: 1, accumulatorBytes: null });
    expect(familyPayload(plan, "P")).toMatchObject({ stepBytes: { value: brute(plan, "P").stepBytes } });
  });

  it("measures an empty unstaged family as zero and rejects unplanned tensors", () => {
    const plan = tilePlan(graphOf("X = Tensor(4, 6)\nY = X[0:0, :]\n"), { Y: [2, 3] });
    expect(plan.families.get("Y")!.count).toBe(0);
    expect(familyPayload(plan, "Y")).toEqual({
      status: "measured", staged: false, stepsPerTask: 1,
      stepBytes: { value: 0, status: "exact", reasons: [] }, accumulatorBytes: null,
    });
    expect(code(() => familyPayload(plan, "X"))).toBe("PLAN_UNPLANNED");
  });

  it("measures an empty staged family as zero", () => {
    const graph = graphOf("X = Tensor(4, 6)\nA = X[0:0, :]\nB = Tensor(6, 3)\nY = matmul(A, B)\n");
    const plan = tilePlan(graph, { Y: [2, 2] }, { Y: { chunk: { k: 2 } } });
    expect(plan.families.get("Y")!.count).toBe(0);
    expect(familyPayload(plan, "Y")).toEqual({
      status: "measured", staged: true, stepsPerTask: 3,
      stepBytes: { value: 0, status: "exact", reasons: [] },
      accumulatorBytes: { value: 0, status: "exact", reasons: [] },
    });
  });

  it("still measures a scalar family's one task", () => {
    const plan = tilePlan(graphOf("X = Tensor()\nY = relu(X)\n"), { Y: [] });
    expect(plan.families.get("Y")!.count).toBe(1);
    expect(familyPayload(plan, "Y")).toMatchObject({
      status: "measured", staged: false, stepBytes: { value: 4, status: "exact" },
    });
  });

  it("declines with the count where position matters and there is too much to measure, and never samples", () => {
    const plan = tilePlan(graphOf(SMALL.mlp), { Y: [1, 1] }, { Y: { chunk: { k: 1 } } });
    expect(familyPayload(plan, "Y", { limits: { ...DEFAULT_PLAN_LIMITS, payloadEvaluations: 16 } })).toEqual({ status: "unmeasured", staged: true, stepsPerTask: 8, reason: "36 tasks of 8 steps to measure" });
    // Operands read directly cost one step whatever the family's size.
    const direct = tilePlan(graphOf(SMALL.ragged), { C: [1, 1] }, { C: { chunk: { k: 1 } } });
    expect(familyPayload(direct, "C", { limits: { ...DEFAULT_PLAN_LIMITS, payloadEvaluations: 1 } }).status).toBe("measured");
  });
});

describe("a payload against the budget", () => {
  it("says within or over only when the figure can establish it", () => {
    const exact = (value: number) => ({ value, status: "exact" });
    expect(budgetVerdict(exact(100), undefined)).toBeNull();
    expect(budgetVerdict(exact(100), 100)).toBe("within");
    expect(budgetVerdict(exact(101), 100)).toBe("over");
    // An upper bound under the limit proves within; over the limit it proves nothing.
    expect(budgetVerdict({ value: 90, status: "upper" }, 100)).toBe("within");
    expect(budgetVerdict({ value: 120, status: "upper" }, 100)).toBe("unknown");
    expect(budgetVerdict({ value: 120, status: "lower" }, 100)).toBe("over");
    expect(budgetVerdict({ value: 90, status: "lower" }, 100)).toBe("unknown");
    expect(budgetVerdict({ value: 90, status: "approximate" }, 100)).toBe("unknown");
    expect(budgetVerdict({ value: null, status: "unknown" }, 100)).toBe("unknown");
  });
});

describe("a task's largest step", () => {
  /** The first step with the largest payload and whether every step reads
   * the same, over every step with no shortcut. */
  const brute = (plan: TilePlan, steps: TaskSteps) => {
    let best = { index: 0, value: -1 };
    let smallest = Infinity;
    for (const step of stepsOf(plan, steps)) {
      const value = stepPayload(plan, step).bytes.value!;
      if (value > best.value) best = { index: step.index, value };
      smallest = Math.min(smallest, value);
    }
    return { status: "measured", index: best.index, bytes: { value: best.value, status: "exact" }, uniform: smallest === best.value };
  };

  const cases: [string, string, Record<string, number[]>, Record<string, StepSpec>, string][] = [
    ["operands read directly, a tail", SMALL.ragged, { C: [3, 2] }, { C: { chunk: { k: 4 } } }, "C"],
    ["operands read directly, no tail", SMALL.gemm, { C: [3, 2] }, { C: { chunk: { k: 2 } } }, "C"],
    ["two reduced axes with tails", SMALL.twoAxes, { C: [2, 3] }, { C: { chunk: { j: 2, k: 2 } } }, "C"],
    ["a fused contraction", SMALL.mlp, { Y: [3, 3] }, { Y: { chunk: { k: 3 } } }, "Y"],
    ["one tensor in both slots", SMALL.shared, { C: [4, 2] }, { C: { chunk: { k: 4 } } }, "C"],
    ["a diagonal operand", SMALL.diagonal, { C: [2, 2] }, { C: { chunk: { k: 3 } } }, "C"],
    ["a prologue", SMALL.prologue, { C: [4, 3] }, { C: { chunk: { k: 3 } } }, "C"],
  ];
  for (const [name, src, tiles, specs, tensorId] of cases)
    it(`${name}: matches every step measured, in every task`, () => {
      const plan = tilePlan(graphOf(src), tiles, specs);
      for (const coord of points(fromBox(plan.families.get(tensorId)!.grid.map((n) => ({ lo: 0, hi: n }))))) {
        const steps = staged(plan, { tensorId, coord });
        expect(taskLargestStep(plan, steps)).toMatchObject(brute(plan, steps));
      }
    });

  it("tells a tail apart from steps that all read the same", () => {
    const ragged = tilePlan(graphOf(SMALL.ragged), { C: [7, 5] }, { C: { chunk: { k: 4 } } });
    expect(taskLargestStep(ragged, staged(ragged, { tensorId: "C", coord: [0, 0] }))).toMatchObject({ index: 0, uniform: false });
    const even = tilePlan(graphOf(SMALL.gemm), { C: [6, 4] }, { C: { chunk: { k: 2 } } });
    expect(taskLargestStep(even, staged(even, { tensorId: "C", coord: [0, 0] }))).toMatchObject({ index: 0, uniform: true });
  });

  it("takes an empty reduced axis in one empty step", () => {
    const graph = graphOf("X = Tensor(4, 6)\nY = Tensor(6, 4)\nS = X[:, 2:2]\nT = Y[2:2, :]\nC = matmul(S, T)\n");
    const plan = tilePlan(graph, { C: [2, 2], S: [2, 1], T: [1, 2] });
    const steps = staged(plan, { tensorId: "C", coord: [0, 0] });
    expect(steps.staging.steps).toBe(1);
    expect(stepOf(plan, steps, 0).box.every((i) => Number.isInteger(i.lo) && Number.isInteger(i.hi))).toBe(true);
    expect(taskLargestStep(plan, steps)).toMatchObject({ status: "measured", index: 0, bytes: { value: 0, status: "exact" }, uniform: true });
    expect(familyPayload(plan, "C")).toMatchObject({ status: "measured", stepsPerTask: 1, stepBytes: { value: 0, status: "exact" } });
  });

  it("declines with the count where position matters and there are too many steps, and never samples", () => {
    const plan = tilePlan(graphOf(SMALL.mlp), { Y: [1, 1] }, { Y: { chunk: { k: 1 } } });
    const steps = staged(plan, { tensorId: "Y", coord: [0, 0] });
    expect(taskLargestStep(plan, steps, { limits: { ...DEFAULT_PLAN_LIMITS, taskStepEvaluations: 7 } })).toEqual({ status: "unmeasured", reason: "8 steps to measure" });
    expect(taskLargestStep(plan, steps, { limits: { ...DEFAULT_PLAN_LIMITS, taskStepEvaluations: 8 } }).status).toBe("measured");
    // Operands read directly cost two steps whatever the task's count.
    const direct = tilePlan(graphOf(SMALL.ragged), { C: [1, 1] }, { C: { chunk: { k: 1 } } });
    const directSteps = staged(direct, { tensorId: "C", coord: [0, 0] });
    expect(taskLargestStep(direct, directSteps, { limits: { ...DEFAULT_PLAN_LIMITS, taskStepEvaluations: 1 } })).toMatchObject({ status: "measured", uniform: true });
  });
});
