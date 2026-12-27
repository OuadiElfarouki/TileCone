import { describe, expect, it } from "vitest";
import type { Figure } from "../../src/core/metrics";
import { planReport } from "../../src/core/plan/interfaces";
import { tilePlan, type StepSpec } from "../../src/core/plan/plan";
import { familyPayload, payloadOf, stepsOf, taskSteps } from "../../src/core/plan/steps";
import { compileDSL } from "../../src/parse/compiler";
import attention from "../fixtures/pytorch/attention.tc?raw";
import biasedMlp from "../fixtures/pytorch/biased_mlp.tc?raw";

/**
 * What a plan of an exported program costs, against two references: the same plan of a program
 * written by hand with other operations, and figures derived here from the shapes. Agreement
 * between the two programs alone would not notice a fault in how the engine counts.
 *
 * Counts are in elements, all of them float32. A multiplication and its addition are 2 FLOPs, a
 * bias, a `relu` and a scale 1 per element, and a softmax 7 per element of a row and 1 per result.
 */
const F32 = 4;

/** One tiled tensor: its tile, and how its reduction is divided. */
type Tiling = Record<string, { tile: number[]; chunk: number }>;

/** Elements by tensor. */
type Elements = Record<string, number>;
type Expected = {
  flops: number;
  recomputed: number;
  largestTask: number;
  dependencies: number;
  written: number;
  /** Per tiled tensor, what its tasks read in total and what of that is distinct. */
  reads: Record<string, { summed: Elements; distinct: Elements }>;
  /** Per tiled tensor, its first task, which has the largest tile. */
  steps: Record<string, { reads: Elements[]; flops: number[]; accumulator: number; epilogue: Elements }>;
};

const total = (elements: Elements) => Object.values(elements).reduce((a, b) => a + b, 0);
const sum = (rows: Elements[]) => rows.reduce((a, row) => a + total(row), 0);

/** The figures of a plan, each required to be exact. `names` maps the program's names to those of the expectation. */
function measure(source: string, tiling: Tiling, names: Record<string, string>) {
  const { resolved, warnings } = compileDSL(source);
  expect(warnings).toEqual([]);
  const own = new Map(Object.entries(names).map(([program, common]) => [common, program]));
  const idOf = (common: string) =>
    Object.values(resolved.tensors).find((t) => t.name === (own.get(common) ?? common))!.id;
  const nameOf = (id: string) => names[resolved.tensors[id].name!] ?? resolved.tensors[id].name!;
  const exact = (figure: Figure) => {
    expect(figure.status).toBe("exact");
    return figure.value!;
  };
  const elements = (rows: readonly { tensorId: string; bytes: Figure }[]): Elements =>
    Object.fromEntries(rows.map((row) => [nameOf(row.tensorId), exact(row.bytes) / F32]));

  const tiles: Record<string, number[]> = {};
  const specs: Record<string, StepSpec> = {};
  for (const [name, { tile, chunk }] of Object.entries(tiling)) {
    const id = idOf(name);
    tiles[id] = tile;
    // Each contraction here sums over one axis, whose label depends on how it is written.
    const whole = taskSteps(tilePlan(resolved, { ...tiles }), { tensorId: id, coord: tile.map(() => 0) });
    if (!("staging" in whole)) throw new Error(whole.reason);
    expect(whole.staging.reduced).toHaveLength(1);
    specs[id] = { chunk: { [whole.staging.reduced[0].label]: chunk } };
  }
  const plan = tilePlan(resolved, tiles, specs);
  const report = planReport(plan);
  const work = report.total!;
  const figures: Expected = {
    flops: exact(work.flops),
    recomputed: exact(work.recomputed),
    largestTask: exact(work.largestTask),
    dependencies: exact(work.dependencies),
    written: exact(work.written) / F32,
    reads: {},
    steps: {},
  };
  for (const family of report.families) {
    if (family.status !== "evaluated") throw new Error(family.status);
    figures.reads[nameOf(family.tensorId)] = {
      summed: elements(family.boundary.map((b) => ({ tensorId: b.tensorId, bytes: b.summed }))),
      distinct: elements(family.boundary.map((b) => ({ tensorId: b.tensorId, bytes: b.distinct }))),
    };
    const task = taskSteps(plan, { tensorId: family.tensorId, coord: tiles[family.tensorId].map(() => 0) });
    if (!("staging" in task)) throw new Error(task.reason);
    const steps = [...stepsOf(plan, task)];
    figures.steps[nameOf(family.tensorId)] = {
      reads: steps.map((step) => elements(payloadOf(plan, step.reads).tensors)),
      flops: steps.map((step) => exact(step.flops)),
      accumulator: exact(task.accumulator.bytes) / F32,
      epilogue: elements(payloadOf(plan, task.epilogue).tensors),
    };
  }
  return { figures, plan, idOf, read: exact(work.read) / F32, readDistinct: exact(work.readDistinct) / F32, exact };
}

type Program = { source: string; names: Record<string, string> };

function check(program: Program, tiling: Tiling, expected: Expected) {
  const { figures, plan, idOf, read, readDistinct, exact } = measure(program.source, tiling, program.names);
  expect(figures).toEqual(expected);
  // The totals and the largest steps that the Plan panel shows follow from the rows above.
  expect(read).toBe(sum(Object.values(expected.reads).map((r) => r.summed)));
  // No two families of these plans read the same tensor.
  expect(readDistinct).toBe(sum(Object.values(expected.reads).map((r) => r.distinct)));
  for (const [name, { reads, accumulator }] of Object.entries(expected.steps)) {
    const payload = familyPayload(plan, idOf(name));
    if (payload.status !== "measured") throw new Error(payload.reason);
    expect(payload.stepsPerTask).toBe(reads.length);
    expect(exact(payload.stepBytes) / F32).toBe(Math.max(...reads.map(total)));
    expect(exact(payload.accumulatorBytes!) / F32).toBe(accumulator);
  }
}

/** X (3, 5), W1 (7, 5), B1 (7), W2 (2, 7), B2 (2). */
describe("an MLP with biases", () => {
  const programs: [string, Program][] = [
    ["exported", {
      source: biasedMlp,
      names: { x: "X", up_weight: "W1", up_bias: "B1", down_weight: "W2", down_bias: "B2", relu_1: "H", add_2: "Y" },
    }],
    ["written by hand", {
      source: `X = Tensor(3, 5, dtype=float32)
W1 = Parameter(7, 5, dtype=float32)
B1 = Parameter(7, dtype=float32)
W2 = Parameter(2, 7, dtype=float32)
B2 = Parameter(2, dtype=float32)
P = einsum("ri,hi->rh", X, W1)
A = add(P, B1)
H = relu(A)
R = einsum("rh,oh->ro", H, W2)
Y = add(R, B2)
`,
      names: {},
    }],
  ];
  // Work on one row of H (5 products, a bias and a relu, 7 times) and on one element of Y.
  const H_ROW = 7 * (2 * 5 + 1 + 1);
  const Y_ELEMENT = 2 * 7 + 1;

  // Tiles of Y are 2 rows or 1, by one column: 4 tasks with 6 rows among them.
  it.each(programs)("%s, in one task per tile of the result", (_, program) =>
    check(program, { Y: { tile: [2, 1], chunk: 3 } }, {
      flops: 6 * (H_ROW + Y_ELEMENT),
      recomputed: 3 * H_ROW, // Both columns of Y compute all 3 rows of H.
      largestTask: 2 * (H_ROW + Y_ELEMENT),
      dependencies: 0,
      written: 3 * 2,
      reads: {
        Y: {
          summed: { X: 6 * 5, W1: 4 * 35, B1: 4 * 7, W2: 4 * 7, B2: 4 * 1 },
          distinct: { X: 15, W1: 35, B1: 7, W2: 14, B2: 2 },
        },
      },
      steps: {
        // The 7 hidden columns in steps of 3, 3 and 1. X is read whole in every step, B2 in none.
        Y: {
          reads: [3, 3, 1].map((h) => ({ X: 2 * 5, W1: h * 5, B1: h, W2: h })),
          flops: [3, 3, 1].map((h) => 2 * 2 * h),
          accumulator: 2,
          epilogue: { B2: 1 },
        },
      },
    }));

  // H in 2x2 tasks of up to 2 rows by 4 columns. Nothing is computed twice.
  it.each(programs)("%s, with the hidden layer written", (_, program) =>
    check(program, { H: { tile: [2, 4], chunk: 2 }, Y: { tile: [2, 1], chunk: 3 } }, {
      flops: 3 * H_ROW + 3 * 2 * Y_ELEMENT,
      recomputed: 0,
      largestTask: 2 * 4 * (2 * 5 + 1 + 1),
      dependencies: 4 * 2, // Each task of Y reads both tiles of H in its rows.
      written: 3 * 7 + 3 * 2,
      reads: {
        H: { summed: { X: 2 * 15, W1: 2 * 35, B1: 2 * 7 }, distinct: { X: 15, W1: 35, B1: 7 } },
        Y: { summed: { H: 6 * 7, W2: 4 * 7, B2: 4 * 1 }, distinct: { H: 21, W2: 14, B2: 2 } },
      },
      steps: {
        H: {
          reads: [2, 2, 1].map((i) => ({ X: 2 * i, W1: 4 * i })),
          flops: [2, 2, 1].map((i) => 2 * 8 * i),
          accumulator: 8,
          epilogue: { B1: 4 },
        },
        Y: {
          reads: [3, 3, 1].map((h) => ({ H: 2 * h, W2: h })),
          flops: [3, 3, 1].map((h) => 2 * 2 * h),
          accumulator: 2,
          epilogue: { B2: 1 },
        },
      },
    }));
});

/** Two batches of two heads. In each, Q (3, 4), K (5, 4) and V (5, 6), and a scale of 0.5. */
describe("attention with a number as its scale", () => {
  const programs: [string, Program][] = [
    ["exported", { source: attention, names: { q: "Q", k: "K", v: "V", multiply_1: "S", matmul_2: "Y" } }],
    ["written by hand", {
      source: `Q = Tensor(2, 2, 3, 4, dtype=float32)
K = Tensor(2, 2, 5, 4, dtype=float32)
V = Tensor(2, 2, 5, 6, dtype=float32)
P = einsum("bhqd,bhkd->bhqk", Q, K)
S = multiply(0.5, P)
A = softmax(S, axis=-1)
Y = einsum("bhqk,bhkv->bhqv", A, V)
`,
      names: {},
    }],
  ];
  // Work on one query's row of 5 scores, of 5 weights, and on one element of Y.
  const SCORE_ROW = 5 * (2 * 4 + 1);
  const WEIGHT_ROW = 5 * (7 + 1);
  const Y_ELEMENT = 2 * 5;
  const HEADS = 4;

  // Tiles of Y are 2 queries or 1, by 3 of the 6 columns: 4 tasks per head with 6 queries among them.
  it.each(programs)("%s, in one task per tile of the result", (_, program) =>
    check(program, { Y: { tile: [1, 1, 2, 3], chunk: 2 } }, {
      flops: HEADS * 6 * (SCORE_ROW + WEIGHT_ROW + 3 * Y_ELEMENT),
      recomputed: HEADS * 3 * (SCORE_ROW + WEIGHT_ROW), // Both halves of Y's columns compute every row.
      largestTask: 2 * (SCORE_ROW + WEIGHT_ROW + 3 * Y_ELEMENT),
      dependencies: 0,
      written: HEADS * 3 * 6,
      reads: {
        Y: {
          summed: { Q: HEADS * 6 * 4, K: HEADS * 4 * 20, V: HEADS * 2 * 30 },
          distinct: { Q: HEADS * 12, K: HEADS * 20, V: HEADS * 30 },
        },
      },
      steps: {
        // The 5 keys in steps of 2, 2 and 1. A softmax needs its whole row, so only V is divided.
        Y: {
          reads: [2, 2, 1].map((k) => ({ Q: 2 * 4, K: 5 * 4, V: 3 * k })),
          flops: [2, 2, 1].map((k) => 2 * 6 * k),
          accumulator: 6,
          epilogue: {},
        },
      },
    }));

  // S in tiles of up to 2 queries by 3 keys. The softmax stays in the tasks of Y.
  it.each(programs)("%s, with the scaled scores written", (_, program) =>
    check(program, { S: { tile: [1, 1, 2, 3], chunk: 3 }, Y: { tile: [1, 1, 2, 3], chunk: 2 } }, {
      flops: HEADS * (3 * SCORE_ROW + 6 * (WEIGHT_ROW + 3 * Y_ELEMENT)),
      recomputed: HEADS * 3 * WEIGHT_ROW,
      largestTask: 2 * (WEIGHT_ROW + 3 * Y_ELEMENT),
      dependencies: HEADS * 4 * 2,
      written: HEADS * (3 * 5 + 3 * 6),
      reads: {
        S: { summed: { Q: HEADS * 2 * 12, K: HEADS * 2 * 20 }, distinct: { Q: HEADS * 12, K: HEADS * 20 } },
        Y: { summed: { S: HEADS * 6 * 5, V: HEADS * 2 * 30 }, distinct: { S: HEADS * 15, V: HEADS * 30 } },
      },
      steps: {
        // The scale is work on the finished sum, and as a number it is read from nowhere.
        S: {
          reads: [3, 1].map((d) => ({ Q: 2 * d, K: 3 * d })),
          flops: [3, 1].map((d) => 2 * 6 * d),
          accumulator: 6,
          epilogue: {},
        },
        Y: {
          reads: [2, 2, 1].map((k) => ({ S: 2 * 5, V: 3 * k })),
          flops: [2, 2, 1].map((k) => 2 * 6 * k),
          accumulator: 6,
          epilogue: {},
        },
      },
    }));
});
