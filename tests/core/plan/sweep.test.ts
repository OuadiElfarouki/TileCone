/**
 * The sweep against brute force.
 *
 * `sweepPlans` measures each tiled tensor on its own and combines the options
 * nothing beats, on the claim that a plan's ranked figures separate by tensor.
 * The brute force here makes no such claim: it builds every plan - every set of
 * tiled tensors, every power-of-two tile extent of every one of them - evaluates
 * each whole with `planReport`, takes each step payload as the largest over
 * every task and every step, and only then discards the beaten plans. The two
 * must list the same plans with the same figures, tied plans included. It
 * also checks what the comparison is for: the plan with the smallest time
 * bound under given rates, over every plan within the budget, is a row.
 *
 * What the brute force shares with the sweep: the tile and chunk extents tried
 * (`extentOptions`) and the rule that a tile takes its largest chunk within
 * the budget. Its graphs have one reduced axis each and no views; the rule
 * between chunkings of several axes, the chunking cap, the limits and the sets
 * that are not exact have tests of their own below.
 */

import { describe, expect, it } from "vitest";
import { compileDSL } from "../../../src/parse/compiler";
import { type ResolvedGraph, graphOutputs } from "../../../src/core/graph";
import { planReport, taskSupplyOf, type Work } from "../../../src/core/plan/interfaces";
import { tilePlan, type StepSpec } from "../../../src/core/plan/plan";
import { tiles as tilesOf, PlanError } from "../../../src/core/plan/tile-family";
import { familyPayload, payloadOf, stagingOf, stepPayload, stepsOf, taskSteps } from "../../../src/core/plan/steps";
import { DEFAULT_PLAN_LIMITS, type PlanLimits } from "../../../src/core/plan/limits";
import { extentOptions } from "../../../src/core/plan/chunking";
import { sweepPlans, type Budget } from "../../../src/core/plan/sweep";
import { planTimeBound } from "../../../src/core/plan/time-bound";

const graphOf = (src: string) => compileDSL(src).resolved;

const MLP = `X = Tensor(4, 4, dtype=float16)
W1 = Parameter(4, 4, dtype=float16)
W2 = Parameter(4, 4, dtype=float16)
H = matmul(X, W1)
Y = matmul(H, W2)
`;
const GEMM = `A = Tensor(6, 8, dtype=float16)
B = Tensor(8, 4, dtype=float16)
C = matmul(A, B)
`;
const EPILOGUE = `A = Tensor(4, 4, dtype=float16)
B = Tensor(4, 2, dtype=float16)
Bias = Parameter(2, dtype=float16)
C = matmul(A, B)
D = add(C, Bias)
Y = relu(D)
`;
const SOFTMAX = `X = Tensor(4, 8, dtype=float16)
W = Parameter(8, 4, dtype=float16)
L = matmul(X, W)
P = softmax(L, axis=-1)
`;

// A task past the first and the middle reads more: the tiles over S read two
// tensors where the tiles over A read one.
const CONCAT_TASK = `A = Tensor(6, 4, dtype=float16)
B1 = Tensor(2, 4, dtype=float16)
B2 = Tensor(2, 4, dtype=float16)
S = add(B1, B2)
Y = concat([A, S], axis=0)
`;
// A later step reads more: the second half of k reaches the fused S.
const CONCAT_STEP = `A1 = Tensor(2, 4, dtype=float16)
P = Tensor(2, 4, dtype=float16)
Q = Tensor(2, 4, dtype=float16)
B = Tensor(8, 2, dtype=float16)
S = add(P, Q)
Ac = concat([A1, S], axis=1)
C = matmul(Ac, B)
`;
// Two plans tie on every figure: one tensor's payload is the plan's, so the
// other's smaller payload changes nothing.
const TIE = `X = Tensor(2, 3, dtype=float16)
W = Parameter(3, 4, dtype=float16)
H = relu(X)
Y = matmul(H, W)
`;

function cartesian<T>(lists: T[][]): T[][] {
  return lists.reduce<T[][]>((acc, list) => acc.flatMap((head) => list.map((item) => [...head, item])), [[]]);
}

const beats = (a: number[], b: number[]) => a.every((v, i) => v <= b[i]) && a.some((v, i) => v < b[i]);

type Brute = { tiles: Record<string, number[]>; steps: Record<string, StepSpec>; key: number[]; total: Work };

/** Every figure a plan is compared by, each from the plan's own report. */
const keyOf = (total: Work, stepBytes: number): number[] => [
  total.recomputed.value!,
  total.read.value! + total.written.value!,
  total.largestTask.value!,
  stepBytes,
  total.flops.value!,
  total.readDistinct.value! + total.written.value!,
];

/** Every plan within the budget, beaten or not. */
function withinBudget(graph: ResolvedGraph, budget: Budget): Brute[] {
  const outputs = graphOutputs(graph).map((t) => t.id);
  const intermediates = Object.values(graph.tensors).filter((t) => t.producer && !outputs.includes(t.id)).map((t) => t.id);
  const sets = cartesian(intermediates.map((id) => [[], [id]])).map((parts) => [...outputs, ...parts.flat()].sort());
  const plans: Brute[] = [];

  for (const set of sets)
    for (const combo of cartesian(set.map((id) => cartesian(graph.tensors[id].resolved.map(extentOptions))))) {
      const tiles = Object.fromEntries(set.map((id, i) => [id, combo[i]]));
      const steps: Record<string, StepSpec> = {};
      let largest = 0;
      let within = true;

      for (const id of set) {
        const bare = tilePlan(graph, tiles);
        const staging = stagingOf(bare, id);
        if (!staging.staged) {
          let worst = 0;
          for (const coord of tilesOf(bare.families.get(id)!))
            worst = Math.max(worst, payloadOf(bare, taskSupplyOf(bare, { tensorId: id, coord }).demand).bytes.value!);
          if (worst > budget.stepBytes) within = false;
          largest = Math.max(largest, worst);
          continue;
        }
        // Every chunking, fewest steps first; the payload is the largest over
        // every task and every step.
        const [axis] = staging.reduced;
        expect(staging.reduced.length).toBe(1);
        const chunks = extentOptions(axis.extent).sort((a, b) => b - a);
        let found = false;
        for (const chunk of chunks) {
          const spec: StepSpec = { chunk: { [axis.label]: chunk } };
          const plan = tilePlan(graph, tiles, { [id]: spec });
          let worst = 0;
          let accumulator = 0;
          for (const coord of tilesOf(plan.families.get(id)!)) {
            const task = taskSteps(plan, { tensorId: id, coord });
            if (!("staging" in task)) throw new Error("unstaged");
            accumulator = Math.max(accumulator, task.accumulator.bytes.value!);
            for (const step of stepsOf(plan, task)) worst = Math.max(worst, stepPayload(plan, step).bytes.value!);
          }
          if (budget.accumulatorBytes !== undefined && accumulator > budget.accumulatorBytes) break;
          if (worst <= budget.stepBytes) {
            if (chunk !== axis.extent) steps[id] = spec;
            largest = Math.max(largest, worst);
            found = true;
            break;
          }
        }
        if (!found) within = false;
      }
      if (!within) continue;

      const total = planReport(tilePlan(graph, tiles, steps)).total!;
      plans.push({
        tiles,
        steps,
        key: keyOf(total, largest),
        total,
      });
    }
  return plans;
}

function bruteForce(graph: ResolvedGraph, budget: Budget): Brute[] {
  const plans = withinBudget(graph, budget);
  return plans.filter((a) => !plans.some((b) => beats(b.key, a.key)));
}

const idOf = (p: { tiles: Record<string, number[]>; steps: Record<string, StepSpec> }) =>
  JSON.stringify([Object.entries(p.tiles).sort(), Object.entries(p.steps).sort()]);

describe("the sweep lists what brute force lists", () => {
  const cases: [string, string, Budget][] = [
    ["gemm, a budget that forces chunks", GEMM, { stepBytes: 48 }],
    ["gemm, a budget nothing exceeds", GEMM, { stepBytes: 1e9 }],
    ["gemm, a bounded accumulator", GEMM, { stepBytes: 64, accumulatorBytes: 32 }],
    ["mlp, a tight budget", MLP, { stepBytes: 40 }],
    ["mlp, a bounded accumulator", MLP, { stepBytes: 96, accumulatorBytes: 64 }],
    ["an epilogue", EPILOGUE, { stepBytes: 32 }],
    ["a tensor without steps", SOFTMAX, { stepBytes: 48 }],
    ["a task that reads more than the first and the middle", CONCAT_TASK, { stepBytes: 20 }],
    ["a step that reads more than the first", CONCAT_STEP, { stepBytes: 40 }],
    ["plans tied on every figure", TIE, { stepBytes: 10 }],
  ];

  for (const [name, src, budget] of cases)
    it(name, () => {
      const graph = graphOf(src);
      const brute = bruteForce(graph, budget);
      const sweep = sweepPlans(graph, { budget, limits: { ...DEFAULT_PLAN_LIMITS, sweepRows: 10_000, sweepPlans: 1_000_000 } });
      expect(sweep.counts.combinationsDropped).toBe(0);
      expect(sweep.counts.setsSkipped + sweep.counts.setsInexact + sweep.counts.overSteps).toBe(0);
      expect(sweep.counts.fusionSets).toBe(sweep.counts.fusionSetsTotal);
      expect(sweep.rows.length).toBe(sweep.counts.unbeaten);
      expect(brute.length).toBeGreaterThan(0);

      expect(sweep.rows.map(idOf).sort()).toEqual(brute.map(idOf).sort());
      const byId = new Map(brute.map((p) => [idOf(p), p]));
      for (const row of sweep.rows) {
        const truth = byId.get(idOf(row))!;
        // Every row is the plan's own report, and within the budget.
        const alone = planReport(tilePlan(graph, row.tiles, row.steps));
        expect(row.total).toEqual(alone.total);
        expect(keyOf(row.total, row.stepBytes)).toEqual(truth.key);
        expect(row.stepBytes).toBeLessThanOrEqual(budget.stepBytes);
        if (budget.accumulatorBytes !== undefined && row.accumulatorBytes !== null)
          expect(row.accumulatorBytes).toBeLessThanOrEqual(budget.accumulatorBytes);
      }
    });
});

describe("the plan with the smallest time bound", () => {
  // Only the ratio of the rates matters. Ratios from 1/16 to 1024 FLOPs per
  // byte, a quarter octave apart, make each term the largest in turn, and the
  // SM counts bring in the largest-task term. The plans compared here are
  // closest near their own FLOPs per byte, 2 to 3 for the MLP: there, the
  // fused plans that move the fewest distinct bytes are the fastest, and a
  // comparison on summed bytes alone dropped them.
  const RATES = Array.from({ length: 57 }, (_, i) => 2 ** (i / 4 - 4)).flatMap((flops) =>
    [1, 4, 64].map((sms) => ({ flopsPerSecond: flops, bytesPerSecond: 1, taskFlopsPerSecond: flops / sms }))
  );
  const cases: [string, string, Budget][] = [
    ["mlp, a tight budget", MLP, { stepBytes: 40 }],
    ["mlp, a bounded accumulator", MLP, { stepBytes: 96, accumulatorBytes: 64 }],
    ["an epilogue", EPILOGUE, { stepBytes: 32 }],
    ["a tensor without steps", SOFTMAX, { stepBytes: 48 }],
    ["a step that reads more than the first", CONCAT_STEP, { stepBytes: 40 }],
  ];

  for (const [name, src, budget] of cases)
    it(`is a row under any rates: ${name}`, () => {
      const graph = graphOf(src);
      const all = withinBudget(graph, budget);
      const sweep = sweepPlans(graph, { budget, limits: { ...DEFAULT_PLAN_LIMITS, sweepRows: 10_000, sweepPlans: 1_000_000 } });
      const seconds = (total: Work, rates: (typeof RATES)[number]) => planTimeBound(total, rates)!.seconds.value!;
      for (const rates of RATES) {
        const best = Math.min(...all.map((plan) => seconds(plan.total, rates)));
        expect(Math.min(...sweep.rows.map((row) => seconds(row.total, rates)))).toBe(best);
      }
    });
});

describe("the budget", () => {
  const graph = graphOf(`M = 64
N = 64
K = 128
A = Tensor(M, K, dtype=float16)
B = Tensor(K, N, dtype=float16)
C = matmul(A, B)
`);
  // A 16 x 16 float32 accumulator: the tile these tests measure chunks on.
  const bounds = { accumulatorBytes: 1024 };
  // The task limit only bounds the work here: a 16 x 16 tiling is 16 tasks.
  const wide = { limits: { ...DEFAULT_PLAN_LIMITS, sweepRows: 10_000, sweepFamilyTasks: 32 } };
  const square = (r: { tiles: Record<string, number[]> }) => r.tiles.C[0] === 16 && r.tiles.C[1] === 16;
  // A 16 x 16 tile reads 16 x BK of A and BK x 16 of B per step: 64 * BK bytes.
  const chunkAt = (stepBytes: number) =>
    sweepPlans(graph, { budget: { stepBytes, ...bounds }, ...wide }).rows.find(square)?.steps.C?.chunk?.k;

  it("takes the largest chunk within it, and changes at the exact byte", () => {
    expect(chunkAt(2048)).toBe(32);
    expect(chunkAt(2047)).toBe(16);
    expect(chunkAt(64 * 128)).toBeUndefined(); // the whole axis: one step, nothing declared
    expect(chunkAt(64 * 128 - 1)).toBe(64);
  });

  it("leaves out a tile extent no chunk brings within it", () => {
    // One element of K under a 16 x 16 tile is still 64 bytes.
    const sweep = sweepPlans(graph, { budget: { stepBytes: 63, ...bounds }, ...wide });
    expect(sweep.rows.some(square)).toBe(false);
    expect(sweep.counts.overBudget).toBeGreaterThan(0);
    for (const row of sweep.rows) expect(row.stepBytes).toBeLessThanOrEqual(63);
  });

  it("reports the row's steps and accumulator", () => {
    const row = sweepPlans(graph, { budget: { stepBytes: 2048, ...bounds }, ...wide }).rows.find(square)!;
    expect(row.perTensor.C).toEqual({ stepsPerTask: 4, stepBytes: 2048, accumulatorBytes: 1024, chunkingCapped: false });
    expect(row.accumulatorBytes).toBe(1024);
  });

  it("keeps a declared accumulator dtype, measures with it, and drops a declaration that does not fit", () => {
    const options = { budget: { stepBytes: 2048, ...bounds }, ...wide };
    const largestTile = (rows: readonly { tiles: Record<string, number[]> }[]) =>
      Math.max(...rows.map((r) => r.tiles.C[0] * r.tiles.C[1]));
    const plain = sweepPlans(graph, options);
    const half = sweepPlans(graph, { ...options, declared: { C: { accumulator: "f16" } } });
    const row = half.rows.find((r) => r.tiles.C[0] * r.tiles.C[1] === 512)!;
    expect(row.perTensor.C.accumulatorBytes).toBe(1024);
    // A float16 sum is half the bytes, so a tile of twice the elements is within the bound.
    expect(largestTile(plain.rows)).toBe(256);
    expect(largestTile(half.rows)).toBe(512);
    for (const r of half.rows) {
      expect(r.steps.C?.accumulator).toBe("f16");
      expect(stagingOf(tilePlan(graph, r.tiles, r.steps), "C")).toMatchObject({ accumulator: "f16" });
    }
    expect(sweepPlans(graph, { ...options, declared: { C: { order: ["nope"] } } })).toEqual(plain);
  });

  it("counts what it did not measure and did not form", () => {
    const sweep = sweepPlans(graph, { budget: { stepBytes: 99 * 1024, ...bounds }, limits: { ...DEFAULT_PLAN_LIMITS, sweepFamilyTasks: 64 } });
    expect(sweep.counts.overTasks).toBeGreaterThan(0);
    // H and Y each keep several options, and one combination is all that is allowed.
    const capped = sweepPlans(graphOf(MLP), { budget: { stepBytes: 40 }, limits: { ...DEFAULT_PLAN_LIMITS, sweepPlans: 1 } });
    expect(capped.counts.combinationsDropped).toBeGreaterThan(0);
    expect(capped.rows.length).toBeLessThanOrEqual(2); // one kept per set
  });

  it("bounds high-rank candidate enumeration even when tiles exceed the task budget", () => {
    // 5^12 choices would allocate hundreds of millions of arrays eagerly.
    // The first choice exceeds the task budget, and must still spend its visit.
    const highRank = graphOf(`X = Tensor(${Array(12).fill(16).join(", ")})\nY = relu(X)\n`);
    const sweep = sweepPlans(highRank, { budget: { stepBytes: 1e15 }, limits: { ...DEFAULT_PLAN_LIMITS, sweepWork: 1, sweepFamilyTasks: 1 } });
    expect(sweep.rows).toEqual([]);
    expect(sweep.counts.setsSkipped).toBe(1);
    expect(sweep.counts.fusionSets).toBe(0);
  });

  it("enumerates a scalar's one empty tile", () => {
    const sweep = sweepPlans(graphOf("X = Tensor()\nY = relu(X)\n"), { budget: { stepBytes: 64 } });
    expect(sweep.rows).toHaveLength(1);
    expect(sweep.rows[0].tiles).toEqual({ Y: [] });
  });

  // Empty tensors come from slices. Each row's steps must be the ones the
  // plan's own steps report, so the sweep and the Plan Steps view agree.
  it.each([
    ["an empty output", "X = Tensor(4, 4)\nW = Tensor(4, 4)\nE = X[2:2, :]\nY = matmul(E, W)\n", 1],
    ["an empty reduced axis", "X = Tensor(4, 6)\nW = Tensor(6, 4)\nS = X[:, 2:2]\nT = W[2:2, :]\nY = matmul(S, T)\n", 1],
    ["an empty output and reduced axis", "X = Tensor(4, 6)\nW = Tensor(6, 4)\nS = X[2:2, 2:2]\nT = W[2:2, :]\nY = matmul(S, T)\n", 1],
  ])("lists %s, with the steps its plan has", (_, src, steps) => {
    const graph = graphOf(src);
    const sweep = sweepPlans(graph, { budget: { stepBytes: 1 << 20 }, tiled: [["Y"]] });
    expect(sweep.rows.length).toBeGreaterThan(0);
    for (const row of sweep.rows) {
      for (const tile of Object.values(row.tiles)) for (const extent of tile) expect(extent).toBeGreaterThanOrEqual(1);
      const own = familyPayload(tilePlan(graph, row.tiles, row.steps), "Y");
      expect(own.status).toBe("measured");
      if (own.status !== "measured") continue;
      expect(row.perTensor.Y.stepsPerTask).toBe(steps);
      expect(row.perTensor.Y.stepsPerTask).toBe(own.stepsPerTask);
      expect(row.perTensor.Y.stepBytes).toBe(own.stepBytes.value);
      expect(row.perTensor.Y.accumulatorBytes).toBe(own.accumulatorBytes?.value ?? null);
    }
  });

  it("without an accumulator bound, lists the one task that computes everything first, and many-task plans beside it", () => {
    // One task moves the fewest bytes, so it leads the key order; it is not the
    // only row, because every smaller tile has a smaller largest task.
    const sweep = sweepPlans(graph, { budget: { stepBytes: 99 * 1024 }, ...wide });
    expect(sweep.rows[0].tiles).toEqual({ C: [64, 64] });
    expect(sweep.rows[0].total.tasks).toBe(1);
    expect(sweep.rows[0].accumulatorBytes).toBe(64 * 64 * 4);
    expect(sweep.rows[0].total.largestTask.value).toBe(sweep.rows[0].total.flops.value);
    const most = Math.max(...sweep.rows.map((r) => r.total.tasks));
    expect(most).toBeGreaterThanOrEqual(16);
    const spread = sweep.rows.find((r) => r.total.tasks === most)!;
    expect(spread.total.largestTask.value).toBe(spread.total.flops.value! / most);
  });

  it("refuses a budget or a limit that is not a positive number", () => {
    const codeOf = (options: Parameters<typeof sweepPlans>[1]) => {
      try {
        sweepPlans(graph, options);
      } catch (e) {
        return (e as PlanError).code;
      }
      return null;
    };
    for (const n of [0, -1, NaN, Infinity]) {
      expect(codeOf({ budget: { stepBytes: n } })).toBe("PLAN_BUDGET");
      expect(codeOf({ budget: { stepBytes: 64, accumulatorBytes: n } })).toBe("PLAN_BUDGET");
    }
    for (const n of [0, -1, 1.5, NaN, Infinity])
      for (const field of Object.keys(DEFAULT_PLAN_LIMITS) as (keyof PlanLimits)[])
        expect(codeOf({ budget: { stepBytes: 64 }, limits: { ...DEFAULT_PLAN_LIMITS, [field]: n } })).toBe("PLAN_LIMIT");
  });
});

describe("what is measured", () => {
  it("is every task: a row over the budget on an unprobed task is not listed", () => {
    const sweep = sweepPlans(graphOf(CONCAT_TASK), { budget: { stepBytes: 20 }, tiled: [["Y"]], limits: { ...DEFAULT_PLAN_LIMITS, sweepRows: 10_000 } });
    // Tiles two rows tall read 16 bytes of A and 32 of B1 and B2 together.
    expect(sweep.rows.some((r) => r.tiles.Y[0] === 2 && r.tiles.Y[1] === 4)).toBe(false);
    for (const row of sweep.rows) expect(row.stepBytes).toBeLessThanOrEqual(20);
  });

  it("is every step: the payload is the largest step's", () => {
    // One task over all of C, k in two halves: the first half reads A1 and four
    // rows of B, 32 bytes; the second reads P and Q and four rows of B, 48.
    const sweep = sweepPlans(graphOf(CONCAT_STEP), { budget: { stepBytes: 48 }, tiled: [["C"]], limits: { ...DEFAULT_PLAN_LIMITS, sweepRows: 10_000 } });
    const row = sweep.rows.find((r) => r.tiles.C[0] === 2 && r.tiles.C[1] === 2)!;
    expect(row.steps.C).toEqual({ chunk: { k: 4 } });
    expect(row.stepBytes).toBe(48);
    // One byte less and the halves no longer fit.
    const tighter = sweepPlans(graphOf(CONCAT_STEP), { budget: { stepBytes: 47 }, tiled: [["C"]], limits: { ...DEFAULT_PLAN_LIMITS, sweepRows: 10_000 } });
    expect(tighter.rows.find((r) => r.tiles.C[0] === 2 && r.tiles.C[1] === 2)!.steps.C).toEqual({ chunk: { k: 2 } });
  });

  it("takes the smallest payload among the chunkings with the fewest steps", () => {
    // Halving k or halving l is two steps either way. Halving l reads 84 bytes
    // per step, halving k 56.
    const graph = graphOf(`A = Tensor(8, 4, dtype=float16)
B = Tensor(4, 4, dtype=float16)
C = Tensor(4, 1, dtype=float16)
Y = einsum("ik,kl,lj->ij", A, B, C)
`);
    const sweep = sweepPlans(graph, { budget: { stepBytes: 84 }, tiled: [["Y"]], limits: { ...DEFAULT_PLAN_LIMITS, sweepRows: 10_000 } });
    const row = sweep.rows.find((r) => r.tiles.Y[0] === 8 && r.tiles.Y[1] === 1)!;
    expect(row.steps.Y).toEqual({ chunk: { k: 2 } });
    expect(row.perTensor.Y).toMatchObject({ stepsPerTask: 2, stepBytes: 56, chunkingCapped: false });
  });

  it("does not call an extent over the budget when only a left-out chunking fits", () => {
    const graph = graphOf(`A = Tensor(1, 64, 64, dtype=float16)
B = Tensor(64, 64, 64, dtype=float16)
C = Tensor(64, 1, dtype=float16)
Y = einsum("abc,bcd,de->ae", A, B, C)
`);
    // One element of b and c with two of d reads exactly 10 bytes; the capped
    // search leaves chunk 1 of b and c out.
    const sweep = sweepPlans(graph, { budget: { stepBytes: 10 }, tiled: [["Y"]] });
    expect(sweep.rows).toEqual([]);
    // No chunking was chosen, so no candidate rests on a capped search.
    expect(sweep.counts).toMatchObject({ chunkingsCapped: 0, cappedUnresolved: 1, overBudget: 0 });
    // Below the smallest payload of any chunking it is over the budget.
    const under = sweepPlans(graph, { budget: { stepBytes: 5 }, tiled: [["Y"]] });
    expect(under.counts).toMatchObject({ cappedUnresolved: 0, overBudget: 1 });
  });

  it("counts an extent whose steps are too many to measure, apart from over the budget", () => {
    // S is fused, so position matters and every step of every task is measured.
    const sweep = sweepPlans(graphOf(CONCAT_STEP), { budget: { stepBytes: 24 }, tiled: [["C"]], limits: { ...DEFAULT_PLAN_LIMITS, sweepStepEvaluations: 2 } });
    expect(sweep.counts.overSteps).toBeGreaterThan(0);
    const free = sweepPlans(graphOf(CONCAT_STEP), { budget: { stepBytes: 24 }, tiled: [["C"]] });
    expect(free.counts.overSteps).toBe(0);
    expect(free.rows.length).toBeGreaterThan(sweep.rows.length);
  });

  it("marks a row whose chunking came from a capped search", () => {
    const graph = graphOf(`A = Tensor(2, 64, 64, 64, dtype=float16)
B = Tensor(64, 64, 64, 2, dtype=float16)
C = einsum("abcd,bcde->ae", A, B)
`);
    const sweep = sweepPlans(graph, { budget: { stepBytes: 1e12 }, tiled: [["C"]] });
    for (const row of sweep.rows) expect(row.perTensor.C.chunkingCapped).toBe(true);
  });

  it("keeps the whole axis among the chunkings when there are too many to try", () => {
    const graph = graphOf(`A = Tensor(2, 64, 64, 64, dtype=float16)
B = Tensor(64, 64, 64, 2, dtype=float16)
C = einsum("abcd,bcde->ae", A, B)
`);
    const sweep = sweepPlans(graph, { budget: { stepBytes: 1e12 }, tiled: [["C"]] });
    expect(sweep.counts.chunkingsCapped).toBeGreaterThan(0);
    for (const row of sweep.rows) expect(row.steps).toEqual({});
  });
});

describe("a set with a figure that is not exact", () => {
  it("is not searched, and is counted", () => {
    // A strided slice past its enumeration limit over-approximates what a task
    // of Y reads, so the work the set does once is not one number.
    const graph = graphOf(`X = Tensor(2048, dtype=float16)
H = relu(X)
S = H[::2]
Y = relu(S)
`);
    const sweep = sweepPlans(graph, { budget: { stepBytes: 1e9 }, tiled: [["Y"]] });
    expect(sweep.counts).toMatchObject({ fusionSets: 0, setsInexact: 1 });
    expect(sweep.rows).toEqual([]);
  });
});

describe("the sets of tiled tensors", () => {
  it("are checked as tilings, each tensor and each set once", () => {
    const graph = graphOf(MLP);
    const codeOf = (tiled: string[][]) => {
      try {
        sweepPlans(graph, { budget: { stepBytes: 1e9 }, tiled });
      } catch (e) {
        return (e as PlanError).code;
      }
      return null;
    };
    expect(codeOf([["Nope"]])).toBe("PLAN_UNKNOWN_TENSOR");
    expect(codeOf([["X"]])).toBe("PLAN_GRAPH_INPUT");
    const once = sweepPlans(graph, { budget: { stepBytes: 1e9 }, tiled: [["Y"]], limits: { ...DEFAULT_PLAN_LIMITS, sweepRows: 10_000 } });
    const twice = sweepPlans(graph, { budget: { stepBytes: 1e9 }, tiled: [["Y", "Y"], ["Y"]], limits: { ...DEFAULT_PLAN_LIMITS, sweepRows: 10_000 } });
    expect(twice.rows).toEqual(once.rows);
    expect(twice.counts).toEqual(once.counts);
  });

  it("not reached within the work limit are counted as not searched", () => {
    const none = sweepPlans(graphOf(MLP), { budget: { stepBytes: 40 }, limits: { ...DEFAULT_PLAN_LIMITS, sweepWork: 1 } });
    expect(none.counts).toMatchObject({ fusionSets: 0, setsSkipped: 2, measured: 0 });
    expect(none.rows).toEqual([]);
    // Enough for the first set and not the second: only the first is counted.
    const all = sweepPlans(graphOf(MLP), { budget: { stepBytes: 40 } });
    let some = none;
    for (let sweepWork = 2; some.counts.fusionSets === 0; sweepWork *= 2)
      some = sweepPlans(graphOf(MLP), { budget: { stepBytes: 40 }, limits: { ...DEFAULT_PLAN_LIMITS, sweepWork } });
    if (some.counts.setsSkipped === 1) expect(some.counts.measured).toBeLessThan(all.counts.measured);
    expect(some.counts.fusionSets + some.counts.setsSkipped).toBe(2);
  });

  it("given as one set take the one-set work limit, which a default search does not", () => {
    const graph = graphOf(MLP);
    const budget = { stepBytes: 40 };
    const tight = { ...DEFAULT_PLAN_LIMITS, sweepWork: 1 };
    const one = sweepPlans(graph, { budget, tiled: [["Y"]], limits: tight });
    expect(one.counts).toMatchObject({ fusionSets: 1, setsSkipped: 0 });
    expect(one.rows.length).toBeGreaterThan(0);
    expect(sweepPlans(graph, { budget, tiled: [["Y"], ["H", "Y"]], limits: tight }).counts)
      .toMatchObject({ fusionSets: 0, setsSkipped: 2 });
    expect(sweepPlans(graph, { budget, tiled: [["Y"]], limits: { ...tight, sweepWorkOneSet: 1 } }).counts)
      .toMatchObject({ fusionSets: 0, setsSkipped: 1 });
    // GEMM has no intermediate, so its default search is one set; it keeps sweepWork.
    expect(sweepPlans(graphOf(GEMM), { budget, limits: tight }).counts)
      .toMatchObject({ fusionSetsTotal: 1, fusionSets: 0, setsSkipped: 1 });
  });

  it("can be given, and are otherwise every fusion of a few intermediates", () => {
    const graph = graphOf(MLP);
    const all = sweepPlans(graph, { budget: { stepBytes: 1e9 } });
    expect(all.counts.fusionSets).toBe(2);
    const fused = sweepPlans(graph, { budget: { stepBytes: 1e9 }, tiled: [["Y"]] });
    expect(fused.counts.fusionSets).toBe(1);
    for (const row of fused.rows) expect(Object.keys(row.tiles)).toEqual(["Y"]);
  });
});
