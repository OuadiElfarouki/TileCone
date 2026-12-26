import { describe, expect, it } from "vitest";
import { figure, type Figure } from "../../src/core/metrics";
import { planReport, taskSupplyOf, type Work } from "../../src/core/plan/interfaces";
import { tilePlan } from "../../src/core/plan/plan";
import { compileDSL } from "../../src/parse/compiler";
import { FIGURE_MARK } from "../../src/view/format";
import {
  describePayloadChange,
  describePlanChange,
  describeStepChange,
  describeTiling,
  describeTilingChange,
  producerReads,
  WORK_ROWS,
  workCell,
  workCellTitle,
  workChange,
} from "../../src/view/plan-work";

const chain = () =>
  compileDSL(`A = Tensor(256, 256, dtype=float16)
B = Tensor(256, 256, dtype=float16)
W = Tensor(256, 128, dtype=float16)
C = matmul(A, B)
Y = matmul(C, W)
`).resolved;

describe("whole-plan rows", () => {
  const written = planReport(tilePlan(chain(), { C: [64, 64], Y: [64, 64] })).total!;
  const fused = planReport(tilePlan(chain(), { Y: [64, 64] })).total!;
  const row = (label: string) => WORK_ROWS.find((r) => r.label === label)!;

  it("lists every Work figure once, in a fixed order", () => {
    expect(WORK_ROWS.map((r) => r.label)).toEqual([
      "tasks",
      "dependencies",
      "FLOPs",
      "recomputed",
      "read",
      "distinct read",
      "written",
      "FLOP / byte",
    ]);
  });

  it("formats each plan's cell with the mark its status earns", () => {
    expect(workCell(row("tasks"), written)).toBe("24");
    expect(workCell(row("FLOPs"), written)).toBe("50.33M");
    expect(workCell(row("recomputed"), fused)).toBe("33.55M");
    expect(workCell(row("written"), fused)).toBe("64.0 KB");
  });

  it("states a kept plan's figure against the current one", () => {
    expect(workChange(row("FLOPs"), fused, written)).toBe("+67% against the current plan");
    expect(workChange(row("tasks"), fused, written)).toBe("-67% against the current plan");
    expect(workChange(row("written"), written, written)).toBe("same as the current plan");
    // Nothing recomputed in the current plan: no ratio to state.
    expect(workChange(row("recomputed"), fused, written)).toBeNull();
  });
});

describe("changes between bounds", () => {
  const exact = (value: number) => figure(value, "exact");
  const upper = (value: number, reason = "strided conv") => figure(value, "upper", [reason]);
  const work = (read: Figure): Work => ({
    tasks: 4,
    dependencies: exact(0),
    flops: exact(1000),
    largestTask: exact(250),
    recomputed: exact(0),
    read,
    readDistinct: exact(100),
    written: exact(100),
    intensity: exact(1),
  });
  const read = WORK_ROWS.find((r) => r.label === "read")!;
  const approx = FIGURE_MARK.approximate;

  it("does not call two equal bounds the same", () => {
    expect(workChange(read, work(upper(100)), work(upper(100)))).toBe(`${approx}same as the current plan`);
  });

  it("marks a change as approximate when either side is a bound", () => {
    expect(workChange(read, work(upper(150)), work(exact(100)))).toBe(`${approx}+50% against the current plan`);
    expect(workChange(read, work(exact(150)), work(upper(100)))).toBe(`${approx}+50% against the current plan`);
    expect(workChange(read, work(exact(150)), work(exact(100)))).toBe("+50% against the current plan");
  });

  it("has no change against an unknown figure", () => {
    const flops = WORK_ROWS.find((r) => r.label === "FLOPs")!;
    const unknown = { ...work(exact(100)), flops: figure(0, "unknown", ["unknown work in Mystery"]) };
    expect(workChange(flops, unknown, work(exact(100)))).toBeNull();
    expect(workCellTitle(flops, unknown, work(exact(100)))).toBe("unknown work in Mystery");
  });

  it("keeps a figure's reasons beside its change", () => {
    const current = work(exact(100));
    expect(workCellTitle(read, work(upper(150)), current)).toBe(
      `${approx}+50% against the current plan · strided conv`
    );
    // The current plan's own cell states only its reasons.
    expect(workCellTitle(read, current, current)).toBeUndefined();
    expect(workCellTitle(read, work(upper(100)), null)).toBe("strided conv");
  });
});

describe("a tiling in words", () => {
  it("names each tiled tensor with its extents, sorted by name", () => {
    const names: Record<string, string> = { t1: "Y", t2: "C", t3: "S" };
    expect(describeTiling({ t1: [64, 64], t2: [64, 128], t3: [] }, (id) => names[id])).toBe(
      "C 64×128, S scalar, Y 64×64"
    );
    expect(describeTiling({}, (id) => id)).toBe("nothing tiled");
  });
});

describe("what a plan changes from a kept one", () => {
  const isOutput = (id: string) => id === "Y";
  const name = (id: string) => id;

  it("names fusing, materializing, retiling, and starting or stopping a write", () => {
    expect(describeTilingChange({ C: [64, 64], Y: [64, 64] }, { Y: [64, 128] }, isOutput, name))
      .toEqual(["fuses C into its consumers", "retiles Y 64×64 → 64×128"]);
    expect(describeTilingChange({ Y: [64, 64] }, { C: [64, 64], Y: [64, 64] }, isOutput, name))
      .toEqual(["materializes C"]);
    expect(describeTilingChange({ C: [64, 64], Y: [64, 64] }, { C: [64, 64] }, isOutput, name))
      .toEqual(["stops writing Y"]);
    expect(describeTilingChange({ C: [64, 64] }, { C: [64, 64], Y: [64, 64] }, isOutput, name))
      .toEqual(["writes Y"]);
    expect(describeTilingChange({ Y: [64, 64] }, { Y: [64, 64] }, isOutput, name)).toEqual([]);
  });

  it("explains measured differences and only shows a proven example of repetition", () => {
    const graph = chain();
    const snapshot = (tiles: Record<string, number[]>) => {
      const plan = tilePlan(graph, tiles);
      return { tiles, plan, work: planReport(plan).total! };
    };
    const written = snapshot({ C: [64, 64], Y: [64, 64] });
    const fused = snapshot({ Y: [64, 64] });
    const compare = (to: typeof fused) => describePlanChange("P1", written, to, isOutput, name);
    expect(compare(fused)).toContain("Skipping the write of C saves 128.0 KB.");
    expect(compare(fused)).toContain("Y (0, 0) and Y (0, 1) both compute C[0:64, 0:256]");
    expect(compare(fused)).toContain("Widening Y on ax1 from 64 to 128 puts both in one task.");
    const upper = figure(42, "upper", ["test"]);
    const bounded = compare({ ...fused, work: { ...fused.work, recomputed: upper, read: upper } });
    expect(bounded).not.toMatch(/Tasks read|recomputed|both compute/);
    const partial = compare(snapshot({ C: [64, 64] }));
    expect(partial).toContain("Output coverage differs");
    expect(partial).not.toMatch(/Writes|Tasks read|recomputed/);
  });
});

describe("the example given for more recomputation", () => {
  const graph = compileDSL(`A = Tensor(m=64, k=64)
B = Tensor(k=64, n=128)
W = Tensor(n=128, p=128)
C = Tensor(i=16, j=16)
D = Tensor(j=16, l=16)
V = Tensor(l=16, q=16)
H = matmul(A, B)
Y = matmul(H, W)
G = matmul(C, D)
Z = matmul(G, V)
`).resolved;
  const snapshot = (tiles: Record<string, number[]>) => {
    const plan = tilePlan(graph, tiles);
    return { tiles, plan, work: planReport(plan).total! };
  };
  const wide = snapshot({ Y: [64, 64], Z: [8, 16] });
  const narrow = snapshot({ Y: [64, 64], Z: [8, 8] });
  const compare = (from: typeof wide, to: typeof wide) => describePlanChange("P1", from, to, () => true, (id) => id);

  it("comes from the branch that changed, and names axes as the tile fields do", () => {
    const text = compare(wide, narrow);
    expect(text).toContain("more recomputed FLOPs. In the current plan, Z (0, 0) and Z (0, 1) both compute G[0:8, 0:16].");
    expect(text).toContain("Widening Z on q from 8 to 16 puts both in one task.");
    expect(text).not.toContain("Y (");
  });

  it("keeps the overall change without naming a family on a bound alone", () => {
    const recomputedByFamily = new Map(narrow.work.recomputedByFamily);
    recomputedByFamily.set("Z", figure(8192, "upper"));
    const text = compare(wide, { ...narrow, work: { ...narrow.work, recomputedByFamily } });
    expect(text).toContain("more recomputed FLOPs.");
    expect(text).not.toMatch(/both compute|Widening/);
  });

  it("ignores a finer grid when it redistributes the same repeated work", () => {
    const concat = compileDSL(`A = Tensor(64, 64)
B = Tensor(64, 64)
H = matmul(A, B)
Y = concat([H, H], axis=1)
D = Tensor(8, 8)
E = Tensor(8, 8)
F = Tensor(8, 16)
T = matmul(D, E)
Z = matmul(T, F)
`).resolved;
    const measure = (tiles: Record<string, number[]>) => {
      const plan = tilePlan(concat, tiles);
      return { tiles, plan, work: planReport(plan).total! };
    };
    const before = measure({ Y: [64, 64], Z: [8, 16] });
    const after = measure({ Y: [64, 48], Z: [8, 8] });
    // Both copies of H are still computed, now across three tasks instead of two.
    for (const { work } of [before, after])
      expect(work.recomputedByFamily.get("Y")?.value).toBe(524288);
    expect(compare(before, after)).toContain("Widening Z");
    const reverse = compare(after, before);
    expect(reverse).toContain("In P1, Z (0, 0) and Z (0, 1) both compute T");
    expect(reverse).not.toMatch(/Widening|Y \(/);
  });

  it("names the intermediate whose recomputation rose within a family", () => {
    const graph = compileDSL(`A = Tensor(64, 64)
B = Tensor(64, 64)
H = matmul(A, B)
P = concat([H, H], axis=1)
D = Tensor(64, 1)
E = Tensor(1, 1)
V = Tensor(1, 128)
G = matmul(D, E)
Q = matmul(G, V)
Y = add(P, Q)
`).resolved;
    const measure = (width: number) => {
      const tiles = { Y: [64, width] };
      const plan = tilePlan(graph, tiles);
      return { tiles, plan, work: planReport(plan).total! };
    };
    const before = measure(64);
    const after = measure(48);
    const repeated = (state: typeof before, id: string) => state.work.recomputedByTensor.get("Y")?.get(id)?.value;
    expect([repeated(before, "H"), repeated(after, "H")]).toEqual([524288, 524288]);
    expect([repeated(before, "G"), repeated(after, "G")]).toEqual([64, 128]);
    const forward = compare(before, after);
    expect(forward).toContain("64 more recomputed FLOPs.");
    expect(forward).toContain("both compute G[");
    expect(forward).not.toContain("both compute H[");
    const backward = compare(after, before);
    expect(backward).toContain("64 fewer recomputed FLOPs.");
    expect(backward).toContain("both compute G[");
    expect(backward).not.toMatch(/both compute H\[|Widening/);

    const family = new Map(after.work.recomputedByTensor.get("Y"));
    family.set("G", figure(128, "upper"));
    const recomputedByTensor = new Map(after.work.recomputedByTensor);
    recomputedByTensor.set("Y", family);
    const bounded = compare(before, { ...after, work: { ...after.work, recomputedByTensor } });
    expect(bounded).toContain("64 more recomputed FLOPs.");
    expect(bounded).not.toContain("both compute");
  });

  it("does not offer the unchanged branch when the recomputation is removed", () => {
    const text = compare(narrow, wide);
    expect(text).toContain("In P1, Z (0, 0) and Z (0, 1) both compute G");
    expect(text).not.toMatch(/Widening|Y \(/);
  });
});

describe("what a plan changes in its steps", () => {
  const graph = compileDSL('A = Tensor(i=8, j=8, k=8, dtype=float16)\nY = einsum("ijk->i", A)').resolved;
  const plan = (steps?: Parameters<typeof tilePlan>[2]) => tilePlan(graph, { Y: [4] }, steps);
  const Y = Object.keys(plan().graph.tensors).find((id) => plan().graph.tensors[id].name === "Y")!;
  const name = () => "Y";

  it("names chunks, loop order and accumulator dtype", () => {
    const next = plan({ [Y]: { chunk: { j: 4 }, order: ["k", "j"], accumulator: "f16" } });
    expect(describeStepChange(plan(), next, name)).toEqual([
      "sets Y's j chunk all → 4", "loops Y over k, j", "accumulates Y in float16 rather than float32",
    ]);
    expect(describeStepChange(next, plan(), name)[0]).toBe("sets Y's j chunk 4 → all");
    expect(describeStepChange(plan(), plan(), name)).toEqual([]);
  });

  it("does not call a chunk of the whole axis a change", () => {
    expect(describeStepChange(plan(), plan({ [Y]: { chunk: { j: 8 } } }), name)).toEqual([]);
  });

  it("says which side of the budget the largest step ends on, between exact figures only", () => {
    const payload = (kb: number, status: "exact" | "upper" = "exact") =>
      ({ step: figure(kb * 1024, status), accumulator: null, unmeasured: null });
    const budget = { stepBytes: 99 * 1024 };
    expect(describePayloadChange(payload(128), payload(64), budget))
      .toBe("Largest step shrinks from 128.0 KB to 64.0 KB, now within the 99.0 KB budget.");
    expect(describePayloadChange(payload(64), payload(128), budget)).toContain("grows from 64.0 KB to 128.0 KB, now over");
    expect(describePayloadChange(payload(32), payload(64), budget)).toContain("still within");
    expect(describePayloadChange(payload(64), payload(64), budget)).toBe("");
    expect(describePayloadChange(payload(64), payload(128, "upper"), budget)).toBe("");
    expect(describePayloadChange(payload(64), { step: null, accumulator: null, unmeasured: "many" }, budget)).toBe("");
  });
});

describe("producerReads", () => {
  // Y's task reads P's one tile directly, and every tile of Q through the
  // untiled S it computes. The million Q records the full join would build
  // take seconds; asking for P alone must not build them.
  const resolved = compileDSL(`A = Tensor(4)
B = Tensor(1000000)
P = relu(A)
Q = relu(B)
S = sum(Q, axis=0)
Y = add(P, S)
`).resolved;
  const plan = tilePlan(resolved, { P: [4], Q: [1], Y: [4] });
  const task = { tensorId: "Y", coord: [0] };

  it("pages only the asked producer's group", () => {
    expect(taskSupplyOf(plan, task).producerGroups.map((g) => [g.tensorId, g.count]))
      .toEqual([["P", 1], ["Q", 1000000]]);
    const started = performance.now();
    expect(producerReads(plan, task, "P")).toEqual(new Map([[0, true]]));
    expect(performance.now() - started).toBeLessThan(500);
  });

  it("is empty for a family the task does not read", () => {
    expect(producerReads(plan, task, "Y")).toEqual(new Map());
  });
});
