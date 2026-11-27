import { describe, expect, it } from "vitest";
import { compileDSL } from "../../src/parse/compiler";
import { planReport } from "../../src/core/plan/interfaces";
import { tilePlan } from "../../src/core/plan/plan";
import { familyPayload } from "../../src/core/plan/steps";
import { planLaws } from "../../src/view/plan-laws";

const GEMM = `M = 96
K = 80
N = 72
A = Tensor(M, K, dtype=float16)
B = Tensor(K, N, dtype=float16)
Y = matmul(A, B)`;
const graph = compileDSL(GEMM).resolved;
const rowsOf = (laws: ReturnType<typeof planLaws>) => {
  if (laws.status !== "available") throw new Error(laws.reason);
  const byLabel = (rows: typeof laws.full) => Object.fromEntries(rows.map((r) => [r.label, r]));
  return { laws, full: byLabel(laws.full), family: byLabel(laws.family) };
};

describe("a tiled tensor's closed forms as listed", () => {
  it("lists the full-tile laws with the figures the plan measures", () => {
    const plan = tilePlan(graph, { Y: [32, 24] }, { Y: { chunk: { k: 16 } } });
    const { laws, full, family } = rowsOf(planLaws(plan, "Y"));
    expect(laws.hasFullTile).toBe(true);
    expect(laws.conditions).toContain("full reduction has more than one term");
    expect(full["FLOPs per step"]).toMatchObject({ expr: "2 · tile[M] · chunk[K] · tile[N]", value: 2 * 32 * 24 * 16 });
    expect(full["step reads"].value).toBe(2 * 32 * 16 + 2 * 16 * 24);
    expect(full["accumulator"].value).toBe(4 * 32 * 24);
    const payload = familyPayload(plan, "Y");
    expect(payload).toMatchObject({ stepBytes: { value: full["step reads"].value }, accumulatorBytes: { value: full["accumulator"].value } });
    const total = planReport(plan).total!;
    expect(family["tasks"].value).toBe(total.tasks);
    expect(family["steps per task"].value).toBe(5);
    expect(family["FLOPs"].value).toBe(total.flops.value);
    expect(family["reads"].value).toBe(total.read.value);
    expect(family["writes"].value).toBe(total.written.value);
  });

  it("gives a full-tile law no figure where no tile is full, and keeps the family's", () => {
    const { laws, full, family } = rowsOf(planLaws(tilePlan(graph, { Y: [128, 24] }), "Y"));
    expect(laws.hasFullTile).toBe(false);
    expect(full["FLOPs per step"].value).toBeNull();
    expect(family["tasks"].value).toBe(3);
  });

  it("keeps the general FLOP law for a reduction of one term", () => {
    const one = compileDSL("A = Tensor(4, 1)\nB = Tensor(1, 6)\nY = matmul(A, B)").resolved;
    const { laws, full } = rowsOf(planLaws(tilePlan(one, { Y: [2, 3] }), "Y"));
    expect(laws.conditions).not.toContain("full reduction has more than one term");
    expect(full["FLOPs per step"].value).toBe(2 * 3);
  });

  it("says why a tensor has none", () => {
    const g = compileDSL("A = Tensor(4, 4)\nY = relu(A)").resolved;
    expect(planLaws(tilePlan(g, { Y: [2, 2] }), "Y")).toMatchObject({ status: "unavailable" });
  });
});

describe("closed forms whose reduced volume passes the safe integer range", () => {
  // The reduced axes sit in different operands, so each tensor is small while
  // their product is 2^54.
  const cases: [string, string][] = [
    ["symbolic extents", "K = 134217728\nL = 134217728\nA = Tensor(4, K, dtype=float16)\nB = Tensor(L, 4, dtype=float16)\n"],
    ["numeric extents", "A = Tensor(4, 134217728, dtype=float16)\nB = Tensor(134217728, 4, dtype=float16)\n"],
  ];
  for (const [name, inputs] of cases)
    it(`${name}: lists the laws and leaves the values it cannot reach unevaluated`, () => {
      const plan = tilePlan(compileDSL(inputs + 'C = einsum("ik,lj->ij", A, B)\n').resolved, { C: [4, 4] });
      const laws = planLaws(plan, "C");
      expect(laws.status).toBe("available");
      if (laws.status !== "available") return;
      const rows = [...laws.full, ...laws.family];
      expect(rows.some((row) => row.value === null)).toBe(true);
    });
});
