import { describe, expect, it } from "vitest";
import { compileDSL } from "../../../src/parse/compiler";
import { checkTile } from "../../../src/core/plan/plan";

const graph = compileDSL(`A = Tensor(4, 6, dtype=float16)
B = Tensor(6, 2, dtype=float16)
C = matmul(A, B)
`).resolved;

describe("checkTile", () => {
  it("accepts a tile the tensor can be planned with", () => {
    expect(checkTile(graph, "C", [2, 2])).toBeNull();
    expect(checkTile(graph, "C", [8, 8])).toBeNull();
  });

  it("returns the reason as a coded PlanError", () => {
    expect(checkTile(graph, "C", [2])?.code).toBe("PLAN_TILE");
    expect(checkTile(graph, "C", [2, 0])?.code).toBe("PLAN_TILE");
    expect(checkTile(graph, "A", [2, 2])?.code).toBe("PLAN_GRAPH_INPUT");
    expect(checkTile(graph, "Z", [2, 2])?.code).toBe("PLAN_UNKNOWN_TENSOR");
  });

  it("lets anything other than a PlanError propagate", () => {
    const broken = { ...graph, tensors: new Proxy(graph.tensors, { get: () => { throw new TypeError("fault"); } }) };
    expect(() => checkTile(broken, "C", [2, 2])).toThrow(TypeError);
  });
});
