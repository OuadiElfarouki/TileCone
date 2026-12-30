import { describe, expect, it } from "vitest";
import type { ResolvedGraph } from "../../src/core/graph";
import { EXAMPLES } from "../../src/examples/index";
import { compileDSL } from "../../src/parse/compiler";
import {
  fittingOperationGroups, nextGroupName, operationGroupSelection, operationListOrder, operationsBetween,
  type OperationGroup, type OperationListEntry,
} from "../../src/view/operation-groups";

/** The id of the operation that produces the tensor named `name`. */
const op = (graph: ResolvedGraph, name: string): string =>
  graph.topo.find((node) => node.outputs.some((tensor) => graph.tensors[tensor].name === name))!.id;

/** The list as output names, with a group shown as `[members]`. */
const listed = (graph: ResolvedGraph, entries: OperationListEntry[] | null) =>
  entries?.map((entry) => {
    const name = (id: string) => graph.tensors[graph.topo.find((node) => node.id === id)!.outputs[0]].name;
    return entry.kind === "operation" ? name(entry.node.id) : `[${entry.nodes.map((node) => name(node.id)).join(" ")}]`;
  }) ?? null;

const group = (name: string, nodeIds: string[]): OperationGroup => ({ name, nodeIds, collapsed: false });

describe("operation group selection", () => {
  const mha = compileDSL(EXAMPLES.find((example) => example.name === "Multi-head attention")!.dsl).resolved;
  const [qp, q4, qh] = ["Qp", "Q4", "Qh"].map((name) => op(mha, name));

  it("groups a projection branch that the list interleaves with its siblings", () => {
    const selection = operationGroupSelection(mha, [], [qh, qp, q4]);
    expect(selection).toEqual({ nodeIds: [qp, q4, qh], reason: null, between: [] });
    const order = listed(mha, operationListOrder(mha, [group("Q", [...selection.nodeIds])]));
    expect(order).toEqual(["Kp", "[Qp Q4 Qh]", "Vp", "K4", "V4", "Kh", "Vh", "Scores", "P", "Z", "Zt", "Zm", "Out"]);
  });

  it("names the operations between a selection, by output tensor", () => {
    expect(operationGroupSelection(mha, [], [qp, op(mha, "Scores")])).toEqual({
      nodeIds: [], reason: "Q4, Qh lie between the selected operations. Select them too.", between: [q4, qh],
    });
  });

  it("refuses operations that only share an input", () => {
    expect(operationGroupSelection(mha, [], [op(mha, "Kp"), qp]).reason).toBe(
      "These operations are independent. Select operations connected through their tensors.");
  });

  it("refuses a selection that touches an existing group", () => {
    const existing = [group("Q", [qp, q4, qh])];
    expect(operationGroupSelection(mha, existing, [qh, op(mha, "Scores")]).reason).toBe(
      'Groups hold operations only. Ungroup "Q" first.');
  });

  it("refuses a group that would feed an existing group both ways", () => {
    // P feeds Q and R; S feeds Q and R. {P, Q} and {S, R} are each connected
    // and have nothing between their members, but each feeds the other.
    const graph = compileDSL("X = Tensor(8)\nP = relu(X)\nS = abs(X)\nQ = add(P, S)\nR = add(S, P)").resolved;
    const [p, s, q, r] = ["P", "S", "Q", "R"].map((name) => op(graph, name));
    expect(operationGroupSelection(graph, [], [p, q]).reason).toBeNull();
    expect(operationGroupSelection(graph, [], [s, r]).reason).toBeNull();
    const first = [group("First", [p, q])];
    expect(operationGroupSelection(graph, first, [s, r]).reason).toBe(
      "This selection and an existing group feed each other, so the list cannot show each as one block.");
    expect(operationListOrder(graph, [...first, group("Second", [s, r])])).toBeNull();
    expect(fittingOperationGroups(graph, [...first, group("Second", [s, r])])).toEqual(first);
  });

  it("lists a group after an operation that feeds a later member", () => {
    const graph = compileDSL("X = Tensor(8)\nA = relu(X)\nB = abs(X)\nC = add(A, B)").resolved;
    const [a, b, c] = ["A", "B", "C"].map((name) => op(graph, name));
    expect(operationGroupSelection(graph, [], [c, a])).toEqual({ nodeIds: [a, c], reason: null, between: [] });
    expect(listed(graph, operationListOrder(graph, [group("AC", [a, c])]))).toEqual(["B", "[A C]"]);
    expect(listed(graph, operationListOrder(graph, []))).toEqual(["A", "B", "C"]);
    expect(operationGroupSelection(graph, [], [a, b]).reason).toContain("independent");
  });
});

describe("operations drawn as one node", () => {
  const mha = compileDSL(EXAMPLES.find((example) => example.name === "Multi-head attention")!.dsl).resolved;
  const [qp, q4, qh, scores] = ["Qp", "Q4", "Qh", "Scores"].map((name) => op(mha, name));
  const qFolds = [mha.topo.find((node) => node.id === qp)!.outputs[0], mha.topo.find((node) => node.id === q4)!.outputs[0]];

  it("are not a group, whole or in part, while the canvas folds them into one node", () => {
    expect(operationGroupSelection(mha, [], [qp, q4, qh], qFolds).reason).toMatch(/drawn as one node/);
    // The group would keep the fold from Qp into Q4 and draw them as one node.
    expect(operationGroupSelection(mha, [], [qp, q4], qFolds).reason).toMatch(/drawn as one node/);
  });

  it("are a group once the canvas draws them apart, or with another node", () => {
    expect(operationGroupSelection(mha, [], [qp, q4, qh]).reason).toBeNull();
    expect(operationGroupSelection(mha, [], [qp, q4, qh], qFolds.slice(0, 1)).reason).toBeNull();
    expect(operationGroupSelection(mha, [], [qp, q4, qh, scores], qFolds).reason).toBeNull();
  });
});

describe("nextGroupName", () => {
  it("takes the lowest unused number", () => {
    expect(nextGroupName([])).toBe("Group 1");
    expect(nextGroupName([group("Group 1", ["a", "b"]), group("Group 3", ["c", "d"])])).toBe("Group 2");
    expect(nextGroupName([group("Attention", ["a", "b"])])).toBe("Group 1");
  });
});

describe("operations between", () => {
  const mha = compileDSL(EXAMPLES.find((example) => example.name === "Multi-head attention")!.dsl).resolved;
  const id = (name: string) => op(mha, name);
  it("takes every operation on a path between two, in graph order, either way round", () => {
    expect(operationsBetween(mha, [id("Qp")], [id("Scores")])).toEqual([id("Qp"), id("Q4"), id("Qh"), id("Scores")]);
    expect(operationsBetween(mha, [id("Scores")], [id("Qp")])).toEqual([id("Qp"), id("Q4"), id("Qh"), id("Scores")]);
  });
  it("leaves out branches that only the list interleaves", () => {
    expect(operationsBetween(mha, [id("Qp")], [id("Qh")])).toEqual([id("Qp"), id("Q4"), id("Qh")]);
  });
  it("gives just the two ends when neither reaches the other", () => {
    expect(operationsBetween(mha, [id("Qp")], [id("Kp")])).toEqual([id("Kp"), id("Qp")]);
  });
  it("ranges from every operation of a unit to every one of another, as pair by pair", () => {
    const all = mha.topo.map((node) => node.id);
    for (let at = 0; at + 4 <= all.length; at++) {
      const from = all.slice(at, at + 2), to = [all[at + 3], all[(at * 5) % all.length]];
      const pairs = new Set(from.flatMap((a) => to.flatMap((b) => operationsBetween(mha, [a], [b]))));
      expect(operationsBetween(mha, from, to)).toEqual(all.filter((node) => pairs.has(node)));
    }
  });
  /* A search per pair took over a second here. The bound is generous for a loaded machine. */
  it("ranges between two units of a hundred operations without a search per pair", () => {
    const chain = compileDSL("X = Tensor(8)\nv0 = relu(X)\n" +
      Array.from({ length: 199 }, (_, i) => `v${i + 1} = abs(v${i})\n`).join("")).resolved;
    const all = chain.topo.map((node) => node.id), start = performance.now();
    expect(operationsBetween(chain, all.slice(0, 100), all.slice(100))).toEqual(all);
    expect(performance.now() - start).toBeLessThan(300);
  });
  it("gives the operation alone from itself", () => {
    expect(operationsBetween(mha, [id("Qp")], [id("Qp")])).toEqual([id("Qp")]);
  });
});
