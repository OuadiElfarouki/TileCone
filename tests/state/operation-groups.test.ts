import { beforeEach, describe, expect, it } from "vitest";
import { useStore } from "../../src/state/store";
import { parseWorkspaceDocument, serializeWorkspace } from "../../src/state/workspace-document";
import { fromBox } from "../../src/core/region";
import { operationGroupSelection } from "../../src/view/operation-groups";

const source = `N = 8
X = Tensor(N)
A = relu(X)
B = softmax(A, axis=0)
C = abs(B)
D = exp(C)
`;
const state = () => useStore.getState();
const ids = ["elementwise_A", "softmax_B"];

beforeEach(() => {
  useStore.setState(useStore.getInitialState(), true);
  state().applyDSL(source);
});

describe("operation groups", () => {
  it("records each group edit in workspace undo without interrupting a probe or a plan", () => {
    const { resolved, baseLayout } = state();
    expect(resolved?.topo.slice(0, 2).map(({ id }) => id)).toEqual(ids);
    state().setSelection("B", fromBox([{ lo: 0, hi: 2 }]), "replace");
    state().setPlanTile("D", [4]);
    const { selection, plan, editBox, selectedOp } = state();
    const history = state().workspaceHistory.length;

    state().createOperationGroup(ids, "  Scores  ");
    state().renameOperationGroup(ids[0], "Attention");
    state().toggleOperationGroup(ids[0]);
    state().ungroupOperations(ids[0]);
    expect(state().operationGroups).toEqual([]);
    // Create, rename and ungroup are steps; the collapse is not.
    expect(state().workspaceHistory).toHaveLength(history + 3);

    state().undoWorkspace();
    expect(state().operationGroups).toEqual([{ name: "Attention", nodeIds: ids, collapsed: true }]);
    // Undoing the rename keeps the group collapsed as it is now.
    state().undoWorkspace();
    expect(state().operationGroups).toEqual([{ name: "Scores", nodeIds: ids, collapsed: true }]);
    state().undoWorkspace();
    expect(state().operationGroups).toEqual([]);
    expect(state().workspaceHistory).toHaveLength(history);
    expect(state()).toMatchObject({ editBox, selectedOp });
    expect(state().resolved).toBe(resolved);
    expect(state().baseLayout).toBe(baseLayout);
    expect(state().selection).toBe(selection);
    expect(state().plan).toBe(plan);
  });

  it("undoes a tile edit made before a collapse, and leaves the collapse", () => {
    state().createOperationGroup(ids, "Scores");
    const before = state().selection;
    state().setSelection("B", fromBox([{ lo: 0, hi: 2 }]), "replace");
    expect(state().selection).not.toBe(before);
    const history = state().workspaceHistory.length;
    state().toggleOperationGroup(ids[0]);
    expect(state().workspaceHistory).toHaveLength(history);

    state().undoWorkspace();
    expect(state().selection).toEqual(before);
    expect(state().operationGroups).toEqual([{ name: "Scores", nodeIds: ids, collapsed: true }]);
  });

  it("refuses missing, separated, repeated, and overlapping members", () => {
    const third = state().resolved!.topo[2].id;
    // B lies between A and C.
    for (const invalid of [[ids[0]], [ids[0], "missing"], [ids[0], third], [ids[0], ids[0]]])
      state().createOperationGroup(invalid, "Invalid");
    state().createOperationGroup(ids, " ");
    expect(state().workspaceHistory).toHaveLength(0);
    state().createOperationGroup(ids, "Scores");
    state().createOperationGroup([ids[1], third], "Also includes scores");
    expect(state().operationGroups).toHaveLength(1);
    expect(state().workspaceHistory).toHaveLength(1);
  });

  it("refuses independent branches that share an input, and groups connected ones out of list order", () => {
    state().applyDSL("X = Tensor(8)\nA = relu(X)\nB = abs(X)\nC = add(A, B)");
    const graph = state().resolved!;
    const [a, b, c] = graph.topo.map(({ id }) => id);
    expect(operationGroupSelection(graph, [], [a, b]).reason).toContain("independent");
    state().createOperationGroup([a, b], "Independent");
    expect(state().operationGroups).toEqual([]);
    expect(state().workspaceHistory).toHaveLength(0);

    // B feeds C but does not lie between A and C, so A and C form a group.
    state().createOperationGroup([c, a], "Ends");
    expect(state().operationGroups).toEqual([{ name: "Ends", nodeIds: [a, c], collapsed: false }]);
    state().ungroupOperations(a);
    state().createOperationGroup([c, b, a], "Joined branches");
    expect(state().operationGroups).toEqual([
      { name: "Joined branches", nodeIds: [a, b, c], collapsed: false },
    ]);
  });

  it("drops saved groups that no longer fit, keeps the rest, and says so", () => {
    state().applyDSL("X = Tensor(8)\nA = relu(X)\nB = abs(X)\nC = exp(A)");
    const workspace = parseWorkspaceDocument(serializeWorkspace(state()));
    const [a, b, c] = ["A", "B", "C"].map((name) => `elementwise_${name}`);
    expect(state().resolved!.topo.map(({ id }) => id).sort()).toEqual([a, b, c]);
    const fits = { name: "Fits", nodeIds: [a, c], collapsed: true };
    expect(state().restoreWorkspace({
      ...workspace, operationGroups: [{ name: "Independent", nodeIds: [a, b], collapsed: true }, fits],
    })).toBe(true);
    expect(state().operationGroups).toEqual([fits]);
    expect(state().workspaceNotice).toBe("1 operation group no longer fits this graph and was left out.");
  });

  it("round-trips names, membership, and disclosure in workspace files", () => {
    state().createOperationGroup(ids, "Scores");
    state().toggleOperationGroup(ids[0]);
    const expected = state().operationGroups;
    const serialized = serializeWorkspace(state());
    state().applyDSL("X = Tensor(2)\nY = relu(X)");
    expect(state().operationGroups).toEqual([]);
    expect(state().restoreWorkspace(parseWorkspaceDocument(serialized))).toBe(true);
    expect(state().operationGroups).toEqual(expected);
    expect(state().workspaceHistory).toEqual([]);
    expect(state().workspaceNotice).toBeNull();

    const saved = parseWorkspaceDocument(serialized);
    expect(state().restoreWorkspace({ ...saved, operationGroups: [expected[0], expected[0]] })).toBe(true);
    expect(state().operationGroups).toEqual(expected);
    expect(state().workspaceNotice).toContain("1 operation group no longer fits");
    expect(() => parseWorkspaceDocument(serialized.replace('"collapsed": true', '"collapsed": "yes"'))).toThrow("invalid operation groups");
  });

  it("carries names through a size rerun and recovers them when a graph rewrite is undone", () => {
    state().createOperationGroup(ids, "Scores");
    const expected = state().operationGroups;
    state().applyDSL(source.replace("N = 8", "N = 16"));
    expect(state().resolved?.tensors.X.resolved).toEqual([16]);
    expect(state().operationGroups).toEqual(expected);
    state().expandNodeInPlace(ids[1]);
    expect(state().operationGroups).toEqual([]);
    state().undoWorkspace();
    expect(state().operationGroups).toEqual(expected);
    expect(state().resolved?.topo[1].id).toBe(ids[1]);
  });
});
