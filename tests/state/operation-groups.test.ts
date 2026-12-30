import { beforeEach, describe, expect, it } from "vitest";
import { useStore } from "../../src/state/store";
import { parseWorkspaceDocument, serializeWorkspace } from "../../src/state/workspace-document";
import { fromBox } from "../../src/core/region";
import { operationGroupSelection } from "../../src/view/operation-groups";
import { EXAMPLES } from "../../src/examples";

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
    // Every edit is a step, the collapse included: it redraws the canvas.
    expect(state().workspaceHistory).toHaveLength(history + 4);

    state().undoWorkspace();
    expect(state().operationGroups).toEqual([{ name: "Attention", nodeIds: ids, collapsed: true }]);
    state().undoWorkspace();
    expect(state().operationGroups).toEqual([{ name: "Attention", nodeIds: ids, collapsed: false }]);
    state().undoWorkspace();
    expect(state().operationGroups).toEqual([{ name: "Scores", nodeIds: ids, collapsed: false }]);
    state().undoWorkspace();
    expect(state().operationGroups).toEqual([]);
    expect(state().workspaceHistory).toHaveLength(history);
    expect(state()).toMatchObject({ editBox, selectedOp });
    expect(state().resolved).toBe(resolved);
    expect(state().baseLayout).toBe(baseLayout);
    expect(state().selection).toBe(selection);
    expect(state().plan).toBe(plan);
  });

  it("undoes a collapse, then the tile edit made before it", () => {
    state().createOperationGroup(ids, "Scores");
    const before = state().selection;
    state().setSelection("B", fromBox([{ lo: 0, hi: 2 }]), "replace");
    const history = state().workspaceHistory.length;
    state().toggleOperationGroup(ids[0]);
    expect(state().workspaceHistory).toHaveLength(history + 1);

    state().undoWorkspace();
    expect(state().operationGroups).toEqual([{ name: "Scores", nodeIds: ids, collapsed: false }]);
    expect(state().selection).not.toEqual(before);
    state().undoWorkspace();
    expect(state().selection).toEqual(before);
  });

  it("selects a group apart from its operations, and forgets it when the group goes", () => {
    state().createOperationGroup(ids, "Scores");
    state().setSelectedOp(ids[1]);
    state().setSelectedGroup(ids[0]);
    expect(state()).toMatchObject({ selectedGroup: ids[0], selectedOp: null });
    state().setSelectedOp(ids[1]);
    expect(state()).toMatchObject({ selectedGroup: null, selectedOp: ids[1] });
    state().setSelectedGroup(ids[0]);
    // A tile chooses the operation that writes it, which ends the group selection.
    state().setSelection("B", fromBox([{ lo: 0, hi: 2 }]), "replace");
    expect(state().selectedGroup).toBeNull();
    state().setSelectedGroup(ids[0]);
    state().ungroupOperations(ids[0]);
    expect(state().selectedGroup).toBeNull();
    state().undoWorkspace();
    state().setSelectedGroup(ids[0]);
    // Undoing the tile edit keeps the group; undoing its creation removes it.
    state().undoWorkspace();
    expect(state().selectedGroup).toBe(ids[0]);
    state().undoWorkspace();
    expect(state().operationGroups).toEqual([]);
    expect(state().selectedGroup).toBeNull();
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
    expect(state().workspaceNotice).toBe('Operation group "Independent" no longer fits the graph and was removed.');
  });

  it("round-trips names, membership, and disclosure in workspace files", () => {
    state().createOperationGroup(ids, "Scores");
    state().toggleOperationGroup(ids[0]);
    const expected = state().operationGroups;
    const serialized = serializeWorkspace(state());
    state().applyDSL("X = Tensor(2)\nY = relu(X)");
    expect(state().operationGroups).toEqual([]);
    expect(state().workspaceNotice).toBe('Operation group "Scores" no longer fits the graph and was removed.');
    useStore.setState({ workspaceNotice: null });
    expect(state().restoreWorkspace(parseWorkspaceDocument(serialized))).toBe(true);
    expect(state().operationGroups).toEqual(expected);
    expect(state().workspaceHistory).toEqual([]);
    expect(state().workspaceNotice).toBeNull();

    const saved = parseWorkspaceDocument(serialized);
    expect(state().restoreWorkspace({ ...saved, operationGroups: [expected[0], expected[0]] })).toBe(true);
    expect(state().operationGroups).toEqual(expected);
    expect(state().workspaceNotice).toBe('Operation group "Scores" no longer fits the graph and was removed.');
    // Groups travel inside the embedded link, whose validation refuses the whole document.
    expect(serialized).toContain('"c": true');
    expect(() => parseWorkspaceDocument(serialized.replace('"c": true', '"c": "yes"'))).toThrow("invalid tiles or settings");
  });

  it("carries names through a size rerun and recovers them when a graph rewrite is undone", () => {
    state().createOperationGroup(ids, "Scores");
    const expected = state().operationGroups;
    state().applyDSL(source.replace("N = 8", "N = 16"));
    expect(state().resolved?.tensors.X.resolved).toEqual([16]);
    expect(state().operationGroups).toEqual(expected);
    state().expandNodeInPlace(ids[1]);
    expect(state().operationGroups).toEqual([]);
    expect(state().workspaceNotice).toBe('Operation group "Scores" no longer fits the graph and was removed.');
    state().undoWorkspace();
    expect(state().operationGroups).toEqual(expected);
    expect(state().resolved?.topo[1].id).toBe(ids[1]);
  });

  it("keeps groups without the substituted operation through a substitution", () => {
    const [, , c, d] = state().resolved!.topo.map(({ id }) => id);
    state().createOperationGroup([c, d], "Tail");
    const expected = state().operationGroups;
    state().expandNodeInPlace(ids[1]);
    expect(state().resolved!.topo.length).toBeGreaterThan(4);
    expect(state().operationGroups).toEqual(expected);
    expect(state().workspaceNotice).toBeNull();
  });

  it("keeps groups that still fit through an edit of the source, and names those removed", () => {
    const [, , c, d] = state().resolved!.topo.map(({ id }) => id);
    state().createOperationGroup(ids, "Scores");
    state().createOperationGroup([c, d], "Tail");
    state().applyDSL(`${source}E = abs(D)\n`);
    expect(state().operationGroups.map(({ name }) => name)).toEqual(["Scores", "Tail"]);
    expect(state().workspaceNotice).toBeNull();

    state().applyDSL(source.replace("C = abs(B)\nD = exp(C)\n", "C = abs(B)\n"));
    expect(state().operationGroups.map(({ name }) => name)).toEqual(["Scores"]);
    expect(state().workspaceNotice).toBe('Operation group "Tail" no longer fits the graph and was removed.');
  });

  it("starts an example without groups even where its operation IDs would fit", () => {
    const attention = EXAMPLES.find((example) => example.name === "Multi-head attention")!;
    const decode = EXAMPLES.find((example) => example.name === "KV-cache decode step")!;
    state().applyDSL(attention.dsl);
    const k = ["einsum_Kp", "reshape_K4", "permute_dims_Kh"];
    state().createOperationGroup(k, "K projection");
    expect(state().operationGroups).toHaveLength(1);
    state().applyDSL(decode.dsl);
    expect(k.every((id) => state().resolved!.topo.some((node) => node.id === id))).toBe(true);
    expect(state().operationGroups).toEqual([]);
  });

  it("restores a moved group node, and drops the offset of a group that is gone", () => {
    state().createOperationGroup(ids, "Scores");
    state().toggleOperationGroup(ids[0]);
    const key = `n:group:${ids[0]}`;
    useStore.setState({ nodeOffsets: { [key]: { dx: 10, dy: 5 } } });
    const saved = serializeWorkspace(state());
    expect(state().restoreWorkspace(parseWorkspaceDocument(saved))).toBe(true);
    expect(state().nodeOffsets[key]).toEqual({ dx: 10, dy: 5 });

    state().ungroupOperations(ids[0]);
    expect(state().restoreWorkspace(parseWorkspaceDocument(serializeWorkspace(state())))).toBe(true);
    expect(state().operationGroups).toEqual([]);
    expect(state().nodeOffsets[key]).toBeUndefined();
  });

  it("starts a new group at its laid-out place, not where an ungrouped one was moved", () => {
    state().createOperationGroup(ids, "Scores");
    const key = `n:group:${ids[0]}`;
    useStore.setState({ nodeOffsets: { [key]: { dx: 10, dy: 5 } } });
    state().ungroupOperations(ids[0]);
    expect(state().nodeOffsets[key]).toEqual({ dx: 10, dy: 5 });
    state().createOperationGroup(ids, "Again");
    expect(state().nodeOffsets[key]).toBeUndefined();
  });

  it("forgets the old node's move also where only a placement's part of it is left", () => {
    state().createOperationGroup(ids, "Scores");
    const key = `n:group:${ids[0]}`;
    useStore.setState({ nodeOffsets: { [key]: { dx: 30, dy: 0 } } });
    state().ungroupOperations(ids[0]);
    // The canvas places the operations, among which the group's node is not drawn.
    state().carryPlacement({});
    expect(state().placementOffsets[key]).toEqual({ dx: -30, dy: 0 });
    state().createOperationGroup(ids, "Again");
    expect(state().placementOffsets[key]).toBeUndefined();
    useStore.setState({ arrangement: { direction: "LR", folded: [] } });
    state().carryPlacement({ "t:X": { dx: 1, dy: 0 } });
    state().setFolded(["t"]);
    expect(state().nodeOffsets[key]).toBeUndefined();
  });
});

describe("operation marks", () => {
  const marks = () => state().operationMarks.ids;
  const C = "elementwise_C", D = "elementwise_D";

  it("are kept apart from the probe and from undo", () => {
    state().setSelectedOp(ids[0]);
    state().seedOperationMarks([ids[0]]);
    state().toggleOperationMarks([ids[1]]);
    expect(marks()).toEqual(ids);
    expect(state().selectedOp).toBe(ids[0]);
    expect(state().workspaceHistory).toHaveLength(0);
  });

  it("do not take in a probe that was dismissed before the next Ctrl/Cmd-click", () => {
    state().setSelectedOp(ids[0]);
    state().seedOperationMarks([ids[0]]);
    // A click away clears the probe and the marks with their seed.
    state().setSelectedOp(null);
    state().clearOperationMarks(true);
    state().toggleOperationMarks([C]);
    expect(marks()).toEqual([C]);
    // A probe cleared some other way leaves a seed that no longer counts.
    state().clearOperationMarks(true);
    state().setSelectedOp(ids[0]);
    state().seedOperationMarks([ids[0]]);
    state().setSelectedOp(null);
    state().toggleOperationMarks([C]);
    expect(marks()).toEqual([C]);
  });

  it("are dropped alone by Escape, which keeps where a range starts", () => {
    state().setSelectedOp(ids[0]);
    state().seedOperationMarks([ids[0]]);
    state().toggleOperationMarks([C]);
    state().clearOperationMarks();
    expect(marks()).toEqual([]);
    expect(state().operationMarks.anchor).toEqual([C]);
  });

  it("start no range from a probe that was dismissed", () => {
    state().setSelectedOp(ids[0]);
    state().seedOperationMarks([ids[0]]);
    // Escape with nothing marked lets go of the probe.
    state().setSelectedOp(null);
    state().markOperationRange([C], false, "list");
    expect(marks()).toEqual([C]);
  });

  it("mark the operations between the anchor and a Shift-click", () => {
    state().toggleOperationMarks([ids[0]]);
    state().markOperationRange([D], false, "list");
    expect(marks()).toEqual([ids[0], ids[1], C, D]);
  });

  it("become the group, and are cleared by ungrouping", () => {
    state().toggleOperationMarks(ids);
    state().createOperationGroup(marks(), "G");
    expect(marks()).toEqual([]);
    state().toggleOperationMarks([C, D]);
    state().ungroupOperations(ids[0]);
    expect(marks()).toEqual([]);
  });

  it("of a group's members go when it is folded, by its arrow or by undo", () => {
    state().createOperationGroup(ids, "G");
    state().toggleOperationMarks([ids[0], C]);
    state().toggleOperationGroup(ids[0]);
    expect(marks()).toEqual([C]);
    state().toggleOperationGroup(ids[0]);
    state().toggleOperationMarks([ids[0]]);
    state().undoWorkspace();
    expect(state().operationGroups[0].collapsed).toBe(true);
    expect(marks()).toEqual([C]);
  });

  it("keep a folded group marked as a whole through an unrelated undo", () => {
    state().createOperationGroup(ids, "G");
    state().toggleOperationGroup(ids[0]);
    state().createOperationGroup([C, D], "H");
    state().toggleOperationMarks(ids);
    state().undoWorkspace();
    expect(marks()).toEqual(ids);
  });

  it("are cleared when the graph changes", () => {
    state().toggleOperationMarks(ids);
    state().applyDSL(source.replace("exp(C)", "abs(C)"));
    expect(marks()).toEqual([]);
  });
});

