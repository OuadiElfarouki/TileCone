import { describe, expect, it } from "vitest";
import { EXAMPLES } from "../../../src/examples/index";
import { compileDSL } from "../../../src/parse/compiler";
import { drawnFoldsOf, foldsWithinGroups, groupHiddenTensors, groupNodeId } from "../../../src/view/graph/collapse";
import { layoutArtifact } from "../../../src/worker/layout-jobs";

const graphOf = (source: string) => compileDSL(source).resolved;
const attention = graphOf(EXAMPLES.find((example) => example.name === "Multi-head attention")!.dsl);
const Q = ["einsum_Qp", "reshape_Q4", "permute_dims_Qh"];
const collapsed = (key: string, nodeIds: readonly string[], name = "Q projection") => ({ key, name, nodeIds });

const HEADS = `
X = Tensor(16, 64)
W = Parameter(64, 64)
b = Parameter(64)
P = linear(X, W)
Pb = add(P, b)
H = reshape(Pb, [16, 4, 16])
Out = exp(H)
`;

describe("what a collapsed group hides", () => {
  it("hides tensors made and read only inside, and keeps inputs, weights and what leaves", () => {
    expect(groupHiddenTensors(attention, Q)).toEqual(["Qp", "Q4"]);
  });

  it("keeps a tensor that is also read outside the group", () => {
    const graph = graphOf("X = Tensor(8)\nA = relu(X)\nB = abs(A)\nC = add(A, B)\n");
    const [a, b] = graph.topo.map(({ id }) => id);
    expect(groupHiddenTensors(graph, [a, b])).toEqual([]);
  });

  it("hides a single-use bias with its product, and not one whose product stays outside", () => {
    const graph = graphOf(HEADS);
    const ids = graph.topo.map(({ id }) => id);
    const [linear, add] = ids;
    expect(groupHiddenTensors(graph, [linear, add])).toEqual(["P", "b"]);
    expect(groupHiddenTensors(graph, ids.slice(1, 3))).toEqual(["Pb"]);
  });
});

describe("folds at group boundaries", () => {
  it("keeps a fold within a group or outside every group, and drops one across a boundary", () => {
    const folded = ["Qp", "Q4"];
    expect(foldsWithinGroups(attention, folded, [])).toEqual(folded);
    expect(foldsWithinGroups(attention, folded, [{ nodeIds: Q }])).toEqual(folded);
    // Qp folds into reshape_Q4, which is in the group while its producer is not.
    expect(foldsWithinGroups(attention, folded, [{ nodeIds: Q.slice(1) }])).toEqual(["Q4"]);
  });

  it("keeps a product and its bias folding together", () => {
    const graph = graphOf(HEADS);
    const [linear, add] = graph.topo.map(({ id }) => id);
    expect(foldsWithinGroups(graph, ["P", "b"], [{ nodeIds: [add, graph.topo[2].id] }])).toEqual([]);
    expect(foldsWithinGroups(graph, ["P", "b"], [{ nodeIds: [linear, add] }])).toEqual(["P", "b"]);
  });

  it("leaves out of the drawn folds those a folded group hides, which change nothing drawn", () => {
    const folded = ["Qp", "Q4"];
    expect(drawnFoldsOf(attention, folded, [{ nodeIds: Q, collapsed: false }])).toEqual(folded);
    expect(drawnFoldsOf(attention, folded, [{ nodeIds: Q, collapsed: true }])).toEqual([]);
    // Whether a hidden tensor is needed, and so unfolded, makes no difference to the picture.
    expect(drawnFoldsOf(attention, ["Q4"], [{ nodeIds: Q, collapsed: true }]))
      .toEqual(drawnFoldsOf(attention, folded, [{ nodeIds: Q, collapsed: true }]));
  });

  it("draws the same layout without the folds a folded group hides", () => {
    const at = (folded: readonly string[]) => layoutArtifact(attention, 1, {}, {
      direction: "LR", folded, collapsed: [collapsed(Q[0], Q)],
    });
    const raw = ["Qp", "Q4"];
    expect(at(drawnFoldsOf(attention, raw, [{ nodeIds: Q, collapsed: true }])).nodes).toEqual(at(raw).nodes);
  });
});

describe("a collapsed group in the layout", () => {
  const layout = layoutArtifact(attention, 1, {}, {
    direction: "LR", folded: [], collapsed: [collapsed(Q[0], Q)],
  });
  const ids = layout.nodes.map(({ id }) => id);

  it("draws its operations as one node named for the group, without its inner tensors", () => {
    const node = layout.nodes.find(({ id }) => id === groupNodeId(Q[0]))!;
    expect(node).toMatchObject({ kind: "op", group: Q[0], calls: Q });
    for (const id of [...Q, "Qp", "Q4"]) expect(ids).not.toContain(id);
    for (const id of ["X", "Wq", "Qh"]) expect(ids).toContain(id);
    expect(layout.collapsed).toEqual([collapsed(Q[0], Q)]);
  });

  it("links what enters and leaves the group once each, without operand slots", () => {
    const touching = layout.links.filter(({ opId }) => opId === groupNodeId(Q[0]))
      .map(({ from, to, operandSlot }) => [from, to, operandSlot]);
    expect(touching).toEqual(expect.arrayContaining([
      ["t:X", "n:group:einsum_Qp", undefined], ["t:Wq", "n:group:einsum_Qp", undefined],
      ["n:group:einsum_Qp", "t:Qh", undefined],
    ]));
    expect(touching).toHaveLength(3);
  });

  it("draws no edge back into the group for a tensor it makes and reads", () => {
    const graph = graphOf("X = Tensor(8)\nA = relu(X)\nB = abs(A)\nC = add(A, B)\nD = exp(C)\n");
    const [a, b, c] = graph.topo.map(({ id }) => id);
    // A is read by B inside and by C outside, so it stays drawn.
    const drawn = layoutArtifact(graph, 1, {}, { direction: "LR", folded: [], collapsed: [collapsed(a, [a, b], "G")] });
    const links = drawn.links.map(({ from, to }) => `${from}>${to}`);
    expect(links).toContain(`n:group:${a}>t:A`);
    expect(links).not.toContain(`t:A>n:group:${a}`);
    expect(links).toContain(`t:A>n:${c}`);
    expect(links).toContain(`n:group:${a}>t:B`);
  });
});
