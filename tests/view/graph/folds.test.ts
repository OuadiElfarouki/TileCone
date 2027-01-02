import { describe, expect, it } from "vitest";
import { opLabel } from "../../../src/core/ops/index";
import { EXAMPLES } from "../../../src/examples/index";
import { compileDSL } from "../../../src/parse/compiler";
import { useStore } from "../../../src/state/store";
import { decodeWorkspace, encodeWorkspace, linkToRestore, workspaceToLink } from "../../../src/state/share";
import { parseWorkspaceDocument, sameSavedWorkspace, serializeWorkspace } from "../../../src/state/workspace-document";
import { leastExtents } from "../../../src/view/graph/base-layout";
import { foldedCalls, foldTargets, hiddenTensors, mainCall } from "../../../src/view/graph/folds";
import { FOLD_BELOW, READABLE_FIT, referenceFit } from "../../../src/view/graph/viewport";
import { tensorCardSize } from "../../../src/view/tensor/card-size";
import { planesOf } from "../../../src/view/tensor/seeds";
import { graphScale } from "../../../src/view/tensor/tiling";
import { layoutArtifact } from "../../../src/worker/layout-jobs";

const exported = import.meta.glob("../../fixtures/pytorch/*.tc", { query: "?raw", import: "default", eager: true }) as Record<string, string>;
const PROGRAMS: [string, string][] = [
  ...EXAMPLES.map((example): [string, string] => [example.name, example.dsl]),
  ...Object.entries(exported).map(([file, source]): [string, string] => [file.split("/").pop()!, source]),
];
const S = () => useStore.getState();
const graphOf = (source: string) => compileDSL(source).resolved;
const foldable = (source: string) => [...foldTargets(graphOf(source)).keys()].sort();

const HEADS = `
X = Tensor(16, 64)
W = Parameter(64, 64)
b = Parameter(64)
P = linear(X, W)
Pb = add(P, b)
H = reshape(Pb, [16, 4, 16])
`;

describe("which tensors fold", () => {
  it("keeps the last tensor of a chain of views", () =>
    expect(foldable(`${HEADS}Q = permute_dims(H, [1, 0, 2])\nOut = exp(Q)\n`)).toEqual(["H", "P", "Pb", "b"]));

  it("folds a swap of the last two axes into the contraction, and shows what it swaps", () =>
    expect(foldable(`${HEADS}K = permute_dims(H, [1, 0, 2])\nKt = permute_dims(K, [0, 2, 1])\nS = matmul(K, Kt)\n`))
      // K has two readers here, so it could not fold in any case.
      .toEqual(["H", "Kt", "P", "Pb", "b"]));

  it("shows the source of a swap even when the swap is its only reader", () =>
    expect(foldable("X = Tensor(4, 8)\nY = Tensor(5, 8)\nA = relu(X)\nT = permute_dims(A, [1, 0])\nZ = matmul(Y, T)\n")).toEqual(["T"]));

  it("folds a swap that nothing contracts like any other view", () =>
    expect(foldable("X = Tensor(4, 8)\nA = relu(X)\nT = permute_dims(A, [1, 0])\nZ = exp(T)\n")).toEqual(["A"]));

  it("takes a bias on either side, and only a vector added to a contraction", () => {
    const base = "X = Tensor(4, 8)\nW = Parameter(8, 8)\nb = Parameter(8)\nM = Parameter(4, 8)\nP = matmul(X, W)\n";
    expect(foldable(`${base}Y = add(b, P)\n`)).toEqual(["P", "b"]);
    expect(foldable(`${base}Y = add(P, M)\n`)).toEqual([]);
    expect(foldable(`${base}R = relu(X)\nY = add(R, b)\n`)).toEqual([]);
    expect(foldable(`${base}Y = add(P, b)\nZ = add(Y, b)\n`)).toEqual([]);
  });

  it("never folds other inputs, outputs or a tensor with several readers", () => {
    for (const [name, source] of PROGRAMS) {
      const graph = graphOf(source);
      for (const id of foldTargets(graph).keys()) {
        const { producer, resolved } = graph.tensors[id];
        expect(graph.consumers[id], `${name} ${id}`).toHaveLength(1);
        expect(!!producer || resolved.length === 1, `${name} ${id}`).toBe(true);
      }
    }
  });
});

describe("the folded picture", () => {
  it.each(PROGRAMS)("%s draws every call once and joins only what it draws", (_name, source) => {
    const graph = graphOf(source);
    const folded = [...foldTargets(graph).keys()];
    for (const hidden of [folded, folded.filter((_, i) => i % 2 === 0)]) {
      const layout = layoutArtifact(graph, 1, {}, { direction: "TB", folded: hidden });
      const drawn = new Set(layout.nodes.map((node) => `${node.kind === "op" ? "n" : "t"}:${node.id}`));
      const calls = layout.nodes.filter((node) => node.kind === "op").flatMap((node) => node.calls ?? [node.id]);
      expect(calls.sort()).toEqual(graph.nodes.map((node) => node.id).sort());
      expect(layout.nodes.filter((node) => node.kind === "tensor").map((node) => node.id).sort())
        .toEqual(Object.keys(graph.tensors).filter((id) => !layout.folded.includes(id)).sort());
      expect(hidden).toEqual(expect.arrayContaining([...layout.folded]));
      if (hidden === folded) expect(layout.folded).toEqual(folded);
      for (const link of layout.links) expect(drawn.has(link.from) && drawn.has(link.to)).toBe(true);
    }
  });

  it("names a folded operation by what it computes, and an operand by its place there", () => {
    const graph = graphOf(`${HEADS}K = permute_dims(H, [1, 0, 2])\nKt = permute_dims(K, [0, 2, 1])\nD = Tensor(4, 16, 16)\nS = matmul(D, Kt)\n`);
    const folded = [...foldTargets(graph).keys()];
    const names = [...foldedCalls(graph, new Set(folded)).values()].map((calls) => `${opLabel(mainCall(calls))} ${calls.length}`);
    expect(names).toEqual(["linear 4", "matmul 2"]);
    const { links } = layoutArtifact(graph, 1, {}, { direction: "LR", folded });
    expect(links.find((link) => link.tensorId === "K" && link.to.startsWith("n:") && link.from === "t:K")?.operandSlot).toBe(1);
  });

  it("folds by itself only a graph too long to read whole", () => {
    const of = (name: string) => {
      const graph = graphOf(EXAMPLES.find((example) => example.name === name)!.dsl);
      return layoutArtifact(graph, S().graphPx).folded.length;
    };
    expect(of("Multi-head attention")).toBe(8);
    expect(foldable(EXAMPLES.find((example) => example.name === "Reshape trap")?.dsl ?? "X = Tensor(1)\nY = relu(X)\n").length).toBeGreaterThan(0);
    expect(of("Reshape trap")).toBe(0);
  });

  it("shows a folded tensor while a tile or the plan is about it", () =>
    {
      const graph = graphOf("X = Tensor(8)\n" + ["A", "B", "C", "D"].map((id) => `${id} = relu(X)\nV${id} = reshape(${id}, [2, 4])\n`).join(""));
      expect(hiddenTensors(graph, ["A", "B", "C", "D"], ["A"], { B: [4] }, new Set(["C"]))).toEqual(["D"]);
    });

  it("shows a product and its bias together, whichever of them is asked for", () => {
    const graph = graphOf(HEADS);
    expect(hiddenTensors(graph, ["P", "b", "Pb"], ["P"], {}, new Set())).toEqual(["Pb"]);
    expect(hiddenTensors(graph, ["P", "b", "Pb"], ["b"], {}, new Set())).toEqual(["Pb"]);
    // A link can name one half too.
    for (const half of ["P", "b"])
      expect(layoutArtifact(graph, 1, {}, { direction: "LR", folded: [half] }).folded).toEqual([]);
  });
});

describe("choosing how to draw a graph", () => {
  const rows = (n: number, row: (i: number, before: string) => string) =>
    `X = Tensor(64, 64)\n${Array.from({ length: n }, (_, i) => row(i, i ? `D${i - 1}` : "X")).join("")}`;
  const SHAPES: [string, string][] = [
    ...[2, 4, 5, 6, 8, 24].map((n): [string, string] => [`a chain of ${n}`, rows(n, (i, x) => `D${i} = ${i % 2 ? `relu(${x})` : `permute_dims(${x}, [1, 0])`}\n`)]),
    ...[1, 2, 3, 4, 10].map((n): [string, string] => [`${n} diamonds`, rows(n, (i, x) => `A${i} = relu(${x})\nB${i} = permute_dims(${x}, [1, 0])\nD${i} = add(A${i}, B${i})\n`)]),
    ["separate chains", Array.from({ length: 16 }, (_, i) => `X${i} = Tensor(8, 8)\nR${i} = reshape(X${i}, [64])\nY${i} = relu(R${i})\n`).join("")],
    ["a split", "X = Tensor(8, 64)\nA, B = split(X, [32, 32], axis=1)\nC = reshape(A, [256])\nD = reshape(B, [256])\nE = add(C, D)\n"],
    ["a scalar, and an input nothing reads", "X = Tensor(8, 8)\nU = Tensor(4096, 2)\nY = relu(X)\nS = sum(Y)\nT = exp(S)\n"],
  ];

  it.each([...PROGRAMS, ...SHAPES])("is the same as trying every placement, for %s", (_name, source) => {
    const graph = graphOf(source), px = graphScale(planesOf(graph));
    const placed = (direction: "LR" | "TB", folded: string[]) => layoutArtifact(graph, px, {}, { direction, folded });
    const fitting = (folded: string[]) => {
      const across = placed("LR", folded), down = placed("TB", folded);
      return referenceFit(across) < READABLE_FIT && referenceFit(down) >= 1.15 * referenceFit(across) ? down : across;
    };
    const whole = fitting([]), targets = [...foldTargets(graph).keys()];
    expect(layoutArtifact(graph, px)).toEqual(referenceFit(whole) >= FOLD_BELOW || !targets.length ? whole : fitting(targets));
    // The bound that spares a long graph the first two is never more than what they take.
    const { across, down } = leastExtents(graph, (tensor) => tensorCardSize(tensor, px));
    expect(across).toBeLessThanOrEqual(placed("LR", []).width);
    expect(down).toBeLessThanOrEqual(placed("TB", []).height);
  });
});

describe("folding and moved cards", () => {
  const load = () => {
    S().applyDSL(`${HEADS}Q = exp(H)\n`);
    useStore.setState({ arrangement: { direction: "LR", folded: [] } });
  };

  it("keeps what the reader moved, hidden cards included", () => {
    load();
    S().setNodeOffset("t:Pb", { dx: 30, dy: 5 });
    S().setFolded(["Pb"]);
    S().setFolded([]);
    expect(S().nodeOffsets["t:Pb"]).toEqual({ dx: 30, dy: 5 });
  });

  it("drops offsets that only held one layout in place, until undo", () => {
    load();
    S().carryPlacement({ "t:Pb": { dx: 900, dy: 0 } });
    S().setFolded(["Pb"]);
    expect(Object.keys(S().nodeOffsets)).toEqual([]);
    S().undoWorkspace();
    expect(S().nodeOffsets["t:Pb"]).toEqual({ dx: 900, dy: 0 });
    expect(S().placementOffsets["t:Pb"]).toEqual({ dx: 900, dy: 0 });
  });

  it("keeps what the reader moved through a placement held in place, before it and after", () => {
    load();
    S().setNodeOffset("t:Q", { dx: 40, dy: 7 });
    // Q is held 100 further along on another layout, then moved again by hand.
    S().carryPlacement({ "t:Q": { dx: 140, dy: 7 }, "t:H": { dx: 100, dy: 0 } });
    S().setNodeOffset("t:Q", { dx: 140, dy: 27 });
    S().setFolded(["Pb"]);
    expect(S().nodeOffsets).toEqual({ "t:Q": { dx: 40, dy: 27 } });
    expect(S().placementOffsets).toEqual({});
  });

  it("resets a move that a placement cancels out, so folding does not bring it back", () => {
    load();
    S().carryPlacement({ "t:Q": { dx: 100, dy: 0 } });
    S().setNodeOffset("t:Q", { dx: 0, dy: 0 });
    expect(S().nodeOffsets).toEqual({});
    const depth = S().workspaceHistory.length;
    S().resetNodeLayout();
    expect(S().workspaceHistory).toHaveLength(depth + 1);
    S().setFolded(["Pb"]);
    expect(S().nodeOffsets).toEqual({});
  });

  it("keeps the move of a card that a group folded over", () => {
    load();
    S().setNodeOffset("t:Pb", { dx: 30, dy: 5 });
    S().carryPlacement({ "t:Q": { dx: 100, dy: 0 } });
    expect(S().nodeOffsets["t:Pb"]).toBeUndefined();
    S().setFolded(["b"]);
    expect(S().nodeOffsets).toEqual({ "t:Pb": { dx: 30, dy: 5 } });
  });

  it.each(["a file", "a link"])("keeps the two apart through %s, a hidden card's move included", (through) => {
    load();
    S().setNodeOffsets({ "t:Q": { dx: 30, dy: 0 }, "t:Pb": { dx: 12, dy: 0 } });
    S().carryPlacement({ "t:Q": { dx: 130, dy: 0 }, "t:H": { dx: 100, dy: 0 } });
    const { placementOffsets } = S();
    const saved = through === "a file" ? parseWorkspaceDocument(serializeWorkspace(S()))
      : linkToRestore(decodeWorkspace(`#s=${encodeWorkspace(workspaceToLink(S()))}`)!);
    S().loadExample(0);
    expect(S().restoreWorkspace(saved)).toBe(true);
    expect(S().nodeOffsets).toEqual({ "t:Q": { dx: 130, dy: 0 }, "t:H": { dx: 100, dy: 0 } });
    expect(S().placementOffsets).toEqual(placementOffsets);
    S().setFolded(["b"]);
    expect(S().nodeOffsets).toEqual({ "t:Q": { dx: 30, dy: 0 }, "t:Pb": { dx: 12, dy: 0 } });
  });

  it("saves again when only the split changed", () => {
    load();
    S().setNodeOffset("t:Q", { dx: 30, dy: 0 });
    const before = S();
    useStore.setState({ placementOffsets: { "t:Q": { dx: 30, dy: 0 } } });
    expect(sameSavedWorkspace(before, S())).toBe(false);
  });

  it("does not reopen on folding what tidying closed, and keeps the rest of the move", () => {
    load();
    S().setNodeOffset("t:Q", { dx: 500, dy: 500 });
    S().tidyNodeLayout({ "t:Q": { dx: 60, dy: 500 }, "t:H": { dx: -20, dy: 0 } });
    S().setFolded(["Pb"]);
    expect(S().nodeOffsets).toEqual({ "t:Q": { dx: 60, dy: 500 } });
  });
});

describe("folding and the figures", () => {
  it.each(PROGRAMS.filter(([, source]) => foldable(source).length))("%s: folding changes nothing but the picture", (_name, source) => {
    S().applyDSL(source);
    const { resolved } = S();
    const output = Object.values(resolved!.tensors).find((tensor) => !(resolved!.consumers[tensor.id] ?? []).length)!;
    S().setSelection(output.id, { boxes: [output.resolved.map((extent) => ({ lo: 0, hi: Math.ceil(extent / 2) }))], exact: true, reasons: [] }, "replace");
    S().setPlanTile(output.id, output.resolved.map((extent) => Math.ceil(extent / 2)));
    useStore.setState({ arrangement: { direction: "TB", folded: [] } });
    const before = { ...S() };
    expect(before.backwardRes && before.plan).toBeTruthy();
    S().setFolded([...foldTargets(resolved!).keys()]);
    const after = S() as unknown as Record<string, unknown>;
    const changed = Object.entries(before).filter(([key, value]) => after[key] !== value).map(([key]) => key);
    expect(changed.filter((key) => !["arrangement", "workspaceHistory", "preview"].includes(key))).toEqual([]);
    S().undoWorkspace();
    expect(S().arrangement?.folded).toEqual([]);
  });
});
