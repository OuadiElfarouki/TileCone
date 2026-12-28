import { describe, expect, it } from "vitest";
import { executeQuery } from "../../../src/core/executor";
import { graphOutputs } from "../../../src/core/graph";
import { planReport } from "../../../src/core/plan/interfaces";
import { tilePlan } from "../../../src/core/plan/plan";
import { fromBox } from "../../../src/core/region";
import { EXAMPLES } from "../../../src/examples/index";
import { compileDSL } from "../../../src/parse/compiler";
import { foldTargets, hiddenTensors } from "../../../src/view/graph/folds";
import { layoutArtifact } from "../../../src/worker/layout-jobs";

const exported = import.meta.glob("../../fixtures/pytorch/*.tc", {
  query: "?raw", import: "default", eager: true,
}) as Record<string, string>;
const programs: [string, string][] = [
  ...EXAMPLES.map((example): [string, string] => [example.name, example.dsl]),
  ...Object.entries(exported).map(([path, source]): [string, string] => [path, source]),
];

describe("analysis is independent of the folded picture", () => {
  it.each(programs)("preserves regions and plan costs for %s", (_name, source) => {
    const graph = compileDSL(source).resolved;
    const output = graphOutputs(graph)[0];
    expect(output).toBeDefined();
    // A whole-output task keeps the test bounded even for the large built-in examples.
    const tile = output.resolved.map((extent) => Math.max(1, extent));
    const region = fromBox(output.resolved.map((extent) => ({ lo: 0, hi: extent })));
    const plan = tilePlan(graph, { [output.id]: tile });
    const before = structuredClone({
      graph,
      query: executeQuery(graph, { tensorId: output.id, region, direction: "both" }),
      report: planReport(plan),
    });
    const all = [...foldTargets(graph).keys()];
    const layout = layoutArtifact(graph, 1, {}, { direction: "TB", folded: all });
    expect(layout.folded).toEqual(all);
    expect(graph).toEqual(before.graph);
    expect(executeQuery(graph, { tensorId: output.id, region, direction: "both" })).toEqual(before.query);
    expect(planReport(plan)).toEqual(before.report);
    // Unfolding must leave the same analysis after a second layout too.
    layoutArtifact(graph, 1, {}, { direction: "LR", folded: [] });
    expect(planReport(plan)).toEqual(before.report);
  }, 30000);

  it("shows Q, K and V in the coordinate system used by attention", () => {
    const source = exported["../../fixtures/pytorch/multi_head.tc"];
    expect(source).toBeDefined();
    const graph = compileDSL(source).resolved;
    const candidates = [...foldTargets(graph).keys()];
    const layout = layoutArtifact(graph, 1, {}, { direction: "TB", folded: candidates });
    const visible = new Set(layout.nodes.filter((node) => node.kind === "tensor").map((node) => node.id));
    for (const id of ["permute_dims_1", "permute_dims_2", "permute_dims_3"]) {
      expect(graph.tensors[id].resolved).toEqual([2, 2, 3, 2]);
      expect(visible.has(id), id).toBe(true);
    }
    expect(layout.folded).toContain("permute_dims_4");
    // A user selection, materialization or replay target reveals a folded tensor.
    for (const id of ["reshape_1", "linear_1", "q_bias"]) {
      expect(candidates).toContain(id);
      expect(hiddenTensors(graph, candidates, [id], {}, new Set())).not.toContain(id);
      expect(hiddenTensors(graph, candidates, [], { [id]: graph.tensors[id].resolved }, new Set())).not.toContain(id);
      expect(hiddenTensors(graph, candidates, [], {}, new Set([id]))).not.toContain(id);
    }
  });
});
