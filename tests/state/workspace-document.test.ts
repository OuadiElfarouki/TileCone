import { beforeEach, describe, expect, it } from "vitest";
import { fromBox, box } from "../../src/core/region";
import { useStore } from "../../src/state/store";
import { parseWorkspaceDocument, serializeWorkspace, sourceWorkspace, workspaceDocument } from "../../src/state/workspace-document";
import { workspaceToLink } from "../../src/state/share";
import { planReport } from "../../src/core/plan/interfaces";

const SOURCE = "A = Tensor(8, 8, dtype=float32)\nB = relu(A)\n";
const S = () => useStore.getState();
beforeEach(() => { useStore.setState(useStore.getInitialState(), true); S().applyDSL(SOURCE); });

describe("opening plain TileCone source", () => {
  it("starts on the first produced output and leaves a saved empty selection alone", () => {
    expect(S().restoreWorkspace(sourceWorkspace(SOURCE + "C = abs(A)\n"))).toBe(true);
    expect(S().selection?.parts.map(part => part.tensorId)).toEqual(["B"]);
    expect(S().direction).toBe("backward");
    expect(S().backwardRes?.tensors.has("A")).toBe(true);
    S().clearSelection();
    const saved = serializeWorkspace(S());
    expect(S().restoreWorkspace(parseWorkspaceDocument(saved))).toBe(true);
    expect(S().selection).toBeNull();
  });

  it("selects a scalar and leaves an empty result or input-only graph unselected", () => {
    expect(S().restoreWorkspace(sourceWorkspace("X = Tensor(2)\nY = sum(X)"))).toBe(true);
    expect(S().selection?.parts[0]).toMatchObject({ tensorId: "Y", box: [] });
    for (const text of ["X = Tensor(4)\nY = X[0:0]", "X = Tensor(4)"]) {
      expect(S().restoreWorkspace(sourceWorkspace(text))).toBe(true);
      expect(S().selection).toBeNull();
    }
  });

  it("rejects a comment-only file without replacing the workspace", () => {
    const before = S().resolved;
    expect(S().restoreWorkspace(sourceWorkspace("# no tensors"))).toBe(false);
    expect(S().resolved).toBe(before);
  });
});

describe("portable workspace documents", () => {
  it("restores unfinished source, disabled tiles, scope, views, placement, and plans", () => {
    S().setSelection("B", fromBox(box([0, 2], [0, 2])), "replace");
    S().setSelection("A", fromBox(box([2, 4], [2, 4])));
    S().toggleBoxHidden(1);
    S().togglePinBox(0);
    S().setViewCfg("B", { projection: false, tile: [2, 2] });
    useStore.setState({ arrangement: { direction: "TB", folded: [] } });
    S().setNodeOffset("t:B", { dx: 27, dy: -16 });
    S().setPlanTile("B", [2, 2]);
    S().selectPlanTask({ tensorId: "B", coord: [1, 1] });
    S().keepPlan(planReport(S().plan!));
    S().setInspectorTab("plan");
    S().setDraftText("unfinished λ = (");
    const expected = workspaceDocument(S());
    const saved = serializeWorkspace(S());
    S().loadExample(0);
    expect(S().restoreWorkspace(parseWorkspaceDocument(saved))).toBe(true);
    expect(workspaceDocument(S())).toEqual(expected);
    expect(S().arrangement).toEqual({ direction: "TB", folded: [] });
    expect(S().dslText).toBe(SOURCE);
    expect(S().draftText).toBe("unfinished λ = (");
    expect(S().backwardRes).not.toBeNull();
    expect(S().workspaceHistory).toEqual([]);
  });

  it("accepts raw Share JSON beyond the URL limit", () => {
    const raw = { ...workspaceToLink(S()), dsl: SOURCE + "#" + "x".repeat(12000) };
    expect(S().restoreWorkspace(parseWorkspaceDocument(JSON.stringify(raw)))).toBe(true);
  });

  it.each(["null", "[]", "{", JSON.stringify({ format: "tilecone-workspace", version: 2 })])(
    "refuses malformed or unsupported documents: %s", (text) => {
      expect(() => parseWorkspaceDocument(text)).toThrow();
    });

  it("validates tile metadata and graph-relative settings without changing the workspace", () => {
    const before = S();
    const doc = workspaceDocument(before);
    expect(() => parseWorkspaceDocument(JSON.stringify({ ...doc, scope: { hidden: [0], group: null, pinned: null } }))).toThrow();
    const badGraph = { ...doc, workspace: { ...doc.workspace, views: { absent: { projection: true, sliders: [0] } } } };
    expect(S().restoreWorkspace(parseWorkspaceDocument(JSON.stringify(badGraph)))).toBe(false);
    expect(S().graph).toBe(before.graph);
    expect(S().draftText).toBe(before.draftText);
  });
});
