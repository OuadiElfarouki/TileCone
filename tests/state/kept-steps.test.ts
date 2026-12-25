import { expect, it } from "vitest";
import { planReport } from "../../src/core/plan/interfaces";
import { useStore } from "../../src/state/store";
import { encodeWorkspace, decodeWorkspace, linkToRestore, workspaceToLink } from "../../src/state/share";
import { parseWorkspaceDocument, serializeWorkspace } from "../../src/state/workspace-document";

const state = () => useStore.getState();
it("compares step choices independently of the tiling and restores them transactionally", () => {
  state().applyDSL('A = Tensor(8, 8, 8, dtype=float16)\nY = einsum("ijk->i", A)');
  state().setPlanTile("Y", [4]);
  const keep = () => state().keepPlan(planReport(state().plan!));
  keep();
  const spec = { chunk: { j: 4 }, order: ["k", "j"], accumulator: "f16" as const };
  state().setPlanSteps("Y", spec);
  keep();
  expect(state().keptPlans).toHaveLength(2);
  state().restoreKeptPlan(1);
  expect(state().planSteps).toEqual({});
  state().undoWorkspace();
  expect(state().planSteps.Y).toEqual(spec);
  const link = workspaceToLink(state());
  const file = serializeWorkspace(state());
  for (const restore of [linkToRestore(decodeWorkspace("#s=" + encodeWorkspace(link))!), parseWorkspaceDocument(file)]) {
    state().loadExample(0);
    expect(state().restoreWorkspace(restore)).toBe(true);
    state().restoreKeptPlan(1);
    expect(state().planSteps).toEqual({});
    state().restoreKeptPlan(2);
    expect(state().planSteps.Y).toEqual(spec);
    const before = state().resolved;
    expect(state().restoreWorkspace({ ...restore, keptSteps: [{}, { Y: { chunk: { wrong: 1 } } }] })).toBe(false);
    expect(state().resolved).toBe(before);
  }
  expect(decodeWorkspace("#s=" + encodeWorkspace({ ...link, keptSteps: [{}] }))).toBeNull();
});
