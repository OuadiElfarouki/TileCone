import { beforeEach, describe, expect, it } from "vitest";
import { planReport } from "../../src/core/plan/interfaces";
import { followOptions } from "../../src/state/plan";
import { decodeWorkspace, encodeWorkspace, linkToRestore, workspaceToLink } from "../../src/state/share";
import { useStore } from "../../src/state/store";
import { parseWorkspaceDocument, serializeWorkspace } from "../../src/state/workspace-document";

const S = () => useStore.getState();

/* matmul -> relu -> relu: each tensor reads the one before it element for
   element, so a follower's tile is its consumer's. */
const CHAIN = `A = Tensor(128, 32)
B = Tensor(32, 64)
H = matmul(A, B)
G = relu(H)
Y = relu(G)
`;

beforeEach(() => {
  S().applyDSL(CHAIN);
});

describe("who sets a tile", () => {
  it("keeps a tile chosen by hand when it equals what the consumer gives", () => {
    S().setPlanTileAt("Y", [64, 32], [0, 0]);
    expect(S().planTiles.G).toEqual([64, 32]);
    expect(S().planLinks).toEqual({ G: "Y" });
    S().setPlanTile("G", [8, 32]);
    expect(S().planLinks).toEqual({});
    // Y now gives G the extents G was set to, which says nothing about intent.
    S().setPlanTile("Y", [8, 32]);
    S().setPlanTile("Y", [32, 32]);
    expect(S().planTiles.G).toEqual([8, 32]);
  });

  it("follows again on request, and is fixed by confirming its own tile", () => {
    S().setPlanTileAt("Y", [64, 32], [0, 0]);
    S().setPlanTile("G", [8, 32]);
    S().setPlanFollow("G", "Y");
    expect(S().planTiles.G).toEqual([64, 32]);
    S().setPlanTile("Y", [16, 32]);
    expect(S().planTiles.G).toEqual([16, 32]);
    const undo = S().workspaceHistory.length;
    S().setPlanTile("G", [16, 32]);
    expect(S().planLinks).toEqual({});
    expect(S().planTiles.G).toEqual([16, 32]);
    expect(S().workspaceHistory).toHaveLength(undo + 1);
    S().setPlanFollow("G", "Y");
    S().setPlanFollow("G", null);
    expect(S().planLinks).toEqual({});
    expect(S().planTiles.G).toEqual([16, 32]);
  });

  it("moves a chain of followers, and fixes the followers of a tensor no longer tiled", () => {
    S().setPlanTileAt("Y", [64, 32], [0, 0]);
    // Only the direct operand is tiled; H is fused into G's tasks, and can follow G.
    expect(S().planTiles.H).toBeUndefined();
    expect(followOptions(S().plan!, "H")).toEqual(["G"]);
    S().setPlanFollow("H", "G");
    expect(S().planLinks).toEqual({ G: "Y", H: "G" });
    S().setPlanTile("Y", [16, 64]);
    expect(S().planTiles).toMatchObject({ Y: [16, 64], G: [16, 64], H: [16, 64] });
    S().setPlanTile("Y", null);
    expect(S().planTiles).toEqual({ G: [16, 64], H: [16, 64] });
    expect(S().planLinks).toEqual({ H: "G" });
  });

  it("keeps a tensor fused on purpose through a consumer's next first division", () => {
    S().setPlanTileAt("Y", [64, 32], [0, 0]);
    S().setPlanTile("G", null);
    expect(S().planLinks).toEqual({ G: null });
    S().setPlanTile("Y", null);
    S().setPlanTileAt("Y", [64, 32], [0, 0]);
    expect(S().planTiles).toEqual({ Y: [64, 32] });
    // Following is G's first division, so its own operand follows it, as a
    // click on G would have done.
    S().setPlanFollow("G", "Y");
    expect(S().planTiles).toEqual({ Y: [64, 32], G: [64, 32], H: [64, 32] });
    expect(S().planLinks).toEqual({ G: "Y", H: "G" });
  });

  it("gives the same plan from the panel's form and from the canvas", () => {
    S().createPlanTile("Y", [64, 32]);
    const form = { tiles: S().planTiles, links: S().planLinks };
    S().applyDSL(CHAIN);
    S().setPlanTileAt("Y", [64, 32], [0, 0]);
    expect({ tiles: S().planTiles, links: S().planLinks }).toEqual(form);
  });

  it("undoes an ownership change with the tiles", () => {
    S().setPlanTileAt("Y", [64, 32], [0, 0]);
    S().setPlanTile("G", [8, 32]);
    S().undoWorkspace();
    expect(S().planTiles.G).toEqual([64, 32]);
    expect(S().planLinks).toEqual({ G: "Y" });
    S().setPlanFollow("G", null);
    S().undoWorkspace();
    expect(S().planLinks).toEqual({ G: "Y" });
  });
});

describe("links saved and restored", () => {
  it("travel in share links and workspace files, with kept plans", () => {
    S().setPlanTileAt("Y", [64, 32], [0, 0]);
    S().keepPlan(planReport(S().plan!));
    S().setPlanTile("G", [8, 32]);
    const link = workspaceToLink(S());
    const file = serializeWorkspace(S());
    for (const restore of [linkToRestore(decodeWorkspace("#s=" + encodeWorkspace(link))!), parseWorkspaceDocument(file)]) {
      S().loadExample(0);
      expect(S().restoreWorkspace(restore)).toBe(true);
      expect(S().planLinks).toEqual({});
      S().restoreKeptPlan(1);
      expect(S().planLinks).toEqual({ G: "Y" });
      S().setPlanTile("Y", [16, 32]);
      expect(S().planTiles.G).toEqual([16, 32]);
    }
  });

  it.each([true, false])("restores ownership alone, including a kept follower = %s", (follows) => {
    S().setPlanTileAt("Y", [16, 16], [33, 18]);
    if (!follows) S().setPlanFollow("G", null);
    const saved = S().planLinks;
    S().keepPlan(planReport(S().plan!));
    S().setPlanFollow("G", follows ? null : "Y");
    const before = S();
    S().keepPlan(planReport(S().plan!));
    expect(S().keptPlans).toHaveLength(1);
    S().restoreKeptPlan(1);
    expect(S().planLinks).toEqual(saved);
    expect(S().plan).toBe(before.plan);
    expect(S().planTask).toBe(before.planTask);
    expect(S().planSupply).toBe(before.planSupply);
    S().restoreKeptPlan(1);
    expect(S().workspaceHistory).toHaveLength(before.workspaceHistory.length + 1);
    S().undoWorkspace();
    expect(S().planLinks).toEqual(before.planLinks);
    S().restoreKeptPlan(1);
    S().setPlanTile("Y", [32, 16]);
    expect(S().planTiles.G).toEqual([follows ? 32 : 16, 16]);
  });

  it("drops a link the restored tiles do not support", () => {
    S().setPlanTileAt("Y", [64, 32], [0, 0]);
    const restore = linkToRestore(workspaceToLink(S()));
    expect(S().restoreWorkspace({ ...restore, planTiles: { Y: [64, 32], G: [8, 32] } })).toBe(true);
    expect(S().planLinks).toEqual({});
    expect(S().restoreWorkspace({ ...restore, planLinks: { G: "Y", H: null, A: null } })).toBe(true);
    // H is an untiled intermediate and may be fused; A is a graph input.
    expect(S().planLinks).toEqual({ G: "Y", H: null });
  });
});
