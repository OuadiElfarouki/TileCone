import { describe, expect, it } from "vitest";
import { compileDSL } from "../../../src/parse/compiler";
import {
  activeHidden, approximateTensors, foldCounts, groupNodeTitle, groupOverviewText, tensorRoles,
} from "../../../src/view/graph/group-activity";

const names: Record<string, string> = { Qp: "Qp", Q4: "Q4" };
const name = (id: string) => names[id];

describe("collapsed group node roles", () => {
  it("keeps each tensor's roles in one order, with the two directions apart", () => {
    const roles = tensorRoles({
      "forward dependency": ["Q", "K"],
      "selected tile": ["Out"],
      "backward dependency": ["Q", "Q"],
    });
    expect(roles.get("Q")).toEqual(["backward dependency", "forward dependency"]);
    expect(roles.get("K")).toEqual(["forward dependency"]);
    expect(roles.get("Out")).toEqual(["selected tile"]);
    expect(roles.has("V")).toBe(false);
  });

  it("places entangled regions after the cones and the plan's tilings after the task's regions", () => {
    const roles = tensorRoles({
      replay: ["Qh"], "plan tiles": ["Qh", "Out"], "plan task": ["Out"], "plan reads": ["Qh"],
      entangled: ["K"], "backward dependency": ["K"],
    });
    expect(roles.get("Qh")).toEqual(["plan reads", "plan tiles", "replay"]);
    expect(roles.get("Out")).toEqual(["plan task", "plan tiles"]);
    expect(roles.get("K")).toEqual(["backward dependency", "entangled"]);
  });

  it("lists the active hidden tensors after the group's counts", () => {
    const roles = tensorRoles({ "plan reads": ["Qp"], replay: ["Qp"] });
    expect(groupNodeTitle("Q projection", 3, ["Qp", "Q4"], roles, name).split("\n")).toEqual([
      "Q projection",
      "3 operations",
      "2 internal tensors",
      "1 active hidden tensor",
      "Qp  plan reads, replay",
    ]);
  });

  it("names the hidden tensors whose region is an over-approximation last", () => {
    const roles = tensorRoles({ "backward dependency": ["Qp", "Q4"], entangled: ["Q4"] });
    const title = (approximate: Set<string>) =>
      groupNodeTitle("Q projection", 3, ["Qp", "Q4"], roles, name, approximate).split("\n");
    expect(title(new Set(["Q4", "Wq"]))).toEqual([
      "Q projection",
      "3 operations",
      "2 internal tensors",
      "2 active hidden tensors",
      "Qp  backward dependency",
      "Q4  backward dependency, entangled",
      "Q4 is highlighted by an over-approximation",
    ]);
    expect(title(new Set(["Qp", "Q4"])).slice(-1)[0]).toBe("Qp, Q4 are highlighted by an over-approximation");
    expect(title(new Set()).slice(-1)[0]).toBe("Q4  backward dependency, entangled");
  });
});

describe("active versus configured hidden tensors", () => {
  it("does not count a tensor the plan only tiles as active", () => {
    const roles = tensorRoles({ "plan tiles": ["Qp", "Q4"], "plan reads": ["Q4"] });
    expect(activeHidden(["Qp", "Q4"], roles)).toEqual(["Q4"]);
    expect(activeHidden(["Qp"], tensorRoles({ "plan tiles": ["Qp"] }))).toEqual([]);
  });

  it("lists planned tilings after the active tensors, so the count matches the lines under it", () => {
    const roles = tensorRoles({ "plan tiles": ["Qp", "Q4"], "plan reads": ["Q4"] });
    expect(groupNodeTitle("Q projection", 3, ["Qp", "Q4"], roles, name).split("\n")).toEqual([
      "Q projection",
      "3 operations",
      "2 internal tensors",
      "1 active hidden tensor",
      "Q4  plan reads",
      "tiled by the plan: Qp, Q4",
    ]);
  });
});

describe("hidden tensor over-approximation", () => {
  const exact = { boxes: [], exact: true, reasons: [] };
  const inexact = { boxes: [], exact: false, reasons: ["reshape"] };

  it("marks a tensor when any of its drawn regions is inexact", () => {
    expect(approximateTensors(["A", "B", "C"], [
      { tensorId: "A", region: exact },
      { tensorId: "A", region: inexact },
      { tensorId: "B", region: exact },
      { tensorId: "B", region: undefined },
      { tensorId: "D", region: inexact },
    ])).toEqual(new Set(["A"]));
  });
});

describe("a collapsed group's overview label", () => {
  it("keeps the active hidden count over the name, and the name over the operation count", () => {
    expect(groupOverviewText("Q projection", 3, 2)).toEqual({ full: "Q projection · 2 active", short: "2 active" });
    expect(groupOverviewText("Q projection", 3, 0)).toEqual({ full: "Q projection", short: "3 ops" });
  });
});

describe("the fold control's counts", () => {
  /* P and b fold into the addition, Pb into the reshape. */
  const graph = compileDSL(`
X = Tensor(16, 64)
W = Parameter(64, 64)
b = Parameter(64)
P = linear(X, W)
Pb = add(P, b)
H = reshape(Pb, [16, 4, 16])
Out = exp(H)
`).resolved;
  const [linear, add] = graph.topo.map(({ id }) => id);
  const group = [{ nodeIds: [linear, add] }];

  it("offers every fold without groups", () => {
    expect(foldCounts(graph, [], ["P", "b", "Pb"], [])).toEqual({ available: 3, folded: 3 });
  });

  it("leaves out a fold that crosses a group boundary", () => {
    expect(foldCounts(graph, group, ["P", "b"], [])).toEqual({ available: 2, folded: 2 });
  });

  it("leaves out folds inside a collapsed group, whose tensors are hidden anyway", () => {
    expect(foldCounts(graph, group, ["P", "b"], ["P", "b"])).toEqual({ available: 0, folded: 0 });
  });
});
