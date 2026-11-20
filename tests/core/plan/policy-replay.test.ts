import { describe, expect, it } from "vitest";
import { taskSupplyOf } from "../../../src/core/plan/interfaces";
import { tilePlan } from "../../../src/core/plan/plan";
import { familyReplay, replayDepthLimit, taskLineage } from "../../../src/core/plan/replay";
import { box, count } from "../../../src/core/region";
import { compileDSL } from "../../../src/parse/compiler";

describe("replaying consumer-specific recomputation", () => {
  const graph = compileDSL(`X = Tensor()
H = relu(X)
Y = relu(H)
Z = add(H, Y)
`).resolved;
  const tiles = { H: [], Y: [], Z: [] };
  const task = { tensorId: "Z", coord: [] };

  it("distinguishes a directly recomputed tensor from the same tensor's tasks on another path", () => {
    const plan = tilePlan(graph, tiles, {}, { Z: ["H"] });
    const supply = taskSupplyOf(plan, task);
    expect(supply.computes.map((c) => c.tensorId)).toEqual(["H"]);
    expect(supply.producerGroups.map((p) => p.tensorId)).toEqual(["Y"]);

    expect(replayDepthLimit(plan, "Z")).toBe(3);
    expect(replayDepthLimit(plan, "Y")).toBe(2);
    const lineage = taskLineage(plan, task);
    expect(lineage.filter((r) => r.tensorId === "H")).toEqual([
      expect.objectContaining({ kind: "computed", level: 1 }),
      expect.objectContaining({ kind: "tasks", level: 2, tasks: 1, definiteTasks: 1 }),
    ]);
    expect(lineage.find((r) => r.tensorId === "X")).toMatchObject({ kind: "input", level: 1 });

    const first = familyReplay(plan, task).frames[0];
    expect(first.reach.get("H")).toMatchObject({ level: 1, region: { exact: true } });
    expect(first.reach.get("H")?.producers).toBeUndefined();
    expect(first.reach.get("Y")?.producers).toBeDefined();

    const stepped = familyReplay(plan, task, { depth: 3 });
    expect(stepped.frames[0].firstPath.map((t) => t.tensorId)).toEqual(["Z", "Y", "H"]);
    expect(stepped.frames[0].reach.get("H")?.producers).toBeDefined();
    expect(stepped.frames[0].reach.get("H")?.level).toBe(1);
  });

  it("keeps role-specific regions and producer coordinates through a transposed path", () => {
    const resolved = compileDSL(`X = Tensor(2, 2)
H = relu(X)
Y = permute_dims(H, [1, 0])
Z = add(H, Y)
`).resolved;
    const plan = tilePlan(resolved, { H: [1, 1], Y: [1, 1], Z: [1, 1] }, {}, { Z: ["H"] });
    const task = { tensorId: "Z", coord: [0, 1] };
    const rows = taskLineage(plan, task).filter((r) => r.tensorId === "H");
    expect(rows).toHaveLength(2);
    expect(rows[0]).toMatchObject({ kind: "computed", level: 1, region: { boxes: [box([0, 1], [1, 2])] } });
    expect(rows[1]).toMatchObject({ kind: "tasks", level: 2, region: { boxes: [box([1, 2], [0, 1])] }, tasks: 1 });
    if (rows[1].kind !== "tasks") throw new Error("expected task lineage");
    expect(rows[1].coordinates.boxes).toEqual([box([1, 2], [0, 1])]);
    expect(rows[1].definiteCoordinates.boxes).toEqual([box([1, 2], [0, 1])]);

    const frame = familyReplay(plan, task, { depth: 3 }).frames.find((f) => f.first.coord.join() === "0,1")!;
    expect(frame.firstPath.map((t) => [t.tensorId, t.coord])).toEqual([
      ["Z", [0, 1]], ["Y", [0, 1]], ["H", [1, 0]],
    ]);
    expect(frame.reach.get("H")?.producers?.boxes).toEqual([box([1, 2], [0, 1])]);
  });

  it("does not invent producer tasks for tensors bypassed on every path", () => {
    const plan = tilePlan(graph, tiles, {}, { Z: ["H", "Y"] });
    expect(replayDepthLimit(plan, "Z")).toBe(1);
    const replay = familyReplay(plan, task, { depth: 3 });
    expect(replay.depth).toBe(1);
    expect(replay.frames[0].reach.get("H")?.producers).toBeUndefined();
    expect(replay.frames[0].reach.get("Y")?.producers).toBeUndefined();
    const lineage = taskLineage(plan, task);
    expect(lineage.filter((r) => r.kind === "tasks")).toEqual([]);
    expect(lineage.filter((r) => r.kind === "computed").map((r) => r.tensorId).sort()).toEqual(["H", "Y"]);
    expect(count(lineage.find((r) => r.tensorId === "X")!.region)).toBe(1);
  });

  it("does not make possible producer tasks definite from an exact recomputed region", () => {
    const resolved = compileDSL(`X = Tensor(8, 4)
H = relu(X)
Idx = Tensor(8, dtype=int32)
Y = take(H, Idx, axis=0)
Z = add(H, Y)
`).resolved;
    const plan = tilePlan(resolved, { H: [2, 4], Y: [8, 4], Z: [8, 4] }, {}, { Z: ["H"] });
    const rows = taskLineage(plan, { tensorId: "Z", coord: [0, 0] }).filter((r) => r.tensorId === "H");
    expect(rows[0]).toMatchObject({ kind: "computed", level: 1, region: { exact: true } });
    expect(rows[1]).toMatchObject({ kind: "tasks", level: 2, region: { exact: false }, tasks: 4, definiteTasks: 0 });
    if (rows[1].kind !== "tasks") throw new Error("expected task lineage");
    expect(rows[1].definiteCoordinates.boxes).toEqual([]);
  });

  it("retains the materialized-only default", () => {
    const plan = tilePlan(graph, tiles);
    expect(replayDepthLimit(plan, "Z")).toBe(3);
    const lineage = taskLineage(plan, task);
    expect(lineage.filter((r) => r.tensorId === "H")).toEqual([
      expect.objectContaining({ kind: "tasks", level: 1, tasks: 1 }),
    ]);
    expect(familyReplay(plan, task).frames[0].reach.get("H")?.producers).toBeDefined();
  });
});
