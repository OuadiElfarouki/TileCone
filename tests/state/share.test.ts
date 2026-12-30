import { describe, expect, it } from "vitest";
import {
  decodeWorkspace,
  encodeWorkspace,
  linkToRestore,
  MAX_HASH_LENGTH,
  planToLink,
  selectionToLink,
  shareTarget,
  WorkspaceLink,
} from "../../src/state/share";
import { box } from "../../src/core/region";

const LINK: WorkspaceLink = {
  dsl: "A = Tensor(4, 4, dtype=float32)\nB = relu(A)\n",
  dir: "both",
  ent: true,
  grid: 32,
  snap: false,
  axes: "numeric",
  pos: { "t:B": [35, -20], "n:elementwise_B": [0, 40] },
  sel: [{ t: "B", box: [[0, 2], [1, 3]] }],
};

describe("workspace links round-trip", () => {
  it("survives encode then decode unchanged", () => {
    expect(decodeWorkspace(`#s=${encodeWorkspace(LINK)}`)).toEqual(LINK);
  });

  it("accepts the hash with or without its leading #", () => {
    const hash = encodeWorkspace(LINK);
    expect(decodeWorkspace(`s=${hash}`)).toEqual(decodeWorkspace(`#s=${hash}`));
  });

  it("carries non-ASCII source through base64 intact", () => {
    const link = { ...LINK, dsl: "# λ - tensor ≈ région\nA = Tensor(2, dtype=float32)\n" };
    expect(decodeWorkspace(`#s=${encodeWorkspace(link)}`)?.dsl).toBe(link.dsl);
  });

  it("preserves ordered selection parts, including their order", () => {
    const selection = {
      parts: [
        { tensorId: "C", box: box([4, 8], [0, 4]) },
        { tensorId: "C", box: box([0, 2], [2, 6]) },
      ],
    };
    const link = { ...LINK, sel: selectionToLink(selection) };
    expect(decodeWorkspace(`#s=${encodeWorkspace(link)}`)?.sel).toEqual([
      { t: "C", box: [[4, 8], [0, 4]] },
      { t: "C", box: [[0, 2], [2, 6]] },
    ]);
  });

  it("keeps each part's tensor, so a link can span several", () => {
    const selection = {
      parts: [
        { tensorId: "A", box: box([0, 2], [0, 2]) },
        { tensorId: "B", box: box([2, 4], [1, 3]) },
        { tensorId: "A", box: box([2, 4], [2, 4]) },
      ],
    };
    const link = { ...LINK, sel: selectionToLink(selection) };
    expect(decodeWorkspace(`#s=${encodeWorkspace(link)}`)?.sel?.map((p) => p.t)).toEqual([
      "A",
      "B",
      "A",
    ]);
  });

  it("reads a pre-multi-tensor link as parts on that one tensor", () => {
    const legacy = { ...LINK, sel: { t: "B", boxes: [[[0, 2], [1, 3]], [[2, 4], [0, 1]]] } };
    expect(decodeWorkspace(`#s=${encodeWorkspace(legacy as never)}`)?.sel).toEqual([
      { t: "B", box: [[0, 2], [1, 3]] },
      { t: "B", box: [[2, 4], [0, 1]] },
    ]);
  });

  it("round-trips every direction, including none", () => {
    for (const dir of ["none", "backward", "forward", "both"] as const)
      expect(decodeWorkspace(`#s=${encodeWorkspace({ ...LINK, dir })}`)?.dir).toBe(dir);
  });

  it("round-trips the combined-with view", () => {
    for (const ent of [false, true])
      expect(decodeWorkspace(`#s=${encodeWorkspace({ ...LINK, ent })}`)?.ent).toBe(ent);
  });
});

describe("a link that cannot be trusted is refused, not repaired", () => {
  it("rejects oversized hashes before decoding them", () => {
    expect(decodeWorkspace(`#s=${"A".repeat(MAX_HASH_LENGTH + 1)}`)).toBeNull();
  });

  it("rejects junk rather than throwing", () => {
    for (const hash of ["", "#", "#s=", "#s=not-base64!!", "#x=abc", "#s=" + btoa("{")])
      expect(decodeWorkspace(hash)).toBeNull();
  });

  it("rejects a payload with no source", () => {
    expect(decodeWorkspace(`#s=${btoa(JSON.stringify({ dir: "both" }))}`)).toBeNull();
  });

  it("rejects an unknown direction", () => {
    const bad = encodeWorkspace({ ...LINK, dir: "sideways" as never });
    expect(decodeWorkspace(`#s=${bad}`)).toBeNull();
  });

  it("rejects malformed boxes rather than restoring half a selection", () => {
    const bad = encodeWorkspace({
      ...LINK,
      sel: [{ t: "B", box: [[3, 1]] as [number, number][] }], // hi <= lo
    });
    expect(decodeWorkspace(`#s=${bad}`)).toBeNull();
  });

  it("rejects a mixed valid and invalid selection rather than keeping a prefix", () => {
    const bad = encodeWorkspace({
      ...LINK,
      sel: [
        { t: "B", box: [[0, 1], [0, 1]] },
        { t: "B", box: [[3, 1]] },
      ],
    });
    expect(decodeWorkspace(`#s=${bad}`)).toBeNull();
  });

  it("rejects explicitly malformed settings while defaulting absent legacy ones", () => {
    for (const patch of [
      { tile: "large" },
      { tile: Infinity },
      { grid: 0 },
      { grid: 24 },
      { grid: null },
      { grid: "auto" },
      { snap: "yes" },
      { ent: "yes" },
    ]) {
      const bad = btoa(JSON.stringify({ ...LINK, ...patch }));
      expect(decodeWorkspace(`#s=${bad}`)).toBeNull();
    }
  });

  it("rejects malformed node layout offsets", () => {
    for (const offsets of [
      { "t:B": [1] },
      { "t:B": [1, Infinity] },
      { "t:B": [1e20, 0] },
      { "t:B": "near" },
      [],
    ]) for (const field of ["pos", "held"]) {
      const bad = btoa(JSON.stringify({ ...LINK, [field]: offsets }));
      expect(decodeWorkspace(`#s=${bad}`), `${field} ${JSON.stringify(offsets)}`).toBeNull();
    }
  });

  /* Positions were tensor-only when the link format was written, so a bare id
     is not an unknown key: it is the `t:` key it predates. Dropping it would
     silently flatten a shared arrangement back to the generated layout. */
  it("reads a legacy link's bare tensor ids as tensor keys", () => {
    const legacy = btoa(JSON.stringify({ ...LINK, pos: { B: [35, -20] } }));
    expect(decodeWorkspace(`#s=${legacy}`)?.pos).toEqual({ "t:B": [35, -20] });
  });

  it("defaults snapping on for links written before it existed", () => {
    const legacy = btoa(JSON.stringify({ dsl: "A = Tensor(2, dtype=float32)\n", dir: "both", tile: 0, sel: null }));
    expect(decodeWorkspace(`#s=${legacy}`)?.snap).toBe(true);
  });

  it("opens an older link's grid on auto, or on one element where it said so", () => {
    // The old `tile` was a shift of the auto tile, not an extent; only its
    // lowest stop, one element per tile, has a counterpart in elements.
    const { grid: _grid, ...rest } = LINK;
    for (const [tile, grid] of [[0, undefined], [-2, undefined], [3, undefined], [-5, 1]] as const) {
      const decoded = decodeWorkspace(`#s=${encodeWorkspace({ ...rest, tile })}`)!;
      expect(decoded.grid).toBe(grid);
      expect(decoded).not.toHaveProperty("tile");
      expect(decoded.sel).toEqual(LINK.sel);
    }
  });

  it("leaves the combined-with view absent for legacy links", () => {
    const { ent: _ent, ...legacy } = LINK;
    expect(decodeWorkspace(`#s=${encodeWorkspace(legacy)}`)?.ent).toBeUndefined();
  });

  it("keeps a null selection null", () => {
    expect(decodeWorkspace(`#s=${encodeWorkspace({ ...LINK, sel: null })}`)?.sel).toBeNull();
  });
});

describe("share target", () => {
  it("is a URL when the payload fits", () => {
    const target = shareTarget("https://x.dev", "/app", LINK);
    if (target.kind !== "link") throw new Error("expected a link");
    expect(target.url.startsWith("https://x.dev/app#s=")).toBe(true);
    expect(decodeWorkspace(target.url.slice(target.url.indexOf("#")))).toEqual(LINK);
  });

  it("reports a payload too long for a link instead of substituting another one", () => {
    const huge = { ...LINK, dsl: "# pad\n".repeat(4000) };
    const target = shareTarget("https://x.dev", "/app", huge);
    expect(target).toEqual({
      kind: "too-long",
      length: encodeWorkspace(huge).length,
      limit: MAX_HASH_LENGTH,
    });
    expect(encodeWorkspace(huge).length).toBeGreaterThan(MAX_HASH_LENGTH);
  });
});

describe("selectionToLink", () => {
  it("is null without a selection", () => {
    expect(selectionToLink(null)).toBeNull();
  });

  it("flattens intervals to [lo, hi] pairs", () => {
    expect(selectionToLink({ parts: [{ tensorId: "A", box: box([1, 5]) }] })).toEqual([
      { t: "A", box: [[1, 5]] },
    ]);
  });

  it("is null for a selection with no parts", () => {
    expect(selectionToLink({ parts: [] })).toBeNull();
  });
});

describe("the shape view travels with the link", () => {
  it("round-trips the chosen reading", () => {
    const link = {
      dsl: "X = Tensor(2, dtype=float32)\n",
      dir: "both" as const,
      snap: true,
      axes: "numeric" as const,
      sel: null,
    };
    expect(decodeWorkspace(`#s=${encodeWorkspace(link)}`)).toEqual(link);
  });

  it("keeps a link written before the setting existed on numeric shapes", () => {
    // Absent is not malformed: a legacy field takes its documented default.
    const legacy = { dsl: "X = Tensor(2, dtype=float32)\n", dir: "both" as const, tile: 0, sel: null };
    const decoded = decodeWorkspace(`#s=${encodeWorkspace(legacy)}`);
    expect(decoded).not.toBeNull();
    expect(decoded!.axes).toBe("numeric");
  });

  it("refuses a link whose shape view is not a known reading", () => {
    const bad = { dsl: "X = Tensor(2, dtype=float32)\n", dir: "both", tile: 0, axes: "hieroglyphs", sel: null };
    expect(decodeWorkspace(`#s=${encodeWorkspace(bad as never)}`)).toBeNull();
  });
});

describe("a tile plan in a link", () => {
  const PLANNED: WorkspaceLink = {
    ...LINK,
    plan: { B: [2, 4] },
    task: { t: "B", at: [1, 0] },
    kept: [{ B: [4, 4] }, { B: [1, 2] }],
    tab: "plan",
  };
  const decoded = (raw: unknown) => decodeWorkspace(`#s=${encodeWorkspace(raw as WorkspaceLink)}`);

  it("round-trips the tiling, the inspected task, the kept tilings and the Plan view", () => {
    expect(decoded(PLANNED)).toEqual(PLANNED);
  });

  it("reads a link without a plan exactly as before", () => {
    const link = decoded(LINK)!;
    expect("plan" in link || "task" in link || "kept" in link || "tab" in link).toBe(false);
  });

  it("is written only for what there is", () => {
    expect(planToLink({ planTiles: {}, planTask: null, keptPlans: [], inspectorTab: "dependencies" })).toEqual({});
    expect(planToLink({
      planTiles: { B: [2, 4] },
      planTask: { tensorId: "B", coord: [1, 0] },
      keptPlans: [{ tiles: { B: [4, 4] } }],
      inspectorTab: "plan",
    })).toEqual({ plan: { B: [2, 4] }, task: { t: "B", at: [1, 0] }, kept: [{ B: [4, 4] }], tab: "plan" });
    // A task with nothing tiled is not a task of any plan, and Dependencies is
    // the view a link opens on without saying so.
    expect(planToLink({
      planTiles: {},
      planTask: { tensorId: "B", coord: [0, 0] },
      keptPlans: [],
      inspectorTab: "dependencies",
    })).toEqual({});
  });

  it.each([
    ["a plan that is not a tiling", { plan: [[2, 4]] }],
    ["an empty plan", { plan: {} }],
    ["a zero extent", { plan: { B: [0, 4] } }],
    ["a fractional extent", { plan: { B: [1.5, 4] } }],
    ["a task without a plan", { plan: undefined, task: { t: "B", at: [0, 0] } }],
    ["a negative task coordinate", { task: { t: "B", at: [-1, 0] } }],
    ["a task with no tensor", { task: { at: [0, 0] } }],
    ["more kept plans than are kept", { kept: [{ B: [1, 1] }, { B: [2, 2] }, { B: [4, 4] }] }],
    ["a kept plan that is not a tiling", { kept: [{ B: "2x4" }] }],
    ["a view other than Plan", { tab: "execution" }],
  ])("refuses %s", (_name, patch) => {
    expect(decoded({ ...PLANNED, ...patch })).toBeNull();
  });
});

describe("the part of the offsets that only holds a layout in place", () => {
  it("travels apart from the whole, and a link without it holds nothing", () => {
    const link: WorkspaceLink = { ...LINK, held: { "t:B": [30, 0], "t:C": [-5, 0] } };
    expect(decodeWorkspace(`#s=${encodeWorkspace(link)}`)).toEqual(link);
    expect(linkToRestore(link).placementOffsets).toEqual({ "t:B": { dx: 30, dy: 0 }, "t:C": { dx: -5, dy: 0 } });
    expect(linkToRestore(LINK).placementOffsets).toBeUndefined();
  });
});

describe("the direction moved cards were placed in", () => {
  it("travels with the tensors folded away, and links from before folding open whole", () => {
    const link: WorkspaceLink = { ...LINK, flow: "TB", fold: ["H"] };
    expect(decodeWorkspace(`#s=${encodeWorkspace(link)}`)).toEqual(link);
    expect(linkToRestore(link).arrangement).toEqual({ direction: "TB", folded: ["H"] });
    expect(decodeWorkspace(`#s=${btoa(JSON.stringify({ ...LINK, fold: [3] }))}`)).toBeNull();
  });

  it("travels with them, and only a known one is read", () => {
    const link: WorkspaceLink = { ...LINK, flow: "TB" };
    expect(decodeWorkspace(`#s=${encodeWorkspace(link)}`)).toEqual(link);
    expect(linkToRestore(link).arrangement).toEqual({ direction: "TB", folded: [] });
    expect(decodeWorkspace(`#s=${btoa(JSON.stringify({ ...LINK, flow: "up" }))}`)).toBeNull();
  });

  it("is left to right for a link from before there was a choice, and open without moved cards", () => {
    expect(linkToRestore(LINK).arrangement).toEqual({ direction: "LR", folded: [] });
    expect(linkToRestore({ ...LINK, pos: {} }).arrangement).toBeUndefined();
  });
});

describe("operation groups in a link", () => {
  const grouped: WorkspaceLink = {
    ...LINK, groups: [{ n: "Head", ops: ["a", "b"], c: true }, { n: "Tail", ops: ["c", "d", "e"] }],
  };

  it("round-trip, and restore as store groups with their collapsed state", () => {
    expect(decodeWorkspace(`#s=${encodeWorkspace(grouped)}`)).toEqual(grouped);
    expect(linkToRestore(grouped).operationGroups).toEqual([
      { name: "Head", nodeIds: ["a", "b"], collapsed: true },
      { name: "Tail", nodeIds: ["c", "d", "e"], collapsed: false },
    ]);
    expect(linkToRestore(LINK).operationGroups).toBeUndefined();
  });

  it.each([
    ["a group of one operation", [{ n: "One", ops: ["a"] }]],
    ["an empty name", [{ n: " ", ops: ["a", "b"] }]],
    ["a collapsed flag other than true", [{ n: "G", ops: ["a", "b"], c: false }]],
    ["an unknown key", [{ n: "G", ops: ["a", "b"], x: 1 }]],
    ["a group that is not a record", ["G"]],
    ["groups that are not a list", { n: "G", ops: ["a", "b"] }],
  ])("refuses %s", (_name, groups) => {
    expect(decodeWorkspace(`#s=${btoa(JSON.stringify({ ...LINK, groups }))}`)).toBeNull();
  });
});
