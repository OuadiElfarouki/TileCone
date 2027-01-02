import { beforeEach, describe, expect, it } from "vitest";
import { coneChange, regionChange } from "../../src/core/cone-change";
import { executeQuery } from "../../src/core/executor";
import { figure } from "../../src/core/metrics";
import { operandReads } from "../../src/core/multiplicity";
import { type Box, box, fromBox, type Region } from "../../src/core/region";
import { EXAMPLES } from "../../src/examples/index";
import { compileDSL } from "../../src/parse/compiler";
import { useStore } from "../../src/state/store";
import { fmt, formatBytes } from "../../src/view/format";
import { readOnceLine, readsSummary } from "../../src/view/multiplicity";
import { changedCount, figureChange, lastTileEdit, regionChangeText, regionChangeTitle, usesBefore } from "../../src/view/tile-change";

const S = () => useStore.getState();
const edit = () => lastTileEdit(S().selection, S().workspaceHistory);
const draw = (id: string, tile: Box, mode: "union" | "subtract" = "union") => S().setSelection(id, fromBox(tile), mode);

describe("the edit a readout is compared across", () => {
  beforeEach(() => {
    S().applyDSL(EXAMPLES.find((example) => example.name === "Plain GEMM")!.dsl);
    S().clearSelection();
    draw("C", box([64, 128], [0, 64]));
  });

  it("is the last one that changed a tile's range, with the range it had", () => {
    expect(edit()).toBeNull(); // a drawn tile had no earlier range
    S().replaceBox(0, box([64, 128], [0, 128]));
    expect(edit()).toEqual({ index: 0, before: box([64, 128], [0, 64]) });
    S().moveSelection(1, 32);
    expect(edit()).toEqual({ index: 0, before: box([64, 128], [0, 128]) });
  });

  it("starts where a held arrow key started", () => {
    S().moveSelection(1, 16);
    S().moveSelection(1, 16, false);
    S().moveSelection(1, 16, false);
    expect(S().selection!.parts[0].box).toEqual(box([64, 128], [48, 112]));
    expect(edit()!.before).toEqual(box([64, 128], [0, 64]));
    // The same object throughout, so its cone is traced once.
    const { before } = edit()!;
    S().moveSelection(1, 16, false);
    expect(edit()!.before).toBe(before);
  });

  it("is passed over by edits that change no tile, and goes back with undo", () => {
    S().replaceBox(0, box([64, 128], [0, 128]));
    S().replaceBox(0, box([64, 128], [0, 192]));
    const entries = S().workspaceHistory.length;
    S().setPlanTile("C", [64, 64]);
    S().setNodeOffset("t:C", { dx: 12, dy: 8 });
    S().commitNodeMove("t:C", { dx: 0, dy: 0 });
    expect(S().workspaceHistory).toHaveLength(entries + 2);
    expect(edit()!.before).toEqual(box([64, 128], [0, 128]));
    while (S().selection!.parts[0].box[1].hi === 192) S().undoWorkspace();
    expect(edit()!.before).toEqual(box([64, 128], [0, 64]));
    S().undoWorkspace();
    expect(edit()).toBeNull();
  });

  it("survives drawing a tile that is already there, which adds none", () => {
    S().replaceBox(0, box([64, 128], [0, 128]));
    const { selection } = S();
    draw("C", box([64, 128], [0, 128]));
    expect(S().selection).not.toBe(selection);
    expect(edit()).toEqual({ index: 0, before: box([64, 128], [0, 64]) });
  });

  it("names the one tile that changed among several, on any tensor", () => {
    draw("C", box([128, 192], [0, 64]));
    draw("A", box([0, 64], [0, 64]));
    expect(edit()).toBeNull();
    S().replaceBox(1, box([128, 192], [64, 128]));
    expect(edit()).toEqual({ index: 1, before: box([128, 192], [0, 64]) });
  });

  it("is none once a tile is drawn, removed or cut in two, and is the range before a trim", () => {
    S().replaceBox(0, box([64, 128], [0, 128]));
    draw("C", box([128, 192], [0, 64]));
    expect(edit()).toBeNull();
    S().deleteBox(1);
    expect(edit()).toBeNull();
    draw("C", box([64, 128], [32, 64]), "subtract");
    expect(S().selection!.parts).toHaveLength(2);
    expect(edit()).toBeNull();
    S().deleteBox(1);
    draw("C", box([64, 128], [16, 32]), "subtract");
    expect(S().selection!.parts.map((part) => part.box)).toEqual([box([64, 128], [0, 16])]);
    expect(edit()).toEqual({ index: 0, before: box([64, 128], [0, 32]) });
  });

  it("does not cross a replaced graph", () => {
    const then = { parts: [{ tensorId: "C", box: box([0, 1], [0, 1]) }] };
    const now = { parts: [{ tensorId: "C", box: box([0, 2], [0, 1]) }] };
    expect(lastTileEdit(now, [{ selection: then }])).toEqual({ index: 0, before: box([0, 1], [0, 1]) });
    expect(lastTileEdit(now, [{ selection: then, source: {} }])).toBeNull();
    expect(lastTileEdit(now, [{ selection: then }, { selection: now, source: {} }])).toBeNull();
    expect(lastTileEdit(null, [{ selection: then }])).toBeNull();
    // Two tiles that both moved are two changes, and neither explains the readout.
    const two = (lo: number) => ({ parts: [0, 8].map((at) => ({ tensorId: "C", box: box([at + lo, at + lo + 1], [0, 1]) })) });
    expect(lastTileEdit(two(1), [{ selection: two(0) }])).toBeNull();
    // One tile gone from A and one new on C is not one tile that moved.
    expect(lastTileEdit(now, [{ selection: { parts: [{ tensorId: "A", box: box([0, 1], [0, 1]) }] } }])).toBeNull();
  });
});

describe("a change in words", () => {
  const { resolved } = compileDSL("A = Tensor(4, 8, dtype=float16)\nB = Tensor(8, 6, dtype=float16)\nC = matmul(A, B)\n");
  const { A, B } = resolved.tensors;
  const cone = (tile: Box) => executeQuery(resolved, { tensorId: "C", region: fromBox(tile), direction: "backward" }).backward!;
  const between = (was: Box, now: Box) => coneChange(cone(was), cone(now));

  it("gives the share of what is needed now that was needed before, and the slices and bytes on hover", () => {
    const wider = between(box([0, 2], [0, 2]), box([0, 2], [0, 4]));
    expect(regionChangeText(wider.get("A")!, 16)).toBe("unchanged");
    expect(regionChangeText(wider.get("B")!, 32)).toBe("50% reused");
    expect(regionChangeTitle(B, wider.get("B")!, "backward")).toBe("newly needed: B[0:8, 2:4] · 32 B");
    // Moved by one column: half of it carries over.
    const moved = between(box([0, 2], [0, 2]), box([0, 2], [1, 3]));
    expect(regionChangeText(moved.get("B")!, 16)).toBe("50% reused");
    expect(regionChangeTitle(B, moved.get("B")!, "forward")).toBe("newly fed: B[0:8, 2] · 16 B\nno longer fed: B[0:8, 0] · 16 B");
    // Moved clear of where it was: nothing carries over.
    expect(regionChangeText(between(box([0, 2], [0, 2]), box([0, 2], [2, 4])).get("B")!, 16)).toBe("0% reused");
    // Shrunk: everything needed now was needed before, which is not the same as unchanged.
    expect(regionChangeText(between(box([0, 2], [0, 4]), box([0, 2], [0, 1])).get("B")!, 8)).toBe("100% reused");
  });

  it("never rounds a partial share to none or all", () => {
    const change = regionChange(fromBox(box([0, 1000])), fromBox(box([1, 1001])));
    expect(regionChangeText(change, 1000)).toBe("99% reused");
    expect(regionChangeText(regionChange(fromBox(box([0, 1])), fromBox(box([0, 1000]))), 1000)).toBe("1% reused");
  });

  it("does not call a difference of bounds a change", () => {
    const bound: Region = { boxes: [box([0, 2], [0, 8])], exact: false, reasons: ["reshape run"] };
    const change = regionChange(bound, bound);
    expect(regionChangeText(change, 16)).toBe("change not known");
    expect(figureChange(figure(64, "upper"), figure(64, "upper"), formatBytes)).toEqual({
      kind: "unknown", text: "change not known",
      title: "≤\u202f64 B before the edit; the two figures are not both exact, so their difference is not known",
    });
    expect(figureChange(figure(64, "exact"), figure(128, "upper"), formatBytes).kind).toBe("unknown");
    expect(figureChange(figure(0, "unknown"), figure(128, "exact"), formatBytes).kind).toBe("unknown");
  });

  it("says which side is a bound where a change is not known", () => {
    const bound: Region = { boxes: [box([0, 2], [0, 8])], exact: false, reasons: ["reshape run"] };
    const exact = fromBox(box([0, 1], [0, 8]));
    const title = (was: Region, now: Region) => regionChangeTitle(A, regionChange(was, now), "backward");
    const end = "so what the edit changed is not established: reshape run";
    expect(title(exact, bound)).toBe(`what is needed is over-approximated, ${end}`);
    expect(title(bound, bound)).toBe(`what is needed is over-approximated, as it was before the edit, ${end}`);
    expect(title(bound, exact)).toBe(`what was needed before the edit was over-approximated, ${end}`);
    // Neither is a bound: only their difference is in too many pieces.
    expect(regionChangeTitle(A, { kind: "unknown", bound: null, reasons: ["box budget"] }, "forward"))
      .toBe("what is fed differs from before in more pieces than are kept, so what the edit changed is not established: box budget");
  });

  it("lists the first slices of a scattered change and counts the rest", () => {
    const scattered: Region = { boxes: [0, 2, 4, 6].flatMap((k) => [box([0, 1], [k, k + 1]), box([2, 3], [k, k + 1])]), exact: true, reasons: [] };
    expect(regionChangeTitle(A, regionChange(fromBox(box([3, 4], [0, 8])), scattered), "backward").split("\n")[0]).toMatch(/^newly needed: (A\[\d, \d\], ){4}4 more · 16 B$/);
  });

  it("signs a figure's change", () => {
    expect(figureChange(figure(4_194_304, "exact"), figure(8_388_608, "exact"), fmt)).toEqual({ kind: "changed", text: "+4.19M", title: "4.19M before the edit" });
    expect(figureChange(figure(2048, "exact"), figure(1024, "exact"), formatBytes)).toEqual({ kind: "changed", text: "−1.0 KB", title: "2.0 KB before the edit" });
    expect(figureChange(figure(2048, "exact"), figure(2048, "exact"), formatBytes)).toEqual({
      kind: "same", text: "±0", title: "2.0 KB before the edit too, though not always of the same elements",
    });
  });

  it("counts the tensors a folded list hides", () => {
    const moved = between(box([0, 2], [0, 2]), box([0, 2], [1, 3]));
    expect(changedCount(["A", "B"], moved)).toBe("1 changed");
    expect(changedCount(["A"], moved)).toBe("unchanged");
    expect(changedCount(["A", "B", "X"], new Map([...moved, ["X", { kind: "unknown", bound: "both", reasons: [] }]]))).toBe("1 changed, 1 not known");
  });

  it("puts an operand's earlier uses beside the present ones", () => {
    const uses = (tile: Box) => operandReads(resolved, cone(tile).tensors);
    const row = (rows: ReturnType<typeof uses>, id: string) => rows.find((r) => r.tensorId === id)!;
    const [was, now] = [uses(box([0, 2], [0, 2])), uses(box([0, 2], [0, 4]))];
    expect(readsSummary(row(now, "A"), usesBefore(row(was, "A"), row(now, "A")))).toBe("4 uses per element, was 2 · 32 B");
    expect(usesBefore(row(was, "B"), row(now, "B"))).toBeNull(); // still one per row of the tile
    expect(usesBefore(undefined, row(now, "A"))).toBeNull();
    expect(usesBefore({ ...row(was, "A"), exact: false }, row(now, "A"))).toBeNull();
  });

  it("keeps the earlier uses of an operand that is now used once", () => {
    const uses = (tile: Box) => operandReads(resolved, cone(tile).tensors);
    const [was, now] = [uses(box([0, 1], [0, 4])), uses(box([0, 1], [0, 1]))];
    const line = readOnceLine(now, (id) => id, (r) => usesBefore(was.find((b) => b.tensorId === r.tensorId), r));
    expect(line.text).toBe("A → C (was 4), B → C"); // B was used once before too
    expect(readOnceLine(now, (id) => id).text).toBe("A → C, B → C");
  });
});
