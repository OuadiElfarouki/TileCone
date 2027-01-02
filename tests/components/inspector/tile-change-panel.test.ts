import { beforeEach, describe, expect, it, vi } from "vitest";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { Inspector } from "../../../src/components/inspector/Inspector";
import {
  analysisTensorId, groupFocus, readoutCovers, useInspectorAnalysis,
} from "../../../src/components/inspector/inspector-analysis";
import { box, count, fromBox } from "../../../src/core/region";
import { EXAMPLES } from "../../../src/examples/index";
import { useStore } from "../../../src/state/store";
import { lastTileEdit } from "../../../src/view/tile-change";

// Static-render tests read the live test store rather than Zustand's initial
// server snapshot. Actions and all derivation logic remain the real implementation.
vi.mock("../../../src/state/store", async (importOriginal) => {
  const actual = await importOriginal<typeof import("../../../src/state/store")>();
  return { ...actual, useStore: Object.assign(
    (selector: (state: ReturnType<typeof actual.useStore.getState>) => unknown) => selector(actual.useStore.getState()),
    actual.useStore
  ) };
});

const S = () => useStore.getState();
const load = (name: string) => {
  S().applyDSL(EXAMPLES.find((example) => example.name === name)!.dsl);
  S().setInspectorTab("dependencies");
  S().clearSelection();
};
const draw = (id: string, ...pairs: [number, number][]) => S().setSelection(id, fromBox(box(...pairs)));
const panel = () => renderToStaticMarkup(createElement(Inspector));

/** The panel's analysis of the store as it stands. */
function analysis() {
  let out: ReturnType<typeof useInspectorAnalysis> | null = null;
  function Probe() {
    const s = S();
    const parts = s.selection!.parts;
    const activeTensorId = analysisTensorId(parts, s.analysisGroup);
    out = useInspectorAnalysis({
      resolved: s.resolved, selection: s.selection, perBox: s.perBox, byTensorRes: s.byTensorRes,
      hiddenBoxes: s.hiddenBoxes, focusedBox: groupFocus(parts, s.focusedBox, activeTensorId), activeTensorId,
      direction: s.direction, tab: s.inspectorTab, edit: lastTileEdit(s.selection, s.workspaceHistory),
    });
    return null;
  }
  renderToStaticMarkup(createElement(Probe));
  return out!;
}

/** Each cone row's name with its mark. */
const marks = (html: string) => Object.fromEntries(
  html.split('<div class="cone-row">').slice(1).map((row) => [
    row.match(/<b>(.*?)<\/b>/)![1],
    row.match(/data-change="\w+"[^>]*>([^<]*)</)?.[1] ?? null,
  ]));

describe("a readout after an edit of its tile", () => {
  beforeEach(() => load("Plain GEMM"));

  it("explains why an edit above the per-tile limit shows only the previous range", () => {
    for (let i = 0; i < 13; i++) draw("C", [i, i + 1], [0, 64]);
    expect(panel()).not.toContain("changes in dependencies and cost are unavailable");
    S().replaceBox(0, box([0, 1], [0, 128]));
    const html = panel();
    expect(html).toContain("was [0, 0:64]");
    expect(html).toContain("changes in dependencies and cost are unavailable");
    expect(html).not.toContain('class="tile-change"');
  });

  it("says what each row, figure and count changed by, against the earlier range", () => {
    draw("C", [64, 128], [0, 64]);
    expect(panel()).not.toContain("tile-change");
    expect(panel()).not.toContain("box-was");
    S().replaceBox(0, box([64, 128], [0, 128]));
    const html = panel();
    expect(html).toContain("was [64:128, 0:64]");
    expect(marks(html)).toEqual({ A: "unchanged", B: "50% reused" });
    expect(html).toContain('title="newly needed: B[0:512, 64:128] · 64.0 KB"');
    const cost = html.match(/<div class="kv">([^]*?)<\/div>/)![1].replace(/<[^>]*>/g, " ").split(/\s+/).join(" ").trim();
    expect(cost).toBe("FLOPs +4.19M 8.39M input bytes +64.0 KB 192.0 KB intermediate bytes ±0 0 B output bytes +8.0 KB 16.0 KB footprint +72.0 KB 208.0 KB");
    expect(html).toContain('title="128.0 KB before the edit">+64.0 KB<');
    expect(html).toContain("128 uses per element, was 64 · 64.0 KB");
    expect(html).toContain("64 uses per element · 128.0 KB");
  });

  it("compares an operand's uses within one operation, not with another that reads it", () => {
    S().applyDSL("X = Tensor(4, 8)\nV = Parameter(8, 4)\nW = Parameter(8, 4)\nP = matmul(X, V)\nQ = matmul(X, W)\nC = concat([P, Q], axis=1)\n");
    S().clearSelection();
    draw("C", [0, 2], [1, 6]); // three columns of P and two of Q
    S().replaceBox(0, box([0, 2], [0, 8]));
    const uses = [...panel().matchAll(/via matmul → (\w)<\/span>[^]*?<button[^>]*>([^<]*)</g)].map(([, to, text]) => [to, text]);
    expect(uses.filter(([, text]) => text.startsWith("4 uses"))).toEqual([
      ["P", "4 uses per element, was 3 · 64 B"], ["Q", "4 uses per element, was 2 · 64 B"],
    ]);
  });

  it("counts the changes a folded list hides", () => {
    load("Multi-head attention");
    draw("Out", [0, 1], [17, 18], [0, 128]);
    S().replaceBox(0, box([0, 1], [17, 25], [0, 128]));
    const folds = [...panel().matchAll(/<summary>(\d+ more tensors[^<]*)<\/summary>/g)].map(([, text]) => text);
    expect(folds).toEqual(["3 more tensors · unchanged", "12 more tensors · 6 changed"]);
  });

  it("shows all three rows in a short dependency list", () => {
    S().applyDSL("A = Tensor(4)\nB = Tensor(4)\nC = Tensor(4)\nY = concat([A, B, C], axis=0)\n");
    S().clearSelection();
    draw("Y", [0, 12]);
    const needs = panel().split("What it feeds")[0];
    for (const name of ["A", "B", "C"]) expect(needs).toContain(`<b>${name}</b>`);
    expect(needs).not.toContain("more tensors");
  });

  it("names the tensors it stopped needing, and says so in no other case", () => {
    S().applyDSL("A = Tensor(2, 4)\nP = Tensor(2, 4)\nC = concat([A, P], axis=1)\n");
    S().clearSelection();
    draw("C", [0, 1], [3, 5]);
    S().replaceBox(0, box([0, 1], [2, 4]));
    expect(panel()).toContain("no longer needed: P");
    S().replaceBox(0, box([0, 1], [2, 5]));
    expect(panel()).not.toContain("cone-gone");
  });

  it("does not say a tensor was needed where the earlier readout only bounded it", () => {
    // Which rows of W a take reads is decided by Idx at run time, so W and what it is made of
    // are marked supersets. Every element of E and Idx the first tile needs is known.
    S().applyDSL(`P = Tensor(4, 4)
Q = Tensor(4, 4)
R = Tensor(2, 4)
Idx = Tensor(2, dtype=int32)
W = concat([P, Q], axis=0)
E = take(W, Idx, axis=0)
Out = concat([E, R], axis=0)
`);
    S().clearSelection();
    draw("Out", [0, 1], [0, 4]);
    S().replaceBox(0, box([2, 3], [0, 4]));
    const gone = [...panel().matchAll(/<p class="hint cone-gone" title="([^"]*)">([^<]*)<\/p>/g)].map(([, title, text]) => [text, title]);
    expect(gone).toEqual([
      ["no longer needed: E, Idx", "before the edit: E 16 B, Idx 4 B"],
      ["not needed now, over-approximated before: W, P, Q",
        "before the edit: W ≤\u202f128 B, P ≤\u202f64 B, Q ≤\u202f64 B"],
    ]);
  });

  it("keeps an operand's earlier uses when it drops to a single one", () => {
    draw("C", [64, 65], [0, 8]);
    S().replaceBox(0, box([64, 72], [0, 1]));
    expect(panel()).toContain("8 uses per element, was 1 · ");
    expect(panel()).toContain("Used once: A → C (was 8)</p>");
    // With nothing reused, one sentence covers every operand; the change is still said.
    S().replaceBox(0, box([64, 65], [0, 1]));
    expect(panel()).toContain("Every operand element here is used by one output.");
    expect(panel()).toContain("Used once: A → C, B → C (was 8)</p>");
    S().replaceBox(0, box([70, 71], [0, 1]));
    expect(panel()).not.toContain("Used once");
  });

  it("compares nothing under Plan, or where the readout is about other tiles", () => {
    draw("C", [64, 128], [0, 64]);
    draw("C", [128, 192], [0, 64]);
    S().replaceBox(1, box([128, 192], [64, 128]));
    expect(analysis().change).not.toBeNull();
    S().hoverBox(0);
    expect(analysis().change).toBeNull();
    expect(panel()).toContain("was [128:192, 0:64]"); // a fact of the tile's row, whatever is pointed at
    S().hoverBox(null);
    S().toggleBoxHidden(1);
    expect(analysis().change).toBeNull();
    S().toggleBoxHidden(1);
    S().setInspectorTab("plan");
    expect(analysis().change).toBeNull();
    S().setInspectorTab("dependencies");
    draw("A", [0, 64], [0, 64]);
    expect(readoutCovers({ index: 1, before: box([128, 192], [0, 64]) }, S().selection!.parts, new Set(), null, "A")).toBe(false);
  });
});

describe("the earlier side of the comparison", () => {
  type Scope = { name: string; tiles: [number, number][][]; scope: () => void };
  const scopes: Scope[] = [
    { name: "one tile", tiles: [[[0, 1], [17, 18], [0, 128]]], scope: () => undefined },
    { name: "one tile of three, pointed at", tiles: [[[0, 1], [0, 8], [0, 128]], [[0, 1], [17, 18], [0, 128]], [[0, 1], [64, 72], [0, 64]]], scope: () => S().hoverBox(1) },
    { name: "three tiles merged", tiles: [[[0, 1], [0, 8], [0, 128]], [[0, 1], [17, 18], [0, 128]], [[0, 1], [64, 72], [0, 64]]], scope: () => undefined },
    { name: "two of three tiles", tiles: [[[0, 1], [0, 8], [0, 128]], [[0, 1], [17, 18], [0, 128]], [[0, 1], [64, 72], [0, 64]]], scope: () => S().toggleBoxHidden(2) },
  ];
  it.each(scopes)("is the readout the panel had before the edit: $name", ({ tiles, scope }) => {
    load("Multi-head attention");
    for (const tile of tiles) draw("Out", ...tile);
    scope();
    const index = tiles.length > 1 ? 1 : 0;
    const before = analysis();
    expect(before.change).toBeNull();
    S().replaceBox(index, box([0, 1], [60, 70], [0, 32]));
    const after = analysis();
    const change = after.change!;
    expect(change.metrics).toEqual(before.metrics);
    expect(change.reads).toEqual(before.reads);
    // The changes add up: what a row had, with what it gained and lost, is what it has.
    const elements = (rows: typeof before.upstream) => new Map(rows.map((row) => [row.tensorId, row.elements]));
    const [was, is] = [elements(before.upstream), elements(after.upstream)];
    for (const id of new Set([...was.keys(), ...is.keys()])) {
      const row = change.upstream.byTensor.get(id)!;
      const delta = row.kind === "changed" ? count(row.added) - count(row.dropped) : 0;
      expect(row.kind, id).not.toBe("unknown");
      expect(is.get(id) ?? 0, id).toBe((was.get(id) ?? 0) + delta);
    }
    // And undo restores the readout it was compared with. An excluded tile stays excluded.
    S().undoWorkspace();
    if (!S().hiddenBoxes.size) scope();
    expect(analysis().metrics).toEqual(before.metrics);
  });
});
