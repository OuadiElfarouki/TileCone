import { describe, expect, it } from "vitest";
import { executeQuery } from "../../src/core/executor";
import { graphOutputs } from "../../src/core/graph";
import { fromBox, type Box } from "../../src/core/region";
import { compileDSL } from "../../src/parse/compiler";
import corpus from "../fixtures/pytorch/random.jsonl?raw";

/**
 * What TileCone says a tile needs, against what PyTorch reads. The programs and the
 * dependencies come from `python/tests/random_programs.py`, so this needs no Python.
 */
type Program = {
  operation: string;
  seed: number;
  dsl: string;
  output: { name: string; shape: number[] };
  /** `needed[o][i]` is "1" where element o of the output reads element i, both row-major. */
  inputs: { name: string; shape: number[]; needed: string[] }[];
};

const programs = corpus.trimEnd().split("\n").map((line) => JSON.parse(line) as Program);
const operations = [...new Set(programs.map((p) => p.operation))];

const elements = (shape: number[]) => shape.reduce((n, extent) => n * extent, 1);
const position = (n: number, shape: number[]) =>
  shape.map((extent, axis) => Math.floor(n / elements(shape.slice(axis + 1))) % extent);
const inside = (at: number[], box: Box) => box.every(({ lo, hi }, axis) => lo <= at[axis] && at[axis] < hi);

/** Every element on its own, then a few larger tiles. */
function tilesOf(shape: number[]): Box[] {
  const single = Array.from({ length: elements(shape) }, (_, n) => position(n, shape).map((i) => ({ lo: i, hi: i + 1 })));
  const larger = [
    shape.map((extent) => ({ lo: 0, hi: Math.ceil(extent / 2) })),
    shape.map((extent) => ({ lo: Math.floor(extent / 2), hi: extent })),
    shape.map((extent, axis) => (axis === 0 ? { lo: 0, hi: extent } : { lo: extent - 1, hi: extent })),
    shape.map((extent) => ({ lo: 0, hi: extent })),
  ];
  return [...single, ...larger];
}

/** Elements that only one side reports. TileCone may enlarge a region and say so, but these programs give it no reason to. */
function disagreements({ dsl, output, inputs }: Program): string[] {
  const { resolved, warnings } = compileDSL(dsl);
  const outputs = graphOutputs(resolved);
  expect(warnings).toEqual([]);
  expect(outputs.map((t) => ({ name: t.name, shape: t.resolved }))).toEqual([output]);
  const found: string[] = [];
  for (const tile of tilesOf(output.shape)) {
    const rows = Array.from({ length: elements(output.shape) }, (_, n) => n).filter((n) => inside(position(n, output.shape), tile));
    const { backward } = executeQuery(resolved, { tensorId: outputs[0].id, region: fromBox(tile), direction: "backward" });
    for (const { name, shape, needed } of inputs) {
      const tensor = Object.values(resolved.tensors).find((t) => t.name === name && !t.producer)!;
      expect(tensor.resolved).toEqual(shape);
      const region = backward!.tensors.get(tensor.id)?.region;
      expect(region?.exact ?? true).toBe(true);
      for (let n = 0; n < elements(shape); n++) {
        const at = position(n, shape);
        const reported = region?.boxes.some((box) => inside(at, box)) ?? false;
        const read = rows.some((row) => needed[row][n] === "1");
        if (read === reported) continue;
        const where = tile.map(({ lo, hi }) => `${lo}:${hi}`).join(",");
        found.push(`[${where}] ${read ? "misses" : "adds"} ${name}[${at}]`);
      }
    }
  }
  return found;
}

describe("dependencies of random PyTorch programs", () => {
  it.each(operations)("%s", (operation) => {
    for (const program of programs.filter((p) => p.operation === operation)) {
      expect(disagreements(program), `seed ${program.seed}\n${program.dsl}`).toEqual([]);
    }
  });

  it("notices a wrong axis and a missing operand", () => {
    const x = { name: "x", shape: [2, 2], needed: ["1100", "1100", "0011", "0011"] };
    const softmax = (axis: number): Program => ({
      operation: "", seed: 0, dsl: `x = Tensor(2, 2, dtype=float32)\ny = softmax(x, axis=${axis})`,
      output: { name: "y", shape: [2, 2] }, inputs: [x],
    });
    expect(disagreements(softmax(1))).toEqual([]);
    expect(disagreements(softmax(0))).toContain("[0:1,0:1] misses x[0,1]");
    expect(disagreements(softmax(0))).toContain("[0:1,0:1] adds x[1,0]");

    const sum = (right: string): Program => ({
      operation: "", seed: 0, dsl: `a = Tensor(2, dtype=float32)\nb = Tensor(2, dtype=float32)\nc = add(a, ${right})`,
      output: { name: "c", shape: [2] },
      inputs: ["a", "b"].map((name) => ({ name, shape: [2], needed: ["10", "01"] })),
    });
    expect(disagreements(sum("b"))).toEqual([]);
    expect(() => disagreements(sum("a"))).not.toThrow();
    expect(disagreements(sum("a"))).toContain("[0:1] misses b[0]");
  });
});
