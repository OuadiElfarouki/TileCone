import { describe, expect, it } from "vitest";
import { executeQuery } from "../../src/core/executor";
import { graphOutputs } from "../../src/core/graph";
import { withNumbers } from "../../src/core/ops/kinds";
import { box, count, fromBox, type Region } from "../../src/core/region";
import { compileDSL } from "../../src/parse/compiler";
import { signatureForNode } from "../../src/parse/signatures";

/**
 * What the Python exporter writes, read by the real compiler. The files come from
 * `python/tests/fixtures.py`, so this needs no Python; its own `--check` reports drift.
 */
const files = import.meta.glob("../fixtures/pytorch/*", {
  query: "?raw",
  import: "default",
  eager: true,
}) as Record<string, string>;

type Expectation = {
  inputs: { name: string; role: "input" | "parameter"; shape: number[]; dtype: string }[];
  operations: { name: string; function: string; operands: string[]; shape: number[]; dtype: string; line: number }[];
  output: string;
  /** The submodules with several operations, for the page that `tilecone.show` writes. */
  groups: { name: string; operations: string[] }[];
  /** Output tile to the boxes it needs of each input, written by hand. */
  tiles: Record<string, Record<string, string[]>>;
};

const read = (file: string) => files[`../fixtures/pytorch/${file}`];
const names = Object.keys(files).filter((f) => f.endsWith(".tc")).map((f) => f.split("/").pop()!.slice(0, -3)).sort();
const DTYPES: Record<string, string> = { f32: "float32", f16: "float16", bf16: "bfloat16" };

const parseBox = (text: string) =>
  box(...text.split(",").map((range) => range.split(":").map(Number) as [number, number]));
const printBoxes = (region: Region) =>
  region.boxes.map((b) => b.map((i) => `${i.lo}:${i.hi}`).join(",")).sort();

const load = (name: string) => ({
  source: read(`${name}.tc`),
  expected: JSON.parse(read(`${name}.json`)) as Expectation,
});

/** Backward demand of an output tile on each graph input, by name. */
function demand(source: string, tile: string) {
  const { resolved } = compileDSL(source);
  const [output] = graphOutputs(resolved);
  const { backward } = executeQuery(resolved, { tensorId: output.id, region: fromBox(parseBox(tile)), direction: "backward" });
  return [...backward!.tensors]
    .filter(([id]) => !resolved.tensors[id].producer)
    .map(([id, { region }]) => ({ name: resolved.tensors[id].name, region }));
}

describe("programs exported from PyTorch", () => {
  it("has the fixtures", () => expect(names).toEqual(["arithmetic", "attention", "biased_mlp", "block", "broadcasting", "causal_attention", "causal_block", "decode", "every_reduction", "gemm", "library_attention", "library_encoder", "mlp", "multi_head", "names", "norm_two_axes", "normalized", "packed_chunk", "packed_split", "packed_unbind", "pointwise", "projection", "reductions", "rotary", "rotary_interleaved", "shared_batch", "shared_operand", "slices", "swiglu", "transposed", "views", "written_rms"]));

  it.each(names)("%s compiles to the captured graph", (name) => {
    const { source, expected } = load(name);
    const { resolved, warnings } = compileDSL(source);
    const nameOf = (id: string) => resolved.tensors[id].name;
    expect(warnings).toEqual([]);
    expect(
      Object.values(resolved.tensors).filter((t) => !t.producer).map((t) => ({
        name: t.name,
        role: t.role === "weight" ? "parameter" : "input",
        shape: t.resolved,
        dtype: DTYPES[t.dtype],
      }))
    ).toEqual(expected.inputs);
    expect(
      // Source order. `topo` may order independent operations differently.
      resolved.nodes.map((node) => {
        const result = resolved.tensors[node.outputs[0]];
        return {
          name: result.name,
          function: // A subscript has no function name.
          signatureForNode(node.op, node.attrs)?.name ?? node.op,
          // The exporter lists a number as Python writes it, so both are read as numbers.
          operands: withNumbers(node.attrs.numbers, node.inputs.map(nameOf)),
          shape: result.resolved,
          dtype: DTYPES[result.dtype],
        };
      })
    ).toEqual(expected.operations.map(({ line: _line, operands, ...operation }) => ({
      ...operation,
      operands: operands.map((o) => (Number.isNaN(Number(o)) ? o : Number(o))),
    })));
    expect(graphOutputs(resolved).map((t) => t.name)).toEqual([expected.output]);
    const lines = source.split("\n");
    for (const { name: result, line } of expected.operations) expect(lines[line - 1]).toMatch(`${result} = `);
  });

  it.each(names)("%s needs the hand-derived regions", (name) => {
    const { source, expected } = load(name);
    expect(Object.keys(expected.tiles).length).toBeGreaterThan(0);
    for (const [tile, needed] of Object.entries(expected.tiles)) {
      const found = demand(source, tile);
      expect(found.every(({ region }) => region.exact)).toBe(true);
      expect(Object.fromEntries(found.map(({ name: input, region }) => [input, printBoxes(region)]))).toEqual(needed);
    }
  });

  it("counts the elements both slots of a shared operand read once", () => {
    const [{ region }] = demand(load("shared_operand").source, "1:3,0:2");
    expect(count(region)).toBe(12);
  });
});
