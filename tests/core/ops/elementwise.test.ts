/**
 * Numbers as operands of elementwise functions. A number changes no region, so
 * the reference is the same call with a rank 0 tensor in its place, which the
 * oracle corpus checks on its own.
 */

import { describe, expect, it } from "vitest";
import { executeQuery } from "../../../src/core/executor";
import { resolveGraph } from "../../../src/core/graph";
import { box, fromBox } from "../../../src/core/region";
import { compileDSL, tryCompileDSL } from "../../../src/parse/compiler";
import { G } from "../../corpus/harness";
import { coneMetrics } from "../../corpus/queries";

const DECLARED = "X = Tensor(4, 6)\nY = Tensor(6)\n";
const graphOf = (call: string) => compileDSL(`${DECLARED}s = Tensor()\nZ = ${call}\n`).resolved;
const tile = fromBox(box([1, 3], [2, 5]));

describe("a number against a tensor of rank 0", () => {
  it.each([
    ["multiply(X, 0.5)", "multiply(X, s)"],
    ["subtract(1, X)", "subtract(s, X)"],
    ["pow(X, 2)", "pow(X, s)"],
    ["add(X, 3, Y)", "add(X, s, Y)"],
    ["add(X, 1, X)", "add(X, s, X)"],
    ["divide(2, X)", "divide(s, X)"],
  ])("%s has the regions and work of %s, and reads 4 bytes less", (number, tensor) => {
    const [a, b] = [graphOf(number), graphOf(tensor)];
    const regions = (g: typeof a) =>
      [...executeQuery(g, { tensorId: "Z", region: tile, direction: "backward" }).backward!.tensors]
        .filter(([id]) => id !== "s").map(([id, { region }]) => [id, region]);
    expect(regions(a)).toEqual(regions(b));
    const [ma, mb] = [a, b].map((g) => coneMetrics(g, "Z", tile));
    expect(ma.flops).toEqual(mb.flops);
    expect(mb.inputBytes.value! - ma.inputBytes.value!).toBe(4);
  });
});

describe("the dtype of a result with a number", () => {
  const dtype = (declared: string, call: string) => {
    const result = tryCompileDSL(`X = Tensor(4, dtype=${declared})\nZ = ${call}\n`);
    return result.ok ? result.program.resolved.tensors.Z.dtype : result.diagnostics[0].message;
  };

  it("is the tensor's", () => {
    expect(dtype("float16", "multiply(X, 0.5)")).toBe("f16");
    expect(dtype("bfloat16", "pow(X, 2)")).toBe("bf16");
    expect(dtype("int32", "add(X, 1)")).toBe("i32");
  });

  it("is float32 where the function has no integer result", () => {
    expect(dtype("int32", "divide(X, 2)")).toBe("f32");
    expect(dtype("int32", "pow(X, 0.5)")).toBe("f32");
  });

  it("refuses a number the dtype does not have", () => {
    expect(dtype("int32", "add(X, 0.5)")).toBe(
      "add: the number 0.5 is not a value int32 can hold - insert an astype(...) to choose the result's dtype");
    expect(dtype("bool", "maximum(X, 1)")).toContain("the number 1 is not a value bool can hold");
  });

  it.each([["int8", -128, 127], ["uint8", 0, 255], ["int32", -2147483648, 2147483647]])("holds %s to its range", (declared, low, high) => {
    for (const n of [low, high]) expect(dtype(declared, `add(X, ${n})`)).not.toContain("the number");
    for (const n of [low - 1, high + 1]) expect(dtype(declared, `add(X, ${n})`)).toContain(`the number ${n} is not a value ${declared} can hold`);
    expect(dtype(declared, "divide(X, 1000)")).toBe("f32");
  });

  it("refuses an int64 whose digits a double loses", () => {
    expect(dtype("int64", "add(X, 9007199254740991)")).toBe("i64");
    expect(dtype("int64", "add(X, 9007199254740993)")).toContain("is too large to be read exactly");
    expect(dtype("float32", "add(X, 1e21)")).toBe("f32");
  });
});

describe("a graph built without the DSL", () => {
  const resolve = (inputs: string[], attrs: Record<string, unknown>) => () =>
    resolveGraph(G({ A: [4], B: [4] }, [["n", "elementwise", inputs, ["Y"], attrs]]));

  it("has as many places for tensors as inputs", () => {
    expect(resolve(["A"], { fn: "add", numbers: [null, 1] })).not.toThrow();
    expect(resolve(["A", "B"], { fn: "add", numbers: [null, 1] })).toThrow("numbers leaves 1 operand for tensors, got 2");
    expect(resolve(["A"], { fn: "add", numbers: [null, null, 1] })).toThrow("numbers leaves 2 operands for tensors, got 1");
  });

  it("counts a number towards the function's operands", () => {
    expect(resolve(["A"], { fn: "relu", numbers: [null, 1] })).toThrow("relu takes exactly 1 input, got 2");
    expect(resolve(["A", "B"], { fn: "divide", numbers: [null, 1, null] })).toThrow("divide takes exactly 2 inputs, got 3");
  });

  it.each([[[]], [[null, null]], [[null, "1"]], [[null, Infinity]], [[null, NaN]], [1]])("refuses numbers %j", (numbers) => {
    expect(resolve(["A", "B"], { fn: "add", numbers })).toThrow("numbers: expected a list of finite numbers");
  });
});
