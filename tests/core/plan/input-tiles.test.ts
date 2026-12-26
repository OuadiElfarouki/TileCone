import { describe, expect, it } from "vitest";
import { inferredTiles, inputTiles } from "../../../src/core/plan/input-tiles";
import { tilePlan } from "../../../src/core/plan/plan";
import { compileDSL } from "../../../src/parse/compiler";

const graphOf = (src: string) => compileDSL(src).resolved;
const tilesOf = (src: string, tile: number[]) => Object.fromEntries(inputTiles(graphOf(src), "Y", tile));

describe("the operand tiles a result tile implies", () => {
  it.each([
    ["a matmul reads its rows and the whole contracted axis",
      "A = Tensor(256, 512)\nB = Tensor(512, 256)\nW = Tensor(256, 128)\nC = matmul(A, B)\nY = matmul(C, W)\n", [64, 32], { C: [64, 256] }],
    ["an elementwise operation reads its own tile, of any size", "X = Tensor(64, 64)\nA = relu(X)\nY = relu(A)\n", [13, 7], { A: [13, 7] }],
    ["one tensor in both slots takes what the two bands span", "X = Tensor(64, 64)\nA = relu(X)\nY = matmul(A, A)\n", [16, 16], { A: [64, 64] }],
    ["a convolution follows the stride and leaves the halo out",
      "X = Tensor(1, 3, 64, 64)\nA = relu(X)\nW = Tensor(8, 3, 3, 3)\nY = conv2d(A, W, stride=2, padding=1)\n", [1, 4, 8, 8], { A: [1, 3, 16, 16] }],
    ["a concat reaches the operand at each end", "X = Tensor(32, 8)\nZ = Tensor(32, 8)\nA = relu(X)\nB = relu(Z)\nY = concat([A, B], axis=0)\n",
      [16, 4], { A: [16, 4], B: [16, 4] }],
    ["a transpose swaps the axes", "X = Tensor(32, 64)\nA = relu(X)\nY = permute_dims(A, [1, 0])\n", [16, 8], { A: [8, 16] }],
    ["a flattened operand keeps the finest cut", "X = Tensor(128)\nA = relu(X)\nY = reshape(A, [4, 32])\n", [2, 8], { A: [8] }],
    ["a softmax reads its whole axis", "X = Tensor(32, 64)\nA = relu(X)\nY = softmax(A, axis=1)\n", [8, 8], { A: [8, 64] }],
  ])("%s", (_, src, tile, expected) => {
    expect(tilesOf(src as string, tile as number[])).toEqual(expected);
  });

  it("follows the operations back from a plan's tiled tensors, past untiled ones", () => {
    const graph = graphOf("X = Tensor(64, 32)\nW = Tensor(32, 16)\nA = relu(X)\nB = relu(A)\nY = matmul(B, W)\n");
    expect(Object.fromEntries(inferredTiles(tilePlan(graph, { Y: [10, 4] })))).toEqual({ A: [10, 32], B: [10, 32] });
    // A tensor of the plan speaks for what is upstream of it, and is not proposed for.
    expect(Object.fromEntries(inferredTiles(tilePlan(graph, { Y: [10, 4], B: [5, 8] })))).toEqual({ A: [5, 8] });
  });
});
