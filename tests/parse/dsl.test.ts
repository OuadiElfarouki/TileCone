import { describe, expect, it } from "vitest";
import { resolveGraph, Graph } from "../../src/core/graph";
import { EXAMPLES } from "../../src/examples/index";
import { toDSL } from "../../src/parse/dsl";
import { parseDSL } from "./helpers";
import { CompilationError, type CompilerDiagnostic, tryCompileDSL } from "../../src/parse/compiler";
import { propagateBackward } from "../../src/core/propagate";
import { box, fromBox } from "../../src/core/region";
import { checkGraph, G } from "../corpus/harness";
import { parseProgram } from "../../src/parse/parser";

const exampleNamed = (name: string) => {
  const example = EXAMPLES.find((candidate) => candidate.name === name);
  if (!example) throw new Error(`missing built-in example "${name}"`);
  return example;
};

/** The authored part of a graph, as plain data: what a DSL round trip must keep. */
function strip(g: Graph) {
  const tensors = Object.fromEntries(
    Object.entries(g.tensors).map(([id, t]) => [
      id,
      {
        id: t.id,
        name: t.name,
        shape: t.shape,
        dtype: t.dtype,
        ...(t.axisNames ? { axisNames: t.axisNames } : {}),
        ...(t.role ? { role: t.role } : {}),
      },
    ])
  );
  const nodes = g.nodes.map((n) => ({
    id: n.id,
    op: n.op,
    inputs: n.inputs,
    outputs: n.outputs,
    attrs: n.attrs,
    ...(n.label ? { label: n.label } : {}),
  }));
  return JSON.parse(JSON.stringify({ nodes, tensors, params: g.params, ...(g.derived ? { derived: g.derived } : {}) }));
}

describe("DSL", () => {
  it("parses the spec's example", () => {
    const g = parseDSL(`M = 8
N = 8
K = 16

# a comment
A = Tensor(M, K, dtype=float16)
B = Tensor(K, N, dtype=float16)

C = einsum("mk,kn->mn", A, B)
D = softmax(C, axis=-1)
`);
    const rg = resolveGraph(g);
    expect(rg.tensors["C"].resolved).toEqual([8, 8]);
    expect(rg.tensors["D"].resolved).toEqual([8, 8]);
    expect(rg.tensors["A"].dtype).toBe("f16");
  });

  it("supports multi-output split and sugar names", () => {
    const g = parseDSL(`X = Tensor(6, 4, dtype=float16)
A, B = split(X, [2, 4], axis=0)
C = add(A, A)
S = sum(C, axis=1, keepdims=true)
`);
    const rg = resolveGraph(g);
    expect(rg.tensors["A"].resolved).toEqual([2, 4]);
    expect(rg.tensors["B"].resolved).toEqual([4, 4]);
    expect(rg.tensors["S"].resolved).toEqual([2, 1]);
    expect(rg.tensors["A"].dtype).toBe("f16");
    expect(rg.tensors["B"].dtype).toBe("f16");
    expect(rg.tensors["S"].dtype).toBe("f16");
  });

  it("uses Parameter for learned graph inputs", () => {
    const g = resolveGraph(parseDSL(`M = 4
K = 6
N = 8
A = Tensor(M, K, dtype=float16)
B = Parameter(K, N, dtype=float16)
Bias = Parameter(N, dtype=float16)
C = matmul(A, B)
D = add(C, Bias)
`));
    expect(g.tensors["A"].role).toBeUndefined(); // plain activation
    expect(g.tensors["B"].role).toBe("weight");
    expect(g.tensors["Bias"].role).toBe("weight");
    expect(g.tensors["D"].resolved).toEqual([4, 8]);
    // a weight is still just a graph input to the analysis
    expect(g.tensors["B"].producer).toBeUndefined();
  });

  it("reduce accepts the singular axis= spelling", () => {
    const g = resolveGraph(parseDSL(`X = Tensor(4, 6, dtype=float32)
s = sum(X, axis=-1)
m = mean(X, axis=0)
`));
    expect(g.tensors["s"].resolved).toEqual([4]);
    expect(g.tensors["m"].resolved).toEqual([6]);
  });

  it("rejects the removed declaration grammar", () => {
    for (const source of ["params M=4\n", "input X [4] f32\n", "weight W [4] f16\n"]) {
      const bad = () => parseDSL(source);
      expect(bad).toThrow(CompilationError);
      expect(bad).toThrow(/expected an assignment/);
    }
  });

  it("says which parameter a call is missing", () => {
    expect(() => parseDSL("X = Tensor(4, 6, dtype=float32)\ns = softmax(X)\n")).toThrow(/softmax\(\) is missing axis/);
  });

  it("reports line numbers on errors", () => {
    expect(() => parseDSL(`X = Tensor(4, dtype=float32)\nY = bogus_op_name(X`)).toThrow(/line 2/);
  });

  /* A fused projection is the reason `sizes` exists in named dimensions: with
     literal sizes, editing H silently splits the wrong columns. */
  it("cuts a split on symbolic sizes", () => {
    const text = `H = 8
KVH = 2
D = 32
X = Tensor(4, H*D+2*KVH*D, dtype=float16)
Q, K, V = split(X, [H*D, KVH*D, KVH*D], axis=-1)
`;
    const g = resolveGraph(parseDSL(text));
    expect(g.tensors.Q.resolved).toEqual([4, 256]);
    expect(g.tensors.K.resolved).toEqual([4, 64]);
    expect(g.tensors.V.resolved).toEqual([4, 64]);
    expect(toDSL(parseDSL(text))).toContain("split(X, [H*D, KVH*D, KVH*D], axis=-1)");
  });

  it("reports symbolic sizes that do not cut up the axis", () => {
    const bad = () => resolveGraph(parseDSL(`H = 8
D = 32
X = Tensor(4, 100, dtype=float16)
A, B = split(X, [H*D, D], axis=-1)
`));
    expect(bad).toThrow(/don't sum to extent 100/);
  });

  /* An attribute holding a dimension expression is source, not a string: it has
     to print as the author wrote it, because expanding a composite writes this
     text back into the editor. Free text such as an equation still quotes. */
  it("prints dimension expressions bare and other strings quoted", () => {
    const out = toDSL(parseDSL(`B = 2
E = 4
X = Tensor(B, E, dtype=float16)
W = Tensor(E, E, dtype=float16)
Y = einsum("be,ef->bf", X, W)
Z = reshape(Y, [B, E*1])
`));
    expect(out).toContain("reshape(Y, [B, E*1])");
    expect(out).toContain('einsum("be,ef->bf"');
  });

  it("round-trips graph -> DSL -> graph losslessly", () => {
    for (const ex of EXAMPLES) {
      const g1 = parseDSL(ex.dsl);
      const g2 = parseDSL(toDSL(g1));
      expect(strip(g2), ex.name).toEqual(strip(g1));
    }
  });

  it("writes a node after the producers it reads, whatever the node list's order", () => {
    const byId = (g: Graph) => {
      const s = strip(g);
      return { ...s, nodes: [...s.nodes].sort((a: { id: string }, b: { id: string }) => a.id.localeCompare(b.id)) };
    };
    for (const ex of EXAMPLES) {
      const g1 = parseDSL(ex.dsl);
      const reversed: Graph = { ...g1, nodes: [...g1.nodes].reverse() };
      resolveGraph(reversed); // a valid graph in this order
      const g2 = parseDSL(toDSL(reversed));
      expect(byId(g2), ex.name).toEqual(byId(g1));
    }
  });

  it("keeps identifiers that coincide with object prototype names", () => {
    const graph = parseDSL("__proto__ = 4\ntoString = Tensor(__proto__)\n");
    expect(Object.prototype.hasOwnProperty.call(graph.params, "__proto__")).toBe(true);
    expect(resolveGraph(graph).tensors["toString"].resolved).toEqual([4]);
  });
});

describe("built-in examples", () => {
  it("all examples parse, resolve, and propagate from their default selection", () => {
    for (const ex of EXAMPLES) {
      const g = resolveGraph(parseDSL(ex.dsl));
      if (ex.defaultSelection) {
        const { tensor, box: b } = ex.defaultSelection;
        const res = propagateBackward(g, { tensorId: tensor, region: fromBox(b.map(([lo, hi]) => ({ lo, hi }))) });
        expect(res.tensors.size, ex.name).toBeGreaterThan(1);
      }
    }
  });

  it("attention: one output token row pulls full K and V for every head", () => {
    const g = resolveGraph(parseDSL(exampleNamed("Multi-head attention").dsl));
    const res = propagateBackward(g, {
      tensorId: "Out",
      region: fromBox(box([0, 1], [17, 18], [0, 128])),
    });
    // Kh/Vh: [B,H,S,D] fully needed
    expect(res.tensors.get("Kh")!.region.boxes).toEqual([box([0, 1], [0, 4], [0, 128], [0, 32])]);
    expect(res.tensors.get("Vh")!.region.boxes).toEqual([box([0, 1], [0, 4], [0, 128], [0, 32])]);
    // scores: only the query row 17, all keys
    expect(res.tensors.get("Scores")!.region.boxes).toEqual([
      box([0, 1], [0, 4], [17, 18], [0, 128]),
    ]);
    expect(res.tensors.get("Scores")!.region.exact).toBe(true);
  });

  it("grouped-query attention: a whole group of query heads reads one KV head", () => {
    const g = resolveGraph(parseDSL(exampleNamed("Grouped-query decode step").dsl));
    const cache = (cols: [number, number]) =>
      propagateBackward(g, {
        tensorId: "Out",
        region: fromBox(box([0, 1], [3, 4], cols)),
      }).tensors.get("Kc")!;

    // One query head, and then all four heads sharing KV head 0: the query work
    // quadruples, the band of cache read does not.
    const one = cache([0, 32]);
    const group = cache([0, 128]);
    expect(one.region.boxes).toEqual([box([0, 1], [0, 1], [0, 96], [0, 32])]);
    expect(group.region.boxes).toEqual(one.region.boxes);
    expect(group.region.exact).toBe(true);

    // The next group reads the other KV head, so the two bands are disjoint.
    expect(cache([128, 160]).region.boxes).toEqual([box([0, 1], [1, 2], [0, 96], [0, 32])]);
  });

  /* The fused projection is one tensor cut three ways, so a single query head
     reaches three disjoint column bands of it: its own query columns, and the
     key and value columns of the KV head its group shares. */
  it("grouped-query attention: one head reaches three bands of the fused weight", () => {
    const g = resolveGraph(parseDSL(exampleNamed("Grouped-query decode step").dsl));
    const weight = (cols: [number, number]) =>
      propagateBackward(g, {
        tensorId: "Out",
        region: fromBox(box([0, 1], [3, 4], cols)),
      }).tensors.get("Wqkv")!;

    // 8 query heads of 32, then 2 key heads of 32, then 2 value heads of 32.
    expect(weight([0, 32]).region.boxes).toEqual([
      box([0, 256], [0, 32]),
      box([0, 256], [256, 288]),
      box([0, 256], [320, 352]),
    ]);
    expect(weight([0, 32]).region.exact).toBe(true);
    expect(weight([128, 160]).region.boxes).toEqual([
      box([0, 256], [128, 160]),
      box([0, 256], [288, 320]),
      box([0, 256], [352, 384]),
    ]);
  });

  /* The one example whose dependency is not decidable from the graph, and the
     example comment tells the reader what to edit to make it decidable - so
     both halves of that claim are checked here. */
  it("mixture of experts: routing is data until it is declared", () => {
    const source = exampleNamed("MoE expert dispatch").dsl;
    const cone = (dsl: string) =>
      propagateBackward(resolveGraph(parseDSL(dsl)), {
        tensorId: "Y",
        region: fromBox(box([3, 4], [0, 64])),
      }).tensors;

    const unknown = cone(source).get("W1")!;
    expect(unknown.region.boxes).toEqual([box([0, 8], [0, 128], [0, 256])]);
    expect(unknown.region.exact).toBe(false);

    const declared = cone(
      source.replace(/take\((W[12]), Idx, axis=0\)/g, "take($1, Idx, axis=0, index_values=[3, 5])")
    ).get("W1")!;
    expect(declared.region.boxes).toEqual([
      box([3, 4], [0, 128], [0, 256]),
      box([5, 6], [0, 128], [0, 256]),
    ]);
    expect(declared.region.exact).toBe(true);
  });

  it("examples validate against the oracle at miniature shapes", () => {
    // reshape trap + layernorm residual + cumsum are cheap enough to brute force as-is
    checkGraph(parseDSL(exampleNamed("Reshape trap").dsl), { perTensorElementCap: 16 });
    const miniLN = parseDSL(`S = 4
E = 6
X = Tensor(S, E, dtype=float32)
W = Tensor(E, dtype=float32)
Bb = Tensor(E, dtype=float32)
H = layer_norm(X, W, Bb)
Y = add(H, X)
`);
    checkGraph(miniLN, { perTensorElementCap: 12 });
    const miniCumsum = parseDSL(`S = 7
X = Tensor(S, dtype=float32)
Y = cumulative_sum(X, axis=0, reverse=false)
Z = cumulative_sum(Y, axis=0, reverse=false)
`);
    checkGraph(miniCumsum);
    const miniAttn = parseDSL(`B = 1
H = 2
S = 4
D = 3
X = Tensor(B, S, H*D, dtype=float32)
Wq = Tensor(H*D, H*D, dtype=float32)
Wk = Tensor(H*D, H*D, dtype=float32)
Wv = Tensor(H*D, H*D, dtype=float32)
Wo = Tensor(H*D, H*D, dtype=float32)
Qp = einsum("bse,ef->bsf", X, Wq)
Kp = einsum("bse,ef->bsf", X, Wk)
Vp = einsum("bse,ef->bsf", X, Wv)
Q4 = reshape(Qp, [B, S, H, D])
K4 = reshape(Kp, [B, S, H, D])
V4 = reshape(Vp, [B, S, H, D])
Qh = permute_dims(Q4, [0, 2, 1, 3])
Kh = permute_dims(K4, [0, 2, 1, 3])
Vh = permute_dims(V4, [0, 2, 1, 3])
Scores = einsum("bhqd,bhkd->bhqk", Qh, Kh)
P = softmax(Scores, axis=-1)
Z = einsum("bhqk,bhkd->bhqd", P, Vh)
Zt = permute_dims(Z, [0, 2, 1, 3])
Zm = reshape(Zt, [B, S, H*D])
Out = einsum("bse,ef->bsf", Zm, Wo)
`);
    checkGraph(miniAttn, { perTensorElementCap: 3, boxSelections: 1, forward: false });
    const miniConv = parseDSL(`N = 1
C = 2
F1 = 2
F2 = 2
H = 6
W = 6
X = Tensor(N, C, H, W, dtype=float32)
W1 = Tensor(F1, C, 3, 3, dtype=float32)
W2 = Tensor(F2, F1, 3, 3, dtype=float32)
Y1 = conv2d(X, W1, stride=2, padding=1)
Y2 = conv2d(Y1, W2, stride=2, padding=1)
`);
    checkGraph(miniConv, { perTensorElementCap: 4, boxSelections: 1, forward: false });
    const miniGemm = parseDSL(`M = 4
N = 4
K = 5
A = Tensor(M, K, dtype=float32)
B = Tensor(K, N, dtype=float32)
C = matmul(A, B)
`);
    checkGraph(miniGemm);
  });
});

/* The parser used to accept several things quietly. Each of these is a case
   where it changed the program instead of refusing it. */
describe("what the parser refuses", () => {
  const parseFails = (src: string): CompilerDiagnostic => {
    const result = tryCompileDSL(src);
    if (result.ok) throw new Error("expected a parse error, but the source compiled");
    return result.diagnostics[0];
  };

  it("rejects trailing input after a constructor", () => {
    const error = parseFails("X = Tensor(4, 8, dtype=float32) THIS_IS_GARBAGE\n");
    expect(error.phase).toBe("parse");
    expect(error.message).toContain("trailing input");
    expect(error.span.start.line).toBe(1);
  });

  it("rejects an internal dtype spelling from the removed grammar", () => {
    const error = parseFails("X = Tensor(4, 8, dtype=f32)\n");
    expect(error.message).toContain("dtype must be one of");
  });

  /* The DSL and the IR spell dtypes differently, so the mapping is a seam with
     two sides and no test can check one alone: every external spelling must
     land on its internal name, and `toDSL` must put the external one back or a
     saved graph reopens as a source the parser rejects. */
  it.each([
    ["float32", "f32"],
    ["float16", "f16"],
    ["bfloat16", "bf16"],
    ["float8", "f8"],
    ["int32", "i32"],
    ["int8", "i8"],
    ["bool", "bool"],
  ])("maps the dtype spelling %s to %s and back", (external, internal) => {
    const graph = parseDSL(`X = Tensor(4, dtype=${external})\n`);
    expect(graph.tensors.X.dtype).toBe(internal);
    expect(toDSL(graph)).toContain(`dtype=${external}`);
  });

  /* The removed grammar put the dtype last as a bare word: `input A [M, K] f16`.
     Read as a dimension that word is a symbol, and the mistake used to surface
     three phases later as `unbound symbolic dim "fp16"` - a true statement
     about a graph nobody meant to write. */
  it("names the mistake when a dtype is written where a dimension belongs", () => {
    expect(parseFails("X = Tensor(4, float16)\n").message).toContain("write dtype=float16");
    expect(parseFails("X = Tensor(a=4, b=float16)\n").message).toContain("write dtype=float16");
    // Only an exact spelling: a symbol may still be named after one.
    expect(parseDSL("float16x = 4\nX = Tensor(float16x, dtype=float32)\n").tensors.X.shape).toEqual([
      "float16x",
    ]);
  });

  /* The constructor always wins in call position, so a tensor bound to one of
     these names could never be read back. */
  it.each([
    ["Tensor = Tensor(4, dtype=float32)\n"],
    ["X = Tensor(4, dtype=float32)\nParameter = relu(X)\n"],
    ["X = Tensor(4, 4, dtype=float32)\nA, Tensor = split(X, [2, 2], axis=0)\n"],
  ])("refuses a constructor name as a tensor name: %s", (source) => {
    expect(parseFails(source).message).toContain("cannot name a tensor");
  });

  it("still allows a declaration with no dtype at all", () => {
    const graph = parseDSL("X = Tensor(4, 8)\n");
    expect(graph.tensors.X.dtype).toBe("f32");
  });
});

describe("numeric literals", () => {
  /* Asserted on the syntax tree: no operation declares a float parameter
     today, and whether a function accepts one is its signature's business,
     not the lexer's. */
  const argValues = (source: string) => {
    const { program, errors } = parseProgram(source);
    expect(errors).toEqual([]);
    const call = program.stmts[program.stmts.length - 1];
    if (call.kind !== "call") throw new Error("expected a call");
    return Object.fromEntries(
      call.args.flatMap((arg) => (arg.kind === "named" && arg.value.kind === "number" ? [[arg.name.value, arg.value.value]] : []))
    );
  };

  it("reads scientific notation in arguments", () => {
    expect(argValues("X = Tensor(4, dtype=float32)\nY = f(X, probe=1e-5)")).toEqual({ probe: 1e-5 });
  });

  it("reads exponents and leading-dot decimals", () => {
    expect(argValues("X = Tensor(4, dtype=float32)\nY = f(X, a=2.5E+3, b=.5, c=-1.5e-2)")).toEqual({
      a: 2500,
      b: 0.5,
      c: -0.015,
    });
  });

  it("reads scientific notation in dimensions and shapes", () => {
    const graph = parseDSL("N = 2e3\nX = Tensor(N, 1e2, dtype=float32)\n");
    expect(graph.params.N).toBe(2000);
    expect(graph.tensors.X.shape).toEqual(["N", 100]);
  });
});

describe("toDSL keeps what the call does not already say", () => {
  it("refuses to print a node with an attribute no parameter writes", () => {
    // `fn` and `nary` are recovered from the call itself; anything else must
    // have a parameter, or expanding a composite and recompiling would lose it.
    const graph = G({ X: [4] }, [["n", "elementwise", ["X"], ["Y"], { fn: "relu", nary: 1, alpha: 0.2 }]]);
    expect(() => toDSL(graph)).toThrow('relu() has no parameter for the elementwise attribute "alpha"');
  });
});
