import { describe, expect, it } from "vitest";
import { coneFindings, MAX_NOTES } from "../../src/core/notes";
import { propagateBackward } from "../../src/core/propagate";
import { box, fromBox } from "../../src/core/region";
import { compileDSL } from "../../src/parse/compiler";

const notesFor = (dsl: string, tensor: string, sel: [number, number][]) => {
  const { resolved } = compileDSL(dsl);
  const back = propagateBackward(resolved, {
    tensorId: tensor,
    region: fromBox(sel.map(([lo, hi]) => ({ lo, hi }))),
  });
  return { resolved, back, notes: coneFindings(resolved, back).notes };
};

const GEMM = `M = 64
N = 64
K = 128
A = Tensor(M, K, dtype=float16)
B = Tensor(K, N, dtype=float16)
C = matmul(A, B)
`;

describe("contraction notes", () => {
  it("names the contracted axis and its extent", () => {
    const { notes } = notesFor(GEMM, "C", [[0, 16], [0, 16]]);
    expect(notes).toHaveLength(1);
    expect(notes[0].op).toBe("matmul");
    // the DSL declared this axis as K, so the note must say K - not the
    // internal einsum label
    expect(notes[0].text).toContain("contracts K=128 in full");
    expect(notes[0].text).toContain("A and B");
  });

  it("attributes the note to the node that causes it", () => {
    const { notes } = notesFor(GEMM, "C", [[0, 16], [0, 16]]);
    const { resolved } = notesFor(GEMM, "C", [[0, 16], [0, 16]]);
    expect(resolved.topo.some((n) => n.id === notes[0].nodeId)).toBe(true);
  });

  it("says nothing about a tensor the cone never reached", () => {
    // selecting an input means no operation is upstream of it at all
    const { notes } = notesFor(GEMM, "A", [[0, 8], [0, 8]]);
    expect(notes).toEqual([]);
  });
});

describe("reduction and normalization notes", () => {
  it("softmax names the axis it normalises over", () => {
    const { notes } = notesFor(
      `X = Tensor(8, 32, dtype=float32)
Y = softmax(X, axis=-1)
`,
      "Y",
      [[0, 2], [0, 4]]
    );
    expect(notes).toHaveLength(1);
    expect(notes[0].text).toContain("softmax normalises X along axis 1");
    expect(notes[0].text).toContain("32 wide");
  });

  it("normalization also reports the axes that stay independent", () => {
    // the fusable half matters: reporting only the constraint would make
    // layernorm look less tileable than it is
    const { notes } = notesFor(
      `X = Tensor(16, 32, dtype=float16)
W = Tensor(32, dtype=float16)
Bb = Tensor(32, dtype=float16)
H = layer_norm(X, W, Bb)
`,
      "H",
      [[0, 4], [0, 32]]
    );
    const text = notes.map((n) => n.text).join(" ");
    expect(text).toContain("statistics");
    // one free axis: singular agreement
    expect(text).toContain("axis 0 stays independent");
  });

  it("agrees in number when several axes stay independent", () => {
    const { notes } = notesFor(
      `X = Tensor(4, 8, 32, dtype=float16)
W = Tensor(32, dtype=float16)
Bb = Tensor(32, dtype=float16)
H = layer_norm(X, W, Bb)
`,
      "H",
      [[0, 2], [0, 2], [0, 32]]
    );
    expect(notes.map((n) => n.text).join(" ")).toContain("axes 0, 1 stay independent");
  });

  it("a reduction names its collapsed axes", () => {
    const { notes } = notesFor(
      `X = Tensor(8, 16, dtype=float32)
Y = sum(X, axis=1)
`,
      "Y",
      [[0, 4]]
    );
    expect(notes.map((n) => n.text).join(" ")).toContain("reduces X over axis 1");
  });
});

describe("notes never over-claim", () => {
  it("a chain of elementwise ops produces no notes but is not 'no cone'", () => {
    const dsl = `X = Tensor(8, 8, dtype=float32)
Y = relu(X)
Z = add(Y, X)
`;
    const { resolved, back, notes } = notesFor(dsl, "Z", [[0, 4], [0, 4]]);
    expect(notes).toEqual([]);
    expect(coneFindings(resolved, back).elementwise).toBe(true);
  });

  it("a cone that reached no operation is not elementwise either", () => {
    const { resolved, back } = notesFor(GEMM, "A", [[0, 8], [0, 8]]);
    expect(coneFindings(resolved, back).elementwise).toBe(false);
  });

  it("a constrained cone is not reported as elementwise", () => {
    const { resolved, back } = notesFor(GEMM, "C", [[0, 16], [0, 16]]);
    expect(coneFindings(resolved, back).elementwise).toBe(false);
  });

  it("is capped so the panel stays a summary", () => {
    const dsl = `S = 32
X = Tensor(S, S, dtype=float16)
A1 = softmax(X, axis=-1)
A2 = softmax(A1, axis=-1)
A3 = softmax(A2, axis=-1)
A4 = softmax(A3, axis=-1)
A5 = softmax(A4, axis=-1)
A6 = softmax(A5, axis=-1)
`;
    const { notes } = notesFor(dsl, "A6", [[0, 4], [0, 32]]);
    expect(notes.length).toBeLessThanOrEqual(MAX_NOTES);
  });

  it("identical statements are not repeated", () => {
    const { notes } = notesFor(
      `S = 32
X = Tensor(S, S, dtype=float16)
A1 = softmax(X, axis=-1)
A2 = softmax(A1, axis=-1)
`,
      "A2",
      [[0, 4], [0, 32]]
    );
    const texts = notes.map((n) => n.text);
    expect(new Set(texts).size).toBe(texts.length);
  });
});

describe("shapes the prototype never covered", () => {
  it("convolution reports the halo neighbouring tiles re-read", () => {
    const { notes } = notesFor(
      `N = 1
C = 3
F = 8
H = 32
W = 32
X = Tensor(N, C, H, W, dtype=float16)
W1 = Tensor(F, C, 3, 3, dtype=float16)
Y = conv2d(X, W1, stride=2, padding=1)
`,
      "Y",
      [[0, 1], [0, 1], [0, 4], [0, 4]]
    );
    const text = notes.map((n) => n.text).join(" ");
    expect(text).toContain("3×3 window");
    expect(text).toContain("overlap by 1×1");
  });

  it("stays silent when the stride is wide enough to tile cleanly", () => {
    // stride 3 with a 3x3 kernel leaves no halo, so there is nothing to warn about
    const { notes } = notesFor(
      `N = 1
C = 3
F = 8
H = 33
W = 33
X = Tensor(N, C, H, W, dtype=float16)
W1 = Tensor(F, C, 3, 3, dtype=float16)
Y = conv2d(X, W1, stride=3)
`,
      "Y",
      [[0, 1], [0, 1], [0, 4], [0, 4]]
    );
    expect(notes.filter((n) => n.op === "conv")).toEqual([]);
  });

  it("a scan is described as triangular, and knows its direction", () => {
    const forward = notesFor(
      `X = Tensor(32, dtype=float32)
Y = cumulative_sum(X, axis=0, reverse=false)
`,
      "Y",
      [[8, 16]]
    );
    expect(forward.notes[0].text).toContain("every earlier element");
    expect(forward.notes[0].text).toContain("triangular");

    const backward = notesFor(
      `X = Tensor(32, dtype=float32)
Y = cumulative_sum(X, axis=0, reverse=true)
`,
      "Y",
      [[8, 16]]
    );
    expect(backward.notes[0].text).toContain("every later element");
  });
});

describe("reshape, the op that looks free and is not", () => {
  const TRAP = `X = Tensor(4, 4, dtype=float32)
F = reshape(X, [16])
`;

  it("warns when a contiguous tile lands on several runs of the input", () => {
    // F[2:6] straddles two rows of X
    const { notes } = notesFor(TRAP, "F", [[2, 6]]);
    const reshape = notes.find((n) => n.op === "reshape");
    expect(reshape).toBeDefined();
    expect(reshape!.text).toContain("2 disjoint runs");
    expect(reshape!.text).toContain("strided in memory");
  });

  it("stays silent when the tile happens to split cleanly", () => {
    // F[0:4] is exactly row 0 of X - one run in, one run out
    const { notes } = notesFor(TRAP, "F", [[0, 4]]);
    expect(notes.filter((n) => n.op === "reshape")).toEqual([]);
  });

  it("counts the runs it actually found", () => {
    // spanning three rows yields three runs, not a generic "several"
    const { notes } = notesFor(TRAP, "F", [[2, 10]]);
    const reshape = notes.find((n) => n.op === "reshape");
    expect(reshape!.text).toContain("3 disjoint runs");
  });
});

describe("look-alike notes are merged, not repeated", () => {
  const QKV = `S = 16
E = 32
X = Tensor(S, E, dtype=float16)
Wq = Tensor(E, E, dtype=float16)
Wk = Tensor(E, E, dtype=float16)
Wv = Tensor(E, E, dtype=float16)
Q = matmul(X, Wq)
K = matmul(X, Wk)
V = matmul(X, Wv)
Kt = permute_dims(K, [1, 0])
S1 = matmul(Q, Kt)
Y = matmul(S1, V)
`;

  it("merges parallel projections without merging a later equal-width contraction", () => {
    const { notes } = notesFor(QKV, "Y", [[0, 4], [0, 8]]);
    const contractionNotes = notes.filter((n) => n.text.includes("contracts E=32"));
    const projection = contractionNotes.find((n) => ["Q", "K", "V"].includes(n.subject))!;
    expect(projection.text).toContain("The same holds for");
    expect(contractionNotes.some((n) => n.subject === "S1")).toBe(true);
  });

  it("merging frees cap slots for genuinely different constraints", () => {
    // Without merging, three identical projection notes would fill the cap and
    // the distinct downstream contraction would never be shown.
    const { notes } = notesFor(QKV, "Y", [[0, 4], [0, 8]]);
    const keys = new Set(notes.map((n) => n.text.replace(/The same holds.*/, "")));
    expect(keys.size).toBe(notes.length);
    expect(notes.length).toBeGreaterThan(1);
  });
});

describe("notes describe the cone that exists", () => {
  it("stays silent when the contraction axis was not pulled in full", () => {
    // A degenerate selection with an empty extent pulls nothing, so the
    // contraction claim would be false.
    const { resolved } = compileDSL(GEMM);
    const back = propagateBackward(resolved, {
      tensorId: "C",
      region: { boxes: [box([0, 0], [0, 16])], exact: true, reasons: [] },
    });
    expect(coneFindings(resolved, back).notes).toEqual([]);
  });
});

describe("cone findings: flags, and what survives the note cap", () => {
  const findingsFor = (dsl: string, tensor: string, sel: [number, number][]) => {
    const { resolved } = compileDSL(dsl);
    const back = propagateBackward(resolved, {
      tensorId: tensor,
      region: fromBox(sel.map(([lo, hi]) => ({ lo, hi }))),
    });
    return { resolved, back, findings: coneFindings(resolved, back) };
  };

  // Five distinct constraints, with the hardest one produced by the *last* node
  // in graph order, so a verdict taken from the capped list would miss it.
  const STACK = `S = 16
E = 16
X = Tensor(S, E, dtype=float16)
W = Tensor(E, dtype=float16)
Bb = Tensor(E, dtype=float16)
V = Tensor(E, E, dtype=float16)
C1 = cumulative_sum(X, axis=0, reverse=false)
C2 = cumulative_sum(C1, axis=0, reverse=true)
P = softmax(C2, axis=-1)
H = layer_norm(P, W, Bb)
Y = matmul(H, V)
`;

  it("keeps the hardest constraint when the cap has to drop one", () => {
    const { findings } = findingsFor(STACK, "Y", [[0, 4], [0, 4]]);
    expect(findings.notes).toHaveLength(MAX_NOTES);
    expect(findings.constraintCount).toBeGreaterThan(findings.notes.length);
    // the contraction is the fifth and last in graph order: dropping by graph
    // order would lose the one constraint that forces staging or accumulation
    expect(findings.notes.some((note) => note.severity === 3)).toBe(true);
    // the weakest constraints are what gave way
    expect(findings.notes.filter((note) => note.severity === 1)).toHaveLength(1);
  });

  it("returns the notes the cap leaves out, so none is lost", () => {
    const { findings } = findingsFor(STACK, "Y", [[0, 4], [0, 4]]);
    expect(findings.notes.length + findings.omitted.length).toBe(findings.constraintCount);
    const shown = new Set(findings.notes.map((note) => note.text));
    expect(findings.omitted.every((note) => !shown.has(note.text))).toBe(true);
    // what gave way is weaker than, or as strong as, everything kept
    const weakestKept = Math.min(...findings.notes.map((note) => note.severity));
    expect(findings.omitted.every((note) => note.severity <= weakestKept)).toBe(true);
  });

  it("reads the surviving notes in graph order, not in ranked order", () => {
    const { resolved, findings } = findingsFor(STACK, "Y", [[0, 4], [0, 4]]);
    const position = (nodeId: string) => resolved.topo.findIndex((n) => n.id === nodeId);
    const order = findings.notes.map((note) => position(note.nodeId));
    expect(order).toEqual([...order].sort((a, b) => a - b));
  });

  it("flags a tensor even when its note did not fit the list", () => {
    const { findings } = findingsFor(STACK, "Y", [[0, 4], [0, 4]]);
    expect(findings.flags.get("V")?.[0]).toContain("summed over for each output element");
    expect(findings.flags.get("H")?.[0]).toContain("summed over for each output element");
  });

  it("addresses flags to the tensors the constraint is visible on", () => {
    const { resolved, findings } = findingsFor(STACK, "Y", [[0, 4], [0, 4]]);
    for (const tensorId of findings.flags.keys())
      expect(resolved.tensors[tensorId]).toBeDefined();
    // softmax closes an axis of its own input, not of its output
    expect(findings.flags.get("C2")?.some((f) => f.includes("softmax"))).toBe(true);
    expect(findings.flags.get("P")?.some((f) => f.includes("softmax"))).toBe(false);
  });

  it("breaks a severity tie on the constraint nearest the tile", () => {
    // five equally hard contractions in a chain, one more than the cap: the
    // reader hits the near ones first, so the farthest is the one left out.
    const CHAIN = `S = 16
X = Tensor(S, 8, dtype=float16)
W1 = Tensor(8, 9, dtype=float16)
W2 = Tensor(9, 10, dtype=float16)
W3 = Tensor(10, 11, dtype=float16)
W4 = Tensor(11, 12, dtype=float16)
W5 = Tensor(12, 13, dtype=float16)
Y1 = matmul(X, W1)
Y2 = matmul(Y1, W2)
Y3 = matmul(Y2, W3)
Y4 = matmul(Y3, W4)
Y5 = matmul(Y4, W5)
`;
    const { findings } = findingsFor(CHAIN, "Y5", [[0, 2], [0, 2]]);
    expect(MAX_NOTES).toBe(4);
    expect(findings.notes.map((note) => note.subject)).toEqual(["Y2", "Y3", "Y4", "Y5"]);
    expect(findings.omitted.map((note) => note.subject)).toEqual(["Y1"]);
  });

  it("keeps the near contraction and the merged projections together", () => {
    // three equally hard contractions: the projections are four steps upstream,
    // the attention product one, and the two projections share one note.
    const QKV = `S = 16
E = 32
X = Tensor(S, E, dtype=float16)
Wq = Tensor(E, E, dtype=float16)
Wk = Tensor(E, E, dtype=float16)
Q = matmul(X, Wq)
K = matmul(X, Wk)
Kt = permute_dims(K, [1, 0])
Y = matmul(Q, Kt)
`;
    const { findings } = findingsFor(QKV, "Y", [[0, 4], [0, 8]]);
    expect(findings.notes.some((note) => note.subject === "Y")).toBe(true);
    expect(
      findings.notes.some(
        (note) => note.subject === "Q" || note.text.includes("same holds for Q")
      )
    ).toBe(true);
  });

  it("ranks a merged note by its nearest member when the cap has to drop one", () => {
    // Five equally hard contractions, one more than the cap. K and Q contract
    // the same axis of P and share one note, which takes K's place in graph
    // order; K is five steps from the tile and Q one. Ranked by its nearest
    // member the merged note is kept and the far end of the chain, Xa, gives
    // way; ranked by K it would have been the one dropped.
    const MERGED = `S = 16
I = Tensor(S, 6, dtype=float16)
Wi = Tensor(6, 7, dtype=float16)
W0 = Tensor(7, 8, dtype=float16)
Wp = Tensor(8, 9, dtype=float16)
Wk = Tensor(9, 10, dtype=float16)
Wq = Tensor(9, 10, dtype=float16)
Xa = matmul(I, Wi)
X0 = matmul(Xa, W0)
P = matmul(X0, Wp)
K = matmul(P, Wk)
Q = matmul(P, Wq)
Kt = permute_dims(K, [1, 0])
R1 = relu(Kt)
R2 = relu(R1)
R3 = relu(R2)
Z = matmul(Q, R3)
`;
    const { findings } = findingsFor(MERGED, "Z", [[0, 4], [0, 4]]);
    expect(MAX_NOTES).toBe(4);
    expect(findings.constraintCount).toBe(5);
    expect(findings.notes.map((note) => note.subject)).toEqual(["X0", "P", "K", "Z"]);
    expect(findings.notes[2].text).toContain("The same holds for Q.");
    expect(findings.omitted.map((note) => note.subject)).toEqual(["Xa"]);
  });

  it("states the constraint an operation puts on a tensor it takes twice", () => {
    // matmul(D, D) contracts D against itself: one slot pulls whole rows, the
    // other whole columns. The union covers the axis; the disjoint boxes that
    // represent it do not, and the note used to vanish because of that.
    const SELF = `M = 256
N = 256
K = 512
A = Tensor(M, K, dtype=float16)
B = Tensor(K, N, dtype=float16)
F = Tensor(N, M, dtype=float16)
C = matmul(A, B)
D = matmul(F, C)
DD = matmul(D, D)
`;
    const { findings } = findingsFor(SELF, "DD", [[0, 32], [0, 32]]);
    // the tile's own operation is stated
    expect(findings.notes.some((note) => note.subject === "DD")).toBe(true);
    // both operand slots are reported against the one tensor they share
    expect(findings.flags.get("D")).toHaveLength(2);
  });

  it("a merged note flags every tensor it was merged from", () => {
    const QKV = `S = 16
E = 32
X = Tensor(S, E, dtype=float16)
Wq = Tensor(E, E, dtype=float16)
Wk = Tensor(E, E, dtype=float16)
Wv = Tensor(E, E, dtype=float16)
Q = matmul(X, Wq)
K = matmul(X, Wk)
V = matmul(X, Wv)
Kt = permute_dims(K, [1, 0])
S1 = matmul(Q, Kt)
Y = matmul(S1, V)
`;
    const { findings } = findingsFor(QKV, "Y", [[0, 4], [0, 8]]);
    for (const weight of ["Wq", "Wk", "Wv"])
      expect(findings.flags.get(weight)?.length).toBeGreaterThan(0);
  });

  it("states the elementwise finding as its own verdict, with no author", () => {
    const { findings } = findingsFor(
      `S = 8
X = Tensor(S, dtype=float32)
Y = add(X, X)
`,
      "Y",
      [[0, 4]]
    );
    expect(findings.elementwise).toBe(true);
    expect(findings.notes).toEqual([]);
  });

  it("says nothing at all when the cone reached no operation", () => {
    const { findings } = findingsFor(GEMM, "A", [[0, 4], [0, 4]]);
    expect(findings.elementwise).toBe(false);
    expect(findings.notes).toEqual([]);
    expect(findings.flags.size).toBe(0);
  });

});

/* A note names an axis the way the source does. An axis name outranks the
   declared dimension, because `emb` says what the axis is where `H*D` only says
   how wide it is - and it is the only one of the two that survives onto a
   produced tensor. If no name survives, the verified symbolic extent is the
   next best source word before a bare position or internal einsum label. */
describe("notes naming axes by their declared names", () => {
  const NAMED = `B = 1
H = 4
S = 32
D = 8
X = Tensor(batch=B, seq=S, emb=H*D, dtype=float16)
Wq = Tensor(emb=H*D, proj=H*D, dtype=float16)
Kc = Tensor(batch=B, head=H, kv=S, dim=D, dtype=float16)
Qp = einsum("bse,ef->bsf", X, Wq)
Q4 = reshape(Qp, [B, S, H, D])
Qh = permute_dims(Q4, [0, 2, 1, 3])
Sc = einsum("bhqd,bhkd->bhqk", Qh, Kc)
Pr = softmax(Sc, axis=-1)
`;

  it("prefers the axis name over the dimension it was declared with", () => {
    const { notes } = notesFor(NAMED, "Qp", [[0, 1], [0, 4], [0, 32]]);
    const contraction = notes.find((note) => note.subject === "Qp")!;
    expect(contraction.text).toContain("contracts emb=32 in full");
    expect(contraction.text).not.toContain("H*D");
  });

  it("names an axis carried onto a produced tensor, which has no declared shape", () => {
    // The contracted axis sits on Qh, an intermediate whose `inDims` is empty.
    // Its co-carrier Kc names that axis `dim`, so the note can say `dim` where
    // it used to fall back to the einsum's internal label `d`.
    const { notes } = notesFor(NAMED, "Sc", [[0, 1], [0, 4], [0, 4], [0, 4]]);
    const contraction = notes.find((note) => note.subject === "Sc")!;
    expect(contraction.text).toContain("contracts dim=8 in full");
  });

  it("names the normalised axis instead of its position", () => {
    const { notes } = notesFor(NAMED, "Pr", [[0, 1], [0, 4], [0, 4], [0, 32]]);
    const softmax = notes.find((note) => note.op === "softmax")!;
    expect(softmax.text).toContain("along axis kv");
    expect(softmax.text).not.toContain("along axis 3");
  });

  it("still falls back to the position when no axis is named", () => {
    const UNNAMED = `X = Tensor(2, 4, 8, dtype=float32)
Y = softmax(X, axis=-1)
`;
    const { notes } = notesFor(UNNAMED, "Y", [[0, 2], [0, 4], [0, 8]]);
    expect(notes[0].text).toContain("along axis 2");
  });

  it("uses a carried symbolic extent before falling back to the position", () => {
    const SYMBOLIC = `B = 2
S = 8
X = Tensor(B, S, dtype=float32)
H = relu(X)
Y = softmax(H, axis=-1)
`;
    const { notes } = notesFor(SYMBOLIC, "Y", [[0, 2], [0, 8]]);
    expect(notes[0].text).toContain("along axis S");
    expect(notes[0].text).not.toContain("along axis 1");
  });

  it("names a reduced axis in the flag as well as the note", () => {
    const { back, resolved } = notesFor(
      `X = Tensor(batch=2, seq=4, emb=8, dtype=float32)
Y = sum(X, axis=1)
`,
      "Y",
      [[0, 2], [0, 8]]
    );
    const { flags } = coneFindings(resolved, back);
    expect(flags.get("X")!.join(" ")).toContain("full axis seq");
  });
});
