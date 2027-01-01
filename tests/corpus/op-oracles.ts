/**
 * Pointwise ground truth for every registered operation, keyed by registry
 * name. Each entry is written from the operation's mathematical definition,
 * never from its `backward`, `forward` or `coaccess`, so the corpus checks the
 * region rules against something they did not produce.
 *
 * `deps` names the input elements (per input slot) one output element reads.
 * `terms`, where present, is finer: one entry per term the operation evaluates
 * for that output element, each naming the element every input contributes,
 * with `null` for a slot the term does not read (padding makes that real). It
 * is the ground truth for entanglement. An operation with `terms` derives
 * `deps` from them - per slot, the non-null entries in order, first occurrence
 * kept - so the two cannot disagree.
 */

import type { OpCtx } from "../../src/core/ops/types";

export type OracleDeps = (outSlot: number, outIndex: number[], ctx: OpCtx) => number[][][];
export type OracleTerms = (outSlot: number, outIndex: number[], ctx: OpCtx) => (number[] | null)[][];
type OpOracle = { deps: OracleDeps; terms?: OracleTerms };

/** `deps` as the flattening of `terms`: each slot's elements, deduplicated. */
function fromTerms(terms: OracleTerms): OpOracle {
  return {
    terms,
    deps: (outSlot, outIndex, ctx) => {
      const deps: number[][][] = ctx.inShapes.map(() => []);
      const seen = ctx.inShapes.map(() => new Set<string>());
      for (const term of terms(outSlot, outIndex, ctx))
        term.forEach((tuple, slot) => {
          if (!tuple) return;
          const key = tuple.join(",");
          if (seen[slot].has(key)) return;
          seen[slot].add(key);
          deps[slot].push(tuple);
        });
      return deps;
    },
  };
}

/** Every index of a shape, row-major. */
function allIndices(shape: number[]): number[][] {
  const out: number[][] = [];
  const walk = (axis: number, index: number[]) => {
    if (axis === shape.length) return void out.push(index.slice());
    for (let v = 0; v < shape[axis]; v++) walk(axis + 1, [...index, v]);
  };
  walk(0, []);
  return out;
}

/** The input element a broadcast output element reads: axes of extent 1 stay at 0. */
function broadcastIndex(outIndex: number[], inShape: number[]): number[] {
  const off = outIndex.length - inShape.length;
  return inShape.map((e, ax) => (e === 1 ? 0 : outIndex[ax + off]));
}

/** `outIndex` with axis `axis` taking every value in [lo, hi). */
function alongAxis(outIndex: number[], axis: number, lo: number, hi: number): number[][] {
  const deps: number[][] = [];
  for (let v = lo; v < hi; v++) {
    const idx = outIndex.slice();
    idx[axis] = v;
    deps.push(idx);
  }
  return deps;
}

// ------------------------------------------------------------------- einsum

/**
 * One term per assignment of the contracted labels. The equation is split
 * here rather than through the operation's parser: the graph has resolved, so
 * it is well formed, and the oracle stays independent of the code under test.
 */
function einsumTerms(eq: string, outIndex: number[], ctx: OpCtx): (number[] | null)[][] {
  const [lhs, rhs] = eq.replace(/\s+/g, "").split("->");
  const operands = lhs.split(",").map((s) => s.split(""));
  const output = rhs === "" ? [] : rhs.split("");
  const ext = new Map<string, number>();
  operands.forEach((labs, i) => labs.forEach((L, ax) => ext.set(L, ctx.inShapes[i][ax])));
  const assign = new Map<string, number>();
  output.forEach((L, ax) => assign.set(L, outIndex[ax]));
  const contracted = [...ext.keys()].filter((L) => !assign.has(L));
  const terms: (number[] | null)[][] = [];
  const rec = (ci: number) => {
    if (ci === contracted.length) {
      terms.push(operands.map((labs) => labs.map((L) => assign.get(L)!)));
      return;
    }
    const L = contracted[ci];
    for (let v = 0; v < ext.get(L)!; v++) {
      assign.set(L, v);
      rec(ci + 1);
    }
    assign.delete(L);
  };
  rec(0);
  return terms;
}

/** `matmul` and `linear` as the einsums they are defined to be. */
function matmulEquation(inShapes: number[][]): string {
  const rank = inShapes[0].length;
  if (rank === 2) return "mk,kn->mn";
  if (rank === 3) return "bmk,bkn->bmn";
  return "bhmk,bhkn->bhmn";
}

function linearEquation(inShapes: number[][]): string {
  return inShapes[0].length === 2 ? "mk,nk->mn" : "bsk,nk->bsn";
}

// --------------------------------------------------------------------- conv

type ConvAttrs = { stride: number[]; pads: [number, number][]; dilation: number[]; groups: number };

/** One term per (input channel within the group, kernel position). */
function convTerms(outIndex: number[], ctx: OpCtx): (number[] | null)[][] {
  const { stride, pads, dilation, groups } = ctx.attrs as ConvAttrs;
  const [xSh, wSh] = ctx.inShapes;
  const nSp = xSh.length - 2;
  const kernel = wSh.slice(2);
  const cpgIn = xSh[1] / groups;
  const cpgOut = wSh[0] / groups;
  const [n, co, ...osp] = outIndex;
  const g = Math.floor(co / cpgOut);
  const terms: (number[] | null)[][] = [];
  const kIdx = new Array(nSp).fill(0);
  const rec = (i: number, ciL: number): void => {
    if (i === nSp) {
      const pos = osp.map((o, j) => o * stride[j] - pads[j][0] + kIdx[j] * dilation[j]);
      const inRange = pos.every((p, j) => p >= 0 && p < xSh[2 + j]);
      // The weight tap is read whichever way the window falls; the activation
      // is only there when the tap lands inside the tensor. A padded tap is a
      // term that reads one operand and not the other.
      terms.push([inRange ? [n, g * cpgIn + ciL, ...pos] : null, [co, ciL, ...kIdx]]);
      return;
    }
    for (let k = 0; k < kernel[i]; k++) {
      kIdx[i] = k;
      rec(i + 1, ciL);
    }
  };
  for (let ciL = 0; ciL < cpgIn; ciL++) rec(0, ciL);
  return terms;
}

type PoolAttrs = { kernelShape: number[]; stride: number[]; pads: [number, number][]; dilation: number[] };

function poolDeps(outIndex: number[], ctx: OpCtx): number[][][] {
  const a = ctx.attrs as PoolAttrs;
  const inSh = ctx.inShapes[0];
  const [n, c, ...osp] = outIndex;
  const deps: number[][] = [];
  const nSp = osp.length;
  const kIdx = new Array(nSp).fill(0);
  const rec = (i: number): void => {
    if (i === nSp) {
      const pos = osp.map((o, j) => o * a.stride[j] - a.pads[j][0] + kIdx[j] * a.dilation[j]);
      if (pos.every((p, j) => p >= 0 && p < inSh[2 + j])) deps.push([n, c, ...pos]);
      return;
    }
    for (let k = 0; k < a.kernelShape[i]; k++) {
      kIdx[i] = k;
      rec(i + 1);
    }
  };
  rec(0);
  return [deps];
}

// ---------------------------------------------------------------- reductions

function reduceDeps(outIndex: number[], ctx: OpCtx): number[][][] {
  const { axes, keepdim } = ctx.attrs as { axes: number[]; keepdim: boolean };
  const inShape = ctx.inShapes[0];
  // Map output coords back to non-reduced input coords.
  const fixed: (number | null)[] = [];
  let o = 0;
  for (let ax = 0; ax < inShape.length; ax++) {
    if (axes.includes(ax)) {
      fixed.push(null);
      if (keepdim) o++;
    } else {
      fixed.push(outIndex[o]);
      o++;
    }
  }
  const deps: number[][] = [];
  const rec = (ax: number, idx: number[]) => {
    if (ax === inShape.length) {
      deps.push(idx.slice());
      return;
    }
    if (fixed[ax] !== null) {
      idx.push(fixed[ax]!);
      rec(ax + 1, idx);
      idx.pop();
    } else {
      for (let v = 0; v < inShape[ax]; v++) {
        idx.push(v);
        rec(ax + 1, idx);
        idx.pop();
      }
    }
  };
  rec(0, []);
  return [deps];
}

function normalizeDeps(outIndex: number[], ctx: OpCtx): number[][][] {
  const { axes, hasWeight, hasBias } = ctx.attrs as {
    axes: number[];
    hasWeight: boolean;
    hasBias: boolean;
  };
  const inShape = ctx.inShapes[0];
  const dataDeps: number[][] = [];
  const rec = (i: number, idx: number[]) => {
    if (i === axes.length) {
      dataDeps.push(idx.slice());
      return;
    }
    const ax = axes[i];
    for (let v = 0; v < inShape[ax]; v++) {
      idx[ax] = v;
      rec(i + 1, idx);
    }
    idx[ax] = outIndex[ax];
  };
  rec(0, outIndex.slice());
  const paramIdx = [axes.map((ax) => outIndex[ax])];
  const deps: number[][][] = [dataDeps];
  if (hasWeight) deps.push(paramIdx.map((p) => p.slice()));
  if (hasBias) deps.push(paramIdx.map((p) => p.slice()));
  return deps;
}

// ---------------------------------------------------------------- data movement

/** Per-axis input index an output index of `pad` reads; null => the padding constant. */
function padAxisPreimage(o: number, lo: number, n: number, mode: string): number | null {
  const j = o - lo;
  if (j >= 0 && j < n) return j;
  if (mode === "constant") return null;
  if (mode === "edge") return j < 0 ? 0 : n - 1;
  return j < 0 ? -j : 2 * n - 2 - j; // reflect
}

function rowMajorStrides(extents: number[]): number[] {
  const st = new Array(extents.length).fill(1);
  for (let i = extents.length - 2; i >= 0; i--) st[i] = st[i + 1] * extents[i + 1];
  return st;
}

/** The one operand `concat` copies this output element from, and where. */
function concatTerms(outIndex: number[], ctx: OpCtx): (number[] | null)[][] {
  const ax = ctx.attrs.axis as number;
  let ofs = 0;
  for (let k = 0; k < ctx.inShapes.length; k++) {
    const e = ctx.inShapes[k][ax];
    if (outIndex[ax] >= ofs && outIndex[ax] < ofs + e) {
      const idx = outIndex.slice();
      idx[ax] -= ofs;
      return [ctx.inShapes.map((_sh, slot) => (slot === k ? idx : null))];
    }
    ofs += e;
  }
  return [];
}

const copy: OpOracle = { deps: (_s, outIndex) => [[outIndex.slice()]] };

const ORACLES: Record<string, OpOracle> = {
  einsum: fromTerms((_s, outIndex, ctx) => einsumTerms(ctx.attrs.equation as string, outIndex, ctx)),
  matmul: fromTerms((_s, outIndex, ctx) => einsumTerms(matmulEquation(ctx.inShapes), outIndex, ctx)),
  linear: fromTerms((_s, outIndex, ctx) => einsumTerms(linearEquation(ctx.inShapes), outIndex, ctx)),
  // One term per output element, reading each operand at its broadcast position.
  elementwise: fromTerms((_s, outIndex, ctx) => [
    ctx.inShapes.map((sh) => broadcastIndex(outIndex, sh)),
  ]),
  reduce: { deps: (_s, outIndex, ctx) => reduceDeps(outIndex, ctx) },
  softmax: {
    deps: (_s, outIndex, ctx) => {
      const ax = ctx.attrs.axis as number;
      return [alongAxis(outIndex, ax, 0, ctx.inShapes[0][ax])];
    },
  },
  normalize: { deps: (_s, outIndex, ctx) => normalizeDeps(outIndex, ctx) },
  permute_dims: {
    deps: (_s, outIndex, ctx) => {
      const perm = ctx.attrs.perm as number[];
      const inIdx: number[] = new Array(perm.length);
      perm.forEach((p, i) => (inIdx[p] = outIndex[i]));
      return [[inIdx]];
    },
  },
  slice: {
    deps: (_s, outIndex, ctx) => {
      const { starts, steps } = ctx.attrs as { starts: number[]; steps: number[] };
      return [[outIndex.map((o, ax) => starts[ax] + o * steps[ax])]];
    },
  },
  pad: {
    deps: (_s, outIndex, ctx) => {
      const { pads, mode } = ctx.attrs as { pads: [number, number][]; mode: string };
      const inShape = ctx.inShapes[0];
      const idx: number[] = [];
      for (let ax = 0; ax < inShape.length; ax++) {
        const v = padAxisPreimage(outIndex[ax], pads[ax][0], inShape[ax], mode);
        if (v === null) return [[]]; // constant padding: no dependency
        idx.push(v);
      }
      return [[idx]];
    },
  },
  concat: fromTerms((_s, outIndex, ctx) => concatTerms(outIndex, ctx)),
  split: {
    deps: (outSlot, outIndex, ctx) => {
      const ax = ctx.attrs.axis as number;
      let ofs = 0;
      for (let k = 0; k < outSlot; k++) ofs += ctx.outShapes[k][ax];
      const idx = outIndex.slice();
      idx[ax] += ofs;
      return [[idx]];
    },
  },
  broadcast_to: { deps: (_s, outIndex, ctx) => [[broadcastIndex(outIndex, ctx.inShapes[0])]] },
  reshape: {
    deps: (_s, outIndex, ctx) => {
      const outSt = rowMajorStrides(ctx.outShapes[0]);
      const inSt = rowMajorStrides(ctx.inShapes[0]);
      let lin = 0;
      outIndex.forEach((v, ax) => (lin += v * outSt[ax]));
      const idx = inSt.map((s) => {
        const v = Math.floor(lin / s);
        lin -= v * s;
        return v;
      });
      return [[idx]];
    },
  },
  conv: fromTerms((_s, outIndex, ctx) => convTerms(outIndex, ctx)),
  pool: { deps: (_s, outIndex, ctx) => poolDeps(outIndex, ctx) },
  scaled_dot_product_attention: {
    deps: (_s, outIndex, ctx) => {
      const rows = outIndex.length - 2, [row, feature] = outIndex.slice(rows), batch = outIndex.slice(0, rows);
      const width = [...Array(ctx.inShapes[0][rows + 1]).keys()];
      const keys = [...Array(ctx.inShapes[1][rows]).keys()].filter((key) => key <= row);
      return [
        keys.length ? width.map((d) => [...batch, row, d]) : [],
        keys.flatMap((key) => width.map((d) => [...batch, key, d])),
        keys.map((key) => [...batch, key, feature]),
      ];
    },
  },
  cumulative_sum: {
    deps: (_s, outIndex, ctx) => {
      const { axis, reverse } = ctx.attrs as { axis: number; reverse: boolean };
      const n = ctx.inShapes[0][axis];
      const [lo, hi] = reverse ? [outIndex[axis], n] : [0, outIndex[axis] + 1];
      return [alongAxis(outIndex, axis, lo, hi)];
    },
  },
  take: fromTerms((_s, outIndex, ctx) => {
    const { axis, indexValues } = ctx.attrs as { axis: number; indexValues?: number[] };
    if (!indexValues) throw new Error("take oracle requires indexValues");
    const p = outIndex[axis];
    const dataIdx = outIndex.slice();
    dataIdx[axis] = indexValues[p];
    return [[dataIdx, [p]]];
  }),
  identity: copy,
  astype: copy,
  contiguous: copy,
  /* The ground truth is the definition this op is given, not a guess at the
     operation it stands for: every output element reads every input element.
     The op's regions equal that set rather than exceeding it, and are still
     marked inexact - they bound an unknown operation, and saying "exact" would
     assert that a real batch norm genuinely reads its whole input. */
  opaque: { deps: (_s, _outIndex, ctx) => ctx.inShapes.map(allIndices) },
};

/** Registry names with an oracle, for the coverage check. */
export const ORACLE_OPS: readonly string[] = Object.keys(ORACLES);

/** The pointwise dependencies of operation `op`. Throws for an op with no oracle. */
export function oracleDeps(op: string): OracleDeps {
  const oracle = ORACLES[op];
  if (!oracle) throw new Error(`${op}: no oracle`);
  return oracle.deps;
}

/** The terms of operation `op`, or undefined when it does not state them. */
export function oracleTerms(op: string): OracleTerms | undefined {
  return ORACLES[op]?.terms;
}
