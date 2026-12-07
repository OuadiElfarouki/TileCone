/**
 * Brute-force ground truth (IDEA.md §8): every element of EVERY tensor gets a
 * fresh global id; id-sets are propagated forward through the graph using each
 * op's pointwise `oracleDeps` semantics (never its box-level backward rule).
 * An element's id-set = its own id + all transitive upstream ids, so the true
 * dependency region of a selection on any tensor falls out by membership tests.
 *
 * Given a frontier, an element of a frontier tensor contributes only its own id
 * to the elements that read it. Every path whose interior crosses the frontier
 * is cut, and the frontier element survives as the path's endpoint - which is
 * the whole definition of a bounded cone (`propagateWithin`), stated pointwise
 * rather than derived from the propagator.
 */

import { ResolvedGraph } from "../../src/core/graph";
import { getOp } from "../../src/core/ops/index";
import { OpCtx } from "../../src/core/ops/types";
import { disjointify, Region } from "../../src/core/region";
import { Tally } from "../../src/core/tally";

/** Every element of a region, once each. Exhaustive: test-sized regions only. */
export function* points(r: Region): Generator<number[]> {
  const c = disjointify(r);
  for (const b of c.boxes) {
    const rank = b.length;
    const idx = b.map((i) => i.lo);
    if (b.some((i) => i.hi <= i.lo)) continue;
    while (true) {
      yield idx.slice();
      let ax = rank - 1;
      while (ax >= 0) {
        idx[ax]++;
        if (idx[ax] < b[ax].hi) break;
        idx[ax] = b[ax].lo;
        ax--;
      }
      if (ax < 0) break;
    }
  }
}

/** The count a tally gives one element, linear in its pieces. */
export function tallyAt(t: Tally, index: readonly number[]): number {
  let n = 0;
  for (const p of t.pieces)
    if (p.box.every((I, ax) => index[ax] >= I.lo && index[ax] < I.hi)) n += p.count;
  return n;
}

export type Oracle = {
  /** tensorId -> flat element index -> set of global element ids (incl. own) */
  sets: Map<string, Set<number>[]>;
  idOf: (tensorId: string, index: number[]) => number;
  ownerOf: (globalId: number) => { tensorId: string; flat: number };
};

export function flatIndex(index: number[], shape: number[]): number {
  let f = 0;
  for (let i = 0; i < shape.length; i++) f = f * shape[i] + index[i];
  return f;
}

export function unflatIndex(flat: number, shape: number[]): number[] {
  const idx = new Array(shape.length).fill(0);
  for (let i = shape.length - 1; i >= 0; i--) {
    idx[i] = flat % shape[i];
    flat = Math.floor(flat / shape[i]);
  }
  return idx;
}

export function computeOracle(
  g: ResolvedGraph,
  frontier: ReadonlySet<string> = new Set()
): Oracle {
  const base = new Map<string, number>();
  const owners: { tensorId: string; flat: number }[] = [];
  let next = 0;
  for (const t of Object.values(g.tensors)) {
    base.set(t.id, next);
    const n = t.resolved!.reduce((a, b) => a * b, 1);
    for (let f = 0; f < n; f++) owners.push({ tensorId: t.id, flat: f });
    next += n;
  }
  const sets = new Map<string, Set<number>[]>();
  for (const t of Object.values(g.tensors)) {
    const n = t.resolved!.reduce((a, b) => a * b, 1);
    const arr: Set<number>[] = [];
    for (let f = 0; f < n; f++) arr.push(new Set([base.get(t.id)! + f]));
    sets.set(t.id, arr);
  }
  for (const node of g.topo) {
    const spec = getOp(node.op)!;
    const ctx: OpCtx = {
      inShapes: g.shapesOf(node.inputs),
      outShapes: g.shapesOf(node.outputs),
      attrs: node.attrs,
    };
    node.outputs.forEach((outId, slot) => {
      const outShape = g.tensors[outId].resolved!;
      const outN = outShape.reduce((a, b) => a * b, 1);
      const outSets = sets.get(outId)!;
      for (let f = 0; f < outN; f++) {
        const outIdx = unflatIndex(f, outShape);
        const deps = spec.oracleDeps(slot, outIdx, ctx);
        deps.forEach((tuples, inSlot) => {
          const inId = node.inputs[inSlot];
          const inShape = g.tensors[inId].resolved!;
          const inSets = sets.get(inId)!;
          const cut = frontier.has(inId);
          for (const tup of tuples) {
            const flat = flatIndex(tup, inShape);
            if (cut) outSets[f].add(base.get(inId)! + flat);
            else for (const id of inSets[flat]) outSets[f].add(id);
          }
        });
      }
    });
  }
  return {
    sets,
    idOf: (tensorId, index) => base.get(tensorId)! + flatIndex(index, g.tensors[tensorId].resolved!),
    ownerOf: (gid) => owners[gid],
  };
}

/** True dependency set of `selection` (region on selTensor) restricted to tensor `onTensor`. */
export function truthBackward(
  g: ResolvedGraph,
  oracle: Oracle,
  selTensor: string,
  selRegion: Region,
  onTensor: string
): Set<number> {
  const selShape = g.tensors[selTensor].resolved!;
  const selSets = oracle.sets.get(selTensor)!;
  const wanted = new Set<number>();
  for (const p of points(selRegion))
    for (const id of selSets[flatIndex(p, selShape)]) wanted.add(id);
  const out = new Set<number>();
  for (const id of wanted) {
    const o = oracle.ownerOf(id);
    if (o.tensorId === onTensor) out.add(o.flat);
  }
  return out;
}

/** True influence set of `selection` on tensor `onTensor` (forward direction). */
export function truthForward(
  oracle: Oracle,
  selTensor: string,
  selRegion: Region,
  onTensor: string
): Set<number> {
  const selIds = new Set<number>();
  for (const p of points(selRegion)) selIds.add(oracle.idOf(selTensor, p));
  const onSets = oracle.sets.get(onTensor)!;
  const out = new Set<number>();
  onSets.forEach((s, f) => {
    for (const id of selIds)
      if (s.has(id)) {
        out.add(f);
        break;
      }
  });
  return out;
}

/** Flat element indices covered by a region. */
export function regionToFlatSet(r: Region, shape: number[]): Set<number> {
  const out = new Set<number>();
  for (const p of points(r)) out.add(flatIndex(p, shape));
  return out;
}

/**
 * Brute-force entanglement: which elements of `otherSlot` are combined with
 * `selRegion` on `fromSlot`, at one node.
 *
 * Built from `oracleTerms`, the operation's own statement of what each term
 * combines, and never from `coaccess` - the same separation that keeps
 * `oracleDeps` independent of `backward`. Enumerating every output element and
 * every term is exactly what makes this ground truth and exactly what makes it
 * unusable outside a test.
 */
export function truthEntangled(
  g: ResolvedGraph,
  nodeId: string,
  fromSlot: number,
  otherSlot: number,
  selRegion: Region,
  /** Count only the terms of these elements of the first output, when given. */
  outputs?: Region
): Set<number> {
  const node = g.topo.find((n) => n.id === nodeId)!;
  const spec = getOp(node.op)!;
  if (!spec.oracleTerms) throw new Error(`${node.op}: no oracleTerms to check against`);
  const ctx: OpCtx = {
    inShapes: g.shapesOf(node.inputs),
    outShapes: g.shapesOf(node.outputs),
    attrs: node.attrs,
  };
  const fromShape = ctx.inShapes[fromSlot];
  const otherShape = ctx.inShapes[otherSlot];
  const selected = regionToFlatSet(selRegion, fromShape);
  const out = new Set<number>();

  node.outputs.forEach((outId, slot) => {
    const outShape = g.tensors[outId].resolved!;
    const n = outShape.reduce((a, b) => a * b, 1);
    const within = outputs && slot === 0 ? regionToFlatSet(outputs, outShape) : null;
    for (let f = 0; f < n; f++) {
      if (within && !within.has(f)) continue;
      for (const term of spec.oracleTerms!(slot, unflatIndex(f, outShape), ctx)) {
        const mine = term[fromSlot];
        const theirs = term[otherSlot];
        if (!mine || !theirs) continue;
        if (!selected.has(flatIndex(mine, fromShape))) continue;
        out.add(flatIndex(theirs, otherShape));
      }
    }
  });
  return out;
}
