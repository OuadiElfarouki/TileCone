import { describe, expect, it } from "vitest";
import { ResolvedGraph, resolveGraph, shapesOf } from "../../src/core/graph";
import { getOp } from "../../src/core/ops/index";
import { OpCtx } from "../../src/core/ops/types";
import { propagateBackward, propagateForward, PropResult } from "../../src/core/propagate";
import { coneReach, Reach } from "../../src/core/reach";
import { box, fromBox } from "../../src/core/region";
import { randInt, randomGraph, rng } from "./harness";
import { oracleDeps } from "./op-oracles";
import { computeOracle, flatIndex, Oracle, truthBackward, truthForward, unflatIndex } from "./oracle";

/* Links and reaches against the pointwise oracle. A link is an operand slot
   through which the true cone carries an element: backward, some element of the
   output's true region reads through that slot; forward, some output element
   reads an element of the input's true region through it. Paths are then
   enumerated one by one, with no shared state, which is the definition the
   counting pass in `core/reach.ts` shortcuts. */

type OLink = { key: string; from: string; to: string; movesData: boolean };

const volume = (shape: number[]) => shape.reduce((a, b) => a * b, 1);

function oracleLinks(g: ResolvedGraph, oracle: Oracle, seed: string, region: ReturnType<typeof fromBox>, dir: "backward" | "forward"): OLink[] {
  const truth = new Map<string, Set<number>>();
  const truthOn = (id: string) => {
    if (!truth.has(id))
      truth.set(id, dir === "backward" ? truthBackward(g, oracle, seed, region, id) : truthForward(oracle, seed, region, id));
    return truth.get(id)!;
  };
  const links: OLink[] = [];
  for (const node of g.topo) {
    const deps = oracleDeps(node.op);
    const ctx: OpCtx = { inShapes: shapesOf(g, node.inputs), outShapes: shapesOf(g, node.outputs), attrs: node.attrs };
    const movesData = getOp(node.op)!.movesData === true;
    node.outputs.forEach((outId, outSlot) => {
      const outShape = g.tensors[outId].resolved!;
      node.inputs.forEach((inId, inSlot) => {
        const inShape = g.tensors[inId].resolved!;
        let carried = false;
        if (dir === "backward") {
          for (const f of truthOn(outId))
            if (deps(outSlot, unflatIndex(f, outShape), ctx)[inSlot].length > 0) {
              carried = true;
              break;
            }
        } else {
          const from = truthOn(inId);
          if (from.size > 0)
            for (let f = 0; f < volume(outShape) && !carried; f++)
              carried = deps(outSlot, unflatIndex(f, outShape), ctx)[inSlot].some((tup) => from.has(flatIndex(tup, inShape)));
        }
        if (carried)
          links.push({
            key: `${node.id}/${outSlot}/${inSlot}`,
            from: dir === "backward" ? outId : inId,
            to: dir === "backward" ? inId : outId,
            movesData,
          });
      });
    });
  }
  return links;
}

/** Every path from the seed, walked one at a time. */
function enumerateReach(links: OLink[], seed: string): Map<string, Reach> {
  const out = new Map<string, Reach>();
  const visit = (id: string, ops: number, computing: number) => {
    const prev = out.get(id);
    out.set(
      id,
      prev
        ? {
            ops: [Math.min(prev.ops[0], ops), Math.max(prev.ops[1], ops)],
            computing: [Math.min(prev.computing[0], computing), Math.max(prev.computing[1], computing)],
            paths: prev.paths + 1n,
            exact: true,
          }
        : { ops: [ops, ops], computing: [computing, computing], paths: 1n, exact: true }
    );
    for (const l of links) if (l.from === id && l.to !== seed) visit(l.to, ops + 1, computing + (l.movesData ? 0 : 1));
  };
  visit(seed, 0, 0);
  return out;
}

const key = (p: PropResult["links"][number]) => `${p.node}/${p.outSlot}/${p.inSlot}`;

describe("reach against the oracle", () => {
  it("never misses a link, never claims a false one, and counts every exact path", () => {
    const r = rng(11);
    let reconverging = 0;
    let moving = 0;
    let compared = 0;
    for (let trial = 0; trial < 20; trial++) {
      const g = resolveGraph(randomGraph(r, randInt(r, 4, 12)));
      const oracle = computeOracle(g);
      for (const t of Object.values(g.tensors)) {
        const shape = t.resolved!;
        if (shape.length === 0 || volume(shape) === 0) continue;
        const idx = shape.map((n) => randInt(r, 0, n));
        const region = fromBox(box(...idx.map((v): [number, number] => [v, v + 1])));
        for (const dir of ["backward", "forward"] as const) {
          const prop = (dir === "backward" ? propagateBackward : propagateForward)(g, { tensorId: t.id, region });
          const truth = oracleLinks(g, oracle, t.id, region, dir);
          const got = new Set(prop.links.map(key));
          const real = new Set(truth.map((l) => l.key));
          for (const l of truth) expect(got, `${dir} from ${t.id}: link ${l.key}`).toContain(l.key);
          for (const l of prop.links) if (l.exact) expect(real, `${dir} from ${t.id}: exact link ${key(l)}`).toContain(key(l));

          const expected = enumerateReach(truth, t.id);
          const reach = coneReach(prop);
          for (const [id, tr] of prop.tensors) {
            const mine = reach.get(id)!;
            expect(mine.ops[0], `${dir} from ${t.id}: depth of ${id}`).toBe(tr.depth);
            if (!mine.exact) continue;
            compared++;
            expect(mine, `${dir} from ${t.id}: reach of ${id}`).toEqual(expected.get(id));
            if (mine.paths > 1n) reconverging++;
            if (mine.computing[0] !== mine.ops[0]) moving++;
          }
        }
      }
    }
    // Agreement means little unless the corpus has several paths and data movement.
    expect(compared).toBeGreaterThan(100);
    expect(reconverging).toBeGreaterThan(10);
    expect(moving).toBeGreaterThan(10);
  });
});
