/**
 * What an edit of a tile adds to its cones and drops from them, against brute force: the
 * pointwise oracle gives the elements each tile truly needs and feeds, and the difference of
 * those sets is what a change must hold - or it must say that it is not known.
 */

import { describe, expect, it } from "vitest";
import { coneChange, regionChange } from "../../src/core/cone-change";
import { resolveGraph } from "../../src/core/graph";
import { propagateBackward, propagateForward } from "../../src/core/propagate";
import { type Box, box, fromBox, type Region } from "../../src/core/region";
import { compileDSL } from "../../src/parse/compiler";
import { randInt, randomGraph, rng } from "../corpus/harness";
import { computeOracle, regionToFlatSet, truthBackward, truthForward } from "../corpus/oracle";

const sorted = (set: Iterable<number>) => [...set].sort((a, b) => a - b);
const minus = (a: Set<number>, b: Set<number>) => sorted([...a].filter((x) => !b.has(x)));

/** Low enough that small graphs give over-approximated regions, which the default limits do not. */
const TIGHT = { stridedEnum: 2, diagEnum: 2, reshapeRuns: 1, maxBoxes: 2, tallyPieces: 2 };

const randomBox = (shape: number[], r: () => number): Box =>
  shape.map((n) => {
    const lo = randInt(r, 0, n);
    return { lo, hi: randInt(r, lo + 1, n + 1) };
  });

describe("the change between two cones", () => {
  it("is the difference of the elements truly needed and fed, or says it is not known", () => {
    const seen = { same: 0, changed: 0, unknown: 0 };
    const absent = { before: 0, after: 0 };
    const sides = { before: 0, after: 0, both: 0 };
    for (let seed = 0; seed < 900; seed++) {
      const r = rng(4100 + seed);
      const g = resolveGraph(randomGraph(r, 5));
      const oracle = computeOracle(g);
      const tensors = Object.values(g.tensors).filter((t) => t.resolved.every((n) => n > 0));
      const target = tensors[randInt(r, 0, tensors.length)];
      const [was, now] = [randomBox(target.resolved, r), randomBox(target.resolved, r)].map(fromBox);
      for (const direction of ["backward", "forward"] as const) {
        const cone = (region: Region) =>
          (direction === "backward" ? propagateBackward : propagateForward)(g, { tensorId: target.id, region }, seed % 2 ? TIGHT : undefined);
        const truth = (region: Region, id: string) =>
          direction === "backward" ? truthBackward(g, oracle, target.id, region, id) : truthForward(oracle, target.id, region, id);
        const [before, after] = [cone(was), cone(now)];
        const changes = coneChange(before, after);
        for (const tensor of Object.values(g.tensors)) {
          const [then, since] = [truth(was, tensor.id), truth(now, tensor.id)];
          const change = changes.get(tensor.id);
          const at = `seed ${seed}, ${direction} from ${target.id} to ${tensor.id}`;
          if (!change) {
            // Neither cone lists it, so neither tile may depend on it.
            expect([then.size, since.size], at).toEqual([0, 0]);
            continue;
          }
          seen[change.kind]++;
          if (!before.tensors.has(tensor.id)) absent.before++;
          if (!after.tensors.has(tensor.id)) absent.after++;
          if (change.kind === "unknown") {
            expect(change.reasons.length, at).toBeGreaterThan(0);
            // One of the regions is a bound, and the change says which. A tensor not reached is exact.
            const [then, since] = [before, after].map((cone) => cone.tensors.get(tensor.id)?.region.exact ?? true);
            expect(then && since, at).toBe(false);
            expect(change.bound, at).toBe(then ? "after" : since ? "before" : "both");
            sides[change.bound!]++;
            continue;
          }
          const [added, dropped] = change.kind === "same" ? [[], []]
            : [change.added, change.dropped].map((region) => sorted(regionToFlatSet(region, tensor.resolved)));
          expect(added, `${at}, added`).toEqual(minus(since, then));
          expect(dropped, `${at}, dropped`).toEqual(minus(then, since));
          expect(change.kind === "changed", at).toBe(added.length + dropped.length > 0);
        }
      }
    }
    // The graphs reach every outcome, and tensors only one of the two cones holds.
    for (const [what, times] of Object.entries({ ...seen, onlyAfter: absent.before, onlyBefore: absent.after }))
      expect(times, what).toBeGreaterThan(10);
    // A bound beside an exact region is rarer than two bounds, since one graph gave both.
    for (const [side, times] of Object.entries(sides)) expect(times, `a bound: ${side}`).toBeGreaterThan(0);
  });

  it("is not read off two bounds, whether they agree or differ", () => {
    const bound = (lo: number, hi: number): Region => ({ boxes: [box([lo, hi])], exact: false, reasons: ["reshape"] });
    expect(regionChange(bound(0, 4), bound(0, 4))).toEqual({ kind: "unknown", bound: "both", reasons: ["reshape"] });
    expect(regionChange(fromBox(box([0, 4])), bound(0, 8))).toEqual({ kind: "unknown", bound: "after", reasons: ["reshape"] });
    expect(regionChange(bound(0, 8), fromBox(box([0, 4])))).toEqual({ kind: "unknown", bound: "before", reasons: ["reshape"] });
  });

  it("is not known where two exact regions differ in more pieces than a region keeps", () => {
    const diagonal: Region = { boxes: Array.from({ length: 200 }, (_, i) => box([i, i + 1], [i, i + 1])), exact: true, reasons: [] };
    const all = fromBox(box([0, 200], [0, 200]));
    for (const change of [regionChange(diagonal, all), regionChange(all, diagonal)]) {
      expect(change).toMatchObject({ kind: "unknown", bound: null });
      expect(change.kind === "unknown" && change.reasons.length).toBeGreaterThan(0);
    }
  });

  it("is all of a tensor only one of the cones reaches", () => {
    const { resolved } = compileDSL("A = Tensor(2, 4)\nP = Tensor(2, 4)\nC = concat([A, P], axis=1)\n");
    const from = (lo: number, hi: number) => propagateBackward(resolved, { tensorId: "C", region: fromBox(box([0, 1], [lo, hi])) });
    const changes = coneChange(from(0, 2), from(4, 6));
    expect(changes.get("A")).toMatchObject({ kind: "changed", added: { boxes: [] }, dropped: { boxes: [box([0, 1], [0, 2])] } });
    expect(changes.get("P")).toMatchObject({ kind: "changed", added: { boxes: [box([0, 1], [0, 2])] }, dropped: { boxes: [] } });
  });
});
