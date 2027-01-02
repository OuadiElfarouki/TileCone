/**
 * Properties that must hold for EVERY registered operation, driven off the
 * registry itself rather than a hand-kept list.
 *
 * Three are checked here:
 *
 * 1. Coverage - the fixture and oracle tables name every registered op, so a
 *    new op cannot ship untested.
 * 2. Adjointness - `forward` and `backward` are two implementations of one
 *    relation, and nothing else in the suite makes them agree directly. The
 *    oracle checks each against truth, but only where the oracle runs; this law
 *    needs no oracle and so runs on every op at every fixture size.
 * 3. Expressibility - every fixture graph prints as DSL and compiles back to
 *    the same canonical attributes and the same cones, so no operation, and no
 *    value an operation accepts, is out of the language's reach.
 */

import { describe, expect, it } from "vitest";
import { listOps, opLabel } from "../../src/core/ops/index";
import { OpCtx } from "../../src/core/ops/types";
import { resolveGraph, shapesOf } from "../../src/core/graph";
import { Box, Region, full, intersect, isEmpty, iv } from "../../src/core/region";
import { propagateBackward } from "../../src/core/propagate";
import { toDSL } from "../../src/parse/dsl";
import { compileDSL } from "../../src/parse/compiler";
import { OP_FIXTURES } from "./op-fixtures";
import { ORACLE_OPS, oracleTerms } from "./op-oracles";
import { checkGraph, rng, randInt } from "./harness";

describe("registry coverage", () => {
  it("every registered op has a fixture", () => {
    const registered = listOps().map((spec) => spec.name).sort();
    const covered = [...new Set(OP_FIXTURES.map((fixture) => fixture.op))].sort();
    // Reported as a set difference rather than a length check, so the failure
    // names the op you just registered instead of a number.
    expect(registered.filter((name) => !covered.includes(name))).toEqual([]);
  });

  it("every registered op has an oracle", () => {
    const registered = listOps().map((spec) => spec.name).sort();
    expect(registered.filter((name) => !ORACLE_OPS.includes(name))).toEqual([]);
  });

  it("no oracle names an op that is not registered", () => {
    const registered = listOps().map((spec) => spec.name);
    expect(ORACLE_OPS.filter((op) => !registered.includes(op))).toEqual([]);
  });

  /* The type requires exactly one FLOP hook, but a spec built by a spread or a
     cast slips past it, and metrics would then throw on first use. */
  it("every op states its work through exactly one FLOP hook", () => {
    const wrong = listOps()
      .filter((spec) => ("flopsPerElement" in spec) === ("flopsForRegion" in spec))
      .map((spec) => spec.name);
    expect(wrong).toEqual([]);
  });

  /* `movesData` is declared rather than read off the FLOP hook, so the two are
     held together here: an op that moves data costs nothing at any fixture, and
     an op whose every fixture costs nothing is declared, apart from the barrier,
     whose zero means unknown. A reduction of an axis of one can cost zero, which
     is why this checks the fixtures and not every shape. */
  it("an op moves data exactly when its work is zero by definition", () => {
    const zeroAtEveryFixture = new Map<string, boolean>();
    for (const fixture of OP_FIXTURES) {
      const g = resolveGraph(fixture.graph);
      const node = g.nodes.find((n) => n.id === fixture.nodeId)!;
      const spec = listOps().find((s) => s.name === node.op)!;
      if (!spec.flopsPerElement) {
        zeroAtEveryFixture.set(spec.name, false);
        continue;
      }
      const ctx: OpCtx = { inShapes: shapesOf(g, node.inputs), outShapes: shapesOf(g, node.outputs), attrs: node.attrs };
      const zero = node.outputs.every((_, slot) => spec.flopsPerElement!(slot, ctx) === 0);
      zeroAtEveryFixture.set(spec.name, (zeroAtEveryFixture.get(spec.name) ?? true) && zero);
    }
    for (const spec of listOps()) {
      const zero = zeroAtEveryFixture.get(spec.name) ?? false;
      if (spec.movesData) expect(zero, `${spec.name} moves data but has work`).toBe(true);
      else if (!spec.unknownWork) expect(zero, `${spec.name} costs nothing but does not declare movesData`).toBe(false);
    }
  });

  it("no fixture names an op that is not registered", () => {
    const registered = listOps().map((spec) => spec.name);
    expect(OP_FIXTURES.map((f) => f.op).filter((op) => !registered.includes(op))).toEqual([]);
  });

  /* An operation that reads no tensor computes nothing from the graph, so a
     zero-input arity is a mistake in every op that describes real semantics.
     `opaque` is the one exception, and it is exempted by name rather than by
     loosening the rule: a constant-like node has to be representable, and the
     alternative to representing it is dropping it. */
  it("every op declares its attribute kinds and a positive input arity", () => {
    for (const spec of listOps()) {
      expect(spec.attrs, `${spec.name} declares no attribute kinds`).toBeDefined();
      if (spec.name === "opaque") continue;
      const min =
        typeof spec.arity.inputs === "number" ? spec.arity.inputs : spec.arity.inputs.min;
      expect(min, `${spec.name} accepts zero inputs`).toBeGreaterThan(0);
    }
  });

  it("only the barrier reads nothing", () => {
    const opaque = listOps().find((spec) => spec.name === "opaque")!;
    const inputs = opaque.arity.inputs;
    expect(typeof inputs === "number" ? inputs : inputs.min).toBe(0);
  });
});

/* The registry name is the identity for dispatch; a reader is owed the name
   they wrote, or - for a barrier - the name of the operation it stands for. */
describe("what an operation is called on screen", () => {
  it("prefers the written name to the implementation's", () => {
    expect(opLabel({ op: "elementwise", attrs: { fn: "relu" } })).toBe("relu");
    expect(opLabel({ op: "reduce", attrs: { fn: "max", axes: [0] } })).toBe("max");
    expect(opLabel({ op: "normalize", attrs: { kind: "layer_norm" } })).toBe("layer_norm");
    expect(opLabel({ op: "conv", attrs: { spatialRank: 2 } })).toBe("conv2d");
    expect(opLabel({ op: "pool", attrs: { kind: "avg", spatialRank: 1 } })).toBe("avg_pool1d");
    expect(opLabel({ op: "opaque", attrs: { op: "BatchNormalization" } })).toBe("BatchNormalization");
  });

  it("falls back to the registry name, and yields to an explicit label", () => {
    expect(opLabel({ op: "matmul", attrs: {} })).toBe("matmul");
    expect(opLabel({ op: "conv" })).toBe("conv");
    expect(opLabel({ op: "opaque", attrs: { op: "Gemm" }, label: "fused block" })).toBe("fused block");
  });
});

/**
 * Every fixture against brute-force truth.
 *
 * `ops.test.ts` keeps a richer hand-written corpus with several variants per
 * operation, and that is where a specific tricky case belongs. This one exists
 * for a different reason: it is driven off the same table the coverage test
 * checks, so "registered" implies "oracle-checked" without anyone remembering
 * to add a case.
 */
describe("oracle corpus: every registered op, via its fixture", () => {
  for (const fixture of OP_FIXTURES)
    it(fixture.op, () => checkGraph(fixture.graph, { perTensorElementCap: 12 }));
});

function randomBox(shape: number[], r: () => number): Box {
  return shape.map((e) => {
    const lo = randInt(r, 0, e);
    const hi = randInt(r, lo + 1, e + 1);
    return iv(lo, hi);
  });
}

function fullBox(shape: number[]): Box {
  return shape.map((e) => iv(0, e));
}

/**
 * The dependency relation restricted to `inBox x outBox` is either empty or it
 * is not, and both directions must agree about which:
 *
 *   forward(inBox)[out] meets outBox   <=>   backward(outBox)[in] meets inBox
 *
 * Both sides say "some element of outBox depends on some element of inBox".
 * An over-approximation may report a meeting that truth does not have, so the
 * law is only asserted when both regions involved are exact; the counter below
 * exists so that a fixture quietly going inexact cannot make this vacuous.
 */
describe("adjointness: forward and backward describe one relation", () => {
  for (const fixture of OP_FIXTURES) {
    it(`${fixture.op}${fixture.note ? ` (${fixture.note.split(":")[0]})` : ""}`, () => {
      const g = resolveGraph(fixture.graph);
      const node = g.nodes.find((n) => n.id === fixture.nodeId)!;
      const spec = listOps().find((s) => s.name === node.op)!;
      const ctx: OpCtx = {
        inShapes: shapesOf(g, node.inputs),
        outShapes: shapesOf(g, node.outputs),
        attrs: node.attrs,
      };
      const r = rng(1234);
      let asserted = 0;

      for (let inSlot = 0; inSlot < ctx.inShapes.length; inSlot++) {
        for (let outSlot = 0; outSlot < ctx.outShapes.length; outSlot++) {
          const cases: [Box, Box][] = [
            [fullBox(ctx.inShapes[inSlot]), fullBox(ctx.outShapes[outSlot])],
          ];
          for (let k = 0; k < 24; k++)
            cases.push([
              randomBox(ctx.inShapes[inSlot], r),
              randomBox(ctx.outShapes[outSlot], r),
            ]);

          for (const [inBox, outBox] of cases) {
            const fwd: Region | undefined = spec.forward(inSlot, inBox, ctx)[outSlot];
            const bwd: Region | undefined = spec.backward(outSlot, outBox, ctx)[inSlot];
            if (!fwd || !bwd || !fwd.exact || !bwd.exact) continue;

            const forwardMeets = !isEmpty(
              intersect(fwd, { boxes: [outBox], exact: true, reasons: [] })
            );
            const backwardMeets = !isEmpty(
              intersect(bwd, { boxes: [inBox], exact: true, reasons: [] })
            );
            expect(
              forwardMeets,
              `${fixture.op}: in slot ${inSlot} ${JSON.stringify(inBox)} vs out slot ${outSlot} ` +
                `${JSON.stringify(outBox)} - forward says ${forwardMeets}, backward says ${backwardMeets}`
            ).toBe(backwardMeets);
            asserted++;
          }
        }
      }
      // A fixture that produced only inexact regions would pass every check
      // above without testing anything - unless being inexact everywhere is the
      // operation's contract, which is then what gets asserted instead.
      if (fixture.inexactByDesign)
        expect(asserted, `${fixture.op}: declared inexact everywhere, but an exact pair appeared`).toBe(0);
      else
        expect(asserted, `${fixture.op}: no exact pair was available to assert on`).toBeGreaterThan(0);
    });
  }
});

/**
 * The entanglement hooks come in a pair. `coaccess` without oracle terms is an
 * analytic claim nothing can check, which is precisely the situation the rest
 * of this file exists to prevent. An oracle with terms derives its
 * dependencies from them, so the two need no separate agreement check.
 */
describe("entanglement hooks", () => {
  it("an op implementing coaccess also has oracle terms", () => {
    const unchecked = listOps()
      .filter((spec) => spec.coaccess && !oracleTerms(spec.name))
      .map((spec) => spec.name);
    expect(unchecked).toEqual([]);
  });
});

describe("every operation is expressible in the DSL", () => {
  for (const fixture of OP_FIXTURES)
    it(`${fixture.op}${fixture.note ? ` (${fixture.note.split(":")[0]})` : ""}`, () => {
      const direct = resolveGraph(fixture.graph);
      const printed = toDSL(fixture.graph);
      const program = compileDSL(printed);
      // Node ids differ - the DSL names a node after its output - so the node
      // is found by what it produces.
      const original = direct.topo.find((n) => n.id === fixture.nodeId)!;
      expect(program.resolved.topo.find((n) => n.outputs[0] === original.outputs[0])!.attrs).toEqual(original.attrs);
      // And the cone of every output is the same region either way.
      for (const out of original.outputs) {
        const seed = { tensorId: out, region: full(direct.tensors[out].resolved) };
        const a = propagateBackward(direct, seed).tensors;
        const b = propagateBackward(program.resolved, seed).tensors;
        expect([...b.keys()].sort()).toEqual([...a.keys()].sort());
        for (const [id, value] of a) expect(b.get(id)!.region).toEqual(value.region);
      }
    });
});
