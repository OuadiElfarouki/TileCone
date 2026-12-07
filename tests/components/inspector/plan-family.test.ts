import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { type BoundaryDemand, type FanOut } from "../../../src/core/plan/interfaces";
import { familyReport } from "../../corpus/queries";
import { tilePlan } from "../../../src/core/plan/plan";
import { compileDSL } from "../../../src/parse/compiler";
import { BoundaryRow } from "../../../src/components/inspector/PlanFamily";

const plan = tilePlan(compileDSL(`A = Tensor(256, 256, dtype=float16)
B = Tensor(256, 256, dtype=float16)
W = Tensor(256, 128, dtype=float16)
C = matmul(A, B)
Y = matmul(C, W)
`).resolved, { C: [64, 64], Y: [64, 64] });
const report = familyReport(plan, "Y");
if (report.status !== "evaluated") throw new Error(report.status);
const c = report.boundary.find((b) => b.tensorId === "C")!;

/** The row's text, with React's text separators and tags removed. */
const rowText = (row: BoundaryDemand) =>
  renderToStaticMarkup(createElement(BoundaryRow, { row, plan, tasks: 8 }))
    .replace(/<!-- -->/g, "").replace(/<[^>]+>/g, " ").replace(/\s+/g, " ");
const withFan = (fanOut: FanOut, exact = true): BoundaryDemand => ({ ...c, exact, fanOut });

describe("the fan-out line of a family row", () => {
  it("states the counts of an exact row", () => {
    expect(rowText(c)).toContain("each tile read by 2 tasks");
    // C has 16 tiles; 13 read, by one to three tasks.
    expect(rowText(withFan({ status: "measured", tilesRead: 13, min: 1, max: 3 })))
      .toContain("each tile read by 1–3 tasks, 3 by none");
  });

  it("states only the bounds of a row with possible reads", () => {
    const text = rowText(withFan({ status: "measured", tilesRead: 13, min: 1, max: 3 }, false));
    expect(text).toContain("each tile read by at most 3 tasks, at least 3 by none");
    expect(text).not.toContain("1–3");
  });

  it("says when the counts were not taken, and why", () => {
    const html = renderToStaticMarkup(createElement(BoundaryRow, {
      row: withFan({ status: "unmeasured", reason: "the family has more than 31 dependencies" }), plan, tasks: 8,
    }));
    expect(html).toContain("tasks per tile not counted");
    expect(html).toContain('title="the family has more than 31 dependencies"');
  });
});
