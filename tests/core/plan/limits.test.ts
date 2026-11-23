import { describe, expect, it } from "vitest";
import { DEFAULT_PLAN_LIMITS, planLimitsOf } from "../../../src/core/plan/limits";
import { PlanError } from "../../../src/core/plan/tile-family";

describe("planLimitsOf", () => {
  it("gives the defaults when no limits are passed", () => {
    expect(planLimitsOf()).toBe(DEFAULT_PLAN_LIMITS);
    expect(planLimitsOf({})).toBe(DEFAULT_PLAN_LIMITS);
  });

  it("returns valid limits unchanged", () => {
    const limits = { ...DEFAULT_PLAN_LIMITS, sweepRows: 1 };
    expect(planLimitsOf({ limits })).toBe(limits);
  });

  it("rejects a limit that is not a positive safe integer, naming the field", () => {
    for (const n of [0, 1.5, NaN]) {
      let error: unknown;
      try {
        planLimitsOf({ limits: { ...DEFAULT_PLAN_LIMITS, stepPaths: n } });
      } catch (e) {
        error = e;
      }
      expect(error).toBeInstanceOf(PlanError);
      expect(error).toMatchObject({ code: "PLAN_LIMIT" });
      expect((error as PlanError).message).toContain("stepPaths");
    }
  });
});
