import { describe, expect, it } from "vitest";
import { figure } from "../../src/core/metrics";
import type { Work } from "../../src/core/plan/interfaces";
import { planTimeBound } from "../../src/core/plan/time-bound";
import { formatRate, formatSeconds, parseRate, timeBoundText } from "../../src/view/plan-time";

describe("a rate as typed", () => {
  it("reads numbers, decimal prefixes and an optional unit", () => {
    expect(parseRate("36e12")).toBe(36e12);
    expect(parseRate("36 T")).toBe(36e12);
    expect(parseRate("36 TFLOP/s")).toBe(36e12);
    expect(parseRate("1.8 TB/s")).toBe(1.8e12);
    expect(parseRate("900GB/s")).toBe(900e9);
    expect(parseRate("5 K")).toBe(5000);
    expect(parseRate("")).toBe("none");
    expect(parseRate("none")).toBe("none");
    for (const bad of ["0", "-3", "fast", "3 X", "1e999"]) expect(parseRate(bad)).toBeNull();
  });

  it("prints what it reads back exactly", () => {
    expect(formatRate(36e12, "FLOP/s")).toBe("36 TFLOP/s");
    expect(formatRate(1.8e12, "B/s")).toBe("1.8 TB/s");
    expect(formatRate(500, "B/s")).toBe("500 B/s");
    for (const n of [36e12, 1.8e12, 123456789, 500, 1234567890123])
      for (const unit of ["FLOP/s", "B/s"]) expect(parseRate(formatRate(n, unit))).toBe(n);
  });
});

describe("a time bound in words", () => {
  const exact = (n: number) => figure(n, "exact");
  const work = { flops: exact(2e9), read: exact(6e6), readDistinct: exact(4e6), written: exact(1e6) } as unknown as Work;

  it("scales seconds", () => {
    expect(formatSeconds(1.5)).toBe("1.5 s");
    expect(formatSeconds(0.00123456)).toBe("1.23 ms");
    expect(formatSeconds(2e-7)).toBe("200 ns");
    expect(formatSeconds(3e-12)).toBe("0.003 ns");
  });

  it("names the larger term when both rates are stated", () => {
    const text = timeBoundText(planTimeBound(work, { flopsPerSecond: 1e12, bytesPerSecond: 1e9 })!);
    expect(text).toEqual({ bound: "≥ 5 ms", terms: ["compute ≥ 2 ms", "memory ≥ 5 ms"], notes: ["The memory term is the larger."] });
  });

  it("says a single stated rate leaves the bound partial", () => {
    const text = timeBoundText(planTimeBound(work, { flopsPerSecond: 1e12 })!);
    expect(text.bound).toBe("≥ 2 ms");
    expect(text.notes[0]).toMatch(/only the compute rate is stated/);
  });

  it("gives no bound from an upper bound on work", () => {
    const text = timeBoundText(planTimeBound({ ...work, flops: figure(2e9, "upper") } as Work, { flopsPerSecond: 1e12 })!);
    expect(text.bound).toBeNull();
    expect(text.terms).toEqual(["compute not established"]);
  });
});
