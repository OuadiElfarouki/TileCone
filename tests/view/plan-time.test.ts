import { describe, expect, it } from "vitest";
import { figure } from "../../src/core/metrics";
import type { Work } from "../../src/core/plan/interfaces";
import { planTimeBound } from "../../src/core/plan/time-bound";
import { formatRate, formatSeconds, parseRate, timeBoundRates, timeBoundText } from "../../src/view/plan-time";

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

  it("rounds a lower bound down, choosing the unit after rounding", () => {
    expect(formatSeconds(0.0012376)).toBe("1.23 ms");
    expect(formatSeconds(0.0009996)).toBe("999 µs");
    expect(formatSeconds(0.376)).toBe("376 ms");
  });

  it("names the larger term when both rates are stated", () => {
    const text = timeBoundText(planTimeBound(work, { flopsPerSecond: 1e12, bytesPerSecond: 1e9 })!);
    expect(text).toEqual({ bound: "≥ 5 ms", terms: ["compute ≥ 2 ms", "memory ≥ 5 ms"], notes: ["The memory term is the larger."] });
  });

  it("says a single stated rate leaves the bound partial", () => {
    const text = timeBoundText(planTimeBound(work, { flopsPerSecond: 1e12 })!);
    expect(text.bound).toBe("≥ 2 ms");
    expect(text.notes).toEqual(["Partial: no memory rate is stated, and its term could raise the bound."]);
  });

  it("gives no bound from an upper bound on work", () => {
    const text = timeBoundText(planTimeBound({ ...work, flops: figure(2e9, "upper") } as Work, { flopsPerSecond: 1e12 })!);
    expect(text.bound).toBeNull();
    expect(text.terms).toEqual(["compute not established"]);
  });

  // All the work in one task, at one of 188 SMs' share of the peak.
  const oneTask = { ...work, largestTask: exact(2e9) } as Work;
  const three = { flopsPerSecond: 1e12, bytesPerSecond: 1e9, taskFlopsPerSecond: 1e12 / 188 };

  it("lists the largest-task term third and names it when it is the largest", () => {
    const text = timeBoundText(planTimeBound(oneTask, three)!);
    expect(text).toEqual({
      bound: "≥ 376 ms",
      terms: ["compute ≥ 2 ms", "memory ≥ 5 ms", "largest task ≥ 376 ms"],
      notes: ["The largest-task term is the largest."],
    });
  });

  it("rests a three-term bound on the others when the largest task is not established", () => {
    const text = timeBoundText(planTimeBound({ ...oneTask, largestTask: figure(2e9, "upper") } as Work, three)!);
    expect(text.bound).toBe("≥ 5 ms");
    expect(text.terms[2]).toBe("largest task not established");
    expect(text.notes).toEqual([
      "Partial: the largest-task term is not established, so the bound rests on the compute and memory terms.",
    ]);
  });

  it("names every term a widened FLOP count leaves unestablished", () => {
    // Widened demand makes the sum and the largest task upper bounds together.
    const widened = { ...oneTask, flops: figure(2e9, "upper"), largestTask: figure(2e9, "upper") } as Work;
    const text = timeBoundText(planTimeBound(widened, three)!);
    expect(text.terms).toEqual(["compute not established", "memory ≥ 5 ms", "largest task not established"]);
    expect(text.notes).toEqual([
      "Partial: the compute and largest-task terms are not established, so the bound rests on the memory term.",
    ]);
  });

  it("names the unstated rates when only a per-task rate is given", () => {
    const text = timeBoundText(planTimeBound(oneTask, { taskFlopsPerSecond: 1e12 / 188 })!);
    expect(text.terms).toEqual(["largest task ≥ 376 ms"]);
    expect(text.notes).toEqual([
      "Partial: neither the compute nor the memory rate is stated, and their terms could raise the bound.",
    ]);
  });
});

describe("the time-bound rates for stated rates", () => {
  it("divides the compute rate over a stated SM count", () => {
    expect(timeBoundRates({ flopsPerSecond: 132e12, bytesPerSecond: 1e12, sms: 132 }, 188)).toEqual({
      flopsPerSecond: 132e12, bytesPerSecond: 1e12, taskFlopsPerSecond: 1e12,
    });
  });

  it("divides it over the preset's count when none is stated", () => {
    expect(timeBoundRates({ flopsPerSecond: 188e12 }, 188)).toEqual({ flopsPerSecond: 188e12, taskFlopsPerSecond: 1e12 });
  });

  it("has no per-task rate without a compute rate", () => {
    const rates = timeBoundRates({ bytesPerSecond: 1e12, sms: 132 }, 188);
    expect(rates).toEqual({ bytesPerSecond: 1e12 });
    expect("taskFlopsPerSecond" in rates).toBe(false);
  });

  it("has no per-task rate without an SM count, stated or preset", () => {
    const rates = timeBoundRates({ flopsPerSecond: 1e12 }, undefined);
    expect(rates).toEqual({ flopsPerSecond: 1e12 });
    expect("taskFlopsPerSecond" in rates).toBe(false);
  });
});
