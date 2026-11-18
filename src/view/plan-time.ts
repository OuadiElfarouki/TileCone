/**
 * How the two rates of the time bound are typed, and how the bound is worded.
 * Pure.
 */

import type { Figure } from "../core/metrics";
import type { PlanTimeBound } from "../core/plan/time-bound";

/** Decimal prefixes: a rate is quoted in GFLOP/s and GB/s, powers of ten. */
const PREFIX: readonly (readonly [string, number])[] = [["P", 1e15], ["T", 1e12], ["G", 1e9], ["M", 1e6], ["k", 1e3]];

/**
 * A rate as typed: `36e12`, `36 T`, `36 TFLOP/s`, `1.8 TB/s`, `900 GB/s`.
 * A prefix is a power of ten, case as written except that `K` is `k`; the unit
 * after it is not read. Nothing, `none` or `unset` is no rate. Null when it is
 * not a positive finite number.
 */
export function parseRate(text: string): number | "none" | null {
  const trimmed = text.trim();
  if (/^(|none|unset|-|—)$/i.test(trimmed)) return "none";
  const match = /^(\d+(?:\.\d+)?(?:e[+-]?\d+)?)\s*([PTGMkK]?)(?:\s*(?:FLOPs?|B)?(?:\s*\/\s*s)?)$/.exec(trimmed);
  if (!match) return null;
  const scale = match[2] ? PREFIX.find(([p]) => p === (match[2] === "K" ? "k" : match[2]))![1] : 1;
  const value = Number(match[1]) * scale;
  return Number.isFinite(value) && value > 0 ? value : null;
}

/** A rate as the field shows it: a prefix where the number reads back exactly,
 * else the number itself. `unit` is `FLOP/s` or `B/s`. */
export function formatRate(rate: number, unit: string): string {
  for (const [prefix, scale] of PREFIX) {
    if (rate < scale) continue;
    const text = `${Number((rate / scale).toPrecision(6))} ${prefix}${unit}`;
    return parseRate(text) === rate ? text : `${rate} ${unit}`;
  }
  return `${rate} ${unit}`;
}

/** Seconds to three significant digits, in the unit that keeps them readable. */
export function formatSeconds(seconds: number): string {
  if (seconds === 0) return "0 s";
  const units: readonly (readonly [string, number])[] = [["s", 1], ["ms", 1e-3], ["µs", 1e-6], ["ns", 1e-9]];
  const [unit, scale] = units.find(([, s]) => seconds >= s) ?? units[units.length - 1];
  return `${Number((seconds / scale).toPrecision(3))} ${unit}`;
}

export type TimeBoundText = Readonly<{
  /** The bound, `≥ 1.2 ms`, or null where neither stated rate establishes one. */
  bound: string | null;
  /** Each stated term, in the order compute, memory. */
  terms: readonly string[];
  /** What the bound rests on and leaves out, one sentence each. */
  notes: readonly string[];
}>;

const term = (f: Figure): string => (f.value === null ? "not established" : `≥ ${formatSeconds(f.value)}`);

/**
 * A time bound in words. The bound is a lower one under stated rates, so the
 * text says which terms were stated, which one is the larger, and when only one
 * was stated that the other could raise it.
 */
export function timeBoundText(bound: PlanTimeBound): TimeBoundText {
  const { compute, memory } = bound.terms;
  const terms: string[] = [];
  if (compute) terms.push(`compute ${term(compute)}`);
  if (memory) terms.push(`memory ${term(memory)}`);
  const notes: string[] = [];
  if (bound.seconds.value === null)
    notes.push("No bound: a figure it needs is an upper bound or unknown, and an upper bound on work cannot bound time from below.");
  else if (bound.completeness === "partial")
    notes.push(
      compute && memory
        ? "Partial: one term is not established, so the bound is the other alone."
        : `Partial: only the ${compute ? "compute" : "memory"} rate is stated; the other term could raise the bound.`
    );
  else if (bound.limiting !== "undetermined")
    notes.push(bound.limiting === "tied" ? "Both terms are equal." : `The ${bound.limiting} term is the larger.`);
  return {
    bound: bound.seconds.value === null ? null : `≥ ${formatSeconds(bound.seconds.value)}`,
    terms,
    notes,
  };
}
