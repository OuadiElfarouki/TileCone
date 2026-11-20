/**
 * How the two rates of the time bound are typed, and how the bound is worded.
 * Pure.
 */

import type { Figure } from "../core/metrics";
import type { PlanTimeBound, TimeBoundRates } from "../core/plan/time-bound";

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

/**
 * Seconds to three significant digits, rounded down, in the unit that keeps
 * them readable. Every time shown is a lower bound, and rounding up would
 * state more than was established (1.2376 ms is "1.23 ms", not "1.24 ms").
 * The unit is chosen after rounding, so 0.9996 ms reads "999 µs".
 */
export function formatSeconds(seconds: number): string {
  if (seconds === 0) return "0 s";
  const units: readonly (readonly [string, number])[] = [["s", 1], ["ms", 1e-3], ["µs", 1e-6], ["ns", 1e-9]];
  const step = 10 ** (Math.floor(Math.log10(seconds)) - 2);
  // The relative 1e-12 absorbs a quotient like 375.99999999999994 that is
  // 376 in exact arithmetic; it is far below the digits shown.
  const floored = Math.floor((seconds / step) * (1 + 1e-12)) * step;
  const [unit, scale] = units.find(([, s]) => floored >= s) ?? units[units.length - 1];
  return `${Number((floored / scale).toPrecision(3))} ${unit}`;
}

export type TimeBoundText = Readonly<{
  /** The bound, `≥ 1.2 ms`, or null where neither stated rate establishes one. */
  bound: string | null;
  /** Each stated term, in the order compute, memory, largest task. */
  terms: readonly string[];
  /** What the bound rests on and leaves out, one sentence each. */
  notes: readonly string[];
}>;

const term = (f: Figure): string => (f.value === null ? "not established" : `≥ ${formatSeconds(f.value)}`);

/** `a`, `a and b`, `a, b and c`. */
const listed = (names: readonly string[]): string =>
  names.length < 2 ? names.join("") : `${names.slice(0, -1).join(", ")} and ${names[names.length - 1]}`;

/**
 * A time bound in words. The bound is a lower one under stated rates, so the
 * text says which terms were stated and which is the largest. A partial bound
 * names what it lacks: the terms whose work figure cannot establish them, and
 * the rates not stated, whose terms could raise it. The largest-task term
 * comes with the compute rate in the panel, so it is listed after the two
 * rates' own terms.
 */
export function timeBoundText(bound: PlanTimeBound): TimeBoundText {
  const named = [
    ["compute", bound.terms.compute],
    ["memory", bound.terms.memory],
    ["largest-task", bound.terms.largestTask],
  ] as const;
  const stated = named.filter((entry): entry is [typeof entry[0], Figure] => entry[1] !== null);
  const terms = stated.map(([name, f]) => `${name === "largest-task" ? "largest task" : name} ${term(f)}`);
  const notes: string[] = [];
  if (bound.seconds.value === null)
    notes.push("No bound: a figure it needs is an upper bound or unknown, and an upper bound on work cannot bound time from below.");
  else if (bound.completeness === "partial") {
    const missing = stated.filter(([, f]) => f.value === null).map(([name]) => name);
    const resting = stated.filter(([, f]) => f.value !== null).map(([name]) => name);
    const unstated = (["compute", "memory"] as const).filter((name) => bound.terms[name] === null);
    const parts: string[] = [];
    if (missing.length)
      parts.push(
        `the ${listed(missing)} ${missing.length > 1 ? "terms are" : "term is"} not established, so the bound rests on the ${listed(resting)} ${resting.length > 1 ? "terms" : "term"}`
      );
    if (unstated.length)
      parts.push(
        unstated.length > 1
          ? "neither the compute nor the memory rate is stated, and their terms could raise the bound"
          : `no ${unstated[0]} rate is stated, and its term could raise the bound`
      );
    notes.push(`Partial: ${parts.join("; ")}.`);
  } else if (bound.limiting !== "undetermined")
    notes.push(
      bound.limiting === "tied"
        ? stated.length > 2 ? "The two largest terms are equal." : "Both terms are equal."
        : `The ${bound.limiting} term is the ${stated.length > 2 ? "largest" : "larger"}.`
    );
  return {
    bound: bound.seconds.value === null ? null : `≥ ${formatSeconds(bound.seconds.value)}`,
    terms,
    notes,
  };
}

/** The time-bound rates for stated rates: the per-task rate is the compute
 * rate over the SM count, stated or the preset's, since a task runs on one SM. */
export function timeBoundRates(
  stated: { flopsPerSecond?: number; bytesPerSecond?: number; sms?: number },
  presetSms: number | undefined
): TimeBoundRates {
  const sms = stated.sms ?? presetSms;
  return {
    ...(stated.flopsPerSecond === undefined ? {} : { flopsPerSecond: stated.flopsPerSecond }),
    ...(stated.bytesPerSecond === undefined ? {} : { bytesPerSecond: stated.bytesPerSecond }),
    ...(stated.flopsPerSecond !== undefined && sms !== undefined
      ? { taskFlopsPerSecond: stated.flopsPerSecond / sms }
      : {}),
  };
}
