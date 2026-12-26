/**
 * The tile extents a stepper moves through on one axis.
 *
 * Three kinds of extent are worth landing on: the powers of two below the
 * axis, which are the sizes kernels tile by; the divisors of the axis, which
 * leave no short last tile (`H = 12` gives 3 and 6, `S = 77` gives 7 and 11);
 * and the whole axis. Powers of two alone would make 12 heads unreachable in
 * whole tiles, and divisors alone would leave a prime axis with nothing between
 * one element and all of it. Typing reaches every other extent.
 */

/** A field's text as a tile extent: a positive whole number, or null. */
export function parseTileExtent(text: string): number | null {
  if (!/^\s*\d+\s*$/.test(text)) return null;
  const value = Number(text);
  return Number.isSafeInteger(value) && value >= 1 ? value : null;
}

/** Above this the divisors are not listed: trial division up to the square
 * root would take noticeable time on a large prime, and no card draws an axis
 * that long. Powers of two and the whole axis are still offered. */
const DIVISOR_LIMIT = 2 ** 40;

function divisors(n: number): number[] {
  const factors: [number, number][] = [];
  let rest = n;
  for (let f = 2; f * f <= rest; f += f === 2 ? 1 : 2) {
    if (rest % f !== 0) continue;
    let power = 0;
    while (rest % f === 0) {
      rest /= f;
      power++;
    }
    factors.push([f, power]);
  }
  if (rest > 1) factors.push([rest, 1]);
  let found = [1];
  for (const [prime, power] of factors) {
    const next: number[] = [];
    for (const d of found) for (let i = 0, m = d; i <= power; i++, m *= prime) next.push(m);
    found = next;
  }
  return found;
}

const known = new Map<number, readonly number[]>();

/** The stops on an axis of `extent` elements, ascending. */
export function tileStops(extent: number): readonly number[] {
  if (!Number.isSafeInteger(extent) || extent < 1) return [];
  const cached = known.get(extent);
  if (cached) return cached;
  const stops = new Set<number>([extent]);
  for (let p = 1; p < extent; p *= 2) stops.add(p);
  if (extent <= DIVISOR_LIMIT) for (const d of divisors(extent)) stops.add(d);
  const sorted = [...stops].sort((a, b) => a - b);
  // A session sees a few dozen extents; the bound only keeps a long one finite.
  if (known.size >= 256) known.clear();
  known.set(extent, sorted);
  return sorted;
}

/** One step: to the next stop up or down, or to the first or last stop. */
export type TileStep = "up" | "down" | "first" | "last";

/** The keys a tile extent field steps with, as a spin button does. Left and
 * right stay with the caret. */
export const TILE_STEP_KEYS: Readonly<Record<string, TileStep>> = {
  ArrowUp: "up", ArrowDown: "down", Home: "first", End: "last",
};

/**
 * The extent a step from `value` lands on, or null when there is none to move
 * to. `allowed` leaves out stops the owner cannot take, such as plan tiles that
 * would give too many tasks. A value between stops steps to the nearest one in
 * that direction.
 */
export function steppedTile(
  value: number, extent: number, step: TileStep, allowed: (extent: number) => boolean = () => true
): number | null {
  const stops = tileStops(extent);
  const order =
    step === "up" ? stops.filter((s) => s > value)
    : step === "down" ? stops.filter((s) => s < value).reverse()
    : step === "first" ? stops
    : [...stops].reverse();
  for (const stop of order) if (allowed(stop)) return stop === value ? null : stop;
  return null;
}
