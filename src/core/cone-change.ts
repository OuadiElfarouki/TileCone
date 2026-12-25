/**
 * What changed between two cones of one graph: per tensor, the elements only the later cone
 * holds and those only the earlier one did (SYSTEM.md section 8). The cones are what a tile
 * needs or feeds before and after an edit, so this is a change of dependency, not of traffic.
 */

import type { PropResult } from "./propagate";
import { isEmpty, type Region, subtract } from "./region";

/** How one tensor's region differs between two cones. */
export type RegionChange =
  /** The same elements. */
  | Readonly<{ kind: "same" }>
  /** Elements in the later cone only, and in the earlier only. One of them may be empty. */
  | Readonly<{ kind: "changed"; added: Region; dropped: Region }>
  /** What entered or left is not established. `bound` names the regions that are supersets of
   * the true ones: two supersets can be equal and stand for different sets, or differ and
   * stand for one. Null when both are exact and differ in more pieces than a region keeps. */
  | Readonly<{ kind: "unknown"; bound: "before" | "after" | "both" | null; reasons: readonly string[] }>;

export function regionChange(before: Region, after: Region): RegionChange {
  const added = subtract(after, before);
  const dropped = subtract(before, after);
  if (!added.exact || !dropped.exact) {
    const bound = before.exact ? (after.exact ? null : "after") : after.exact ? "before" : "both";
    const reasons = bound ? [...before.reasons, ...after.reasons] : [...added.reasons, ...dropped.reasons];
    return { kind: "unknown", bound, reasons: [...new Set(reasons)].sort() };
  }
  return isEmpty(added) && isEmpty(dropped) ? { kind: "same" } : { kind: "changed", added, dropped };
}

/** The region of a tensor a cone does not list: propagation did not reach it, which is exact. */
const NOT_REACHED: Region = { boxes: [], exact: true, reasons: [] };

/** The change of every tensor either cone reaches. */
export function coneChange(before: PropResult | null, after: PropResult | null): Map<string, RegionChange> {
  const regionIn = (cone: PropResult | null, id: string) => cone?.tensors.get(id)?.region ?? NOT_REACHED;
  const reached = new Set([...(before?.tensors.keys() ?? []), ...(after?.tensors.keys() ?? [])]);
  return new Map([...reached].map((id) => [id, regionChange(regionIn(before, id), regionIn(after, id))]));
}
