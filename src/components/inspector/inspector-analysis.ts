import { useMemo } from "react";
import { coneChange, type RegionChange } from "../../core/cone-change";
import { contributions } from "../../core/contribution";
import { executeQuery } from "../../core/executor";
import { type AggregateReadout, coneReadout, computeMetrics, type TensorReadout } from "../../core/metrics";
import { type OperandReads, operandReads } from "../../core/multiplicity";
import { coneFindings } from "../../core/notes";
import { inputSharing } from "../../core/demand";
import type { PropResult } from "../../core/propagate";
import { fromBox, Region, union } from "../../core/region";
import type { ResolvedGraph } from "../../core/graph";
import type { TileEdit } from "../../view/tile-change";
import { analysisTarget, groupPropResult, BoxProp, Direction, InspectorTab, SelPart } from "../../view/workspace";

const EMPTY_PARTS: SelPart[] = [];

/**
 * Which tensor's tiles the readout below the list describes.
 *
 * Deliberately not a function of tile focus. Focus *narrows* within the group -
 * `groupFocus` below is what applies it - and never re-scopes: a hover is a
 * preview, and a preview that changes what the panel is about makes the pointer
 * an editor. It also made the group header unusable, since the header sits
 * inside the hovered list and the pointer must cross other groups' rows to
 * reach it. A click that means "go there" pins the tile, and pinning names the
 * group in the store.
 *
 * Falls back to the anchor when the group holds no tiles, which is the state a
 * workspace with a single group stays in.
 */
export function analysisTensorId(parts: SelPart[], group: string | null): string | null {
  return analysisTarget(parts, group, null).tensorId;
}

/**
 * The focused tile, but only where it belongs to the group being analysed.
 *
 * One expression of "focus narrows, it never re-scopes", read by everything
 * below the tiles list. The list itself keeps the raw focus, because the row
 * under the pointer should light up whichever group it is in.
 */
export function groupFocus(
  parts: SelPart[],
  focus: number | null,
  tensorId: string | null
): number | null {
  return focus !== null && parts[focus]?.tensorId === tensorId ? focus : null;
}

/** Preserve global indices, which own tile colors, while excluding other groups. */
export function groupAttribution(perBox: BoxProp[] | null, parts: SelPart[], tensorId: string | null): BoxProp[] | null {
  return perBox?.map((prop, index) => parts[index]?.tensorId === tensorId
    ? prop : { backward: null, forward: null }) ?? null;
}

/**
 * The per-tile backward cones the analysis is currently scoped to, in the same
 * order and under the same rules as `enabledPropResult`. `null` past
 * `MAX_PER_BOX_PROPS`, where per-tile attribution has been dropped.
 */
export function enabledBackwardProps(
  perBox: BoxProp[] | null,
  parts: SelPart[],
  hiddenBoxes: Set<number>,
  focusedBox: number | null,
  tensorId: string | null
): PropResult[] | null {
  if (!perBox || !tensorId) return null;
  if (
    focusedBox !== null &&
    !hiddenBoxes.has(focusedBox) &&
    parts[focusedBox]?.tensorId === tensorId
  ) {
    const one = perBox[focusedBox]?.backward;
    return one ? [one] : [];
  }
  return perBox.flatMap((prop, index) =>
    hiddenBoxes.has(index) || parts[index]?.tensorId !== tensorId || !prop.backward
      ? []
      : [prop.backward]
  );
}

/**
 * Whether the readout covers the tile an edit changed: it is among the tiles analysed, and
 * no other tile is focused. Otherwise the readout is about tiles the edit left alone.
 */
export function readoutCovers(
  edit: TileEdit | null,
  parts: SelPart[],
  hiddenBoxes: Set<number>,
  focusedBox: number | null,
  tensorId: string | null
): edit is TileEdit {
  return !!edit && parts[edit.index]?.tensorId === tensorId && !hiddenBoxes.has(edit.index) &&
    (focusedBox === null || focusedBox === edit.index);
}

/** One direction's rows against those before the edit. */
export type ConeChange = {
  byTensor: Map<string, RegionChange>;
  /** Tensors the earlier readout listed and this one does not. Not needed now either way;
   * where the earlier region was a bound, it is not known that they were (`byTensor`). */
  gone: TensorReadout[];
};

/** What the readout was before the last edit of a tile it covers, to compare with. */
export type ReadoutChange = {
  metrics: AggregateReadout | null;
  reads: OperandReads[] | null;
  upstream: ConeChange;
  downstream: ConeChange;
};

/** Contribution classification is useful only when downstream rows are shown. */
export function contributionAnalysisEnabled(direction: Direction): boolean {
  return direction === "forward" || direction === "both";
}

type InspectorAnalysisArgs = {
  resolved: ResolvedGraph | null;
  selection: { parts: SelPart[] } | null;
  perBox: BoxProp[] | null;
  byTensorRes: Record<string, { backward: PropResult | null; forward: PropResult | null }> | null;
  hiddenBoxes: Set<number>;
  focusedBox: number | null;
  /** The tensor whose tiles this readout describes. Analysis never mixes two. */
  activeTensorId: string | null;
  direction: Direction;
  tab: InspectorTab;
  /** The last edit of a tile, for what it changed; null when there is none to compare with. */
  edit: TileEdit | null;
};

/**
 * Memoized analysis model consumed by the inspector view.
 *
 * Each derivation keeps its own dependency list and active-tab gate: Plan uses
 * its own model, and Dependencies measures cost, demand, reads and notes.
 * Direction gates contribution probes.
 */
export function useInspectorAnalysis({
  resolved,
  selection,
  perBox,
  byTensorRes,
  hiddenBoxes,
  focusedBox,
  activeTensorId,
  direction,
  tab,
  edit,
}: InspectorAnalysisArgs) {
  const parts = selection?.parts ?? EMPTY_PARTS;
  const coneAnalysis = tab !== "plan";
  const dependencies = tab === "dependencies";
  const scopedBack = useMemo(
    () => coneAnalysis ? groupPropResult(byTensorRes, perBox, parts, hiddenBoxes, focusedBox, activeTensorId, "backward") : null,
    [coneAnalysis, byTensorRes, perBox, parts, hiddenBoxes, focusedBox, activeTensorId]
  );
  const scopedFwd = useMemo(
    () => coneAnalysis ? groupPropResult(byTensorRes, perBox, parts, hiddenBoxes, focusedBox, activeTensorId, "forward") : null,
    [coneAnalysis, byTensorRes, perBox, parts, hiddenBoxes, focusedBox, activeTensorId]
  );

  const metrics = useMemo(() => {
    if (!resolved || !scopedBack) return null;
    return computeMetrics(resolved, scopedBack);
  }, [resolved, scopedBack]);

  /**
   * Duplicate graph-input element demand among enabled tiles. It is unsampled
   * and uses already propagated cones. Conservative regions make duplicate
   * demand an upper bound, and this says nothing about actual cache traffic.
   */
  const sharing = useMemo(() => {
    if (!dependencies) return null;
    const cones = enabledBackwardProps(perBox, parts, hiddenBoxes, focusedBox, activeTensorId);
    if (!resolved || !cones || cones.length < 2) return null;
    return inputSharing(resolved, cones);
  }, [dependencies, resolved, perBox, parts, hiddenBoxes, focusedBox, activeTensorId]);

  const findings = useMemo(
    () => (dependencies && resolved && scopedBack ? coneFindings(resolved, scopedBack) : null),
    [dependencies, resolved, scopedBack]
  );

  /** How many outputs of each operation in the cone read each operand element. */
  const reads = useMemo(
    () => (dependencies && resolved && scopedBack ? operandReads(resolved, scopedBack.tensors) : null),
    [dependencies, resolved, scopedBack]
  );

  /** The tile's own region per tensor, scoped the same way as its cones. */
  const seeds = useMemo(() => {
    const map = new Map<string, Region>();
    if (!coneAnalysis || !selection) return map;
    const onTensor = selection.parts.filter((part, index) => part.tensorId === activeTensorId && !hiddenBoxes.has(index));
    const scoped =
      focusedBox !== null &&
      !hiddenBoxes.has(focusedBox) &&
      selection.parts[focusedBox]?.tensorId === activeTensorId
        ? [selection.parts[focusedBox]]
        : onTensor;
    for (const part of scoped) {
      const prev = map.get(part.tensorId);
      map.set(part.tensorId, prev ? union(prev, fromBox(part.box)) : fromBox(part.box));
    }
    return map;
  }, [coneAnalysis, selection, focusedBox, hiddenBoxes, activeTensorId]);

  const contributionEnabled = dependencies && contributionAnalysisEnabled(direction);
  const contribution = useMemo(
    () =>
      contributionEnabled && resolved && scopedFwd
        ? contributions(resolved, scopedFwd, seeds)
        : null,
    [contributionEnabled, resolved, scopedFwd, seeds]
  );

  const upstream = useMemo(() => {
    if (!metrics || !scopedBack) return [];
    const roots = new Set(scopedBack.roots);
    return metrics.tensors.filter((row) => !roots.has(row.tensorId));
  }, [metrics, scopedBack]);

  const downstream = useMemo(() => {
    if (!resolved || !scopedFwd) return [];
    const roots = new Set(scopedFwd.roots);
    return coneReadout(resolved, scopedFwd).filter((row) => !roots.has(row.tensorId));
  }, [resolved, scopedFwd]);

  /* The readout as it was before the edit: the same tiles, scoped the same way, with the
     edited one's earlier cone in its place. That cone is traced again rather than kept. The
     earlier range is the snapshot's own object, so while an arrow key is held, which is one
     edit, it is traced once. */
  const covered = dependencies && perBox && readoutCovers(edit, parts, hiddenBoxes, focusedBox, activeTensorId) ? edit : null;
  const editedIndex = covered?.index ?? null;
  const earlierBox = covered?.before ?? null;
  const earlier = useMemo(() => {
    if (!resolved || !activeTensorId || !earlierBox) return null;
    const { backward, forward } = executeQuery(resolved, { tensorId: activeTensorId, region: fromBox(earlierBox), direction: "both" });
    return { backward, forward };
  }, [resolved, activeTensorId, earlierBox]);
  const change = useMemo((): ReadoutChange | null => {
    if (!resolved || !earlier || !perBox) return null;
    const then = perBox.map((prop, index) => (index === editedIndex ? earlier : prop));
    const back = groupPropResult(null, then, parts, hiddenBoxes, focusedBox, activeTensorId, "backward");
    const fwd = groupPropResult(null, then, parts, hiddenBoxes, focusedBox, activeTensorId, "forward");
    const against = (before: PropResult | null, after: PropResult | null): ConeChange => ({
      byTensor: coneChange(before, after),
      gone: before ? coneReadout(resolved, before).filter((row) => !after?.tensors.has(row.tensorId)) : [],
    });
    return {
      metrics: back && computeMetrics(resolved, back),
      reads: back && operandReads(resolved, back.tensors),
      upstream: against(back, scopedBack),
      downstream: against(fwd, scopedFwd),
    };
  }, [resolved, earlier, perBox, editedIndex, parts, hiddenBoxes, focusedBox, activeTensorId, scopedBack, scopedFwd]);

  return { metrics, sharing, reads, findings, seeds, contribution, upstream, downstream, change };
}
