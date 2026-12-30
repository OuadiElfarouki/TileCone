/** Workspace undo: snapshots of selection, layout, operation groups and plan. */

import { Graph, ResolvedGraph } from "../core/graph";
import { StepSpec, TaskRef } from "../core/plan/plan";
import { Arrangement, BaseGraphLayout } from "../view/graph/graph-scene";
import { NodeOffsets } from "../view/graph/node-layout";
import type { OperationGroup } from "../view/operation-groups";
import { idRecord, type Selection } from "../view/workspace";
import type { ViewCfg } from "../view/tensor/tensor-view";
import { State } from "./types";
import type { CompilerDiagnostic } from "../parse/compiler";

/** What a plan edit changes: the tile extents per planned tensor, and the task inspected. */
export type PlanEdit = {
  tiles: Record<string, number[]>;
  links: Record<string, string | null>;
  steps: Record<string, StepSpec>;
  task: TaskRef | null;
};

export type WorkspaceSnapshot = {
  /** Display scale per resized card; a card absent here has the fitted size. */
  cardScales: Record<string, number>;
  selection: Selection;
  nodeOffsets: NodeOffsets;
  placementOffsets: NodeOffsets;
  /** What `nodeOffsets` are measured from. */
  arrangement: Arrangement | null;
  operationGroups: readonly OperationGroup[];
  /** Required so that no edit can record a snapshot that forgets the plan. */
  plan: PlanEdit;
  /**
   * The source and graph as they were, for the one edit that replaces them.
   *
   * Expanding a composite rewrites `dslText` and `draftText` with generated DSL
   * — the author's comments, formatting and names for intermediates all go —
   * and it is reached by clicking a glyph on the canvas, sometimes with the
   * source panel collapsed to a rail where none of that is even visible.
   * Without this, undo restored a selection into a graph that no longer had the
   * composite in it, and the shortcut sheet's promise was false for the largest
   * action in the app.
   *
   * Absent on the ordinary entries, which change neither.
   */
  source?: {
    dslText: string;
    draftText: string;
    /** Spans belong to these exact source texts. Restore the last build's
     * warnings or failed draft's errors together with the source, not alone. */
    diagnostics: CompilerDiagnostic[];
    diagnosticsSource: string;
    loadError: string | null;
    graph: Graph;
    resolved: ResolvedGraph;
    baseLayout: BaseGraphLayout | null;
    /** The graph's identity on the Worker lanes, null where none built it. */
    workerGraphId: number | null;
    graphPx: number;
    exampleIndex: number;
  };
};
export const WORKSPACE_HISTORY_LIMIT = 40;

export function planEditOf(state: Pick<State, "planTiles" | "planLinks" | "planSteps" | "planTask">): PlanEdit {
  return { tiles: state.planTiles, links: state.planLinks, steps: state.planSteps, task: state.planTask };
}

const sameSpec = (a: StepSpec, b: StepSpec): boolean => {
  const chunkA = a.chunk ?? {};
  const chunkB = b.chunk ?? {};
  const labels = Object.keys(chunkA).sort();
  return (
    a.accumulator === b.accumulator &&
    labels.length === Object.keys(chunkB).length &&
    labels.every((label) => chunkA[label] === chunkB[label]) &&
    (a.order ?? []).length === (b.order ?? []).length &&
    (a.order ?? []).every((label, i) => label === b.order![i])
  );
};

export function sameSteps(a: Record<string, StepSpec>, b: Record<string, StepSpec>): boolean {
  if (a === b) return true;
  const left = Object.keys(a).sort();
  const right = Object.keys(b).sort();
  return left.length === right.length && left.every((id, i) => id === right[i] && sameSpec(a[id], b[id]));
}

/** Whether two tilings divide the same tensors at the same extents. */
export function sameTiles(
  a: Record<string, number[]>,
  b: Record<string, number[]>
): boolean {
  const left = Object.keys(a).sort();
  const right = Object.keys(b).sort();
  return (
    left.length === right.length &&
    left.every((id, i) => id === right[i] && sameNumbers(a[id], b[id]))
  );
}

export function sameLinks(a: Record<string, string | null>, b: Record<string, string | null>): boolean {
  const keys = Object.keys(a);
  return keys.length === Object.keys(b).length && keys.every((key) => Object.prototype.hasOwnProperty.call(b, key) && a[key] === b[key]);
}

/** Whether two plan edits divide the same tensors the same way and inspect the same task. */
export function samePlanEdit(a: PlanEdit, b: PlanEdit): boolean {
  return sameLinks(a.links, b.links) && sameTiles(a.tiles, b.tiles) && sameSteps(a.steps, b.steps) && sameTask(a.task, b.task);
}

export const sameNumbers = (a: readonly number[], b: readonly number[]): boolean =>
  a.length === b.length && a.every((value, index) => value === b[index]);

export const sameTask = (a: TaskRef | null, b: TaskRef | null): boolean =>
  a === b || (!!a && !!b && a.tensorId === b.tensorId && sameNumbers(a.coord, b.coord));

export function appendWorkspaceHistory(
  history: WorkspaceSnapshot[],
  snapshot: WorkspaceSnapshot
): WorkspaceSnapshot[] {
  return [...history, snapshot].slice(-WORKSPACE_HISTORY_LIMIT);
}

type WorkspaceState = Pick<State, "workspaceHistory" | "selection" | "nodeOffsets" | "placementOffsets" | "arrangement" | "operationGroups" | "planTiles" | "planLinks" | "planSteps" | "planTask" | "viewCfgs">;

export function cardScalesOf(state: Pick<State, "viewCfgs">): Record<string, number> {
  return idRecord(Object.fromEntries(Object.entries(state.viewCfgs).flatMap(([id, cfg]) => cfg.scale === undefined ? [] : [[id, cfg.scale]])));
}

/** `viewCfgs` with each card's display scale as `cardScales` records it. */
export function withCardScales(viewCfgs: Record<string, ViewCfg>, cardScales: Record<string, number>): Record<string, ViewCfg> {
  const next = idRecord<ViewCfg>();
  let changed = false;
  for (const [id, cfg] of Object.entries(viewCfgs)) {
    const scale = cardScales[id];
    if (scale === cfg.scale) next[id] = cfg;
    else {
      const { scale: _scale, ...rest } = cfg;
      next[id] = scale === undefined ? rest : { ...rest, scale };
      changed = true;
    }
  }
  return changed ? next : viewCfgs;
}

/** The workspace as it stands: what an undo restores. */
export function workspaceSnapshot(state: Omit<WorkspaceState, "workspaceHistory">): WorkspaceSnapshot {
  return {
    selection: state.selection, nodeOffsets: state.nodeOffsets, placementOffsets: state.placementOffsets,
    arrangement: state.arrangement, operationGroups: state.operationGroups,
    plan: planEditOf(state), cardScales: cardScalesOf(state),
  };
}

/**
 * The history with the workspace as it stands recorded as one undo step.
 * Every edit records through here, so no edit can record a snapshot that
 * leaves out part of the workspace. `changes` supplies what the state no
 * longer holds: a node move records the offsets from before the drag.
 */
export function recordWorkspace(
  state: WorkspaceState,
  changes: Partial<WorkspaceSnapshot> = {}
): WorkspaceSnapshot[] {
  return appendWorkspaceHistory(state.workspaceHistory, { ...workspaceSnapshot(state), ...changes });
}
