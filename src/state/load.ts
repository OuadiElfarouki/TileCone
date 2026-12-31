/** Installing a compiled graph, an example, or a shared workspace. */

import { NO_MARKS } from "../view/operation-marks";
import type { CompilerDiagnostic } from "../parse/compiler";
import { validateSelection } from "../core/executor";
import { Graph, ResolvedGraph } from "../core/graph";
import { familyOf, tilePlan } from "../core/plan/plan";
import { canonicalSteps } from "../core/plan/steps";
import { DEFAULT_BUDGET } from "../core/plan/presets";
import { fromBox } from "../core/region";
import { EXAMPLES } from "../examples/index";
import { BaseGraphLayout, readNodeKey } from "../view/graph/graph-scene";
import { wholeFolds } from "../view/graph/folds";
import { FOLD_BELOW, referenceFit } from "../view/graph/viewport";
import { NodeOffset, NodeOffsets, subtractOffsets } from "../view/graph/node-layout";
import { fittingOperationGroups, isOperationGroups, moduleGroups, type OperationGroup } from "../view/operation-groups";
import { groupNodeId, isGroupNodeId } from "../view/graph/collapse";
import { planesOf, startingTiles } from "../view/tensor/seeds";
import { defaultViewCfg, remapped, ViewCfg, viewCfgFits } from "../view/tensor/tensor-view";
import { carriedAxisTiles } from "../view/tensor/axis-grid";
import { graphScale, isGridTile } from "../view/tensor/tiling";
import { idRecord, MAX_NODE_OFFSET, operationForTensor, withHues } from "../view/workspace";
import { planRestoreArtifact } from "../worker/analysis-jobs";
import type { PlanRestoreArtifact } from "../worker/analysis-protocol";
import { recompute } from "./analysis";
import { isBudget, isRates, presentRates, restoredKeptPlans, checkedPlanLinks, NO_PLAN, NO_PLAN_LINKS } from "./plan";
import { State, WorkspaceRestore } from "./types";

export function loadResolvedGraph(
  graph: Graph,
  resolved: ResolvedGraph,
  worker?: { graphId: number | null; layout: BaseGraphLayout; graphPx: number }
): Pick<
  State,
  | "graph" | "resolved" | "baseLayout" | "arrangement" | "drawnFolds" | "operationGroups" | "selectedGroup" | "operationMarks" | "renamingGroup" | "groupPlacement" | "workerGraphId" | "loadError" | "diagnostics" | "selection" | "backwardRes" | "forwardRes"
  | "byTensorRes"
  | "entangled"
  | "perBox" | "focusedBox" | "pinnedBox" | "editBox" | "viewCfgs" | "preview" | "graphPx"
  | "hiddenBoxes" | "analysisGroup" | "workspaceHistory" | "nodeOffsets" | "placementOffsets"
  | "planTiles" | "planLinks" | "planSteps" | "sweep" | "planEvaluation" | "replayJob" | "planTask" | "plan" | "planSupply" | "keptPlans" | "planTrail" | "lineageFocus" | "planStep"
  | "replayPlayback" | "reuseLens" | "replayDepth" | "placementCarry" | "resizingTensor" | "axisTiles"
> {
  const viewCfgs = Object.create(null) as Record<string, ViewCfg>;
  for (const t of Object.values(resolved.tensors)) viewCfgs[t.id] = defaultViewCfg(t.resolved);
  return {
    graph,
    resolved,
    baseLayout: worker?.layout ?? null,
    arrangement: worker ? { direction: worker.layout.direction, folded: worker.layout.folded } : null,
    drawnFolds: worker?.layout.folded ?? [],
    operationGroups: [],
    selectedGroup: null,
    operationMarks: NO_MARKS,
    renamingGroup: null,
    groupPlacement: null,
    workerGraphId: worker?.graphId ?? null,
    loadError: null,
    diagnostics: [],
    entangled: null,
    selection: null,
    // Undo entries refer to node IDs and coordinates in one resolved graph.
    // They must never survive a graph replacement or composite rewrite.
    workspaceHistory: [],
    nodeOffsets: idRecord<NodeOffset>(),
    placementOffsets: idRecord<NodeOffset>(),
    backwardRes: null,
    byTensorRes: null,
    forwardRes: null,
    perBox: null,
    focusedBox: null,
    pinnedBox: null,
    editBox: null,
    hiddenBoxes: new Set<number>(),
    analysisGroup: null,
    replayPlayback: null,
    reuseLens: null,
    replayDepth: idRecord<number>(),
    preview: null,
    viewCfgs,
    axisTiles: idRecord<number>(),
    graphPx: worker?.graphPx ?? graphScale(planesOf(resolved)),
    // A plan names tensors and tile coordinates in one graph, as the selection
    // does, and a kept plan's totals were measured on this graph alone.
    ...NO_PLAN,
    planLinks: NO_PLAN_LINKS,
    // A sweep's rows are plans of the graph it ran on.
    sweep: { status: "idle" },
    planEvaluation: { status: "idle" },
    replayJob: { status: "idle" },
    keptPlans: [],
    planTrail: null,
    lineageFocus: null,
    planStep: null,
    placementCarry: false,
    resizingTensor: null,
  };
}

/**
 * Whether two graphs have the same tensors and the same operations wired the
 * same way, so that they differ at most in sizes - the case a parameter edit
 * produces. Node and tensor ids are what positions and views are keyed by.
 */
export function sameStructure(a: Graph, b: Graph): boolean {
  const tensorsA = Object.keys(a.tensors);
  if (tensorsA.length !== Object.keys(b.tensors).length) return false;
  if (!tensorsA.every((id) => {
    const tensor = a.tensors[id];
    const other = b.tensors[id];
    return !!other && tensor.shape.length === other.shape.length &&
      tensor.dtype === other.dtype && tensor.role === other.role &&
      sameData(tensor.axisNames, other.axisNames);
  })) return false;
  if (a.nodes.length !== b.nodes.length) return false;
  const same = (x: string[], y: string[]) => x.length === y.length && x.every((v, i) => v === y[i]);
  const byId = new Map(b.nodes.map((node) => [node.id, node]));
  return a.nodes.every((node) => {
    const other = byId.get(node.id);
    return !!other && other.op === node.op && sameData(node.attrs, other.attrs) &&
      same(node.inputs, other.inputs) && same(node.outputs, other.outputs);
  });
}

/** Attribute order in the source does not change an operation's meaning. */
function sameData(a: unknown, b: unknown): boolean {
  if (a === b) return true;
  if (Array.isArray(a))
    return Array.isArray(b) && a.length === b.length && a.every((value, i) => sameData(value, b[i]));
  if (!a || !b || typeof a !== "object" || typeof b !== "object" || Array.isArray(b)) return false;
  const left = a as Record<string, unknown>;
  const right = b as Record<string, unknown>;
  const keys = Object.keys(left);
  return keys.length === Object.keys(right).length &&
    keys.every((key) => Object.prototype.hasOwnProperty.call(right, key) && sameData(left[key], right[key]));
}

/**
 * A card's view carried onto its tensor's new shape: slider positions and a
 * tile clamped into the new extents, the chosen axes kept. A view that still
 * does not fit falls back to the default rather than failing the install.
 */
export function carriedViewCfg(shape: number[], previous: ViewCfg | undefined): ViewCfg {
  if (!previous || previous.sliders.length !== shape.length) return defaultViewCfg(shape);
  const cfg: ViewCfg = {
    projection: previous.projection,
    sliders: previous.sliders.map((v, axis) => Math.min(v, Math.max(1, shape[axis]) - 1)),
    ...(previous.tile ? { tile: previous.tile.map((v, axis) => Math.min(v, Math.max(1, shape[axis]))) } : {}),
    ...(previous.axes ? { axes: [previous.axes[0], previous.axes[1]] as [number, number] } : {}),
    ...(previous.unfold ? { unfold: previous.unfold } : {}),
    ...(previous.scale !== undefined ? { scale: previous.scale } : {}),
  };
  // A shape that grew past what unfolds keeps the rest of its view, sliced.
  const { unfold: _unfold, ...sliced } = cfg;
  return viewCfgFits(shape, cfg) ? cfg : viewCfgFits(shape, sliced) ? sliced : defaultViewCfg(shape);
}

/** The groups that still fit a rebuilt graph, and a notice naming those removed. */
export function carriedOperationGroups(
  resolved: ResolvedGraph, groups: readonly OperationGroup[]
): { operationGroups: readonly OperationGroup[]; notice: string | null } {
  const operationGroups = fittingOperationGroups(resolved, groups);
  // Each kept group accounts for one original, so a repeated group is reported too.
  const unmatched = [...operationGroups];
  const removed = groups.filter((group) => {
    const index = unmatched.findIndex((kept) => kept.name === group.name &&
      kept.nodeIds.length === group.nodeIds.length && group.nodeIds.every((id) => kept.nodeIds.includes(id)));
    if (index < 0) return true;
    unmatched.splice(index, 1);
    return false;
  });
  const names = removed.map((group) => `"${group.name}"`).join(", ");
  return {
    operationGroups,
    notice: removed.length
      ? `Operation ${removed.length === 1 ? "group" : "groups"} ${names} no longer ${removed.length === 1 ? "fits" : "fit"} the graph and ${removed.length === 1 ? "was" : "were"} removed.`
      : null,
  };
}

/** Install one successful DSL compilation. Shared by the synchronous fallback
 * and the Worker path so they cannot drift in example/default-selection rules. */
export function installedDSLState(
  text: string,
  graph: Graph,
  resolved: ResolvedGraph,
  worker?: { graphId: number; layout: BaseGraphLayout; graphPx: number },
  previous?: Pick<State, "graph" | "viewCfgs" | "axisTiles" | "dslText" | "arrangement" | "operationGroups" | "nodeOffsets" | "placementOffsets">,
  warnings: CompilerDiagnostic[] = []
): Partial<State> {
  const base = loadResolvedGraph(graph, resolved, worker);
  const sameGraph = previous?.graph && sameStructure(previous.graph, graph);
  const exampleIndex = EXAMPLES.findIndex((example) => example.dsl === text);
  /* Groups name operations of the reader's source, so an edit of that source
     keeps every group that still fits and says which ones it removed. Loading an
     example's own source starts without groups unless the structure is the same
     (a reload): node IDs such as `einsum_Kp` recur across unrelated examples. */
  let groupNotice: string | null = null;
  if (previous && (sameGraph || exampleIndex < 0)) {
    const carried = carriedOperationGroups(resolved, previous.operationGroups);
    base.operationGroups = carried.operationGroups;
    groupNotice = carried.notice;
  }
  /* A run that changed only sizes keeps the workspace the reader arranged:
     each card's view and the grid here, and the placement of every node, which the canvas
     carries over once it has the new layout to measure against. The selection
     and the plan are still reset - their coordinates belong to the old sizes.
     Building the very text already built is a reload, and starts fresh. */
  if (sameGraph && previous.dslText !== text) {
    for (const t of Object.values(resolved.tensors))
      base.viewCfgs[t.id] = carriedViewCfg(t.resolved, previous.viewCfgs[t.id]);
    base.axisTiles = carriedAxisTiles(resolved, previous.axisTiles);
    base.placementCarry = true;
    // The carry measures the rest; what the reader moved is theirs on the new layout too.
    base.nodeOffsets = subtractOffsets(previous.nodeOffsets, previous.placementOffsets);
    // Cards that stay where they are keep the arrangement they were placed in.
    base.arrangement = previous.arrangement ?? base.arrangement;
  }
  const example = exampleIndex >= 0 ? EXAMPLES[exampleIndex] : null;
  const state: Partial<State> = {
    ...base,
    ...(groupNotice ? { workspaceNotice: groupNotice } : {}),
    dslText: text,
    draftText: text,
    exampleIndex,
    focusNode: null,
    // An operation id names a node of the graph being replaced.
    selectedOp: null,
    compiling: false,
    /* An example opens on Dependencies, where its starter tile is drawn and
       described; the Plan view shows neither, and a fresh graph has no plan.
       An experiment's source never reaches here: it is restored with its plan.
       The reader's own source keeps the view they built it from. */
    ...(example ? { inspectorTab: "dependencies" as const } : {}),
  };
  if (example?.defaultSelection) {
    state.selection = {
      parts: [{
        tensorId: example.defaultSelection.tensor,
        box: example.defaultSelection.box.map(([lo, hi]) => ({ lo, hi })),
        hue: 0,
      }],
    };
    state.focusedBox = null;
    state.pinnedBox = null;
    // The starter tile is the one placed last, so the keyboard moves it.
    state.editBox = 0;
    state.selectedOp = operationForTensor(resolved, example.defaultSelection.tensor);
    Object.assign(state, recompute(resolved, state.selection));
  }
  state.loadError = null;
  state.diagnostics = warnings;
  state.diagnosticsSource = text;
  return state;
}

/**
 * The workspace an experiment's source opens on, when that exact source is
 * built: the graph fresh, the example's selection, and the experiment's plan,
 * task and kept tilings, on the Plan view. Restored like a shared link, so the
 * kept plans are evaluated where a link's are. Canvas settings stay the
 * reader's own. Null for any other source.
 */
export function experimentWorkspace(
  text: string,
  state: Pick<State, "direction" | "showEntangled" | "gridTile" | "snapToGrid" | "axisMode" | "planBudget" | "planRates">
): WorkspaceRestore | null {
  const example = EXAMPLES.find((candidate) => candidate.dsl === text);
  const experiment = example?.experiment;
  if (!example || !experiment) return null;
  const selection = example.defaultSelection;
  return {
    dsl: text,
    direction: state.direction,
    showEntangled: state.showEntangled,
    gridTile: state.gridTile,
    snapToGrid: state.snapToGrid,
    axisMode: state.axisMode,
    planBudget: state.planBudget,
    planRates: state.planRates,
    parts: selection
      ? [{ tensorId: selection.tensor, box: selection.box.map(([lo, hi]) => ({ lo, hi })) }]
      : null,
    planTiles: experiment.tiles,
    planTask: { tensorId: experiment.task.tensor, coord: experiment.task.coord },
    keptTilings: experiment.kept,
    planView: true,
  };
}

export const validWorkspaceFields = (workspace: WorkspaceRestore): boolean =>
  ["none", "backward", "forward", "both"].includes(workspace.direction) &&
  (workspace.showEntangled === undefined || typeof workspace.showEntangled === "boolean") &&
  (workspace.operationGroups === undefined || isOperationGroups(workspace.operationGroups)) &&
  isGridTile(workspace.gridTile) &&
  typeof workspace.snapToGrid === "boolean" &&
  ["symbolic", "numeric"].includes(workspace.axisMode);

/** Validate the graph-relative pieces of a shared workspace and install them
 * over a freshly loaded graph. Compilation itself may happen in either realm.
 * The browser passes measurements computed in its restore Worker transaction. */
export function restoredWorkspaceState(
  workspace: WorkspaceRestore,
  graph: Graph,
  resolved: ResolvedGraph,
  worker?: { graphId: number | null; layout: BaseGraphLayout; graphPx: number },
  restoredPlan?: PlanRestoreArtifact
): Partial<State> {
  const base = loadResolvedGraph(graph, resolved, worker);
  let groupNotice: string | null = null;
  if (workspace.operationGroups) {
    // A group is list organization: one that no longer fits the graph is left out
    // and said so, rather than refusing the tiles and plan saved beside it.
    const carried = carriedOperationGroups(resolved, workspace.operationGroups.map(({ name, nodeIds, collapsed }) =>
      ({ name: name.trim(), nodeIds: [...nodeIds], collapsed })));
    base.operationGroups = carried.operationGroups;
    groupNotice = carried.notice;
  }
  // Folded when the usual folds leave the graph too small to read.
  if (workspace.moduleParts)
    base.operationGroups = moduleGroups(resolved, workspace.moduleParts,
      !!base.baseLayout && referenceFit(base.baseLayout) < FOLD_BELOW);
  // Without a Worker the canvas places the graph, in the arrangement named here.
  if (!base.arrangement && workspace.arrangement)
    base.arrangement = { ...workspace.arrangement, folded: wholeFolds(resolved, workspace.arrangement.folded) };
  for (const [id, cfg] of Object.entries(workspace.viewCfgs ?? {})) {
    const shape = resolved.tensors[id]?.resolved;
    if (!shape || !viewCfgFits(shape, cfg)) throw new Error(`invalid view for tensor "${id}"`);
    base.viewCfgs[id] = {
      projection: cfg.projection,
      sliders: cfg.sliders.slice(),
      ...(cfg.tile ? { tile: cfg.tile.slice() } : {}),
      ...(cfg.axes && remapped(shape, cfg) ? { axes: [cfg.axes[0], cfg.axes[1]] as [number, number] } : {}),
      ...(cfg.unfold ? { unfold: cfg.unfold } : {}),
      ...(cfg.scale !== undefined ? { scale: cfg.scale } : {}),
    };
  }
  // Select only after compilation, within the same transaction as the graph.
  // An empty output has no valid tile, while a scalar has one (an empty box).
  let parts = workspace.parts ?? [];
  if (workspace.startOnOutput && workspace.parts === null) {
    if (!Object.keys(resolved.tensors).length) throw new Error("The source declares no tensors.");
    const [first] = startingTiles(resolved, { gridTile: workspace.gridTile, axisTiles: {} }, base.viewCfgs, base.baseLayout);
    if (first && first.box.every(({ hi }) => hi > 0)) parts = [{ tensorId: first.tensorId, box: first.box }];
  }
  const checkedParts = parts.map((part) => {
    const checked = validateSelection(resolved, {
      tensorId: part.tensorId,
      region: fromBox(part.box),
    });
    if (checked.region.boxes.length !== 1)
      throw new Error(`selection on tensor "${part.tensorId}" is empty`);
    const hue = part.hue !== undefined && Number.isSafeInteger(part.hue) && part.hue >= 0 ? part.hue : undefined;
    return { tensorId: checked.tensorId, box: checked.region.boxes[0], ...(hue !== undefined ? { hue } : {}) };
  });
  const selection = checkedParts.length ? { parts: withHues(checkedParts) } : null;
  const hiddenBoxes = new Set(workspace.hiddenBoxes ?? []);
  for (const index of hiddenBoxes) {
    if (!Number.isSafeInteger(index) || index < 0 || index >= checkedParts.length)
      throw new Error("invalid disabled tile");
  }
  const analysisGroup = workspace.analysisGroup ?? null;
  if (analysisGroup !== null && !checkedParts.some((p) => p.tensorId === analysisGroup))
    throw new Error("invalid analysis group");
  const pinnedBox = workspace.pinnedBox ?? null;
  if (pinnedBox !== null && (!Number.isSafeInteger(pinnedBox) || pinnedBox < 0 ||
      pinnedBox >= checkedParts.length || hiddenBoxes.has(pinnedBox) ||
      checkedParts[pinnedBox].tensorId !== analysisGroup))
    throw new Error("invalid selected tile");
  if (workspace.draftText !== undefined && typeof workspace.draftText !== "string")
    throw new Error("invalid draft");
  const nodeIds = new Set(resolved.nodes.map((node) => node.id));
  /* A collapsed group's node is moved like an operation. Its offset is kept while
     the group exists; one left by a group that no longer does names nothing to
     place, and as presentation alone it is dropped rather than refusing the rest. */
  const groupNodes = new Set((base.operationGroups ?? []).map((group) => groupNodeId(group.nodeIds[0])));
  const checkedOffsets = (offsets: Readonly<NodeOffsets> = {}): NodeOffsets => {
    const checked = Object.create(null) as NodeOffsets;
    for (const [key, offset] of Object.entries(offsets)) {
      const named = readNodeKey(key);
      if (named?.kind === "op" && isGroupNodeId(named.id) && !groupNodes.has(named.id)) continue;
      const placed = named !== null &&
        (named.kind === "tensor" ? !!resolved.tensors[named.id] : nodeIds.has(named.id) || groupNodes.has(named.id));
      if (!placed ||
          !Number.isFinite(offset.dx) || !Number.isFinite(offset.dy) ||
          Math.abs(offset.dx) > MAX_NODE_OFFSET || Math.abs(offset.dy) > MAX_NODE_OFFSET)
        throw new Error(`invalid layout offset for node "${key}"`);
      if (Math.abs(offset.dx) >= 1e-6 || Math.abs(offset.dy) >= 1e-6)
        checked[key] = { dx: offset.dx, dy: offset.dy };
    }
    return checked;
  };
  const nodeOffsets = checkedOffsets(workspace.nodeOffsets), placementOffsets = checkedOffsets(workspace.placementOffsets);
  const planTiles = idRecord(workspace.planTiles);
  const task = workspace.planTask ?? null;
  // A task that names no tile of the plan is refused rather than dropped: the
  // link's task is what its Plan view describes.
  // Step declarations are refused like an invalid tile: one that does not fit
  // the graph and the tiling refuses the whole restore.
  const planBudget = workspace.planBudget ?? DEFAULT_BUDGET;
  if (!isBudget(planBudget)) throw new Error("invalid budget");
  const planRates = workspace.planRates ?? {};
  if (!isRates(planRates)) throw new Error("invalid rates");
  // `canonicalSteps` checks every declaration as it reads it.
  const planSteps = canonicalSteps(tilePlan(resolved, planTiles, idRecord(workspace.planSteps)));
  const checkedPlan = tilePlan(resolved, planTiles, planSteps);
  if (task) familyOf(checkedPlan, task);
  const restored = restoredPlan ?? planRestoreArtifact(resolved, {
    tiles: planTiles, task, kept: workspace.keptTilings ?? [],
    steps: planSteps, keptSteps: workspace.keptSteps,
  });
  const plan = {
    planTiles, planLinks: checkedPlanLinks(resolved, planTiles, idRecord(workspace.planLinks ?? {})), planSteps, planTask: task,
    planBudget,
    planRates: presentRates(planRates),
    plan: Object.keys(planTiles).length ? checkedPlan : null,
    planSupply: restored.supply,
  };
  return {
    ...base,
    ...(groupNotice ? { workspaceNotice: groupNotice } : {}),
    ...plan,
    keptPlans: restoredKeptPlans(resolved, workspace.keptTilings ?? [], restored.reports, workspace.keptSteps, workspace.keptLinks),
    selectedOp: operationForTensor(
      resolved,
      plan.planTask?.tensorId ?? analysisGroup ?? checkedParts[checkedParts.length - 1]?.tensorId ?? null
    ),
    // Both views are restored explicitly: a workspace saved on Dependencies
    // opens on Dependencies whichever view the reader was in when opening it.
    inspectorTab: workspace.planView ? "plan" : "dependencies",
    dslText: workspace.dsl,
    draftText: workspace.draftText ?? workspace.dsl,
    exampleIndex: EXAMPLES.findIndex((example) => example.dsl === workspace.dsl),
    focusNode: null,
    direction: workspace.direction,
    showEntangled: workspace.showEntangled ?? false,
    gridTile: workspace.gridTile,
    axisTiles: carriedAxisTiles(resolved, workspace.axisTiles ?? {}),
    snapToGrid: workspace.snapToGrid,
    axisMode: workspace.axisMode,
    nodeOffsets,
    placementOffsets,
    selection,
    hiddenBoxes,
    analysisGroup,
    pinnedBox,
    focusedBox: pinnedBox,
    compiling: false,
    ...recompute(resolved, selection),
  };
}
