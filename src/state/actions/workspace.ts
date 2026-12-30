import { expandNodeWithAttrs } from "../../core/expand";
import { marksWithout } from "../../view/operation-marks";
import { Graph, ResolvedGraph } from "../../core/graph";
import { planRestoreArtifact } from "../../worker/analysis-jobs";
import { CompilationError, compileDSL, tryCompileDSL, type CompilerDiagnostic } from "../../parse/compiler";
import { toDSL } from "../../parse/dsl";
import { EXAMPLES } from "../../examples/index";
import { carriedAxisTiles } from "../../view/tensor/axis-grid";
import { BaseGraphLayout } from "../../view/graph/graph-scene";
import { InspectorTab } from "../../view/workspace";
import { selectedGroupGone } from "../../view/operation-groups";
import { recompute } from "../analysis";
import { adoptCompiledGraph, analysisWorkerAvailable, compileInWorker, restoreInWorker } from "../analysis-worker-client";
import { compile } from "../compile-epoch";
import { planEditOf, samePlanEdit, withCardScales, workspaceSnapshot, WorkspaceSnapshot } from "../history";
import {
  carriedOperationGroups,
  experimentWorkspace,
  installedDSLState,
  loadResolvedGraph,
  restoredWorkspaceState,
  validWorkspaceFields,
} from "../load";
import { derivePlan, validateKeptTilings } from "../plan";
import { carryHidden, revealActiveTile } from "../selection-edit";
import { GetState, RestoreOutcome, SetState, State, WorkspaceRestore } from "../types";
import { sameSavedWorkspace } from "../workspace-document";
import { sameParameterizedSource } from "../../view/params";

const firstError = ([first]: CompilerDiagnostic[]): string =>
  `line ${first.span.start.line}: ${first.message}`;

const failed = (error: unknown): RestoreOutcome => ({
  status: "failed",
  reason: error instanceof Error ? error.message : String(error),
  diagnostics: error instanceof CompilationError ? error.diagnostics : [],
});

const INVALID_SETTINGS = "its view settings are not valid";

/** Restore without a Worker, as one transaction on this thread. */
function restoreOnThread(set: SetState, workspace: WorkspaceRestore): RestoreOutcome {
  compile.epoch++;
  try {
    if (!validWorkspaceFields(workspace)) return failed(INVALID_SETTINGS);
    const program = compileDSL(workspace.dsl);
    const resolved = program.resolved;
    validateKeptTilings(workspace.keptTilings ?? [], workspace.keptSteps);
    const restored = planRestoreArtifact(resolved, {
      tiles: workspace.planTiles ?? {}, task: workspace.planTask ?? null,
      kept: workspace.keptTilings ?? [],
      ...(workspace.planSteps ? { steps: workspace.planSteps } : {}),
      ...(workspace.keptSteps ? { keptSteps: workspace.keptSteps } : {}),
    });
    set({
      ...restoredWorkspaceState(workspace, program.graph, resolved, undefined, restored),
      diagnostics: program.warnings,
      diagnosticsSource: workspace.dsl,
    });
    return { status: "restored" };
  } catch (error) {
    return failed(error);
  }
}

/** Loading sources and examples, restoring shared links, undo, and composite expansion. */
export const workspaceActions = (set: SetState, get: GetState): Pick<
  State,
  "loadExample"
  | "loadExampleAsync"
  | "stageExample"
  | "setDraftText"
  | "applyDSL"
  | "applyDSLAsync"
  | "restoreWorkspace"
  | "restoreWorkspaceAsync"
  | "undoWorkspace"
  | "expandNodeInPlace"
> => ({
  loadExample: (i) => get().applyDSL(EXAMPLES[i].dsl),

  loadExampleAsync: (i) => get().applyDSLAsync(EXAMPLES[i].dsl),

  stageExample: (i) => {
    if (get().compiling) compile.epoch++;
    set({
      draftText: EXAMPLES[i].dsl,
      compiling: false,
      loadError: null,
      diagnostics: [],
    });
  },

  setDraftText: (text) => {
    // A response for the previous draft must never overwrite text entered
    // while that response was in flight.
    if (get().compiling) compile.epoch++;
    set({ draftText: text, compiling: false });
  },

  applyDSL: (text) => {
    const experiment = experimentWorkspace(text, get());
    if (experiment) {
      get().restoreWorkspace(experiment);
      return;
    }
    compile.epoch++;
    // `tryCompileDSL` rather than the throwing form: a thrown CompilationError
    // flattens to its first diagnostic's message, and the editor wants all of
    // them. Everything the compiler found in one pass reaches the panel.
    const result = tryCompileDSL(text);
    if (!result.ok) {
      set({
        draftText: text,
        compiling: false,
        diagnostics: result.diagnostics,
        diagnosticsSource: text,
        loadError: firstError(result.diagnostics),
      });
      return;
    }
    try {
      const program = result.program;
      set(installedDSLState(text, program.graph, program.resolved, undefined, get(), program.warnings));
    } catch (e) {
      // Compilation succeeded; anything failing here is a workspace-build
      // problem with no source span to attach it to.
      set({ draftText: text, compiling: false, loadError: (e as Error).message, diagnostics: [] });
    }
  },

  applyDSLAsync: async (text) => {
    if (!analysisWorkerAvailable()) {
      get().applyDSL(text);
      return get().dslText === text && get().loadError === null;
    }
    const experiment = experimentWorkspace(text, get());
    if (experiment) {
      set({ draftText: text, loadError: null, diagnostics: [] });
      const outcome = await get().restoreWorkspaceAsync(experiment);
      if (outcome.status === "failed") set({ loadError: outcome.reason });
      return outcome.status === "restored";
    }
    const epoch = ++compile.epoch;
    set({ compiling: true, draftText: text, loadError: null, diagnostics: [] });
    try {
      // A size edit keeps the arrangement, so it is laid out the same way again.
      const { dslText, arrangement } = get();
      const resized = dslText !== text && sameParameterizedSource(dslText, text);
      const result = await compileInWorker(text, resized ? arrangement ?? undefined : undefined);
      if (epoch !== compile.epoch) return false;
      if (!result.ok) {
        set({
          compiling: false,
          diagnostics: result.diagnostics,
          diagnosticsSource: text,
          loadError: firstError(result.diagnostics),
        });
        return false;
      }
      const installed = installedDSLState(text, result.artifact.graph, result.artifact.resolved, {
        graphId: result.graphId,
        layout: result.artifact.layout,
        graphPx: result.artifact.graphPx,
      }, get(), result.artifact.warnings);
      adoptCompiledGraph(result.graphId, result.artifact.resolved);
      set(installed);
      return true;
    } catch (error) {
      if (epoch !== compile.epoch) return false;
      set({
        compiling: false,
        loadError: error instanceof Error ? error.message : String(error),
        diagnostics: [],
      });
      return false;
    }
  },

  restoreWorkspace: (workspace) => restoreOnThread(set, workspace).status === "restored",

  restoreWorkspaceAsync: async (workspace) => {
    if (!analysisWorkerAvailable()) return restoreOnThread(set, workspace);
    if (!validWorkspaceFields(workspace)) return failed(INVALID_SETTINGS);
    const epoch = ++compile.epoch;
    const before = get();
    /** Whether the workspace moved on while the Worker was busy. */
    const superseded = () => epoch !== compile.epoch || !sameSavedWorkspace(before, get());
    set({ compiling: true });
    try {
      validateKeptTilings(workspace.keptTilings ?? [], workspace.keptSteps);
      const result = await restoreInWorker(workspace.dsl, {
        tiles: workspace.planTiles ?? {}, task: workspace.planTask ?? null,
        kept: workspace.keptTilings ?? [],
        ...(workspace.planSteps ? { steps: workspace.planSteps } : {}),
        ...(workspace.keptSteps ? { keptSteps: workspace.keptSteps } : {}),
      }, workspace.arrangement);
      if (superseded()) {
        if (epoch === compile.epoch) set({ compiling: false });
        return { status: "cancelled" };
      }
      if (!result.ok) {
        set({ compiling: false });
        return { status: "failed", reason: firstError(result.diagnostics), diagnostics: result.diagnostics };
      }
      const restored = restoredWorkspaceState(workspace, result.artifact.graph, result.artifact.resolved, {
        graphId: result.graphId,
        layout: result.artifact.layout,
        graphPx: result.artifact.graphPx,
      }, result.restoredPlan);
      adoptCompiledGraph(result.graphId, result.artifact.resolved);
      set({ ...restored, diagnostics: result.artifact.warnings, diagnosticsSource: workspace.dsl });
      return { status: "restored" };
    } catch (error) {
      const cancelled = superseded();
      if (epoch === compile.epoch) set({ compiling: false });
      return cancelled ? { status: "cancelled" } : failed(error);
    }
  },

  undoWorkspace: () => {
    const { workspaceHistory, resolved, selection, perBox, entangled, hiddenBoxes, operationGroups } = get();
    if (!workspaceHistory.length) return;
    const prev = workspaceHistory[workspaceHistory.length - 1];
    // Only a step that restores tiles or the plan moves the slices to show
    // them; undoing a node move leaves a slice the reader scrubbed where it is.
    const geometryChanged = prev.selection !== selection || !samePlanEdit(planEditOf(get()), prev.plan);
    if (prev.source) {
      // The complete pre-expansion graph is part of this one special history
      // entry. Restoring it directly avoids recompiling and relaying out a
      // potentially large graph on the UI thread during Undo.
      compile.epoch++;
      const source = prev.source;
      const loaded = loadResolvedGraph(
        source.graph,
        source.resolved,
        source.baseLayout
          ? { graphId: source.workerGraphId, layout: source.baseLayout, graphPx: source.graphPx }
          : undefined
      );
      // The graph goes back to the Worker lanes with its own id, as at an
      // install: jobs on the expanded graph end, and later ones can name it.
      if (loaded.workerGraphId != null) adoptCompiledGraph(loaded.workerGraphId, source.resolved);
      set({
        ...loaded,
        viewCfgs: withCardScales(loaded.viewCfgs, prev.cardScales),
        axisTiles: carriedAxisTiles(source.resolved, get().axisTiles),
        dslText: source.dslText,
        draftText: source.draftText,
        diagnostics: source.diagnostics,
        diagnosticsSource: source.diagnosticsSource,
        loadError: source.loadError,
        exampleIndex: source.exampleIndex,
        nodeOffsets: prev.nodeOffsets, placementOffsets: prev.placementOffsets,
        arrangement: prev.arrangement,
        operationGroups: prev.operationGroups,
        selection: prev.selection,
        workspaceHistory: workspaceHistory.slice(0, -1),
        focusNode: null,
        compiling: false,
        ...recompute(source.resolved, prev.selection),
        ...derivePlan(source.resolved, prev.plan.tiles, prev.plan.task, get(), prev.plan.steps),
        planLinks: prev.plan.links,
      });
      return;
    }
    // A group edit changes the list and the groups drawn collapsed, nothing else.
    // Undoing it must leave the active probe and the plan alone, including their
    // transient focus.
    if (prev.operationGroups !== operationGroups) {
      // Groups that come back folded hide their members, so their marks go, as
      // folding them would; a group renamed in place that undo removes stops editing.
      const foldedNow = new Set(operationGroups.filter((group) => group.collapsed).map((group) => group.nodeIds.join()));
      const hidden = prev.operationGroups
        .filter((group) => group.collapsed && !foldedNow.has(group.nodeIds.join())).flatMap((group) => group.nodeIds);
      const renaming = get().renamingGroup;
      set({
        operationGroups: prev.operationGroups, workspaceHistory: workspaceHistory.slice(0, -1),
        /* A group edit places the group in place, which moves nodes without an
           undo step of its own; undo gives back the positions from before the
           edit with the groups, so the earlier picture returns exactly. */
        nodeOffsets: prev.nodeOffsets, placementOffsets: prev.placementOffsets, groupPlacement: null,
        ...(selectedGroupGone(get().selectedGroup, prev.operationGroups) ? { selectedGroup: null } : {}),
        operationMarks: marksWithout(get().operationMarks, hidden),
        ...(renaming && selectedGroupGone(renaming.key, prev.operationGroups) ? { renamingGroup: null } : {}),
      });
      return;
    }
    set({
      selection: prev.selection,
      nodeOffsets: prev.nodeOffsets, placementOffsets: prev.placementOffsets,
      arrangement: prev.arrangement,
      viewCfgs: withCardScales(get().viewCfgs, prev.cardScales),
      workspaceHistory: workspaceHistory.slice(0, -1),
      focusedBox: null,
      pinnedBox: null,
      editBox: null,
      hiddenBoxes: carryHidden(hiddenBoxes, selection?.parts, prev.selection?.parts),
      // The restored selection may not contain the group at all, and undo is
      // not the place to guess which of its tensors the reader meant.
      analysisGroup: null,
      preview: null,
      ...recompute(resolved, prev.selection, { selection, perBox, entangled }),
      ...derivePlan(resolved, prev.plan.tiles, prev.plan.task, get(), prev.plan.steps),
      planLinks: prev.plan.links,
      /* One history holds tile edits and plan edits alike, so a step back can
         restore something the visible panel does not show. Undo then looks as
         if it did nothing and the change is found later by accident, so the
         view the restored edit belongs to is brought forward with it. */
      ...(samePlanEdit(planEditOf(get()), prev.plan)
        ? {}
        : { inspectorTab: "plan" as InspectorTab }),
    });
    if (geometryChanged) revealActiveTile(get);
  },

  expandNodeInPlace: (nodeId) => {
    const state = get();
    const { graph, resolved } = state;
    if (!graph || !resolved) return;
    try {
      const expanded = expandNodeWithAttrs(graph, nodeId);
      // Source and graph remain one transaction: rerunning or sharing the text
      // must restore the same primitive graph currently shown in the workspace.
      const source = toDSL(expanded.graph, expanded.canonicalAttrs);
      // `loadResolvedGraph` clears the history, and rightly: its entries name
      // tensors and coordinates in the graph being replaced. The one entry that
      // survives is the one it cannot invalidate, because it is what to go back
      // *to* — recorded after the clear, for that reason.
      const restore: WorkspaceSnapshot = {
        ...workspaceSnapshot(state),
        source: {
          dslText: state.dslText,
          draftText: state.draftText,
          diagnostics: state.diagnostics,
          diagnosticsSource: state.diagnosticsSource,
          loadError: state.loadError,
          graph,
          resolved,
          baseLayout: state.baseLayout,
          workerGraphId: state.workerGraphId,
          graphPx: state.graphPx,
          exampleIndex: state.exampleIndex,
        },
      };
      const install = (
        nextGraph: Graph,
        nextResolved: ResolvedGraph,
        worker?: { graphId: number; layout: BaseGraphLayout; graphPx: number },
        warnings: CompilerDiagnostic[] = [],
        adopt?: () => void
      ) => {
        // The other operations keep their IDs, so groups without the expanded
        // operation stay; one that held it no longer fits and is removed.
        const groups = carriedOperationGroups(nextResolved, state.operationGroups);
        const next = {
          ...loadResolvedGraph(nextGraph, nextResolved, worker),
          operationGroups: groups.operationGroups,
          ...(groups.notice ? { workspaceNotice: groups.notice } : {}),
          // Expanding an operation leaves the sizes as they were.
          axisTiles: carriedAxisTiles(nextResolved, get().axisTiles),
          diagnostics: warnings,
          diagnosticsSource: source,
          dslText: source,
          draftText: source,
          exampleIndex: -1,
          focusNode: null,
          compiling: false,
          workspaceHistory: [restore],
        };
        // As at the other installs: adopt the build only once its state is made.
        adopt?.();
        set(next);
      };

      if (!analysisWorkerAvailable()) {
        compile.epoch++;
        const program = compileDSL(source);
        install(program.graph, program.resolved, undefined, program.warnings);
        return;
      }

      const epoch = ++compile.epoch;
      set({ compiling: true, loadError: null, diagnostics: [] });
      void compileInWorker(source).then((result) => {
        if (epoch !== compile.epoch) return;
        if (!result.ok) {
          set({
            compiling: false,
            diagnostics: result.diagnostics,
            diagnosticsSource: source,
            loadError: result.diagnostics[0]?.message ?? "expanded graph did not compile",
          });
          return;
        }
        install(result.artifact.graph, result.artifact.resolved, {
          graphId: result.graphId,
          layout: result.artifact.layout,
          graphPx: result.artifact.graphPx,
        }, result.artifact.warnings, () => adoptCompiledGraph(result.graphId, result.artifact.resolved));
      }).catch((error) => {
        if (epoch === compile.epoch) set({
          compiling: false,
          loadError: error instanceof Error ? error.message : String(error),
          diagnostics: [],
        });
      });
    } catch (e) {
      set({ compiling: false, loadError: (e as Error).message });
    }
  },
});
