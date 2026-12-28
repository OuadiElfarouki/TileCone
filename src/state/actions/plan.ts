import { checkTile } from "../../core/plan/plan";
import { tileBox } from "../../core/plan/tile-family";
import { hasUnitStride, stepCoordinate } from "../../core/coordinates";
import { proposedPlanTile } from "../../view/tensor/seeds";
import { idRecord, operationForTensor } from "../../view/workspace";
import { recordWorkspace, sameLinks, sameNumbers, sameTask, sameTiles } from "../history";
import {
  activePlanTrail,
  AUTO_PLAN_TASKS,
  checkedPlanLinks,
  checkedSteps,
  derivePlan,
  divided,
  following,
  inspectTask,
  isBudget,
  isRates,
  MAX_KEPT_PLANS,
  NO_PLAN_LINKS,
  type PlanTiling,
  samePlanConfiguration,
  planTaskCount,
  presentRates,
  replayDepthOf,
  retiled,
  sameBudget,
  sameRates,
  tileContaining,
  untiled,
} from "../plan";
import { revealHidden } from "../selection-edit";
import { GetState, SetState, State } from "../types";
import { planReport } from "../../core/plan/interfaces";
import { familyReplay, type FamilyReplay } from "../../core/plan/replay";
import { sweepArtifact } from "../../worker/analysis-jobs";
import {
  analysisWorkerAvailable,
  cancelSweep,
  isAnalysisCancelled,
  planInWorker,
  replayInWorker,
  sweepInWorker,
} from "../analysis-worker-client";

/** Counts sweeps asked for, so a result arriving after a later request, a
 * cleared sweep or a new budget is recognised and dropped. */
let sweepEpoch = 0;
/** The same for plan evaluations. */
let evaluationEpoch = 0;
/** The same for replays. */
let replayEpoch = 0;
/** The last tiling evaluated on request. Coming back to it - an undo, a
 * restored kept plan - evaluates it again without a second request. */
let requestedTiling: { graph: unknown; tiles: Record<string, number[]> } | null = null;

/** The declared tiling and the inspected task. */
export const planActions = (set: SetState, get: GetState): Pick<
  State,
  "setPlanTile"
  | "setPlanFollow"
  | "createPlanTile"
  | "selectPlanTask"
  | "followPlanTask"
  | "backPlanTask"
  | "planTaskAt"
  | "setPlanTileAt"
  | "setPlanSteps"
  | "setPlanBudget"
  | "setPlanRates"
  | "evaluatePlan"
  | "computeReplay"
  | "cancelReplay"
  | "runSweep"
  | "clearSweep"
  | "installSweepRow"
  | "tilePlanTensor"
  | "movePlanTask"
  | "keepPlan"
  | "dropKeptPlan"
  | "restoreKeptPlan"
> => ({
  setPlanTile: (tensorId, tile) => {
    const state = get();
    const { resolved, planTiles, planLinks } = state;
    if (!resolved) return;
    if (tile) {
      // The panel validates before calling; an invalid tile changes nothing.
      if (checkTile(resolved, tensorId, tile)) return;
      // Confirming a follower's own tile is choosing it, which fixes it.
      if (planTiles[tensorId] && sameNumbers(planTiles[tensorId], tile) && typeof planLinks[tensorId] !== "string") return;
      installTiling(state, set, retiled(state, tensorId, tile));
    } else if (tensorId in planTiles) installTiling(state, set, untiled(state, tensorId));
  },

  setPlanFollow: (tensorId, consumer) => {
    const state = get();
    const { resolved, planLinks } = state;
    if (!resolved) return;
    if (consumer === null) {
      if (typeof planLinks[tensorId] !== "string") return;
      const links = idRecord(planLinks);
      delete links[tensorId];
      installTiling(state, set, { tiles: state.planTiles, links });
      return;
    }
    if (planLinks[tensorId] === consumer) return;
    const next = following(state, tensorId, consumer);
    if (next) installTiling(state, set, next);
  },

  createPlanTile: (tensorId, tile) => {
    const state = get();
    const { resolved, planTiles } = state;
    if (!resolved?.tensors[tensorId]?.producer || planTiles[tensorId] || checkTile(resolved, tensorId, tile)) return;
    installTiling(state, set, divided(state, tensorId, tile));
  },

  setPlanSteps: (tensorId, steps) => {
    const state = get();
    const { resolved, planSteps, planTask } = state;
    if (!resolved || !state.planTiles[tensorId]) return;
    // An unsupported declaration changes nothing. One that only spells out the
    // defaults is none, and clears what was declared: kept, it would take an
    // undo step and read as another plan.
    const own = steps ? checkedSteps(resolved, state.planTiles, tensorId, steps) : {};
    if (!own) return;
    const declared = idRecord(planSteps);
    delete declared[tensorId];
    Object.assign(declared, own);
    const next = derivePlan(resolved, state.planTiles, planTask, state, declared);
    if (next.planSteps === planSteps) return;
    set({ workspaceHistory: recordWorkspace(state), ...next });
  },

  setPlanBudget: (budget) => {
    const current = get().planBudget;
    if (!isBudget(budget) || sameBudget(budget, current)) return;
    // A sweep's rows are the plans within the budget it ran under.
    sweepEpoch++;
    cancelSweep();
    set({
      planBudget: {
        stepBytes: budget.stepBytes,
        ...(budget.accumulatorBytes === undefined ? {} : { accumulatorBytes: budget.accumulatorBytes }),
      },
      sweep: { status: "idle" },
    });
  },

  // The sweep does not use the rates, so its rows stand.
  setPlanRates: (rates) => {
    if (!isRates(rates) || sameRates(rates, get().planRates)) return;
    set({ planRates: presentRates(rates) });
  },

  evaluatePlan: async (requested = false) => {
    const { resolved, plan, planTiles, planEvaluation, workerGraphId } = get();
    const about =
      planEvaluation.status !== "idle" &&
      planEvaluation.graph === resolved &&
      sameTiles(planEvaluation.tiles, planTiles);
    // A failure is kept until it is asked again; a steps edit is not asking.
    if (about && (planEvaluation.status !== "failed" || !requested)) return;
    // The replay shares the query lane; asking for both would cancel each in turn.
    const replay = get().replayJob;
    if (requested && replay.status === "running" && replay.plan === plan) return;
    if (requested) requestedTiling = { graph: resolved, tiles: planTiles };
    else requested = requestedTiling?.graph === resolved && sameTiles(requestedTiling.tiles, planTiles);
    if (!resolved || !plan || (!requested && planTaskCount(plan) > AUTO_PLAN_TASKS)) {
      // An evaluation of an earlier tiling answers nothing now.
      evaluationEpoch++;
      if (planEvaluation.status !== "idle") set({ planEvaluation: { status: "idle" } });
      return;
    }
    const failed = (error: unknown) => ({
      planEvaluation: {
        status: "failed" as const,
        graph: resolved,
        tiles: planTiles,
        message: error instanceof Error ? error.message : String(error),
      },
    });
    const epoch = ++evaluationEpoch;
    if (!analysisWorkerAvailable()) {
      try {
        set({ planEvaluation: { status: "done", graph: resolved, tiles: planTiles, report: planReport(plan) } });
      } catch (error) {
        set(failed(error));
      }
      return;
    }
    set({ planEvaluation: { status: "running", graph: resolved, tiles: planTiles } });
    const stillAsked = () =>
      epoch === evaluationEpoch && get().resolved === resolved && sameTiles(get().planTiles, planTiles);
    try {
      // A report depends on the tiling alone, so the tiles are the request.
      const report = await planInWorker({ graphId: workerGraphId, graph: resolved, tiles: planTiles });
      if (stillAsked()) set({ planEvaluation: { status: "done", graph: resolved, tiles: planTiles, report } });
    } catch (error) {
      if (!stillAsked()) return;
      /* A cancellation is the query lane dropping this job for another, not an
         answer about it, and the question is unchanged - so ask again. This
         ends: the lane runs one query at a time and a build cancels a job once.
         The evaluation and the replay share the lane, and neither is asked for
         while the other runs (`computeReplay`, and the request check above);
         the evaluation a plan change starts makes a running replay stale. */
      if (isAnalysisCancelled(error)) {
        set({ planEvaluation: { status: "idle" } });
        await get().evaluatePlan(requested);
        return;
      }
      set(failed(error));
    }
  },

  computeReplay: () => {
    const state = get();
    const { plan, planTask: task } = state;
    if (state.inspectorTab !== "plan" || !plan || !task || state.planEvaluation.status === "running")
      return Promise.resolve(null);
    const { depth } = replayDepthOf(state);
    const epoch = ++replayEpoch;
    set({ replayJob: { status: "running", plan, task, depth } });
    // The Plan view still shows what was asked about. Leaving it, another task,
    // plan or depth, or `cancelReplay`, retires the question.
    const stillAsked = () => {
      const now = get();
      return epoch === replayEpoch && now.inspectorTab === "plan" && now.plan === plan &&
        sameTask(now.planTask, task) && replayDepthOf(now).depth === depth;
    };
    // An answer no longer asked for retires its job, unless a newer one holds it.
    const dropped = (): null => {
      if (epoch === replayEpoch) set({ replayJob: { status: "idle" } });
      return null;
    };
    const ask = (): Promise<FamilyReplay | null> =>
      (analysisWorkerAvailable()
        ? replayInWorker({
            graphId: get().workerGraphId,
            graph: plan.graph,
            tiles: Object.fromEntries([...plan.families].map(([id, family]) => [id, [...family.tile]])),
            task,
            depth,
          })
        : Promise.resolve().then(() => familyReplay(plan, task, { depth }))
      ).then(
        (replay) => {
          if (!stillAsked()) return dropped();
          set({ replayJob: { status: "idle" } });
          return replay;
        },
        (error: unknown) => {
          if (!stillAsked()) return dropped();
          // Asked again for the reason `evaluatePlan` asks again.
          if (isAnalysisCancelled(error)) return ask();
          set({
            replayJob: {
              status: "failed", plan, task, depth,
              message: error instanceof Error ? error.message : String(error),
            },
          });
          return null;
        }
      );
    return ask();
  },

  cancelReplay: () => {
    replayEpoch++;
    if (get().replayJob.status !== "idle") set({ replayJob: { status: "idle" } });
  },

  runSweep: async (scope) => {
    const { resolved, planTiles, planSteps, planBudget, workerGraphId } = get();
    if (!resolved) return;
    // The sweep chooses chunks; the order and accumulator dtype declared on the
    // current plan are kept, so a row differs from it only in what was searched.
    const declared = Object.fromEntries(
      Object.entries(planSteps).flatMap(([id, spec]) =>
        spec.order === undefined && spec.accumulator === undefined
          ? []
          : [[id, {
              ...(spec.order === undefined ? {} : { order: spec.order }),
              ...(spec.accumulator === undefined ? {} : { accumulator: spec.accumulator }),
            }]]
      )
    );
    const tiled = Object.keys(planTiles).sort();
    // The current scope searches one set of tiled tensors; core gives a
    // one-set sweep its larger work bound.
    const current = scope === "current" && tiled.length > 0;
    const options = {
      budget: planBudget,
      ...(Object.keys(declared).length ? { declared } : {}),
      ...(current ? { tiled: [tiled] } : {}),
    };
    const epoch = ++sweepEpoch;
    set({ sweep: { status: "running", scope } });
    // The graph and the budget the result answers for: a replacement of either
    // while the sweep ran makes it an answer to a question no longer asked.
    const stillAsked = () => epoch === sweepEpoch && get().resolved === resolved && get().planBudget === planBudget;
    try {
      const result = analysisWorkerAvailable()
        ? await sweepInWorker({ graphId: workerGraphId, graph: resolved, options })
        : sweepArtifact(resolved, options);
      if (stillAsked()) set({ sweep: { status: "done", scope, budget: planBudget, result } });
    } catch (error) {
      if (!stillAsked()) return;
      if (isAnalysisCancelled(error)) {
        set({ sweep: { status: "idle" } });
        return;
      }
      set({ sweep: { status: "failed", scope, message: error instanceof Error ? error.message : String(error) } });
    }
  },

  clearSweep: () => {
    sweepEpoch++;
    cancelSweep();
    if (get().sweep.status !== "idle") set({ sweep: { status: "idle" } });
  },

  installSweepRow: (index) => {
    const state = get();
    const { resolved, sweep } = state;
    const row = sweep.status === "done" ? sweep.result.rows[index] : undefined;
    if (!resolved || !row) return;
    const next = derivePlan(resolved, idRecord(row.tiles), state.planTask, state, idRecord(row.steps));
    if (next.planTiles === state.planTiles && next.planSteps === state.planSteps) return;
    // A row is a tiling, not a record of who chose it: the links that still
    // describe its tiles stay, and the other tiles are fixed.
    set({
      workspaceHistory: recordWorkspace(state),
      ...next,
      planLinks: checkedPlanLinks(resolved, next.planTiles, state.planLinks),
      inspectorTab: "plan",
    });
  },

  selectPlanTask: (task) => {
    const state = get();
    if (!state.resolved) return;
    const next = derivePlan(state.resolved, state.planTiles, task, state);
    if (task && !next.planTask) return; // not a task of this plan
    if (sameTask(state.planTask, next.planTask)) {
      const selectedOp = next.planTask
        ? operationForTensor(state.resolved, next.planTask.tensorId)
        : state.selectedOp;
      if (selectedOp !== state.selectedOp) set({ selectedOp });
      return;
    }
    set({
      workspaceHistory: recordWorkspace(state),
      selectedOp: next.planTask ? operationForTensor(state.resolved, next.planTask.tensorId) : state.selectedOp,
      ...(next.planTask ? { selectedGroup: null } : {}),
      ...next,
    });
  },

  followPlanTask: (task) => {
    const state = get();
    const from = state.planTask;
    if (!from || sameTask(from, task)) return;
    const trail = activePlanTrail(state);
    get().selectPlanTask(task);
    // Only once the step has landed: a task the plan does not have is refused.
    // `to` is the installed object, which `activePlanTrail` compares by identity.
    const landed = get().planTask;
    if (landed && sameTask(landed, task))
      set({ planTrail: { from: [...(trail?.from ?? []), from], to: landed } });
  },

  backPlanTask: (index) => {
    const trail = activePlanTrail(get());
    const target = trail?.from[index];
    if (!trail || !target) return;
    get().selectPlanTask(target);
    const landed = get().planTask;
    if (landed && sameTask(landed, target))
      set({ planTrail: index > 0 ? { from: trail.from.slice(0, index), to: landed } : null });
  },

  planTaskAt: (tensorId, element) => {
    const state = get();
    const resolved = state.resolved;
    if (!resolved?.tensors[tensorId]?.producer) return;
    const tile =
      state.planTiles[tensorId] ??
      proposedPlanTile(resolved, state.plan, tensorId, state, state.viewCfgs);
    inspectTask(state, set, tensorId, tile, element);
  },

  setPlanTileAt: (tensorId, tile, element) => {
    const state = get();
    const resolved = state.resolved;
    if (!resolved?.tensors[tensorId]?.producer) return;
    inspectTask(state, set, tensorId, tile, element);
  },

  tilePlanTensor: (tensorId) => {
    const state = get();
    const resolved = state.resolved;
    if (!resolved?.tensors[tensorId]?.producer || state.planTiles[tensorId]) return;
    get().createPlanTile(
      tensorId,
      proposedPlanTile(resolved, state.plan, tensorId, state, state.viewCfgs)
    );
  },

  movePlanTask: (axis, delta, record = true) => {
    const state = get();
    const { plan, planTask, resolved } = state;
    if (!plan || !planTask || !resolved) return;
    const family = plan.families.get(planTask.tensorId)!;
    if (!Number.isSafeInteger(axis) || axis < 0 || axis >= family.grid.length || !Number.isSafeInteger(delta)) return;
    const coord = stepCoordinate(planTask.coord, family.grid, axis, delta, hasUnitStride(family.shape, axis));
    if (sameNumbers(coord, planTask.coord)) return;
    set({
      workspaceHistory: record
        ? recordWorkspace(state)
        : state.workspaceHistory,
      ...derivePlan(resolved, state.planTiles, { tensorId: planTask.tensorId, coord }, state),
    });
    revealHidden(get, planTask.tensorId, tileBox(family, coord));
  },

  /* `report` is the evaluation of the current tiling (`planEvaluation`). It is
     an argument so a caller can keep a report it measured itself. */
  keepPlan: ({ total, unwritten }) => {
    const { plan, planTiles, planSteps, planLinks, keptPlans } = get();
    if (!plan || !total || keptPlans.length >= MAX_KEPT_PLANS) return;
    if (keptPlans.some((kept) => samePlanConfiguration(kept.tiles, kept.steps, planTiles, planSteps))) return;
    const id = (keptPlans[keptPlans.length - 1]?.id ?? 0) + 1;
    const links = Object.keys(planLinks).length ? { links: planLinks } : {};
    set({ keptPlans: [...keptPlans, { id, tiles: planTiles, steps: planSteps, ...links, total, unwritten }] });
  },

  dropKeptPlan: (id) => {
    const { keptPlans } = get();
    if (keptPlans.some((kept) => kept.id === id))
      set({ keptPlans: keptPlans.filter((kept) => kept.id !== id) });
  },

  restoreKeptPlan: (id) => {
    const state = get();
    const { resolved, planTask, planTiles } = state;
    const kept = state.keptPlans.find((k) => k.id === id);
    if (!resolved || !kept) return;
    const links = kept.links ?? NO_PLAN_LINKS;
    if (samePlanConfiguration(kept.tiles, kept.steps, planTiles, state.planSteps)) {
      // Ownership affects future edits only. Preserve the task, trail and analysis.
      if (!sameLinks(links, state.planLinks))
        set({ workspaceHistory: recordWorkspace(state), planLinks: links });
      return;
    }
    // The inspected task moves to the kept tiling's tile holding its first
    // element, and is dropped when the kept plan does not tile its tensor.
    const tile = planTask ? kept.tiles[planTask.tensorId] : undefined;
    const task =
      planTask && tile
        ? {
            tensorId: planTask.tensorId,
            coord: tileContaining(
              tile,
              planTask.coord.map((c, axis) => c * planTiles[planTask.tensorId][axis])
            ),
          }
        : null;
    const next = derivePlan(resolved, kept.tiles, task, state, kept.steps ?? {});
    set({
      workspaceHistory: recordWorkspace(state),
      ...next,
      planLinks: checkedPlanLinks(resolved, next.planTiles, links),
    });
  },
});

/**
 * Install a tiling and its links as one undo step. A task on a retiled tensor
 * moves to the new tile holding its first element, whether the tensor was
 * retiled by the edit or followed one that was; a task on a tensor no longer
 * tiled is dropped.
 */
function installTiling(state: State, set: SetState, { tiles, links }: PlanTiling): void {
  const resolved = state.resolved!;
  const { planTask, planTiles } = state;
  const previous = planTask ? planTiles[planTask.tensorId] : undefined;
  const settled = planTask ? tiles[planTask.tensorId] : undefined;
  const task =
    planTask && previous
      ? !settled ? null
        : sameNumbers(settled, previous) ? planTask
        : {
            tensorId: planTask.tensorId,
            coord: tileContaining(settled, planTask.coord.map((c, axis) => c * previous[axis])),
          }
      : planTask;
  const next = derivePlan(resolved, tiles, task, state);
  set({
    workspaceHistory: recordWorkspace(state),
    ...next,
    planLinks: checkedPlanLinks(resolved, next.planTiles, links),
  });
}
