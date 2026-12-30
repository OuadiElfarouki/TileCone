import { remapped, unfoldRefusal, ViewCfg, viewCfgFits } from "../../view/tensor/tensor-view";
import { Direction, idRecord, layoutMovable, viewAnchorIndex } from "../../view/workspace";
import { revealHidden } from "../selection-edit";
import { GetState, SetState, State } from "../types";
import { cardCanResize } from "../../view/tensor/card-size";
import { followedSliders } from "../../view/tensor/replay-slice";
import { stepOf, taskSteps } from "../../core/plan/steps";
import { canonicalize, unionOf, type Region } from "../../core/region";

/** View settings: directions, theme, per-tensor views, detail, snapping, the
 *  canvas tool, the inspector view, playback. */
export const viewActions = (set: SetState, get: GetState): Pick<
  State,
  "setDragging"
  | "toggleEntangled"
  | "setDirection"
  | "toggleDirection"
  | "setTheme"
  | "setCanvasTool"
  | "arrangeNodes"
  | "setViewCfg"
  | "setViewAxes"
  | "setSnapToGrid"
  | "setAxisMode"
  | "setInspectorTab"
  | "setReplayPlayback"
  | "setReuseLens"
  | "setLineageFocus"
  | "setPlanStep"
  | "setReplayDepth"
  | "setReplaySliceOnly"
  | "updateReplayPlayback"
  | "setGridTile"
  | "setAxisTile"
  | "clearAxisTiles"
  | "setFocusNode"
  | "setSelectedOp"
  | "setSelectedGroup"
> => ({
  setDragging: (v) => set({ dragging: v }),

  toggleEntangled: () => set({ showEntangled: !get().showEntangled }),

  // Direction is a view setting. It changes what is drawn and which section the
  // inspector shows, never what was analysed, so no repropagation follows.
  setDirection: (d) => set({ direction: d }),

  toggleDirection: (axis) => {
    const { direction } = get();
    const backward = direction === "backward" || direction === "both";
    const forward = direction === "forward" || direction === "both";
    const nextBackward = axis === "backward" ? !backward : backward;
    const nextForward = axis === "forward" ? !forward : forward;
    const next: Direction = nextBackward
      ? nextForward ? "both" : "backward"
      : nextForward ? "forward" : "none";
    set({ direction: next });
  },

  setTheme: (theme) => set({ theme }),

  setCanvasTool: (tool) => set({ canvasTool: tool, ...(tool === "tiles" ? { resizingTensor: null } : {}) }),

  // The Plan view has only Tiles, and the tool remembered for Dependencies is not its to change.
  arrangeNodes: () => {
    const state = get();
    if (layoutMovable(state.inspectorTab) && state.canvasTool !== "arrange") set({ canvasTool: "arrange" });
  },

  setViewCfg: (tensorId, cfg) => {
    const state = get();
    const shape = state.resolved?.tensors[tensorId]?.resolved;
    const next = { ...state.viewCfgs[tensorId], ...cfg };
    if (!shape || !viewCfgFits(shape, next)) return;
    const stored: ViewCfg = { ...next, sliders: next.sliders.slice() };
    if (next.tile) stored.tile = next.tile.slice();
    else delete stored.tile;
    if (!next.unfold) delete stored.unfold;
    if (next.scale === undefined) delete stored.scale;
    if (next.axes && remapped(shape, next)) stored.axes = [next.axes[0], next.axes[1]];
    else delete stored.axes;
    // Choosing a slice on a card a replay is turning takes the card over: the
    // walk stops there, as it does for the transport's own slider, and the
    // card shows the chosen slice until the replay moves on.
    const playback = state.replayPlayback;
    const takeover = playback && cfg.sliders &&
      followedSliders(state, tensorId, shape, state.viewCfgs[tensorId]) !== null
      ? { replayPlayback: { ...playback, paused: true, released: [...(playback.released ?? []), tensorId] } }
      : {};
    set({
      ...takeover,
      viewCfgs: idRecord({ ...state.viewCfgs, [tensorId]: stored }),
      preview: null,
      ...(state.resizingTensor === tensorId && !cardCanResize(shape, stored, state.graphPx) ? { resizingTensor: null } : {}),
    });
  },

  setViewAxes: (tensorId, axes) => {
    const state = get();
    const shape = state.resolved?.tensors[tensorId]?.resolved;
    if (!shape) return;
    const cfg = state.viewCfgs[tensorId];
    // The default pair is stored as absent, so "is this card remapped" has one
    // answer however the pair was reached.
    const chosen = axes && remapped(shape, { axes }) ? axes : undefined;
    const next: ViewCfg = { ...cfg, sliders: cfg.sliders.slice() };
    if (chosen) next.axes = [chosen[0], chosen[1]];
    else delete next.axes;
    // A pair that leaves too many hidden indices to unfold slices them instead.
    if (next.unfold && unfoldRefusal(shape, next)) delete next.unfold;
    if (!viewCfgFits(shape, next)) return;
    set({ viewCfgs: idRecord({ ...state.viewCfgs, [tensorId]: next }), preview: null,
      ...(state.resizingTensor === tensorId && !cardCanResize(shape, next, state.graphPx) ? { resizingTensor: null } : {}) });
    const parts = state.selection?.parts ?? [];
    const anchor = viewAnchorIndex(parts, tensorId, state.focusedBox);
    if (anchor !== null) revealHidden(get, tensorId, parts[anchor].box);
  },

  setSnapToGrid: (v) => set({ snapToGrid: v }),

  setAxisMode: (v) => set({ axisMode: v }),

  // The lens draws a row of the view it was opened in, so leaving the view
  // takes it down rather than leaving a card shaded by a list not on screen.
  setInspectorTab: (tab) => set((state) => ({
    inspectorTab: tab,
    resizingTensor: null,
    ...(state.reuseLens && state.reuseLens.view !== tab ? { reuseLens: null } : {}),
  })),

  setReplayPlayback: (replayPlayback) => set({ replayPlayback }),

  setReuseLens: (reuseLens) => set({ reuseLens }),

  setLineageFocus: (lineageFocus) => set({ lineageFocus }),

  setPlanStep: (index) => {
    const { plan, planTask, planStep } = get();
    if (index === null || !plan || !planTask) {
      if (planStep) set({ planStep: null });
      return;
    }
    if (planStep && planStep.plan === plan && planStep.task === planTask && planStep.index === index) return;
    const steps = taskSteps(plan, planTask);
    if (!("staging" in steps) || !Number.isInteger(index) || index < 0 || index >= steps.staging.steps) return;
    const step = stepOf(plan, steps, index);
    // One region per tensor: what the step reads there, or needs of it.
    const parts = new Map<string, Region[]>();
    for (const { tensorId, region } of [...step.reads, ...step.needs])
      parts.set(tensorId, [...(parts.get(tensorId) ?? []), region]);
    const reach = new Map([...parts].map(([tensorId, regions]) => [tensorId, canonicalize(unionOf(regions))]));
    set({ planStep: { plan, task: planTask, index, reach } });
  },

  setReplayDepth: (tensorId, depth) =>
    set((state) => ({
      replayDepth: idRecord({ ...state.replayDepth, [tensorId]: Math.max(1, Math.floor(depth)) }),
    })),

  setReplaySliceOnly: (on) => set((state) => {
    const id = state.replayPlayback?.replay.task.tensorId;
    const cfg = id === undefined ? undefined : state.viewCfgs[id];
    const shape = id === undefined ? undefined : state.resolved?.tensors[id]?.resolved;
    const shown = on && id !== undefined && shape ? followedSliders(state, id, shape, cfg) : null;
    return {
      replaySliceOnly: on,
      ...(shown ? { viewCfgs: idRecord({ ...state.viewCfgs, [id!]: { ...cfg!, sliders: shown } }) } : {}),
    };
  }),

  updateReplayPlayback: (patch) => set((state) => ({
    replayPlayback: state.replayPlayback
      ? {
          ...state.replayPlayback,
          // Cards the reader took over follow again once the replay moves.
          ...(patch.visited !== undefined && patch.visited !== state.replayPlayback.visited
            ? { released: undefined }
            : {}),
          ...patch,
        }
      : null,
  })),

  setGridTile: (v) => set({ gridTile: v }),

  setAxisTile: (size, tile) => set((state) => {
    if (tile !== null && (!Number.isSafeInteger(tile) || tile < 1)) return state;
    const axisTiles = idRecord(state.axisTiles);
    if (tile === null) delete axisTiles[size];
    else axisTiles[size] = tile;
    return { axisTiles };
  }),

  clearAxisTiles: () => set({ axisTiles: idRecord<number>() }),

  setFocusNode: (node) => set({ focusNode: node }),

  // An operation and a group are never selected together.
  setSelectedOp: (nodeId) => set(nodeId ? { selectedOp: nodeId, selectedGroup: null } : { selectedOp: null }),
  setSelectedGroup: (key) => set(key ? { selectedGroup: key, selectedOp: null } : { selectedGroup: null }),
});
