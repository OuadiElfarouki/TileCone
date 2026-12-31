import { create } from "zustand";
import { NO_MARKS } from "../view/operation-marks";
import { EXAMPLES } from "../examples/index";
import { NodeOffset } from "../view/graph/node-layout";
import { ViewCfg } from "../view/tensor/tensor-view";
import { MAX_ELEM_PX } from "../view/tensor/tiling";
import { CanvasTool, idRecord, Theme } from "../view/workspace";
import { layoutActions } from "./actions/layout";
import { operationGroupActions } from "./actions/operation-groups";
import { planActions } from "./actions/plan";
import { selectionActions } from "./actions/selection";
import { viewActions } from "./actions/view";
import { workspaceActions } from "./actions/workspace";
import { NO_PLAN, NO_PLAN_LINKS } from "./plan";
import { DEFAULT_BUDGET } from "../core/plan/presets";
import { State } from "./types";

function initialTheme(): Theme {
  if (typeof window === "undefined") return "light";
  try {
    const saved = window.localStorage.getItem("tilecone.theme");
    if (saved === "light" || saved === "dark") return saved;
  } catch {
    // Storage is optional; the OS preference remains a complete fallback.
  }
  return window.matchMedia?.("(prefers-color-scheme: dark)").matches ? "dark" : "light";
}

/** A workspace preference, like the theme: remembered, never shared in a link.
 *  The generated layout is what a link should reproduce, plus whatever the
 *  author moved, and not which tool their own canvas was in. */
function initialCanvasTool(): CanvasTool {
  if (typeof window === "undefined") return "tiles";
  try {
    return window.localStorage.getItem("tilecone.canvasTool") === "arrange" ? "arrange" : "tiles";
  } catch {
    // Storage is optional; the Tiles default is the complete fallback.
    return "tiles";
  }
}

export const useStore = create<State>((set, get) => {
  return ({
  dslText: EXAMPLES[0].dsl,
  draftText: EXAMPLES[0].dsl,
  exampleIndex: 0,
  graph: null,
  resolved: null,
  baseLayout: null,
  arrangement: null,
  drawnFolds: [],
  operationGroups: [],
  workerGraphId: null,
  compiling: false,
    autosaveStatus: null,
    workspaceNotice: null,
  inProgramPage: false,
  loadError: null,
  diagnostics: [],
  diagnosticsSource: "",
  showEntangled: false,
  inspectorTab: "dependencies",
  replayPlayback: null,
  reuseLens: null,
  replayDepth: idRecord<number>(),
  replaySliceOnly: false,
  ...NO_PLAN,
  planLinks: NO_PLAN_LINKS,
  planBudget: DEFAULT_BUDGET,
  planRates: {},
  sweep: { status: "idle" },
  planEvaluation: { status: "idle" },
  replayJob: { status: "idle" },
  keptPlans: [],
  planTrail: null,
  lineageFocus: null,
  planStep: null,
  entangled: null,
  selection: null,
  workspaceHistory: [],
  direction: "both",
  theme: initialTheme(),
  backwardRes: null,
  byTensorRes: null,
  forwardRes: null,
  perBox: null,
  focusedBox: null,
  pinnedBox: null,
  editBox: null,
  hiddenBoxes: new Set<number>(),
  analysisGroup: null,
  dragging: false,
  preview: null,
  viewCfgs: idRecord<ViewCfg>(),
  graphPx: MAX_ELEM_PX,
  gridTile: null,
  axisTiles: idRecord<number>(),
  snapToGrid: true,
  // A new workspace opens on labels, because that is what the graph gained.
  // A shared link deliberately defaults the other way: see `share.ts`, where an
  // older payload keeps the numeric cards it was written against.
  axisMode: "symbolic",
  focusNode: null,
  selectedOp: null,
  selectedGroup: null,
  operationMarks: NO_MARKS,
  renamingGroup: null,
  groupPlacement: null,
  panelW: { left: 330, right: 300 },
  panelCollapsed: { left: false, right: false },
  nodeOffsets: idRecord<NodeOffset>(),
  placementOffsets: idRecord<NodeOffset>(),
  placementCarry: false,
  canvasTool: initialCanvasTool(),
    resizingTensor: null,
  ...workspaceActions(set, get),
  ...operationGroupActions(set, get),
  ...selectionActions(set, get),
  ...viewActions(set, get),
  ...planActions(set, get),
  ...layoutActions(set, get),
  });
});

/* The evaluation follows the plan: every change of plan - an edit, an undo, a
   restore, a new graph - is a change of `plan`, so this one subscription keeps
   `planEvaluation` idle or about the current tiling. Without a Worker the
   evaluation is synchronous and has landed when the edit returns. */
useStore.subscribe((state, previous) => {
  if (state.plan !== previous.plan) void state.evaluatePlan();
});

/** Four components derive the same boolean from the theme to mix tile hues. */
export const useDark = (): boolean => useStore((s) => s.theme === "dark");
