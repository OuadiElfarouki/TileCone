import { StoreApi } from "zustand";
import type { OperationMarks } from "../view/operation-marks";
import { Entanglement } from "../core/entangle";
import { Graph, ResolvedGraph } from "../core/graph";
import { PlanReport, PlanTotal, TaskSupply } from "../core/plan/interfaces";
import { StepSpec, TaskRef, TilePlan } from "../core/plan/plan";
import type { FamilyReplay } from "../core/plan/replay";
import type { Budget, Sweep } from "../core/plan/sweep";
import { PropResult } from "../core/propagate";
import { Box, Region } from "../core/region";
import { CompilerDiagnostic } from "../parse/compiler";
import { BaseGraphLayout, Arrangement } from "../view/graph/graph-scene";
import { NodeOffset, NodeOffsets } from "../view/graph/node-layout";
import type { ModulePart, OperationGroup } from "../view/operation-groups";
import { AxisMode } from "../view/tensor/shape-label";
import { ViewCfg } from "../view/tensor/tensor-view";
import type { GridTile } from "../view/tensor/tiling";
import type { ReuseLens } from "../view/reuse-lens";
import {
  BoxProp,
  CanvasTool,
  ConeDirection,
  Direction,
  ReplayPlayback,
  InspectorTab,
  PanelSide,
  type Selection,
  SelPart,
  Theme,
} from "../view/workspace";
import { WorkspaceSnapshot } from "./history";
import type { PlanLinks, StatedRates } from "./plan";

/** See `State.focusNode`. */
export type FocusRequest =
  | { kind: "tensor"; id: string }
  | { kind: "op"; id: string; frame?: "operands" }
  /** A group by its key, its first member: its node when collapsed, its members and
   * their drawn operands when expanded. */
  | { kind: "group"; id: string };

export type SweepScope = "current" | "all";
export type SweepState =
  | { status: "idle" }
  | { status: "running"; scope: SweepScope }
  | { status: "done"; scope: SweepScope; budget: Budget; result: Sweep }
  | { status: "failed"; scope: SweepScope; message: string };

/**
 * The evaluation of the current tiling: `planReport` of the plan, run in the
 * query Worker where there is one. It names the graph and tiling it answers
 * for. The store starts it whenever the plan changes and has at most
 * `AUTO_PLAN_TASKS` tasks, and on request otherwise, so it is idle or about the
 * current tiling. Step declarations do not change a report, so a steps edit
 * keeps it.
 */
export type PlanEvaluation =
  | { status: "idle" }
  | { status: "running"; graph: ResolvedGraph; tiles: Record<string, number[]> }
  | { status: "done"; graph: ResolvedGraph; tiles: Record<string, number[]>; report: PlanReport }
  | { status: "failed"; graph: ResolvedGraph; tiles: Record<string, number[]>; message: string };

/**
 * The family replay being computed for the Plan view: the frames of the
 * inspected task's family at its depth, in the query Worker where there is one.
 * It names the plan, task and depth it was asked for; an answer is kept only
 * while the Plan view still shows them. Its playback, once computed, is
 * `replayPlayback`, walked by the panel's timers (`usePlanReplay`).
 */
export type ReplayJob =
  | { status: "idle" }
  | { status: "running"; plan: TilePlan; task: TaskRef; depth: number }
  | { status: "failed"; plan: TilePlan; task: TaskRef; depth: number; message: string };

/** Keep the declarations and evaluated work together for comparison. */
export type KeptPlan = {
  id: number;
  tiles: Record<string, number[]>;
  steps?: Record<string, StepSpec>;
  /** Who set each tile (`PlanLinks`); absent when every tile is fixed. */
  links?: PlanLinks;
  total: PlanTotal;
  unwritten: readonly string[];
};

/**
 * How a restore ended. `cancelled` means something newer replaced it, so there
 * is nothing to report; `failed` left the workspace untouched and says why, with
 * the compiler's diagnostics when the source is what failed.
 */
export type RestoreOutcome =
  | { status: "restored" }
  | { status: "cancelled" }
  | { status: "failed"; reason: string; diagnostics: CompilerDiagnostic[] };

export type WorkspaceRestore = {
  dsl: string;
  /** Plain source files alone request an initial tile. Saved selections, including none, win. */
  startOnOutput?: boolean;
  /** An unrun (possibly invalid) draft restored beside the last built source. */
  draftText?: string;
  operationGroups?: readonly OperationGroup[];
  /** The submodules of a captured module, which become groups in place of `operationGroups`. */
  moduleParts?: readonly ModulePart[];
  hiddenBoxes?: number[];
  analysisGroup?: string | null;
  pinnedBox?: number | null;
  direction: Direction;
  /** Optional for callers restoring links written before entanglement existed. */
  showEntangled?: boolean;
  gridTile: GridTile;
  /** Grid tiles per named size; a name the graph lacks is left out. */
  axisTiles?: Record<string, number>;
  snapToGrid: boolean;
  /** Whether a compact shape reads as semantic labels or numeric extents. */
  axisMode: AxisMode;
  nodeOffsets?: NodeOffsets;
  /** The part of `nodeOffsets` that is not the reader's own; absent, all of it is. */
  placementOffsets?: NodeOffsets;
  /** What the graph was laid out as; absent lets the graph choose. */
  arrangement?: Arrangement;
  viewCfgs?: Record<string, ViewCfg>;
  parts: SelPart[] | null;
  /** Tile extents per planned tensor; absent restores nothing tiled. */
  planTiles?: Record<string, number[]>;
  /** Step declarations per tiled tensor; each must fit the graph and `planTiles`. */
  planSteps?: Record<string, StepSpec>;
  /** Followed and fused tensors (`PlanLinks`); a link that no longer holds is dropped. */
  planLinks?: PlanLinks;
  /** The stated budget; absent restores the default preset's. */
  planBudget?: Budget;
  /** The stated rates of the time bound; absent restores none. */
  planRates?: StatedRates;
  /** The inspected task, which must be a tile of `planTiles`. */
  planTask?: TaskRef | null;
  /**
   * Tilings kept for comparison, oldest first. Restoring evaluates each one
   * again, so the caller supplies tilings and never figures.
   */
  keptTilings?: Record<string, number[]>[];
  /** Step declarations aligned with keptTilings; absent entries mean no declarations. */
  keptSteps?: Record<string, StepSpec>[];
  /** Links aligned with keptTilings. */
  keptLinks?: PlanLinks[];
  /** Open on the Plan view rather than whichever view is current. */
  planView?: boolean;
};

/** Direct canvas gestures add by default; Alt subtracts. "replace" is internal
 * for examples, restored URL state, and operation-list probes. */
export type Compose = "union" | "subtract" | "replace";

export type State = {
  /** Source currently installed in `graph`/`resolved` and encoded by Share. */
  dslText: string;
  /** Editable source. It may differ from `dslText` while the built workspace
   * remains live; a successful `applyDSL` advances both together. */
  draftText: string;
  exampleIndex: number;
  graph: Graph | null;
  resolved: ResolvedGraph | null;
  /** Structural layout computed beside compilation in the analysis Worker. */
  baseLayout: BaseGraphLayout | null;
  /** The direction the graph is laid out in and the tensors the reader leaves
   * folded, null until the first placement chooses both. Offsets are measured from
   * that placement. The canvas still shows a folded tensor that has a tile or that
   * the plan is about, without changing this. */
  arrangement: Arrangement | null;
  /** The folded tensors the canvas last drew: the arrangement's folds less those
   * kept drawn by a tile, the plan or a group boundary. Grouping refuses
   * operations that these folds draw as one node, since its frame would hold a
   * single node. */
  drawnFolds: readonly string[];
  operationGroups: readonly OperationGroup[];
  /** Worker-side identity of `resolved`, used by later plan analysis requests. */
  workerGraphId: number | null;
  compiling: boolean;
  autosaveStatus: "saved" | "saving" | "unavailable" | null;
  workspaceNotice: string | null;
  /** The page was written by the Python package for one program. It has no
   * address that a link could reopen, and saves nothing in the browser. */
  inProgramPage: boolean;
  loadError: string | null;
  /**
   * Diagnostics from the last compile, in source order: warnings for a
   * successful build, or errors for a failed draft. Source undo restores them
   * with the exact source texts their spans describe.
   *
   * `loadError` remains the first one's message because callers outside the
   * source panel only want "did it fail, and why" in one line. This is the
   * list the editor shows: the compiler reports all independent errors in one
   * pass, and reducing that to the first would put the author back on the
   * fix-one-recompile loop the collecting phases exist to end.
   */
  diagnostics: CompilerDiagnostic[];
  /**
   * The exact source text `diagnostics` were computed from, whose offsets
   * their spans are. Once the draft differs from it the spans describe text
   * that is no longer there, and the editor stops navigating to them rather
   * than select something unrelated. Meaningless while `diagnostics` is empty.
   */
  diagnosticsSource: string;

  /** `region.boxes` are the user's ordered PARTS (identity-stable, may overlap),
   * never a canonicalized set. See the note in core/region.ts. */
  selection: Selection;
  /** Chronological snapshots shared by selection edits and tensor moves. */
  workspaceHistory: WorkspaceSnapshot[];
  direction: Direction;
  theme: Theme;
  backwardRes: PropResult | null;
  /**
   * One cone per tensor drawn on, so the inspector can analyse a tensor's
   * tiles without mixing in tiles that sit on a different tensor. Available in
   * both regimes: derived from `perBox` under the attribution cap, and taken
   * straight from the grouped queries above it, where per-tile results do not
   * exist to filter.
   */
  byTensorRes: Record<string, { backward: PropResult | null; forward: PropResult | null }> | null;
  forwardRes: PropResult | null;
  /** One propagation per selection box, so a highlighted region can be traced
   * back to the box that produced it. Null when there are too many boxes. */
  perBox: BoxProp[] | null;
  /** The part currently highlighted: the pinned one, else the hovered one. */
  focusedBox: number | null;
  /** Sticky focus set by clicking a part; survives the pointer leaving the row. */
  pinnedBox: number | null;
  /**
   * The part the keyboard edits: the tile just drawn, or the one last clicked
   * in the tiles list, until a press anywhere else releases it. Separate from
   * the pin, which narrows the analysis to one tile; selecting a tile to move
   * it must not hide the comparison the reader drew it for. With none, the
   * arrows, Delete and `h` act on nothing (`keyboardTile`).
   */
  editBox: number | null;
  /**
   * Parts excluded from merged analysis and dependency paint. Focus is still a
   * separate transient choice, but hiding the focused part clears that focus so
   * the inspector cannot name a tile it is no longer analysing.
   *
   * Indexes into `selection.parts`. Edits clear metadata for affected parts and
   * remap it by object identity for untouched parts on other tensors.
   */
  hiddenBoxes: Set<number>;
  /**
   * The tensor whose tiles the inspector analyses, when the user has said so.
   *
   * Scope is deliberate state rather than something read off the pointer: a
   * draw, a pin, or a group header names it, and it survives until one of those
   * three names another. Hovering deliberately cannot reach it - a preview must
   * not change what the panel is *about*, and the group header sits inside the
   * hovered list, so letting hover re-scope made reaching for the header undo
   * the click that got there. Null falls back to the anchor tensor, which is
   * where a workspace with one group stays.
   */
  analysisGroup: string | null;
  /** True while any drag is in progress : a card rubber-band or a canvas pan :
   * so Escape can cancel the band and text selection can be suppressed. */
  dragging: boolean;
  preview: { backward: PropResult | null; forward: PropResult | null } | null; // bidirectional hover probe
  /**
   * What the selection is combined with, per selected tile.
   *
   * A separate toggle rather than a fourth `Direction`, because entanglement is
   * orthogonal to the cone: "what this tile reads" and "what it is multiplied
   * against" are both worth seeing at once, and folding them into one control
   * would make them alternatives.
   */
  showEntangled: boolean;
  /** Parallel to `selection.parts`; null without a selection or past the attribution cap. */
  entangled: Entanglement[][] | null;

  /**
   * Which class of question the inspector is answering.
   *
   * `dependencies` is every figure that is a function of the graph and the
   * drawn region: exact, or a bound with its reason named. `plan` is every
   * figure that rests on a declared tiling: exact for that tiling, or bounded.
   * An execution the graph does not fix - which tensors are written, which are
   * computed where they are needed - is a choice the plan states, never one
   * the inspector assumes.
   */
  inspectorTab: InspectorTab;
  /** A replay of the inspected task's family on the cards. It never changes
   *  `selection` or `plan`; those remain underneath it. */
  replayPlayback: ReplayPlayback | null;
  /**
   * The operand-reuse row drawn on its operand's card (`view/reuse-lens.ts`).
   * Transient view state, never an edit: what it draws is derived from the
   * current scope, so a change of tile or task redraws it, and a row the
   * scope no longer has draws nothing.
   */
  reuseLens: ReuseLens | null;
  /**
   * How many levels of the plan's tasks a replay of each family follows
   * upstream, by the family's tensor. Absent is 1: the family's own tasks.
   * View state, cleared with the graph its tensor ids belong to.
   */
  replayDepth: Record<string, number>;
  /** Replays walk only the runs on the slice the family's card shows. */
  replaySliceOnly: boolean;

  viewCfgs: Record<string, ViewCfg>;
  /** Px per element for every card in this graph. A property of the resolved
   * graph, not of the view: derived once at load, so equal dimensions render at
   * equal lengths and no card resizes as a side effect of a view setting.
   * View controls never recompute this value. */
  graphPx: number;
  /** The canvas grid: a tile extent in elements for every axis without a tile
   * of its tensor's own, or null to size each axis by its length (`axisTile`). */
  gridTile: GridTile;
  /** Tiles chosen per named size (`axis-grid.ts`), which outrank `gridTile` on
   * every axis of that size. They name this graph's sizes, as `viewCfgs` names
   * its tensors, and are kept or dropped with those. */
  axisTiles: Record<string, number>;
  /**
   * Whether a drawn box is expanded to whole tiles. On, a drag reads as "these
   * cells", which is what the drawn lattice invites. Off, it cuts an arbitrary
   * element range : the same reach the inspector's range field already has, but
   * from the gesture. Analysis is unaffected either way: regions have always
   * been element-precise, only the gesture rounded.
   */
  snapToGrid: boolean;
  /**
   * Whether a compact shape reads as semantic labels or numeric extents. The
   * tensor details retain axis identity, symbolic extent, and bound extent as
   * separate facts without making every graph label carry all three.
   */
  axisMode: AxisMode;
  /** A one-shot request to bring a node into view. Carries the kind because an
   * operation row centres its operator, not the tensor it writes. `operands`
   * frames an operation with the cards it reads and writes, zoomed to fit them,
   * rather than centring it at the current scale. Consumed by the viewport and
   * cleared, so asking twice acts twice. */
  focusNode: FocusRequest | null;
  /**
   * The row standing highlighted in the operations list.
   *
   * Distinct from `focusNode`, which is a one-shot "glide the viewport here"
   * request and clears the moment the glide lands. This one persists: it is the
   * operation the reader is currently working at, set from either end - click a
   * row and a starter tile appears on its output; touch a tile and its row
   * lights. A click on empty canvas, a press elsewhere outside the graph, or
   * Escape clears it. Panning, zooming and fit keep it: moving the view is not
   * choosing anything else.
   */
  selectedOp: string | null;
  /** The operation group the reader chose, by its key (first member), on its canvas
   * node or its Operations header. A group is a selection of its own rather than one
   * of its operations: its last operation in list order is not what it stands for.
   * Never set together with `selectedOp`; Escape and a press elsewhere clear it. */
  selectedGroup: string | null;
  /** The operations marked to group, shared by the Operations list and the canvas
   * (`view/operation-marks.ts`). Transient: not an undo step and not saved. */
  operationMarks: OperationMarks;
  /** The group whose name is being edited, and where: its Operations header, or
   * its frame or node on the canvas. The edit happens on the surface it began on. */
  renamingGroup: { key: string; surface: "list" | "canvas" } | null;
  /** A group edit that changes what the canvas draws, waiting for its layout:
   * the canvas places it in place (`view/graph/disclosure-placement.ts`) rather
   * than letting the new layout move every node. `nodeIds` are the group's
   * members, which an ungrouped group no longer names. Set by the group actions,
   * never by undo, which restores the earlier positions exactly instead. */
  groupPlacement: { kind: "create" | "fold" | "unfold" | "ungroup"; key: string; nodeIds: readonly string[] } | null;
  setGroupPlacement: (placement: State["groupPlacement"]) => void;
  /** Width in px of each side panel when open, and whether it is collapsed to a
   * rail. Collapsing keeps the remembered width so reopening restores it. */
  panelW: { left: number; right: number };
  panelCollapsed: { left: boolean; right: boolean };
  /** User displacement from dagre's collision-free base placement, keyed by
   * scene node key so operation nodes move on the same terms as cards. */
  nodeOffsets: NodeOffsets;
  /** The part of `nodeOffsets` that holds nodes where one layout had them, after a
   * size, card or group change or a tidy. It means nothing on a layout with other
   * tensors folded. The rest is what the reader moved, which every layout keeps. */
  placementOffsets: NodeOffsets;
  /**
   * Set when a run changed only sizes: the canvas should keep every node where
   * it was on screen, measured against the new layout, rather than starting
   * from the generated one. The canvas consumes it with `carryPlacement`.
   */
  placementCarry: boolean;
  /**
   * What the canvas edits. `tiles` keeps the graph's placement fixed while tiles
   * are drawn on the tensors; `arrange` moves nodes from anywhere on them and
   * draws nothing. Holding Ctrl/Cmd borrows `arrange` for one gesture
   * without changing this.
   */
  canvasTool: CanvasTool;
  /** Transient resize mode; the Arrange tool remains selected when it ends. */
  resizingTensor: string | null;
  setResizingTensor: (id: string | null) => void;
  setCardScale: (id: string, scale: number, record?: boolean) => void;
  /**
   * Size and position together, for live gestures. With `room`, every other
   * node is placed again from the offsets `room.from`, moving the ones the
   * card now covers aside (`roomForNode`): a resize makes its own room rather
   * than stopping at its neighbours, and shrinking back returns them.
   */
  setCardGeometry: (
    id: string,
    scale: number,
    offset: NodeOffset,
    record?: boolean,
    room?: { layout: BaseGraphLayout; from: Readonly<NodeOffsets> }
  ) => void;
  /** Put a card's scale and every node offset back as they were, unrecorded:
   * what cancelling a resize does. */
  restoreCardGeometry: (id: string, scale: number, offsets: Readonly<NodeOffsets>) => void;
  /** Make room at requested sizes, keeping this tensor anchored. Undoable. */
  makeRoomForCard: (id: string, layout: BaseGraphLayout) => void;
  /** Record a finished resize as one undo step, back to these offsets. */
  commitCardResize: (id: string, beforeScale: number, beforeOffsets: Readonly<NodeOffsets>) => void;

  /**
   * Tile extents per planned tensor (see `core/plan`). Independent of the
   * canvas lattice: detail, zoom and projection never change it. Cleared when
   * the graph is replaced, like the selection.
   */
  planTiles: Record<string, number[]>;
  /**
   * How the tasks of a tiled tensor divide their reduction (`core/plan/steps`):
   * a chunk per reduced axis, a loop order, an accumulator dtype. Only tensors
   * with a declaration appear. `derivePlan` drops a declaration the tiling no
   * longer supports, so every entry here fits `plan`.
   */
  planSteps: Record<string, StepSpec>;
  /**
   * Which tiled tensors follow a consumer's tile and which intermediates were
   * fused on purpose (`PlanLinks` in `state/plan`). Every entry holds for
   * `planTiles`: a follower's tile is what its consumer gives it.
   */
  planLinks: PlanLinks;
  /**
   * The budget the engineer states (`core/plan/sweep`): bytes a task may hold
   * of its operands per step, and optionally bytes an accumulator may take. It
   * describes a machine, not a graph, so a graph replacement keeps it; a link
   * carries it, and one without it restores the default preset's.
   */
  planBudget: Budget;
  /**
   * The rates the time bound divides by (`core/plan/time-bound`): peak FLOPs
   * per second and bytes per second, each an upper limit the engineer states,
   * either one absent, and the SM count the compute rate is spread over,
   * absent for the first preset's. Like the budget it describes a machine: a
   * graph replacement keeps it, a link carries it, and it is not an undo step.
   */
  planRates: StatedRates;
  /**
   * The last sweep asked for. Transient: never saved or shared, and reset by a
   * graph replacement or a budget change, since its rows are plans of one graph
   * within one budget. `current` sweeps the set of tensors the plan tiles;
   * `all` the sets `sweepPlans` searches by default.
   */
  sweep: SweepState;
  /** The current tiling's report; transient, like the sweep. */
  planEvaluation: PlanEvaluation;
  /** The family replay being computed; transient. */
  replayJob: ReplayJob;
  /** The task the Plan view describes. */
  planTask: TaskRef | null;
  /** Derived from `planTiles` against `resolved`; null when nothing is tiled. */
  plan: TilePlan | null;
  /** Derived: what `planTask` reads and which producer tasks supply it. */
  planSupply: TaskSupply | null;
  /**
   * The tasks followed to reach `to` through their producer lists, oldest
   * first, so the Plan view can step back to any of them. Read through
   * `activePlanTrail`, which drops it once the inspected task is not `to` -
   * a click on a card, an arrow step, a retiling or an undo - so nothing has
   * to clear it.
   */
  planTrail: { from: TaskRef[]; to: TaskRef } | null;
  /**
   * The tasks of one upstream tensor that the inspected task depends on,
   * outlined on that tensor's card while its lineage row is pointed at.
   * Transient view state.
   */
  lineageFocus: { tensorId: string; coordinates: Region; definite: Region } | null;
  /**
   * The step of the inspected task the Plan view is showing, with what it reads
   * and needs on each tensor. The cards paint it over the task's whole demand.
   * It describes one task of one plan, so it holds both and is ignored once
   * either is no longer the current one. Transient view state.
   */
  planStep: { plan: TilePlan; task: TaskRef; index: number; reach: ReadonlyMap<string, Region> } | null;
  /**
   * Plans kept for comparison with the current one, oldest first, at most
   * `MAX_KEPT_PLANS`. Each holds the totals it was evaluated to; the graph
   * cannot change under them, since replacing it clears them. Links carry
   * only the tilings and step declarations. Undo skips keeping and dropping.
   */
  keptPlans: KeptPlan[];

  /** Compile and install an example immediately: app boot and tests. */
  loadExample: (i: number) => void;
  /** Browser entry point: compilation, inference, and layout run in a Worker. */
  loadExampleAsync: (i: number) => Promise<boolean>;
  /** Put an example in the editor without replacing the built workspace. */
  stageExample: (i: number) => void;
  setDraftText: (text: string) => void;
  applyDSL: (text: string) => void;
  applyDSLAsync: (text: string) => Promise<boolean>;
  /** Compile, validate, and install a shared workspace as one transaction. */
  restoreWorkspace: (workspace: WorkspaceRestore) => boolean;
  restoreWorkspaceAsync: (workspace: WorkspaceRestore) => Promise<RestoreOutcome>;
  setSelection: (tensorId: string, region: Region, compose?: Compose) => void;
  clearSelection: () => void;
  undoWorkspace: () => void;
  createOperationGroup: (nodeIds: readonly string[], name: string) => void;
  renameOperationGroup: (firstNodeId: string, name: string) => void;
  toggleOperationGroup: (firstNodeId: string) => void;
  ungroupOperations: (firstNodeId: string) => void;
  /** Plain click on a unit (an operation row, or what a canvas node stands for): marks
   * nothing, clears the marks, and seeds the next Ctrl/Cmd-click while it is probed. */
  seedOperationMarks: (unit: readonly string[]) => void;
  /** Ctrl/Cmd-click on a unit (a row, or the operations a canvas node stands for). */
  toggleOperationMarks: (unit: readonly string[]) => void;
  /** Shift-click on a unit: the operations between the anchor and it, in whole nodes on the
   * canvas; `add` keeps the marks. */
  markOperationRange: (unit: readonly string[], add: boolean, surface: "list" | "canvas") => void;
  /** A rectangle's operations; `add` keeps the marks. */
  markOperations: (ids: readonly string[], add: boolean) => void;
  /** Escape: the marks go and the probe's seed stays. With `dismiss`, a click away,
   * the anchor and seed go too. */
  clearOperationMarks: (dismiss?: boolean) => void;
  setRenamingGroup: (renaming: { key: string; surface: "list" | "canvas" } | null) => void;
  /** Move the whole selection along one axis, clamped to the tensor.
   * `record` false appends no undo entry : used for auto-repeat, so holding an
   * arrow key is one undo step rather than forty. */
  moveSelection: (axis: number, delta: number, record?: boolean) => void;
  /** Nudge with the current snap unit; stride-one axes carry in row-major order. */
  nudgeSelection: (axis: number, sign: -1 | 1, multiplier?: number, record?: boolean) => void;
  /** Replace one ordered selection part without renumbering its peers. */
  replaceBox: (index: number, box: Box) => void;
  deleteBox: (index: number) => void;
  /** Transient hover focus; ignored while a part is pinned. */
  hoverBox: (index: number | null) => void;
  /** Click a part to pin it, or the same part again to unpin. */
  togglePinBox: (index: number) => void;
  /** Drop both hover and pin. What Escape does. */
  clearFocus: () => void;
  /** Release the keyboard's tile (`editBox`) without touching focus or pin. */
  releaseEditBox: () => void;
  /** Scope every readout below the tiles list to one tensor's tiles. Releases
   * the pin, which is itself a group choice and would otherwise outrank this
   * one and block hovering the group just chosen. */
  selectAnalysisGroup: (tensorId: string | null) => void;
  /** Include/exclude one part from merged analysis and dependency paint. */
  toggleBoxHidden: (index: number) => void;
  setDragging: (v: boolean) => void;
  setDirection: (d: Direction) => void;
  toggleDirection: (d: ConeDirection) => void;
  setTheme: (theme: Theme) => void;
  setCanvasTool: (tool: CanvasTool) => void;
  /** Choose Arrange because a node was picked on the canvas, where the view has it. */
  arrangeNodes: () => void;
  setViewCfg: (tensorId: string, cfg: Partial<ViewCfg>) => void;
  /**
   * Give a tensor a tile of its own, one extent per axis, or return it to the
   * canvas default with `null`. A gesture setting like snap and detail: it
   * changes future gestures and is not an undo step. With `refit`, the part at
   * that index is replaced by the tile of the new extents that contains its
   * lower corner, as one undoable selection edit.
   */
  setTensorTile: (tensorId: string, tile: number[] | null, refit?: number) => void;
  /**
   * Draw `axes` as the tensor card's rows and columns, or the default pair with
   * `null`. Presentation only. The hidden-axis positions move onto the tile the
   * tensor's view is about (`viewAnchorIndex`), so the tile being studied stays
   * on screen when the axes it was seen through become hidden.
   */
  setViewAxes: (tensorId: string, axes: [number, number] | null) => void;
  setGridTile: (v: GridTile) => void;
  /** Give a named size its own grid tile, or null to return it to the slider. */
  setAxisTile: (size: string, tile: number | null) => void;
  clearAxisTiles: () => void;
  setSnapToGrid: (v: boolean) => void;
  setAxisMode: (v: AxisMode) => void;
  setInspectorTab: (tab: InspectorTab) => void;
  setReplayPlayback: (playback: ReplayPlayback | null) => void;
  /** Draw one reuse row on its card, or none. */
  setReuseLens: (lens: ReuseLens | null) => void;
  /** Set the replay depth of one family; values below 1 are 1. */
  setReplayDepth: (tensorId: string, depth: number) => void;
  /** Keep replays to one slice, or not. Turned on during a replay, the slice is
   *  the one on screen, which the family's card then keeps as its own. */
  setReplaySliceOnly: (on: boolean) => void;
  updateReplayPlayback: (patch: Partial<ReplayPlayback>) => void;
  /** Tile a produced tensor with these extents, or stop tiling it with `null`.
   * Only this tensor and the ones following it change; it becomes fixed, and
   * confirming a follower's own tile fixes it. Undoable. */
  setPlanTile: (tensorId: string, tile: number[] | null) => void;
  /** Make a produced tensor follow a tiled consumer's tile, tiling it if it was
   * fused, or with null stop it following, keeping its tile. Undoable. */
  setPlanFollow: (tensorId: string, consumer: string | null) => void;
  /** Declare how a tiled tensor's tasks divide their reduction, or clear the
   * declaration with null. One the graph does not support changes nothing. */
  setPlanSteps: (tensorId: string, steps: StepSpec | null) => void;
  /** State the budget. One that is not positive, finite numbers changes nothing. */
  setPlanBudget: (budget: Budget) => void;
  /** State the time bound's rates. A rate present that is not a positive,
   * finite number, or an SM count that is not a positive whole number, changes
   * nothing. */
  setPlanRates: (rates: StatedRates) => void;
  /** Evaluate the current tiling, in the Worker where there is one. Without
   * `requested`, only a plan of at most `AUTO_PLAN_TASKS` tasks is evaluated.
   * A tiling already evaluated or being evaluated is not evaluated again. */
  evaluatePlan: (requested?: boolean) => Promise<void>;
  /** Compute the replay of the inspected task's family at its depth, in the
   * Worker where there is one. Resolves with the frames while the Plan view
   * still shows that plan, task and depth, and with null otherwise. Not offered
   * while the plan is being evaluated: the two share the query lane. */
  computeReplay: () => Promise<FamilyReplay | null>;
  /** Drop a replay being computed; its answer is then discarded. */
  cancelReplay: () => void;
  /** Sweep the plans within the budget, in the Worker where there is one. */
  runSweep: (scope: SweepScope) => Promise<void>;
  /** Drop the sweep's result, ending one that is running. */
  clearSweep: () => void;
  /** Make a sweep row the current tiling and step declarations: a plan edit,
   * undone like one. */
  installSweepRow: (index: number) => void;
  /** Inspect one task, or none. Undoable. */
  selectPlanTask: (task: TaskRef | null) => void;
  /** Inspect a producer of the inspected task, remembering where it came from. */
  followPlanTask: (task: TaskRef) => void;
  /** Return to the `index`th task of the trail, dropping the ones after it. */
  backPlanTask: (index: number) => void;
  setLineageFocus: (focus: { tensorId: string; coordinates: Region; definite: Region } | null) => void;
  /** Show a step of the inspected task on the cards, or none. A step the task
   * does not have changes nothing. */
  setPlanStep: (index: number | null) => void;
  /**
   * Inspect the task whose tile contains `element`. A produced tensor the plan
   * does not tile yet is tiled at `defaultTile` first; a graph input has no
   * tasks and is ignored.
   */
  planTaskAt: (tensorId: string, element: number[]) => void;
  /** Divide `tensorId` into tiles of `tile` and inspect the task holding `element`. */
  setPlanTileAt: (tensorId: string, tile: number[], element: number[]) => void;
  /** Tile a produced tensor at the default extents, leaving the inspected task alone. */
  tilePlanTensor: (tensorId: string) => void;
  /** Tile a produced tensor not tiled yet, as a first division on the canvas
   * does: its untiled produced operands follow it. Undoable. */
  createPlanTile: (tensorId: string, tile: number[]) => void;
  /** Step tasks, carrying along stride-one axes; clamp at the outer grid ends. */
  movePlanTask: (axis: number, delta: number, record?: boolean) => void;
  /** Keep the current tiling and its evaluation for comparison; one without a total is not kept. */
  keepPlan: (report: PlanReport) => void;
  /** Stop keeping a plan. */
  dropKeptPlan: (id: number) => void;
  /** Restore a kept tiling and its step declarations. Undoable. */
  restoreKeptPlan: (id: number) => void;
  setFocusNode: (node: FocusRequest | null) => void;
  /** Light one row of the operations list, or clear it with `null`. */
  setSelectedOp: (nodeId: string | null) => void;
  setSelectedGroup: (key: string | null) => void;
  /** Preview a panel resize, clamped to the usable open range. */
  setPanelWidth: (side: PanelSide, w: number) => void;
  /** Commit a resize. A raw width under `PANEL_COLLAPSE_AT` collapses here,
   * after pointer capture has delivered the release event. */
  finishPanelResize: (side: PanelSide, w: number) => void;
  togglePanel: (side: PanelSide) => void;
  /** Live, unrecorded movement used while a drag owns pointer capture. */
  setNodeOffset: (key: string, offset: NodeOffset) => void;
  /** Record one completed drag, restoring `before` when workspace undo runs. */
  commitNodeMove: (key: string, before: NodeOffset) => void;
  /** One undo step for nodes moved together, each from its offset in `before`. */
  commitNodeMoves: (before: Readonly<Record<string, NodeOffset>>) => void;
  /** Sets several nodes' offsets in one update, as a set move does each frame. */
  setNodeOffsets: (offsets: Readonly<Record<string, NodeOffset>>) => void;
  /** Restore Dagre's generated placement as one undoable workspace action. */
  /** Installs the arrangement with its empty bands closed (`tidiedOffsets`), as one undo step. */
  tidyNodeLayout: (offsets: NodeOffsets) => void;
  resetNodeLayout: () => void;
  /** Install offsets that keep a size-only run's nodes in place; no undo step. */
  carryPlacement: (offsets: NodeOffsets) => void;
  /** Record what a first placement chose; no undo step. */
  recordArrangement: (arrangement: Arrangement) => void;
  /** Fold away exactly these tensors, as one undoable action. */
  setFolded: (folded: readonly string[]) => void;
  /** Preview the cone of the box a click would commit, not of one element:
   * a projection gesture selects whole hidden axes, so a cell-sized preview
   * would understate the cone the same gesture goes on to produce. */
  setPreviewBox: (tensorId: string | null, box?: Box, expectedView?: ViewCfg) => void;
  toggleEntangled: () => void;
  expandNodeInPlace: (nodeId: string) => void;
};

export type SetState = StoreApi<State>["setState"];
export type GetState = () => State;
