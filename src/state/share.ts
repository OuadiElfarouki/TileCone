import { Box } from "../core/region";
import { AxisMode } from "../view/tensor/shape-label";
import { isViewCfg, type ViewCfg } from "../view/tensor/tensor-view";
import { isGridTile } from "../view/tensor/tiling";
import { type LayoutDirection, nodeKey, readNodeKey } from "../view/graph/graph-scene";
import type { NodeOffsets } from "../view/graph/node-layout";
import { Direction, InspectorTab, MAX_NODE_OFFSET } from "../view/workspace";
import { isOperationGroups, type OperationGroup } from "../view/operation-groups";
import type { DType } from "../core/dtypes";
import type { StepSpec, TaskRef } from "../core/plan/plan";
import { DEFAULT_BUDGET } from "../core/plan/presets";
import type { Budget } from "../core/plan/sweep";
import { isBudget, isRates, MAX_KEPT_PLANS, sameBudget, type StatedRates } from "./plan";
import type { State, WorkspaceRestore } from "./types";

/**
 * Shareable workspace state.
 *
 * Encoding and decoding live together on purpose: they were split across a
 * toolbar and `App` before, and when the toolbar was removed the encoder went
 * with it, leaving the app able to restore links nobody could produce. Keeping
 * the pair in one module makes that failure impossible to repeat and lets the
 * round trip be tested directly.
 */
export type WorkspaceLink = {
  dsl: string;
  dir: Direction;
  /** Optional: links written before the combined-with view existed default off. */
  ent?: boolean;
  /** Optional: the canvas grid's tile in elements; absent is auto. */
  grid?: number;
  /** Optional: grid tiles per named size, in elements. */
  gridAxes?: Record<string, number>;
  /** Read only, never written: links made before `grid` carry a power-of-two
   * shift of the auto tile here, which `parseWorkspaceLink` turns into `grid`. */
  tile?: number;
  /** Optional: links written before snapping existed simply default to on. */
  snap?: boolean;
  /** Optional: links written before the shape view existed keep numeric cards. */
  axes?: AxisMode;
  /** Optional: user displacement from the generated graph layout, keyed by
   * scene node key. Links written before operations could move carry bare
   * tensor ids, which `decodeWorkspace` reads as the `t:` keys they were. */
  pos?: Record<string, [number, number]>;
  /**
   * Optional: the part of `pos` that only holds nodes where one layout had them,
   * which folding drops (`placementOffsets`). A node can be here and not in `pos`,
   * when the two parts of its displacement cancel or a fold hides it. Links
   * written without it open with every displacement as the reader's own.
   */
  held?: Record<string, [number, number]>;
  /** The direction the graph is laid out in, which `pos` displaces. Links written
   * before there was a choice carry none: with moved cards they are left to right. */
  flow?: LayoutDirection;
  /** The tensors folded away, read with `flow`. An id the graph cannot fold is ignored. */
  fold?: string[];
  /** Optional: the operation groups, each as `n` its name, `ops` its member
   * operations and `c` true when collapsed. Whether the members still form a
   * group of the graph is answered on restore, which leaves out those that do not. */
  groups?: { n: string; ops: string[]; c?: true }[];
  /** Missing entries use the default projected view at index zero. */
  views?: Record<string, ViewCfg>;
  /**
   * One entry per drawn part, in order, each naming its own tensor. The order
   * is load-bearing: it is what assigns hues and footprint rows, so parts are
   * listed flat rather than grouped by tensor.
   *
   * Links written before tiles could span tensors carry the older
   * `{ t, boxes }` object; `decodeWorkspace` accepts both.
   */
  /** `h` is the tile's colour slot; links written before slots carry none,
   * and their tiles take slots in order. */
  sel: { t: string; box: [number, number][]; h?: number }[] | null;
  /**
   * Optional: the tile plan, as extents per tiled tensor. Links written before
   * plans could be shared carry none and open with nothing tiled.
   */
  plan?: Record<string, number[]>;
  planLinks?: Record<string, string | null>;
  keptLinks?: Record<string, string | null>[];
  /** Optional: the inspected task, as its tensor and tile coordinate. */
  task?: { t: string; at: number[] };
  /**
   * Optional: the tilings kept for comparison, oldest first. Step declarations
   * travel separately. Their figures are measured again when the link is opened, so a
   * link cannot assert figures the graph does not produce.
   */
  kept?: Record<string, number[]>[];
  keptSteps?: NonNullable<WorkspaceLink["steps"]>[];
  /**
   * Optional: how tiled tensors divide their reductions into steps, per tensor:
   * `c` the chunk per reduced axis, `o` the loop order, `a` the accumulator
   * dtype. Only declared fields are written, and only for tensors of `plan`.
   */
  steps?: Record<string, { c?: Record<string, number>; o?: string[]; a?: string }>;
  /**
   * Optional: the stated budget, `s` bytes per step and `a` bytes per
   * accumulator. Written only when it is not the default preset's, so a link
   * made at the default reads as one written before budgets existed.
   */
  budget?: { s: number; a?: number };
  /**
   * Optional: the stated rates of the time bound, `f` FLOPs per second and `b`
   * bytes per second, and `n` the SM count the compute rate is spread over.
   * Written only when one of the three is stated; an absent `n` restores the
   * first preset's count.
   */
  rates?: { f?: number; b?: number; n?: number };
  /** Optional: present only when the link was made in the Plan view. */
  tab?: "plan";
};

type LegacySel = { t: string; boxes: [number, number][][] };

const isBox = (box: unknown): box is [number, number][] =>
  Array.isArray(box) &&
  box.length > 0 &&
  box.every(
    (interval) =>
      Array.isArray(interval) &&
      interval.length === 2 &&
      interval.every((v) => Number.isSafeInteger(v)) &&
      interval[0] < interval[1]
  );

/** Tile extents: one positive whole number per axis. */
const isExtents = (value: unknown): value is number[] =>
  Array.isArray(value) && value.every((v) => Number.isSafeInteger(v) && v > 0);

/** A tiling: at least one tensor, each with extents. Whether the extents fit
 *  the tensor is a question about the graph, answered on restore. */
const isTiling = (value: unknown): value is Record<string, number[]> =>
  !!value && typeof value === "object" && !Array.isArray(value) &&
  Object.keys(value).length > 0 &&
  Object.entries(value).every(([id, extents]) => !!id && isExtents(extents));

/** Followed consumers and explicit fusion, checked against the graph on restore. */
const isPlanLinks = (value: unknown): value is Record<string, string | null> =>
  !!value && typeof value === "object" && !Array.isArray(value) &&
  Object.entries(value).every(([id, consumer]) => !!id && (consumer === null || (typeof consumer === "string" && !!consumer)));

/** Grid tiles by size name. Whether the graph has the size is answered on restore. */
const isAxisTiles = (value: unknown): value is Record<string, number> =>
  !!value && typeof value === "object" && !Array.isArray(value) && isExtents(Object.values(value)) &&
  Object.keys(value).every(Boolean);

/** The short keys a link writes for the fields of a budget and of the rates. */
const BUDGET_KEYS: Record<string, keyof Budget> = { s: "stepBytes", a: "accumulatorBytes" };
const RATE_KEYS: Record<string, keyof StatedRates> = { f: "flopsPerSecond", b: "bytesPerSecond", n: "sms" };

/** A link's record under the store's field names, or null when it is not a
 * record or holds a key the link format does not have. */
function spelledOut(value: unknown, names: Record<string, string>): Record<string, unknown> | null {
  if (!value || typeof value !== "object" || Array.isArray(value)) return null;
  const entries = Object.entries(value);
  if (!entries.every(([key]) => Object.prototype.hasOwnProperty.call(names, key))) return null;
  return Object.fromEntries(entries.map(([key, field]) => [names[key], field]));
}

const GROUP_KEYS: Record<string, keyof OperationGroup> = { n: "name", ops: "nodeIds", c: "collapsed" };

/** Link groups as store groups, or null when one is malformed. A group is
 * written collapsed only as `c: true`, so any other `c` is refused. */
/** Displacements by scene node key; null when malformed. A bare id is a tensor's,
 * from links written before operations could move. */
function readOffsets(value: unknown): Record<string, [number, number]> | null | undefined {
  if (value === undefined) return undefined;
  if (!value || typeof value !== "object" || Array.isArray(value)) return null;
  const entries = Object.entries(value);
  if (!entries.every(([id, offset]) => !!id && Array.isArray(offset) && offset.length === 2 &&
    offset.every((part) => typeof part === "number" && Number.isFinite(part) && Math.abs(part) <= MAX_NODE_OFFSET)))
    return null;
  return Object.fromEntries(entries.map(([id, offset]) => [readNodeKey(id) ? id : nodeKey("tensor", id), offset]));
}

function readGroups(value: unknown): OperationGroup[] | null {
  if (!Array.isArray(value)) return null;
  const groups = value.map((entry) => {
    const group = spelledOut(entry, GROUP_KEYS);
    if (!group || (group.collapsed !== undefined && group.collapsed !== true)) return null;
    return { ...group, collapsed: group.collapsed === true };
  });
  return groups.every((group) => group !== null) && isOperationGroups(groups) ? [...groups] : null;
}

const DIRECTIONS: Direction[] = ["none", "backward", "forward", "both"];
const AXIS_MODES: AxisMode[] = ["symbolic", "numeric"];

/** Hash payloads above this are impractical as URLs; Share offers the
 * workspace file instead. */
/** @internal Exported so the link/too-long boundary is tested directly. */
export const MAX_HASH_LENGTH = 8000;

export function encodeWorkspace(state: WorkspaceLink): string {
  return btoa(unescape(encodeURIComponent(JSON.stringify(state))));
}

/** Whether a location hash is meant as a workspace link, readable or not. */
export const isWorkspaceHash = (hash: string): boolean => /^#?s=/.test(hash);

/**
 * Parse a `#s=` payload. Returns null for anything malformed rather than
 * throwing or repairing: a link that cannot be trusted should fall back to the
 * default example, not to a half-restored workspace.
 */
export function decodeWorkspace(hash: string): WorkspaceLink | null {
  const m = /^#?s=(.+)$/.exec(hash);
  if (!m) return null;
  // The encoder never emits a URL payload beyond this boundary. Enforce the
  // same limit before base64 decoding so an untrusted location hash cannot make
  // startup allocate and parse an arbitrarily large document.
  if (m[1].length > MAX_HASH_LENGTH) return null;
  try {
    return parseWorkspaceLink(JSON.parse(decodeURIComponent(escape(atob(m[1])))));
  } catch {
    return null;
  }
}

/** The same structural validation for URL payloads and workspace files. */
export function parseWorkspaceLink(value: unknown): WorkspaceLink | null {
  try {
    if (!value || typeof value !== "object" || Array.isArray(value)) return null;
    const raw = value as Partial<WorkspaceLink>;
    if (typeof raw.dsl !== "string" || !raw.dsl) return null;
    const dir = raw.dir === undefined
      ? "backward"
      : DIRECTIONS.includes(raw.dir as Direction) ? (raw.dir as Direction) : null;
    if (raw.tile !== undefined && !Number.isFinite(raw.tile)) return null;
    if (raw.grid !== undefined && (raw.grid === null || !isGridTile(raw.grid))) return null;
    if (raw.gridAxes !== undefined && !isAxisTiles(raw.gridAxes)) return null;
    // The old shift's lowest stop meant one element per tile. The others sized
    // each axis by its length, which no one extent restates, so they open on
    // auto. Stored selections and plans are element ranges and do not move.
    const grid = raw.grid ?? (raw.tile !== undefined && raw.tile <= -5 ? 1 : undefined);
    const ent = raw.ent === undefined
      ? undefined
      : typeof raw.ent === "boolean" ? raw.ent : null;
    const snap = raw.snap === undefined
      ? true
      : typeof raw.snap === "boolean" ? raw.snap : null;
    // Absent is a legacy link taking its documented default; present-but-wrong
    // is a payload that cannot be trusted, and is refused like any other.
    //
    // This default is `numeric` while a fresh workspace opens on `symbolic`
    // (`store.ts`), and the divergence is the point: a link should restore the
    // cards it was written against, not be reinterpreted by a later default.
    const axes = raw.axes === undefined
      ? "numeric"
      : AXIS_MODES.includes(raw.axes as AxisMode) ? (raw.axes as AxisMode) : null;
    if (dir === null || ent === null || snap === null || axes === null) return null;

    const pos = readOffsets(raw.pos), held = readOffsets(raw.held);
    if (pos === null || held === null) return null;

    if (raw.flow !== undefined && raw.flow !== "LR" && raw.flow !== "TB") return null;
    if (raw.fold !== undefined && !(Array.isArray(raw.fold) && raw.fold.every((id) => typeof id === "string"))) return null;
    if (raw.groups !== undefined && !readGroups(raw.groups)) return null;

    let views: WorkspaceLink["views"];
    if (raw.views !== undefined) {
      if (!raw.views || typeof raw.views !== "object" || Array.isArray(raw.views)) return null;
      if (!Object.entries(raw.views).every(([id, cfg]) => !!id && isViewCfg(cfg))) return null;
      views = raw.views;
    }

    let sel: WorkspaceLink["sel"] = null;
    const candidate: unknown = raw.sel;
    if (Array.isArray(candidate)) {
      if (!candidate.every(
        (p): p is { t: string; box: [number, number][]; h?: number } =>
          !!p && typeof p === "object" && typeof (p as { t?: unknown }).t === "string" &&
          isBox((p as { box?: unknown }).box) &&
          ((p as { h?: unknown }).h === undefined ||
            (Number.isSafeInteger((p as { h?: unknown }).h) && ((p as { h: number }).h) >= 0))
      )) return null;
      if (candidate.length) sel = candidate;
    } else if (candidate && typeof candidate === "object") {
      // Legacy single-tensor form: every box belonged to one tensor.
      const legacy = candidate as Partial<LegacySel>;
      if (typeof legacy.t === "string" && Array.isArray(legacy.boxes)) {
        if (!legacy.boxes.every(isBox)) return null;
        const parts = legacy.boxes.map((box) => ({ t: legacy.t as string, box }));
        if (parts.length) sel = parts;
      } else return null;
    } else if (candidate !== undefined && candidate !== null) return null;

    if (raw.plan !== undefined && !isTiling(raw.plan)) return null;
    if (raw.planLinks !== undefined && !isPlanLinks(raw.planLinks)) return null;
    if (raw.keptLinks !== undefined && (!Array.isArray(raw.keptLinks) || raw.keptLinks.length !== raw.kept?.length || !raw.keptLinks.every(isPlanLinks))) return null;
    if (raw.task !== undefined) {
      const task = raw.task as Partial<{ t: unknown; at: unknown }> | null;
      if (
        !task || typeof task !== "object" || typeof task.t !== "string" ||
        !Array.isArray(task.at) || !task.at.every((v) => Number.isSafeInteger(v) && v >= 0)
      ) return null;
      // A task is a tile of the plan, so there is no task without one.
      if (raw.plan === undefined) return null;
    }
    if (raw.kept !== undefined && (
      !Array.isArray(raw.kept) || raw.kept.length > MAX_KEPT_PLANS || !raw.kept.every(isTiling)
    )) return null;
    if (raw.keptSteps !== undefined && (
      !Array.isArray(raw.keptSteps) || raw.keptSteps.length !== raw.kept?.length || !raw.keptSteps.every(isStepsLink)
    )) return null;
    if (raw.tab !== undefined && raw.tab !== "plan") return null;
    if (raw.budget !== undefined && !isBudget(spelledOut(raw.budget, BUDGET_KEYS))) return null;
    if (raw.rates !== undefined) {
      const rates = spelledOut(raw.rates, RATE_KEYS);
      // A link writes rates only when one is stated.
      if (!isRates(rates) || Object.values(rates).every((rate) => rate === undefined)) return null;
    }
    if (raw.steps !== undefined) {
      // Shape only: whether each declaration fits the graph is checked against
      // the compiled program, where a misfit refuses the restore.
      if (raw.plan === undefined || !isStepsLink(raw.steps)) return null;
    }
    return {
      dsl: raw.dsl,
      dir,
      ...(ent === undefined ? {} : { ent }),
      ...(grid === undefined ? {} : { grid }),
      ...(raw.gridAxes ? { gridAxes: raw.gridAxes } : {}),
      snap,
      axes,
      ...(pos ? { pos } : {}),
      ...(held ? { held } : {}),
      ...(raw.flow ? { flow: raw.flow } : {}),
      ...(raw.fold ? { fold: raw.fold as string[] } : {}),
      ...(raw.groups?.length ? { groups: raw.groups } : {}),
      ...(views ? { views } : {}),
      sel,
      ...(raw.plan ? { plan: raw.plan } : {}),
      ...(raw.planLinks && Object.keys(raw.planLinks).length ? { planLinks: raw.planLinks } : {}),
      ...(raw.keptLinks?.length ? { keptLinks: raw.keptLinks } : {}),
      ...(raw.task ? { task: raw.task } : {}),
      ...(raw.keptSteps?.length ? { keptSteps: raw.keptSteps } : {}),
      ...(raw.kept?.length ? { kept: raw.kept } : {}),
      ...(raw.steps && Object.keys(raw.steps).length ? { steps: raw.steps } : {}),
      ...(raw.budget ? { budget: raw.budget } : {}),
      ...(raw.rates ? { rates: raw.rates } : {}),
      ...(raw.tab ? { tab: raw.tab } : {}),
    };
  } catch {
    return null;
  }
}

/** The ordered selection parts, in link form. */
export function selectionToLink(
  selection: { parts: { tensorId: string; box: Box; hue?: number }[] } | null
): WorkspaceLink["sel"] {
  if (!selection || !selection.parts.length) return null;
  return selection.parts.map((p) => ({
    t: p.tensorId,
    box: p.box.map((interval) => [interval.lo, interval.hi]) as [number, number][],
    ...(p.hue !== undefined ? { h: p.hue } : {}),
  }));
}

/** Step declarations in link form, by shape alone. */
function isStepsLink(value: unknown): value is NonNullable<WorkspaceLink["steps"]> {
  if (!value || typeof value !== "object" || Array.isArray(value)) return false;
  return Object.entries(value).every(([id, spec]) => {
    if (!id || !spec || typeof spec !== "object" || Array.isArray(spec)) return false;
    const { c, o, a, ...rest } = spec as { c?: unknown; o?: unknown; a?: unknown };
    if (Object.keys(rest).length) return false;
    const chunkOk =
      c === undefined ||
      (!!c && typeof c === "object" && !Array.isArray(c) &&
        Object.entries(c).every(([label, extent]) => !!label && Number.isSafeInteger(extent) && (extent as number) >= 1));
    const orderOk = o === undefined || (Array.isArray(o) && o.every((label) => typeof label === "string" && !!label));
    return chunkOk && orderOk && (a === undefined || typeof a === "string");
  });
}

function encodeSteps(steps?: Record<string, StepSpec>): NonNullable<WorkspaceLink["steps"]> {
  return Object.fromEntries(
    Object.entries(steps ?? {}).flatMap(([id, spec]) => {
      const entry = {
        ...(spec.chunk && Object.keys(spec.chunk).length ? { c: { ...spec.chunk } } : {}),
        ...(spec.order?.length ? { o: [...spec.order] } : {}),
        ...(spec.accumulator ? { a: spec.accumulator } : {}),
      };
      return Object.keys(entry).length ? [[id, entry]] : [];
    })
  );
}

function decodeSteps(steps: NonNullable<WorkspaceLink["steps"]>): Record<string, StepSpec> {
  return Object.fromEntries(Object.entries(steps).filter(([, spec]) => Object.keys(spec).length).map(([id, { c, o, a }]) => [
    id, { ...(c ? { chunk: c } : {}), ...(o ? { order: o } : {}), ...(a !== undefined ? { accumulator: a as DType } : {}) },
  ]));
}

/** The plan, the inspected task, the kept tilings and the Plan view, in link
 *  form. Each is left out when there is none, so a link without a plan reads
 *  exactly as one written before plans could be shared. */
export function planToLink(state: {
  planTiles: Record<string, number[]>;
  planLinks?: Record<string, string | null>;
  /** Absent where the caller has no step declarations to write. */
  planSteps?: Record<string, StepSpec>;
  /** Absent where the caller has no budget to write. */
  planBudget?: Budget;
  /** Absent where the caller has no rates to write. */
  planRates?: StatedRates;
  planTask: TaskRef | null;
  keptPlans: readonly { tiles: Record<string, number[]>; steps?: Record<string, StepSpec>; links?: Record<string, string | null> }[];
  inspectorTab: InspectorTab;
}): Pick<WorkspaceLink, "plan" | "steps" | "budget" | "rates" | "task" | "kept" | "keptSteps" | "planLinks" | "keptLinks" | "tab"> {
  const tiled = Object.keys(state.planTiles).length > 0;
  const steps = encodeSteps(state.planSteps);
  const keptSteps = state.keptPlans.map((k) => encodeSteps(k.steps));
  const keptLinks = state.keptPlans.map((k) => k.links ?? {});
  return {
    ...(tiled ? { plan: { ...state.planTiles } } : {}),
    ...(state.planLinks && Object.keys(state.planLinks).length ? { planLinks: { ...state.planLinks } } : {}),
    ...(keptLinks.some((links) => Object.keys(links).length) ? { keptLinks } : {}),
    ...(tiled && Object.keys(steps).length ? { steps } : {}),
    ...(state.planBudget && !sameBudget(state.planBudget, DEFAULT_BUDGET)
      ? {
          budget: {
            s: state.planBudget.stepBytes,
            ...(state.planBudget.accumulatorBytes === undefined ? {} : { a: state.planBudget.accumulatorBytes }),
          },
        }
      : {}),
    ...(state.planRates &&
      (state.planRates.flopsPerSecond !== undefined || state.planRates.bytesPerSecond !== undefined || state.planRates.sms !== undefined)
      ? {
          rates: {
            ...(state.planRates.flopsPerSecond === undefined ? {} : { f: state.planRates.flopsPerSecond }),
            ...(state.planRates.bytesPerSecond === undefined ? {} : { b: state.planRates.bytesPerSecond }),
            ...(state.planRates.sms === undefined ? {} : { n: state.planRates.sms }),
          },
        }
      : {}),
    ...(tiled && state.planTask
      ? { task: { t: state.planTask.tensorId, at: [...state.planTask.coord] } }
      : {}),
    ...(keptSteps.some((spec) => Object.keys(spec).length) ? { keptSteps } : {}),
    ...(state.keptPlans.length ? { kept: state.keptPlans.map((k) => ({ ...k.tiles })) } : {}),
    ...(state.inspectorTab === "plan" ? { tab: "plan" as const } : {}),
  };
}

const offsetsToLink = (offsets: Readonly<NodeOffsets>): Record<string, [number, number]> =>
  Object.fromEntries(Object.entries(offsets).map(([id, { dx, dy }]) => [id, [dx, dy]]));

const linkToOffsets = (offsets: WorkspaceLink["pos"] = {}): NodeOffsets =>
  Object.fromEntries(Object.entries(offsets).map(([id, [dx, dy]]) => [id, { dx, dy }]));

/** Only semantic inputs travel; results and worker identities are rebuilt. */
export function workspaceToLink(state: State): WorkspaceLink {
  return {
    dsl: state.dslText, dir: state.direction, ent: state.showEntangled,
    ...(state.gridTile === null ? {} : { grid: state.gridTile }),
    ...(Object.keys(state.axisTiles).length ? { gridAxes: { ...state.axisTiles } } : {}),
    snap: state.snapToGrid, axes: state.axisMode,
    views: Object.fromEntries(Object.entries(state.viewCfgs).filter(([, cfg]) =>
      !cfg.projection || !!cfg.tile || !!cfg.axes || cfg.scale !== undefined || cfg.sliders.some((v) => v !== 0))),
    pos: offsetsToLink(state.nodeOffsets),
    ...(Object.keys(state.placementOffsets).length ? { held: offsetsToLink(state.placementOffsets) } : {}),
    ...(state.arrangement ? { flow: state.arrangement.direction } : {}),
    ...(state.arrangement?.folded.length ? { fold: [...state.arrangement.folded] } : {}),
    ...(state.operationGroups.length ? {
      groups: state.operationGroups.map((group) => ({
        n: group.name, ops: [...group.nodeIds], ...(group.collapsed ? { c: true as const } : {}),
      })),
    } : {}),
    sel: selectionToLink(state.selection),
    ...planToLink(state),
  };
}

export function linkToRestore(link: WorkspaceLink): WorkspaceRestore {
  return {
    dsl: link.dsl, direction: link.dir, showEntangled: link.ent === true,
    gridTile: link.grid ?? null, ...(link.gridAxes ? { axisTiles: link.gridAxes } : {}), snapToGrid: link.snap !== false, axisMode: link.axes ?? "numeric",
    viewCfgs: link.views,
    nodeOffsets: linkToOffsets(link.pos), ...(link.held ? { placementOffsets: linkToOffsets(link.held) } : {}),
    ...(link.flow || Object.keys(link.pos ?? {}).length
      ? { arrangement: { direction: link.flow ?? "LR" as const, folded: link.fold ?? [] } } : {}),
    ...(link.groups ? { operationGroups: readGroups(link.groups) ?? [] } : {}),
    parts: link.sel?.map((p) => ({
      tensorId: p.t,
      box: p.box.map(([lo, hi]) => ({ lo, hi })),
      ...(p.h !== undefined ? { hue: p.h } : {}),
    })) ?? null,
    planTiles: link.plan,
    planLinks: link.planLinks,
    keptLinks: link.keptLinks,
    ...(link.steps ? { planSteps: decodeSteps(link.steps) } : {}),
    ...(link.keptSteps ? { keptSteps: link.keptSteps.map(decodeSteps) } : {}),
    ...(link.budget
      ? { planBudget: { stepBytes: link.budget.s, ...(link.budget.a === undefined ? {} : { accumulatorBytes: link.budget.a }) } }
      : {}),
    ...(link.rates
      ? {
          planRates: {
            ...(link.rates.f === undefined ? {} : { flopsPerSecond: link.rates.f }),
            ...(link.rates.b === undefined ? {} : { bytesPerSecond: link.rates.b }),
            ...(link.rates.n === undefined ? {} : { sms: link.rates.n }),
          },
        }
      : {}),
    planTask: link.task ? { tensorId: link.task.t, coord: link.task.at } : null,
    keptTilings: link.kept,
    planView: link.tab === "plan",
  };
}

/** What Share can hand over: a URL, or the length that keeps it from being one. */
export type ShareTarget =
  | { kind: "link"; url: string }
  | { kind: "too-long"; length: number; limit: number };

/**
 * A shareable URL, or the reason there is none. A workspace too long for a
 * link is not copied in some other form: the reader expects a link on the
 * clipboard, and is told to download the workspace file instead.
 */
export function shareTarget(origin: string, pathname: string, state: WorkspaceLink): ShareTarget {
  const hash = encodeWorkspace(state);
  return hash.length > MAX_HASH_LENGTH
    ? { kind: "too-long", length: hash.length, limit: MAX_HASH_LENGTH }
    : { kind: "link", url: `${origin}${pathname}#s=${hash}` };
}
