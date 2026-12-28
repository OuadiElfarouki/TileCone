/**
 * What a collapsed group's node says about the tensors it hides.
 *
 * A collapsed group is a black box the reader chose, so the app never opens it to
 * show the answer. Its node accounts for the hidden tensors instead: how many take
 * part in the current answer, how each does, and which of their regions are
 * over-approximations. The canvas draws these; it does not decide them.
 */
import type { ResolvedGraph } from "../../core/graph";
import type { Region } from "../../core/region";
import { visibleApproximation } from "../tensor/gesture";
import { foldsWithinGroups } from "./collapse";
import { foldTargets } from "./folds";

/** Why a tensor takes part in the current answer. Backward and forward stay apart,
 * since a hidden tensor's direction is what its group node cannot otherwise show. */
export const TENSOR_ROLES = [
  "selected tile", "backward dependency", "forward dependency", "entangled",
  "plan task", "plan reads", "plan computes", "plan tiles", "replay",
] as const;
export type TensorRole = (typeof TENSOR_ROLES)[number];

/** Roles that describe how the workspace is set up rather than the question being
 * asked. A tensor the plan tiles is not reached by the inspected task for that, so
 * it is listed on the node's tooltip but does not count as active: a dimmed group
 * would otherwise report active hidden tensors. */
export const CONFIGURED_ROLES: ReadonlySet<TensorRole> = new Set<TensorRole>(["plan tiles"]);

/** Each tensor's roles, in the order of `TENSOR_ROLES` whatever order the sources
 * come in, so a tooltip reads the same way on every node. */
export function tensorRoles(sources: Partial<Record<TensorRole, Iterable<string>>>): Map<string, TensorRole[]> {
  const roles = new Map<string, TensorRole[]>();
  for (const role of TENSOR_ROLES)
    for (const id of sources[role] ?? []) {
      const held = roles.get(id) ?? [];
      if (!held.includes(role)) roles.set(id, [...held, role]);
    }
  return roles;
}

/** A tensor's roles that place it in the current answer. */
export const activeRoles = (roles: readonly TensorRole[] | undefined): TensorRole[] =>
  (roles ?? []).filter((role) => !CONFIGURED_ROLES.has(role));

/** The hidden tensors that take part in the current answer, in their given order. */
export const activeHidden = (
  hidden: readonly string[], roles: ReadonlyMap<string, readonly TensorRole[]>
): string[] => hidden.filter((id) => activeRoles(roles.get(id)).length > 0);

/** What a collapsed group node says in its tooltip: what it stands for, then each
 * active hidden tensor and how it takes part, then the hidden tensors the plan
 * tiles, then those whose region is an over-approximation. The active count is
 * followed by exactly the tensors it counts. */
export function groupNodeTitle(
  name: string, operations: number, hidden: readonly string[],
  roles: ReadonlyMap<string, readonly TensorRole[]>, tensorName: (id: string) => string,
  approximate: ReadonlySet<string> = new Set()
): string {
  const active = activeHidden(hidden, roles);
  const configured = hidden.filter((id) => roles.get(id)?.some((role) => CONFIGURED_ROLES.has(role)));
  const inexact = hidden.filter((id) => approximate.has(id));
  return [
    name,
    `${operations} operation${operations === 1 ? "" : "s"}`,
    `${hidden.length} internal tensor${hidden.length === 1 ? "" : "s"}`,
    ...(active.length ? [`${active.length} active hidden tensor${active.length === 1 ? "" : "s"}`] : []),
    ...active.map((id) => `${tensorName(id)}  ${activeRoles(roles.get(id)).join(", ")}`),
    ...(configured.length ? [`tiled by the plan: ${configured.map(tensorName).join(", ")}`] : []),
    ...(inexact.length
      ? [`${inexact.map(tensorName).join(", ")} ${inexact.length === 1 ? "is" : "are"} highlighted by an over-approximation`]
      : []),
  ].join("\n");
}

/**
 * The tensors among `ids` whose highlighted region is an over-approximation, given
 * every region drawn for them. Only the node hiding a tensor can say so, since its
 * card is not drawn.
 */
export function approximateTensors(
  ids: Iterable<string>, regions: Iterable<{ tensorId: string; region: Region | undefined }>
): Set<string> {
  const byTensor = new Map<string, (Region | undefined)[]>();
  for (const { tensorId, region } of regions) byTensor.set(tensorId, [...(byTensor.get(tensorId) ?? []), region]);
  return new Set([...ids].filter((id) => visibleApproximation(...(byTensor.get(id) ?? [])).approximate));
}

/**
 * A collapsed group's overview label, without the over-approximation mark the
 * caller appends. Under space pressure the active count outranks the name, and
 * the name outranks the operation count: the count is static, the active count
 * changes with the question being asked. `full` is tried first, `short` where it
 * has no room.
 */
export function groupOverviewText(name: string, operations: number, active: number): { full: string; short: string } {
  return active > 0
    ? { full: `${name} · ${active} active`, short: `${active} active` }
    : { full: name, short: `${operations} ops` };
}

/**
 * The fold control's counts, from what the drawing can show rather than from every
 * fold target. A fold that crosses a group boundary is never drawn, and one inside a
 * collapsed group changes nothing visible, so neither is offered or counted. The
 * stored fold preference keeps them, so they return when the group is expanded or
 * removed.
 */
export function foldCounts(
  graph: ResolvedGraph,
  groups: readonly { nodeIds: readonly string[] }[],
  drawnFolded: readonly string[],
  groupHidden: Iterable<string>
): { available: number; folded: number } {
  const inGroups = new Set(groupHidden);
  return {
    available: foldsWithinGroups(graph, [...foldTargets(graph).keys()], groups).filter((id) => !inGroups.has(id)).length,
    folded: drawnFolded.filter((id) => !inGroups.has(id)).length,
  };
}
