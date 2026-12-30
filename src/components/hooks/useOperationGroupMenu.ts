import { useMemo } from "react";
import type { ResolvedGraph } from "../../core/graph";
import type { MenuHandlers, MenuSpec } from "../../view/menu";
import { nextGroupName, operationGroupSelection, type OperationGroup } from "../../view/operation-groups";
import { useStore } from "../../state/store";

export type OperationGroupAction = "group" | "disclosure" | "rename" | "ungroup";

/** Where a menu was opened, which is where its rename happens. */
export type OperationGroupSurface = "list" | "canvas";

/**
 * The group menu for `ids`: what it offers and whether each entry applies. The
 * Operations list and the canvas show the same menu, so a selection gets the
 * same answer, with the same reason, on either surface. `group` is the group
 * that holds every id, which the other entries act on.
 */
export function operationGroupMenuSpec(
  graph: ResolvedGraph, groups: readonly OperationGroup[], ids: readonly string[], drawnFolds: readonly string[] = []
): { spec: MenuSpec<OperationGroupAction>; group: OperationGroup | undefined } {
  const reason = operationGroupSelection(graph, groups, ids, drawnFolds).reason;
  const group = ids.length ? groups.find((item) => ids.every((id) => item.nodeIds.includes(id))) : undefined;
  const oneGroup = "Select operations from one group";
  const spec: MenuSpec<OperationGroupAction> = [
    { kind: "action", id: "group", label: "Group", disabled: !!reason,
      title: reason ?? "Group the selected operations" },
    // "Fold", as the canvas folds view chains: one verb for drawing operations as one node.
    { kind: "action", id: "disclosure", label: group?.collapsed ? "Unfold on canvas" : "Fold on canvas",
      disabled: !group,
      title: group ? (group.collapsed ? "Draw its operations and tensors again, and list them here"
        : "Fold its operations and inner tensors into one node, and fold its rows here") : oneGroup },
    { kind: "action", id: "rename", label: "Rename group", disabled: !group,
      title: group ? "Rename this group" : oneGroup },
    { kind: "action", id: "ungroup", label: "Ungroup", disabled: !group,
      title: group ? "Ungroup these operations" : oneGroup },
  ];
  return { spec, group };
}

/** Where focus goes when an entry removes what the menu was opened on. */
export type GroupFocus = {
  /** Given the first operation of the group that was ungrouped. */
  ungrouped?: (firstId: string) => void;
  /** Given the group's key, and whether it is folded now. */
  disclosed?: (key: string, folded: boolean) => void;
};

/**
 * The group menu for `ids` with its handlers, for `OptionsMenu`. Group and
 * Rename open the group's name for editing on `surface`, the one the menu was
 * chosen from.
 */
export function useOperationGroupMenu(
  ids: readonly string[], surface: OperationGroupSurface, focus: GroupFocus = {}
): { spec: MenuSpec<OperationGroupAction>; handlers: MenuHandlers<OperationGroupAction> } {
  const resolved = useStore((s) => s.resolved);
  const groups = useStore((s) => s.operationGroups);
  const drawnFolds = useStore((s) => s.drawnFolds);
  // Memoized because the owners re-render on every probe and cone change, which
  // leave the menu alone, and checking a selection walks the graph.
  const { spec, group } = useMemo(() => resolved
    ? operationGroupMenuSpec(resolved, groups, ids, drawnFolds)
    : { spec: [], group: undefined }, [resolved, groups, ids, drawnFolds]);

  const handlers: MenuHandlers<OperationGroupAction> = {
    action: {
      group: () => {
        const state = useStore.getState();
        if (!state.resolved) return;
        const current = operationGroupSelection(state.resolved, state.operationGroups, ids, state.drawnFolds);
        if (current.reason) return;
        state.createOperationGroup(current.nodeIds, nextGroupName(state.operationGroups));
        // The group gets a default name at once; its name opens for editing only
        // if the store accepted it.
        const key = current.nodeIds[0];
        if (useStore.getState().operationGroups.some((item) => item.nodeIds[0] === key))
          state.setRenamingGroup({ key, surface });
      },
      disclosure: () => {
        if (!group) return;
        useStore.getState().toggleOperationGroup(group.nodeIds[0]);
        focus.disclosed?.(group.nodeIds[0], !group.collapsed);
      },
      rename: () => {
        if (group) useStore.getState().setRenamingGroup({ key: group.nodeIds[0], surface });
      },
      ungroup: () => {
        if (!group) return;
        const firstId = group.nodeIds[0];
        useStore.getState().ungroupOperations(firstId);
        focus.ungrouped?.(firstId);
      },
    },
    choice: {},
  };
  return { spec, handlers };
}
