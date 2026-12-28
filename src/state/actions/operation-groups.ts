import type { ResolvedGraph } from "../../core/graph";
import { operationGroupsFit, operationGroupSelection, selectedGroupGone, type OperationGroup } from "../../view/operation-groups";
import { graphIsInteractive } from "../../view/workspace";
import { groupNodeId } from "../../view/graph/collapse";
import { nodeKey } from "../../view/graph/graph-scene";
import { recordWorkspace } from "../history";
import type { GetState, SetState, State } from "../types";

export function operationGroupActions(set: SetState, get: GetState): Pick<
  State, "createOperationGroup" | "renameOperationGroup" | "toggleOperationGroup" | "ungroupOperations"
> {
  /* Every group edit is an undo step, disclosure included: collapsing a group draws
     it as one node on the canvas, which arranges the graph again, as folding does. */
  const edit = (change: (groups: readonly OperationGroup[], graph: ResolvedGraph) => readonly OperationGroup[]) => {
    const state = get();
    if (!state.resolved || !graphIsInteractive(state)) return;
    const operationGroups = change(state.operationGroups, state.resolved);
    if (operationGroups === state.operationGroups || !operationGroupsFit(state.resolved, operationGroups)) return;
    set({
      operationGroups, workspaceHistory: recordWorkspace(state),
      // A selected group that no longer exists is no longer selected.
      ...(selectedGroupGone(state.selectedGroup, operationGroups) ? { selectedGroup: null } : {}),
    });
  };

  const changeGroup = (firstNodeId: string, change: (group: OperationGroup) => OperationGroup | null) =>
    edit((groups) => {
      const index = groups.findIndex((group) => group.nodeIds[0] === firstNodeId);
      if (index < 0) return groups;
      const current = groups[index];
      const next = change(current);
      if (next === current) return groups;
      return [...groups.slice(0, index), ...(next ? [next] : []), ...groups.slice(index + 1)];
    });

  return {
    createOperationGroup: (nodeIds, name) => {
      const label = name.trim();
      if (!label) return;
      const before = get().operationGroups;
      edit((groups, graph) => {
        const selection = operationGroupSelection(graph, groups, nodeIds);
        if (selection.reason) return groups;
        return [...groups, { name: label, nodeIds: selection.nodeIds, collapsed: false }];
      });
      /* A group's node is keyed by its first operation, so a group ungrouped after
         its node was moved leaves an offset that a new group starting at the same
         operation would take over. The new group starts where the layout puts it. */
      const groups = get().operationGroups;
      if (groups === before) return;
      const key = nodeKey("op", groupNodeId(groups[groups.length - 1].nodeIds[0]));
      if (key in get().nodeOffsets) {
        const { [key]: _stale, ...rest } = get().nodeOffsets;
        set({ nodeOffsets: rest });
      }
    },
    renameOperationGroup: (firstNodeId, name) => {
      const label = name.trim();
      if (label) changeGroup(firstNodeId, (group) => label === group.name ? group : { ...group, name: label });
    },
    toggleOperationGroup: (firstNodeId) =>
      changeGroup(firstNodeId, (group) => ({ ...group, collapsed: !group.collapsed })),
    /* The group node's offset stays: undo brings the group back to where it was
       moved, and restoring a workspace drops an offset whose group is gone. */
    ungroupOperations: (firstNodeId) => changeGroup(firstNodeId, () => null),
  };
}
