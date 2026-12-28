import type { ResolvedGraph } from "../../core/graph";
import { operationGroupsFit, operationGroupSelection, type OperationGroup } from "../../view/operation-groups";
import { graphIsInteractive } from "../../view/workspace";
import { recordWorkspace } from "../history";
import type { GetState, SetState, State } from "../types";

export function operationGroupActions(set: SetState, get: GetState): Pick<
  State, "createOperationGroup" | "renameOperationGroup" | "toggleOperationGroup" | "ungroupOperations"
> {
  /* Disclosure is how the list is read, like a collapsed panel, so it is saved
     with the workspace but is not an undo step: Ctrl+Z after expanding a group
     undoes the last edit instead. */
  const edit = (change: (groups: readonly OperationGroup[], graph: ResolvedGraph) => readonly OperationGroup[], record = true) => {
    const state = get();
    if (!state.resolved || !graphIsInteractive(state)) return;
    const operationGroups = change(state.operationGroups, state.resolved);
    if (operationGroups !== state.operationGroups && operationGroupsFit(state.resolved, operationGroups))
      set({ operationGroups, ...(record ? { workspaceHistory: recordWorkspace(state) } : {}) });
  };

  const changeGroup = (firstNodeId: string, change: (group: OperationGroup) => OperationGroup | null, record = true) =>
    edit((groups) => {
      const index = groups.findIndex((group) => group.nodeIds[0] === firstNodeId);
      if (index < 0) return groups;
      const current = groups[index];
      const next = change(current);
      if (next === current) return groups;
      return [...groups.slice(0, index), ...(next ? [next] : []), ...groups.slice(index + 1)];
    }, record);

  return {
    createOperationGroup: (nodeIds, name) => {
      const label = name.trim();
      if (!label) return;
      edit((groups, graph) => {
        const selection = operationGroupSelection(graph, groups, nodeIds);
        if (selection.reason) return groups;
        return [...groups, { name: label, nodeIds: selection.nodeIds, collapsed: false }];
      });
    },
    renameOperationGroup: (firstNodeId, name) => {
      const label = name.trim();
      if (label) changeGroup(firstNodeId, (group) => label === group.name ? group : { ...group, name: label });
    },
    toggleOperationGroup: (firstNodeId) =>
      changeGroup(firstNodeId, (group) => ({ ...group, collapsed: !group.collapsed }), false),
    ungroupOperations: (firstNodeId) => changeGroup(firstNodeId, () => null),
  };
}
