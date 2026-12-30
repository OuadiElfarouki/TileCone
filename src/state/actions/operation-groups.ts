import type { ResolvedGraph } from "../../core/graph";
import { operationGroupsFit, operationGroupSelection, selectedGroupGone, type OperationGroup } from "../../view/operation-groups";
import { graphIsInteractive } from "../../view/workspace";
import { groupNodeId } from "../../view/graph/collapse";
import { nodeKey } from "../../view/graph/graph-scene";
import { withoutOffset } from "../../view/graph/node-layout";
import { recordWorkspace } from "../history";
import {
  drawnUnits, foldedGroupUnits, liveSeed, marksWithout, NO_MARKS, rangeMarks, rectangleMarks, seededMarks, toggledMarks,
} from "../../view/operation-marks";
import type { GetState, SetState, State } from "../types";

export function operationGroupActions(set: SetState, get: GetState): Pick<
  State, "createOperationGroup" | "renameOperationGroup" | "toggleOperationGroup" | "ungroupOperations"
  | "seedOperationMarks" | "toggleOperationMarks" | "markOperationRange" | "markOperations"
  | "clearOperationMarks" | "setRenamingGroup" | "setGroupPlacement"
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
        const selection = operationGroupSelection(graph, groups, nodeIds, get().drawnFolds);
        if (selection.reason) return groups;
        return [...groups, { name: label, nodeIds: selection.nodeIds, collapsed: false }];
      });
      /* A group's node is keyed by its first operation, so a group ungrouped after
         its node was moved leaves an offset that a new group starting at the same
         operation would take over. The new group starts where the layout puts it. */
      const groups = get().operationGroups;
      if (groups === before) return;
      // The marks became the group, drawn in a frame where its members are.
      const created = groups[groups.length - 1];
      set({ operationMarks: NO_MARKS, groupPlacement: { kind: "create", key: created.nodeIds[0], nodeIds: created.nodeIds } });
      const key = nodeKey("op", groupNodeId(groups[groups.length - 1].nodeIds[0]));
      // Either part of a displacement can be there without the other.
      const { nodeOffsets, placementOffsets } = get();
      if (key in nodeOffsets || key in placementOffsets)
        set({ nodeOffsets: withoutOffset(nodeOffsets, key), placementOffsets: withoutOffset(placementOffsets, key) });
    },
    renameOperationGroup: (firstNodeId, name) => {
      const label = name.trim();
      if (label) changeGroup(firstNodeId, (group) => label === group.name ? group : { ...group, name: label });
    },
    toggleOperationGroup: (firstNodeId) => {
      const before = get().operationGroups;
      changeGroup(firstNodeId, (group) => ({ ...group, collapsed: !group.collapsed }));
      const group = get().operationGroups.find((item) => item.nodeIds[0] === firstNodeId);
      // Folding hides the members' rows, and a mark the reader cannot see would
      // still join the next group; the folded node is marked as a whole instead.
      if (get().operationGroups === before || !group) return;
      set({ groupPlacement: { kind: group.collapsed ? "fold" : "unfold", key: firstNodeId, nodeIds: group.nodeIds } });
      if (group.collapsed) set({ operationMarks: marksWithout(get().operationMarks, group.nodeIds) });
    },
    /* The group node's offset stays: undo brings the group back to where it was
       moved, and restoring a workspace drops an offset whose group is gone. */
    ungroupOperations: (firstNodeId) => {
      const before = get().operationGroups;
      const gone = before.find((group) => group.nodeIds[0] === firstNodeId);
      changeGroup(firstNodeId, () => null);
      if (get().operationGroups !== before && gone) set({
        operationMarks: NO_MARKS, renamingGroup: null,
        groupPlacement: { kind: "ungroup", key: firstNodeId, nodeIds: gone.nodeIds },
      });
    },
    seedOperationMarks: (unit) => set({ operationMarks: seededMarks(unit) }),
    toggleOperationMarks: (unit) => {
      const { resolved, operationMarks, selectedOp } = get();
      if (resolved) set({ operationMarks: toggledMarks(resolved, liveSeed(operationMarks, selectedOp), unit) });
    },
    markOperationRange: (unit, add, surface) => {
      const { resolved, operationGroups, drawnFolds, operationMarks, selectedOp } = get();
      if (!resolved) return;
      const units = surface === "canvas"
        ? drawnUnits(resolved, operationGroups, drawnFolds) : foldedGroupUnits(operationGroups);
      set({ operationMarks: rangeMarks(resolved, units, liveSeed(operationMarks, selectedOp), unit, add) });
    },
    markOperations: (ids, add) =>
      set({ operationMarks: rectangleMarks(foldedGroupUnits(get().operationGroups), get().operationMarks, ids, add) }),
    clearOperationMarks: (dismiss = false) => {
      const marks = get().operationMarks;
      if (dismiss) { if (marks !== NO_MARKS) set({ operationMarks: NO_MARKS }); }
      else if (marks.ids.length) set({ operationMarks: { ...marks, ids: [] } });
    },
    setRenamingGroup: (renamingGroup) => set({ renamingGroup }),
    setGroupPlacement: (groupPlacement) => set({ groupPlacement }),
  };
}
