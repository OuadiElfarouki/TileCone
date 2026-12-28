import React from "react";
import { useStore } from "../../state/store";
import { frameCountText, frameLabelContent, type FrameLabel } from "../../view/graph/frame-label";
import type { PlacedFrame } from "../../view/graph/frames";
import { overviewTextScale } from "../../view/graph/overview-labels";
import { unitMark } from "../../view/operation-marks";
import { graphIsInteractive } from "../../view/workspace";
import { CanvasGroupName } from "./CanvasGroupName";
import { focusWhenDrawn } from "./focus-when-drawn";
import type { useOperationMarking } from "./useOperationMarking";

type Marking = ReturnType<typeof useOperationMarking>;

export const labelSelector = (key: string) => `.group-frame-label[data-group="${CSS.escape(key)}"]`;

/**
 * The frames around unfolded groups, drawn behind the nodes and connectors. A
 * frame's body takes no pointer, so cards, tiles, panning and node gestures work
 * through it. Its label is the group's handle on the canvas, with the gestures
 * and states of a folded group's node: a click selects the group, Ctrl/Cmd-click
 * and Shift-click mark its operations, right-click opens the group menu, and the
 * arrow folds it. Rename group chosen from the canvas edits the name in place.
 */
export function GroupFrames({ frames, labels, placed, viewScale, hot, nodeHandlers, markingKeyDown, hint }: {
  frames: readonly PlacedFrame[];
  labels: readonly FrameLabel[];
  /** Where the overview solver put each label, when the view is zoomed out. */
  placed: ReadonlyMap<string, { x: number; w: number }>;
  viewScale: number;
  /** Whether any of these operations takes part in the current answer. */
  hot: (unit: readonly string[]) => boolean;
  nodeHandlers: Marking["nodeHandlers"];
  markingKeyDown: Marking["markingKeyDown"];
  /** The marking gestures, for the tooltip; empty where nothing can be marked. */
  hint: string;
}): React.ReactElement {
  const groups = useStore((s) => s.operationGroups);
  const marks = useStore((s) => s.operationMarks);
  const selectedGroup = useStore((s) => s.selectedGroup);
  const selectedOp = useStore((s) => s.selectedOp);
  const renamingGroup = useStore((s) => s.renamingGroup);
  const setSelectedGroup = useStore((s) => s.setSelectedGroup);
  const toggleOperationGroup = useStore((s) => s.toggleOperationGroup);
  const labelByKey = new Map(labels.map((label) => [label.key, label]));

  return (
    <>
      {frames.map(({ key, rect }) => {
        const label = labelByKey.get(key);
        const group = groups.find((candidate) => candidate.nodeIds[0] === key);
        if (!label || !group) return null;
        const unit = group.nodeIds;
        const { name, count, box } = label;
        const at = placed.get(key) ?? { x: label.request.rect.x, w: label.request.rect.w };
        const content = frameLabelContent({ ...box, w: at.w }, name, count);
        const selected = selectedGroup === key;
        const containsSelected = !selected && selectedOp !== null && unit.includes(selectedOp);
        const mark = unitMark(marks, unit);
        const renaming = renamingGroup?.surface === "canvas" && renamingGroup.key === key;
        const select = () => setSelectedGroup(key);
        return (
          <div
            key={key}
            className={`group-frame${hot(unit) ? "" : " dim"}${
              selected ? " selected" : containsSelected ? " contains-selected" : ""}${
              mark === "all" ? " marked" : mark === "some" ? " marked-some" : ""}`}
            data-group={key}
            style={{
              left: rect.x, top: rect.y, width: rect.w, height: rect.h,
              "--label-scale": overviewTextScale(viewScale),
            } as React.CSSProperties}
          >
            <div
              className="group-frame-label"
              data-group={key}
              data-unit={unit.join(" ")}
              style={{
                left: at.x - rect.x, top: box.y - rect.y, height: box.h, fontSize: box.font,
                // A name being edited takes all the room the frame gives it.
                width: renaming ? Math.max(box.w, content.w) : content.w,
              }}
              tabIndex={0}
              role="group"
              aria-label={`${name} group, ${count} operations, unfolded${
                selected ? ", selected" : containsSelected ? ", contains the selected operation" : ""}${
                mark === "all" ? ", marked" : mark === "some" ? ", partly marked" : ""}`}
              aria-keyshortcuts="Enter Space Control+Enter Meta+Enter Shift+Enter Shift+F10"
              title={`${name}: ${frameCountText(count)}${containsSelected ? "\ncontains the selected operation" : ""}${hint}\nthe arrow folds it`}
              onKeyDown={(e) => {
                if (!graphIsInteractive(useStore.getState())) return;
                if (e.target !== e.currentTarget) return;
                if (markingKeyDown(e, unit)) return;
                if (e.key !== "Enter" && e.key !== " ") return;
                e.preventDefault();
                e.stopPropagation();
                select();
              }}
              {...nodeHandlers(key, { unit, select, group: true, fixed: true })}
            >
              {/* Blocked from selecting the group as a folded group's arrow is,
                  through the shared `expand-btn` class. */}
              {box.legible && (
                <button
                  className="expand-btn frame-fold"
                  title={`fold ${name}`}
                  aria-label={`fold ${name}`}
                  onClick={(e) => {
                    e.stopPropagation();
                    if (!graphIsInteractive(useStore.getState())) return;
                    toggleOperationGroup(key);
                    // The folded node takes focus from the arrow, which goes with the frame.
                    focusWhenDrawn(`.group-node[data-group="${CSS.escape(key)}"]`, e.currentTarget);
                  }}
                >
                  ▾
                </button>
              )}
              {renaming ? (
                <CanvasGroupName groupKey={key} name={name} onEnd={(refocus) => {
                  if (refocus) requestAnimationFrame(() => document.querySelector<HTMLElement>(labelSelector(key))?.focus());
                }} />
              ) : (
                <>
                  {(content.text === "full" || content.text === "name" || content.text === "clipped") && (
                    <span className="frame-name">{name}</span>
                  )}
                  {(content.text === "full" || content.text === "count") && (
                    <span className="frame-count">{frameCountText(count)}</span>
                  )}
                </>
              )}
            </div>
          </div>
        );
      })}
    </>
  );
}
