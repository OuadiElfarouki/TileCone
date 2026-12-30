import React from "react";
import { useStore } from "../../state/store";
import { frameCountText, frameLabelContent, type FrameLabel } from "../../view/graph/frame-label";
import type { PlacedFrame } from "../../view/graph/frames";
import { overviewTextScale } from "../../view/graph/overview-labels";
import { unitMark } from "../../view/operation-marks";
import { activeCanvasTool } from "../../view/workspace";
import { CanvasGroupName } from "./CanvasGroupName";
import { labelSelector } from "./focus-when-drawn";
import { nodeStateClass, nodeStateHint, nodeStateLabel, type NodeState } from "../../view/graph/node-state";
import type { useOperationMarking } from "./useOperationMarking";
import type { useGraphGestures } from "./useGraphGestures";

type Marking = ReturnType<typeof useOperationMarking>;
type Gestures = ReturnType<typeof useGraphGestures>;

/** What a move of a frame is keyed by, beside the scene's node keys. */
export const frameMoveKey = (key: string) => `frame:${key}`;

/**
 * The frames around unfolded groups, drawn behind the nodes and connectors. A
 * frame's body takes no pointer, so cards, tiles, panning and node gestures work
 * through it. Its label is the group's handle on the canvas, with the gestures
 * and states of a folded group's node: a click selects the group, Ctrl/Cmd-click
 * and Shift-click mark its operations, and right-click opens the group menu, which
 * folds it. Rename group chosen from the canvas edits the name in place.
 *
 * The label also moves the group as a block, everything the frame holds, as a
 * node moves: with Arrange or a Ctrl/Cmd-drag, and by the arrows under the
 * Arrange tool. Only the label does: the frame's empty area is canvas under either
 * tool, so a press there pans or lets the selection go.
 */
export function GroupFrames({
  frames, labels, placed, viewScale, hot, nodeHandlers, dragFollow, movingNode, blockedNode, hint,
}: {
  frames: readonly PlacedFrame[];
  labels: readonly FrameLabel[];
  /** Where the overview solver put each label, when the view is zoomed out. */
  placed: ReadonlyMap<string, { x: number; w: number }>;
  viewScale: number;
  /** Whether any of these operations takes part in the current answer. */
  hot: (unit: readonly string[]) => boolean;
  nodeHandlers: Marking["nodeHandlers"];
  /** What follows a press that started a move: the handle that took the press holds the pointer. */
  dragFollow: Gestures["dragFollow"];
  /** The move in progress and the last one refused, by move key (`frameMoveKey` for a frame). */
  movingNode: string | null;
  blockedNode: string | null;
  /** The marking gestures, for the tooltip; empty where nothing can be marked. */
  hint: string;
}): React.ReactElement {
  const groups = useStore((s) => s.operationGroups);
  const marks = useStore((s) => s.operationMarks);
  const selectedGroup = useStore((s) => s.selectedGroup);
  const selectedOp = useStore((s) => s.selectedOp);
  const renamingGroup = useStore((s) => s.renamingGroup);
  const setSelectedGroup = useStore((s) => s.setSelectedGroup);
  const arranging = useStore((s) => activeCanvasTool(s) === "arrange");
  const labelByKey = new Map(labels.map((label) => [label.key, label]));

  return (
    <>
      {frames.map(({ key, rect, nodes }) => {
        const label = labelByKey.get(key);
        const group = groups.find((candidate) => candidate.nodeIds[0] === key);
        if (!label || !group) return null;
        const unit = group.nodeIds;
        const { name, count, box } = label;
        const at = placed.get(key) ?? { x: label.request.rect.x, w: label.request.rect.w };
        const content = frameLabelContent({ ...box, w: at.w }, name, count);
        const selected = selectedGroup === key;
        const state: NodeState = {
          hot: hot(unit), selected, containsSelected: selectedOp !== null && unit.includes(selectedOp),
          moving: movingNode === frameMoveKey(key), blocked: blockedNode === frameMoveKey(key), mark: unitMark(marks, unit),
        };
        const renaming = renamingGroup?.surface === "canvas" && renamingGroup.key === key;
        const select = () => setSelectedGroup(key);
        const handlers = nodeHandlers(frameMoveKey(key), { kind: "group", unit, select, moves: nodes });
        return (
          <div
            key={key}
            className={`group-frame${nodeStateClass(state)}`}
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
              aria-label={`${name} group, ${count} operations, unfolded${nodeStateLabel(state)}`}
              aria-keyshortcuts={`Enter Space Control+Enter Meta+Enter Shift+Enter Shift+F10${
                arranging ? " ArrowUp ArrowDown ArrowLeft ArrowRight" : ""}`}
              title={`${name}: ${frameCountText(count)}${nodeStateHint(state)}${hint}`}
              {...handlers}
              {...dragFollow}
            >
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
