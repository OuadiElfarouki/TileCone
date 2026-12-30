import React, { useEffect, useMemo, useRef, useState } from "react";
import { useStore } from "../../state/store";
import { markPreview, NO_PREVIEW, type MarkPreview } from "../../view/graph/marking";
import { pressGesture, type PressKeys } from "../../view/canvas-gestures";
import { unitMark } from "../../view/operation-marks";
import { graphIsInteractive } from "../../view/workspace";
import { useOptionsMenu, type OptionsMenuState } from "../chrome/OptionsMenu";
import { useOperationGroupMenu, type OperationGroupAction } from "../hooks/useOperationGroupMenu";
import { clickHasPress, isPrimaryPress } from "../pointer";
import { canvasGroupFocus } from "./focus-when-drawn";
import type { useGraphGestures } from "./useGraphGestures";
import type { MenuHandlers, MenuSpec } from "../../view/menu";

/** Under Tiles a press anywhere on an operation selects it, except on
 * the substitute button, a folded chain's count and a group's name field, which
 * own their presses. Under Arrange the node's contents stop taking the
 * pointer, so the whole box moves it. */
const OPERATION_SELECT_BLOCKERS = ".expand-btn, .fold-btn, input";

/** @internal DOM-light hit-test seam for the node gesture tests. */
export function canSelectOperation(target: unknown): boolean {
  if (!target || typeof (target as { closest?: unknown }).closest !== "function") return true;
  return !(target as { closest: (selector: string) => unknown }).closest(OPERATION_SELECT_BLOCKERS);
}

const inField = (target: unknown): boolean =>
  !!target && typeof (target as { closest?: unknown }).closest === "function" &&
  !!(target as { closest: (selector: string) => unknown }).closest("input");

const NO_IDS: readonly string[] = [];

/** A drawn node the reader can mark: the operations it stands for, and what a
 * plain click on it does. A click on an `operation` node, which a fold node is
 * too, probes it, clears the marks and seeds the next ones; a click on a `group`,
 * folded or framed, selects the group and leaves the marks alone. */
export type MarkTarget = {
  kind: "operation" | "group";
  unit: readonly string[];
  select: () => void;
  /** What a drag moves when not the node alone: a frame moves everything it holds. */
  moves?: readonly string[];
};

type NodeMoves = Pick<ReturnType<typeof useGraphGestures>, "startNodeDrag" | "nudgeNode" | "clearBlocked">;

/**
 * Marking operations on the canvas, as the Operations list does, on the same
 * marks in the store: Ctrl/Cmd-click toggles a node's operations, Shift-click
 * marks the operations on a path from the anchor, right-click opens the group
 * menu for the marks or the node. A modified press may also be the start of a
 * borrowed move; it marks only if released inside the click slop.
 *
 * All of these arrange the graph, so each chooses Arrange when made under Tiles.
 *
 * `nodeHandlers` is every gesture a node takes, by pointer and by keyboard, so an
 * operation, a fold node, a folded group and a frame's label cannot differ in one.
 */
export function useOperationMarking({ startNodeDrag, nudgeNode, clearBlocked }: NodeMoves): {
  preview: MarkPreview;
  menu: OptionsMenuState;
  groupMenu: { spec: MenuSpec<OperationGroupAction>; handlers: MenuHandlers<OperationGroupAction> };
  nodeHandlers: (key: string, target: MarkTarget) => Pick<React.HTMLAttributes<HTMLElement>,
    "onPointerDownCapture" | "onPointerDown" | "onClick" | "onContextMenu" | "onKeyDown" | "onBlur">;
} {
  const interactive = useStore(graphIsInteractive);
  const resolved = useStore((s) => s.resolved);
  const groups = useStore((s) => s.operationGroups);
  const drawnFolds = useStore((s) => s.drawnFolds);
  const marks = useStore((s) => s.operationMarks);
  const seedOperationMarks = useStore((s) => s.seedOperationMarks);
  const menu = useOptionsMenu(interactive);
  const [menuIds, setMenuIds] = useState<readonly string[]>(NO_IDS);
  const groupMenu = useOperationGroupMenu(menuIds, "canvas", canvasGroupFocus);
  /** Whether the last press was taken by a node drag, whose release has already
   * decided what the press meant; the click that follows it then does nothing. A
   * cancelled drag may be followed by no click, so this can outlive its press. */
  const pressTaken = useRef(false);
  /** The keys held at the press, which decide what its click does. */
  const pressKeys = useRef<PressKeys | null>(null);

  // Checking whether the marks can form a group walks the graph, so it runs when
  // the marks or the groups change, not on every probe or cone change.
  const preview = useMemo(
    () => resolved ? markPreview(resolved, groups, marks.ids, drawnFolds) : NO_PREVIEW,
    [resolved, groups, marks.ids, drawnFolds]
  );

  useEffect(() => {
    setMenuIds(NO_IDS);
    // A rename begun on the canvas belongs to the graph it began on.
    const state = useStore.getState();
    if (state.renamingGroup?.surface === "canvas") state.setRenamingGroup(null);
  }, [resolved, interactive]);
  // The menu's ids only describe the open menu.
  useEffect(() => {
    if (!menu.anchor) setMenuIds(NO_IDS);
  }, [menu.anchor]);
  // A single operation cannot form a group, so a graph of one offers no marking.
  const groupable = (resolved?.topo.length ?? 0) >= 2;
  const clickOf = (keys: PressKeys) => pressGesture(useStore.getState(), "operation", keys);

  /** Ctrl/Cmd toggles, Shift marks the range (adding with Ctrl/Cmd too). False
   * for a press without either, which is a plain click. */
  const mark = (keys: PressKeys, unit: readonly string[]): boolean => {
    if (!groupable) return false;
    const state = useStore.getState();
    const { click, add } = clickOf(keys);
    if (click === "range") state.markOperationRange(unit, add, "canvas");
    else if (click === "toggle") state.toggleOperationMarks(unit);
    else return false;
    state.arrangeNodes();
    return true;
  };
  const plain = (target: MarkTarget) => {
    // The whole node, as a Ctrl/Cmd-click on it would mark.
    if (target.kind === "operation") seedOperationMarks(target.unit);
    target.select();
    useStore.getState().arrangeNodes();
  };

  const openMenu = (e: React.MouseEvent<HTMLElement>, { kind, unit }: MarkTarget) => {
    const state = useStore.getState();
    /* The menu acts on the marks when the node is one of them, else on the node
       alone. Right-click never marks: one operation cannot form a group, so
       marking it would show a selection that nothing can act on. Marks made in the
       list can take in part of a fold node; it is drawn as marked in part, so its
       menu is the marks' too, with what keeps them from forming a group. A group's
       node or frame offers the group's own entries unless all of it is marked, as
       its Operations header does. */
    const marked = unitMark(state.operationMarks, unit);
    const onMarks = marked === "all" || (marked === "some" && kind === "operation");
    e.currentTarget.focus({ preventScroll: true });
    setMenuIds(onMarks ? state.operationMarks.ids : unit);
    if (state.renamingGroup?.surface === "canvas") state.setRenamingGroup(null);
    state.arrangeNodes();
    menu.onContextMenu(e);
  };

  /** `key` is what a drag moves: a scene key, or `frame:<group key>` with `target.moves`. */
  const nodeHandlers = (key: string, target: MarkTarget) => ({
    /* A press that the move gesture takes - the Arrange tool, or Ctrl/Cmd borrowing
       it - is decided on release: inside the click slop it was a click, and a
       modified click marks; beyond it, it moved the node and marks nothing. A
       modified press does not select, so marking leaves the probe alone. */
    onPointerDownCapture: (e: React.PointerEvent<HTMLElement>) => {
      pressTaken.current = false;
      const modifiers = { ctrlKey: e.ctrlKey, metaKey: e.metaKey, shiftKey: e.shiftKey };
      pressKeys.current = modifiers;
      if (inField(e.target)) return;
      const modified = clickOf(modifiers).click !== "select";
      const markable = canSelectOperation(e.target);
      const started = startNodeDrag(e, key, (dragged) => {
        if (dragged) return;
        if (!modified) plain(target);
        else if (markable) mark(modifiers, target.unit);
      }, target.moves);
      if (!started) return;
      pressTaken.current = true;
      // Moving a node selects it, so the list shows which one is being placed.
      if (!modified) target.select();
    },
    onPointerDown: (e: React.PointerEvent<HTMLElement>) => {
      if (!graphIsInteractive(useStore.getState())) return;
      if (!isPrimaryPress(e) || !canSelectOperation(e.target)) return;
      e.preventDefault();
      e.stopPropagation();
      // A modified press marks on its click; it neither probes nor pans.
      if (clickOf(e).click !== "select") return;
      plain(target);
    },
    onClick: (e: React.MouseEvent<HTMLElement>) => {
      if (!graphIsInteractive(useStore.getState())) return;
      if (!canSelectOperation(e.target)) return;
      e.stopPropagation();
      // A click without a press has only its own keys, and no drag has decided it.
      const pressed = clickHasPress(e);
      const taken = pressed && pressTaken.current, keys = (pressed && pressKeys.current) || e;
      pressTaken.current = false;
      pressKeys.current = null;
      if (taken) return;
      if (!mark(keys, target.unit)) plain(target);
    },
    onContextMenu: (e: React.MouseEvent<HTMLElement>) => {
      if (!graphIsInteractive(useStore.getState()) || inField(e.target)) return;
      e.stopPropagation();
      /* macOS turns Ctrl-click into a context menu event on the primary button
         and sends no click. Where no borrowed move took the press (which blocks
         this event, see the canvas), it is handled as the Ctrl-click it was. */
      if (e.ctrlKey && e.button === 0) {
        e.preventDefault();
        if (canSelectOperation(e.target)) mark(e, target.unit);
        return;
      }
      if (!groupable) {
        e.preventDefault();
        return;
      }
      openMenu(e, target);
    },
    /* Enter and Space are the plain click, Ctrl/Cmd+Enter and Shift+Enter the
       marking clicks, and the arrows move the node under Arrange. Shift+F10 and the
       context-menu key raise the context menu event, handled as a right-click. */
    onKeyDown: (e: React.KeyboardEvent<HTMLElement>) => {
      if (!graphIsInteractive(useStore.getState()) || e.target !== e.currentTarget) return;
      if (e.key !== "Enter" && e.key !== " ") {
        nudgeNode(e, key, { select: target.select, moving: target.moves });
        return;
      }
      e.preventDefault();
      e.stopPropagation();
      // A drag in progress holds the marks and the selection it began with.
      if (useStore.getState().dragging) return;
      if (e.key !== "Enter" || !mark(e, target.unit)) plain(target);
    },
    onBlur: () => clearBlocked(key),
  });

  return { preview, menu, groupMenu, nodeHandlers };
}

