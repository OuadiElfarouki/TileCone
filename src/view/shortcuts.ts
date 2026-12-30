/** One manifest drives both key matching and the visible shortcut sheet. Local
 * controls may own an action (the source editor owns Run), but neither they nor
 * the dialog restate its key or label. An entry without `keys` is a pointer
 * gesture that the sheet still has to teach; it never matches a key event. */
export type Shortcut = {
  id: string;
  label: string;
  action: string;
  keys?: readonly string[];
  alt?: boolean;
  primary?: boolean;
  shift?: boolean;
};

export const SHORTCUTS = {
  move: {
    id: "move",
    label: "Arrow keys",
    action: "move the focused tile; the stride-one axis carries across rows and panels",
    keys: ["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown"],
  },
  moveFast: {
    id: "move-fast",
    label: "Shift + arrow",
    action: "move it eight steps",
    keys: ["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown"],
    shift: true,
  },
  planBack: {
    id: "plan-back",
    label: "Alt + ←",
    action: "back to the task you followed this one from",
    keys: ["ArrowLeft"],
    alt: true,
  },
  deleteTile: {
    id: "delete-tile",
    label: "Del / Backspace",
    action: "remove the focused tile",
    /* Backspace as well as Delete: it is the key that says "remove this" on a
       laptop keyboard that has no Delete. Neither can reach a text field - the
       global bindings stand down wherever focus is typing. */
    keys: ["Delete", "Backspace"],
  },
  toggleTile: {
    id: "toggle-tile",
    label: "H",
    action: "show or hide the focused tile's needs and feeds",
    keys: ["h"],
  },
  cutTile: {
    id: "cut-tile",
    label: "Alt + drag",
    action: "cut the dragged range out of the tiles on a tensor",
  },
  markOperation: {
    id: "mark-operation",
    label: "Ctrl/Cmd + click",
    action: "mark or unmark an operation or group",
  },
  markRange: {
    id: "mark-range",
    label: "Shift + click",
    action: "mark every operation on a path between the last one clicked and this one",
  },
  markRectangle: {
    id: "mark-rectangle",
    label: "Shift + drag",
    action: "on empty canvas, mark the operations a rectangle touches",
  },
  borrowMove: {
    id: "borrow-move",
    label: "Ctrl/Cmd + drag",
    action: "move a card, operation or group without switching to arrange",
  },
  moveNode: {
    id: "move-node",
    label: "Arrow keys",
    action: "move the focused card, operation or group",
    keys: ["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown"],
  },
  moveNodeFast: {
    id: "move-node-fast",
    label: "Shift + arrow",
    action: "move it eight steps",
    keys: ["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown"],
    shift: true,
  },
  movePlanTask: {
    id: "move-plan-task",
    label: "Arrow keys",
    action: "step the inspected task one tile; the stride-one axis carries in row-major order",
    keys: ["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown"],
  },
  replayPause: {
    id: "replay-pause",
    label: "Space",
    action: "pause or resume a replay",
    keys: [" "],
  },
  escape: {
    id: "escape",
    label: "Esc",
    action: "cancel a gesture, clear the marks, return from arrange to tiles, let go of a selection, unpin a tile, or leave a field",
    keys: ["Escape"],
  },
  undo: {
    id: "undo",
    label: "Ctrl/Cmd + Z",
    action: "undo the last tile, tensor, plan, layout or group edit",
    keys: ["z"],
    primary: true,
  },
  needs: { id: "needs", label: "U", action: "toggle what it needs", keys: ["u"] },
  feeds: { id: "feeds", label: "D", action: "toggle what it feeds", keys: ["d"] },
  entangled: {
    id: "entangled",
    label: "E",
    action: "toggle Co-access Surface",
    keys: ["e"],
  },
  fit: { id: "fit", label: "F", action: "fit the graph to the viewport", keys: ["f"] },
  focusOp: {
    id: "focus-op",
    label: "O",
    action: "zoom to the selected operation or group and the cards it reads and writes",
    keys: ["o"],
  },
  viewMode: {
    id: "view-mode",
    label: "P",
    action: "switch between the Dependencies and Plan views",
    keys: ["p"],
  },
  scrub: {
    id: "scrub",
    label: "[ / ]",
    action: "step the slice, or a projected tile, along the first hidden axis that has one",
    keys: ["[", "]"],
  },
  zoom: { id: "zoom", label: "Scroll", action: "zoom around the pointer" },
  /* The browser raises the same context-menu event for a right-click, the
     Menu key and Shift+F10 on a focused element, so one handler serves all
     three and none of them is a binding this manifest matches. */
  options: {
    id: "options",
    label: "Right-click / Shift+F10",
    action: "options: an operation's or group's, a card's under arrange, or the inspected tile's",
  },
  help: { id: "help", label: "?", action: "open this shortcut sheet", keys: ["?"] },
  leftPanel: {
    id: "left-panel",
    label: "Alt + 1",
    action: "toggle the source panel",
    keys: ["1"],
    alt: true,
  },
  rightPanel: {
    id: "right-panel",
    label: "Alt + 2",
    action: "toggle the tile inspector",
    keys: ["2"],
    alt: true,
  },
  run: {
    id: "run",
    label: "Ctrl/Cmd + Enter",
    action: "run edited graph source",
    keys: ["Enter"],
    primary: true,
  },
} as const satisfies Record<string, Shortcut>;

export const SHORTCUT_GROUPS = [
  /* The view condition is a property of the group, not of each binding: every
     key that edits the selection wants it, and repeating it five times would
     read as five separate rules. */
  {
    title: "Selection",
    items: [
      SHORTCUTS.move,
      SHORTCUTS.moveFast,
      SHORTCUTS.cutTile,
      SHORTCUTS.deleteTile,
      SHORTCUTS.toggleTile,
      SHORTCUTS.escape,
      SHORTCUTS.undo,
    ],
    note: "Tile edits apply in the Dependencies view, under tiles.",
  },
  { title: "View", items: [SHORTCUTS.viewMode, SHORTCUTS.needs, SHORTCUTS.feeds, SHORTCUTS.entangled, SHORTCUTS.fit, SHORTCUTS.focusOp, SHORTCUTS.scrub, SHORTCUTS.zoom, SHORTCUTS.options, SHORTCUTS.help] },
  /* `run` builds the source; it is not a panel control. The sheet is the one
     place the bindings are taught, so its grouping is the mental model a reader
     leaves with. */
  {
    title: "Plan",
    items: [SHORTCUTS.movePlanTask, SHORTCUTS.planBack, SHORTCUTS.replayPause],
    note: "Applies in the Plan view, where the task is named.",
  },
  {
    title: "Grouping",
    items: [SHORTCUTS.markOperation, SHORTCUTS.markRange, SHORTCUTS.markRectangle],
    note: "Then right-click a marked operation to group. On a focused operation, Enter works as a click, with the same keys held.",
  },
  /* Layout keys are reached through the thing they move, not globally: they
     act on whatever has focus, which is what makes one pair of arrows mean the
     tile in one place and the card in another without either claiming them. */
  {
    title: "Layout",
    items: [SHORTCUTS.borrowMove, SHORTCUTS.moveNode, SHORTCUTS.moveNodeFast],
    note: "The arrows apply under arrange: Tab to a card, an operation or a group.",
  },
  { title: "Panels", items: [SHORTCUTS.leftPanel, SHORTCUTS.rightPanel] },
  { title: "Source", items: [SHORTCUTS.run] },
] as const;

type KeyboardLike = Pick<KeyboardEvent, "key" | "altKey" | "ctrlKey" | "metaKey" | "shiftKey">;

export function matchesShortcut(event: KeyboardLike, binding: Shortcut): boolean {
  if (!binding.keys) return false;
  // `key` already folds Shift into a printable character, so an exact match is
  // what keeps Ctrl+Shift+Z - the redo chord this app does not implement - from
  // silently undoing, and what lets `?` bind without claiming which layout
  // produces it. Named keys do not fold, so a binding that wants Shift with one
  // says so and its unshifted base binding still matches.
  if (!binding.keys.includes(event.key)) return false;
  // Alt and the platform-primary modifier must match exactly. Otherwise a plain
  // app binding such as F steals established browser chords such as Ctrl+F.
  if (!!binding.alt !== event.altKey) return false;
  if (!!binding.primary !== (event.ctrlKey || event.metaKey)) return false;
  if (binding.shift && !event.shiftKey) return false;
  return true;
}
