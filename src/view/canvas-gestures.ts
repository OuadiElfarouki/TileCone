import { activeCanvasTool, layoutMovable, type CanvasTool, type InspectorTab } from "./workspace";

/** What a press lands on. A folded group's node and a frame's label answer as an
 * operation does; `frame` is a frame's empty area. */
export type PressTarget = "tensor" | "operation" | "frame" | "background";

export type PressKeys = { ctrlKey: boolean; metaKey: boolean; shiftKey: boolean; altKey?: boolean };

/** What a press does: `click` when it is released within the click slop, `drag`
 * beyond it. `null` where that does nothing. */
export type PressGesture = {
  click: "tile" | "cut" | "task" | "select" | "toggle" | "range" | "dismiss" | null;
  drag: "tile" | "cut" | "task" | "move" | "rectangle" | "pan" | null;
  /** The marks a range or rectangle makes join the ones there. */
  add: boolean;
};

const gesture = (click: PressGesture["click"], drag: PressGesture["drag"], add = false): PressGesture => ({ click, drag, add });

/**
 * The one table of what a press on the canvas means, from the tool, the view and
 * the keys held at the press. Tiles edits the analysis and Arrange the graph's
 * organization; Ctrl/Cmd borrows Arrange for one press, and the Plan view, which
 * keeps the arrangement as it stands, moves nothing under either.
 *
 * It is read once, at the press: a key pressed or released during a gesture does
 * not change it. Whether the graph can be edited, or has enough operations to
 * group, is the caller's to check.
 */
export function pressGesture(
  state: { canvasTool: CanvasTool; inspectorTab: InspectorTab }, target: PressTarget, keys: PressKeys
): PressGesture {
  const primary = keys.ctrlKey || keys.metaKey;
  const moves = layoutMovable(state.inspectorTab) && (primary || activeCanvasTool(state) === "arrange");
  switch (target) {
    case "tensor":
      if (moves) return gesture(null, "move");
      if (state.inspectorTab === "plan") return gesture("task", "task");
      return keys.altKey ? gesture("cut", "cut") : gesture("tile", "tile");
    case "operation":
      return gesture(keys.shiftKey ? "range" : primary ? "toggle" : "select", moves ? "move" : null, keys.shiftKey && primary);
    case "frame":
      // A frame that cannot be moved is background: a press goes through it.
      if (moves && !keys.shiftKey) return gesture(primary ? "toggle" : "select", "move");
      return pressGesture(state, "background", keys);
    case "background":
      return keys.shiftKey ? gesture(null, "rectangle", primary) : gesture("dismiss", "pan");
  }
}
