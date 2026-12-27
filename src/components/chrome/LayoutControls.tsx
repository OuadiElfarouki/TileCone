import React from "react";
import { useStore } from "../../state/store";
import { activeCanvasTool, layoutMovable } from "../../view/workspace";
import { moveModifierKey } from "../hooks/useMoveModifier";

/**
 * The layout group: the tool that moves nodes, and the way back.
 *
 * The select tool is the default because reading is: a press on a card draws a
 * tile and a press on an operation picks it, and the generated rank is what
 * makes a chain legible. The move tool turns every node, card or operation, into
 * furniture dragged from anywhere on it, for arranging a graph to be looked at
 * or shown. Holding Ctrl/Cmd borrows it for one drag without switching, so a
 * single card can be moved aside in the middle of reading. That is the common
 * case, so it is written beside the toggle rather than left in its tooltip;
 * the toggle stays for arranging many nodes, and for input with no modifier.
 *
 * `reset` belongs here rather than beside the zoom buttons: it restores
 * generated placement, which is this group's subject, while zoom and fit change
 * only where the viewport is pointed and leave every node where it was. The
 * group rides the canvas for the same reason the grid settings do - the canvas
 * is what it acts on, and unlike either side panel it never collapses out from
 * under a live gesture.
 *
 * Resetting also re-fits the view, which is viewport state the canvas owns, so
 * the action arrives as a callback rather than being read from the store here.
 */
export function LayoutControls({
  onResetLayout, onToggleFolds, foldable, folded,
}: {
  onResetLayout: () => void;
  onToggleFolds: () => void;
  /** How many tensors can be folded away. */
  foldable: number;
  /** How many are out of the picture, or null when the reader shows them all. None are
   * while tiles or the plan are about every folded tensor. */
  folded: number | null;
}): React.ReactElement {
  const moveTool = useStore((s) => activeCanvasTool(s) === "move");
  const movable = useStore((s) => layoutMovable(s.inspectorTab));
  const setCanvasTool = useStore((s) => s.setCanvasTool);
  const moved = useStore((s) => Object.keys(s.nodeOffsets).length > 0);
  /* The Plan view keeps the arrangement as it stands, so both controls are
     unavailable there rather than hidden: the group keeps its place, and the
     reason is on each control. */
  const locked = "the Plan view keeps cards and operations where they are; switch to Dependencies to move them";
  const key = moveModifierKey();

  return (
    <div className="layout-controls">
      <span className="setup-kicker">layout</span>
      <button
        className={`mini toggle${moveTool ? " on" : ""}`}
        aria-pressed={moveTool}
        disabled={!movable}
        onClick={() => setCanvasTool(moveTool ? "select" : "move")}
        title={movable
          ? `drag cards and operations from anywhere on them; Esc or off returns to drawing tiles and selecting operations. Hold ${key} to move one without switching`
          : locked}
      >
        move
      </button>
      {/* The bar has room for the hint or for the fold button on one line; the
          toggle's title says the same. */}
      {movable && !moveTool && !foldable && (
        <span className="layout-hint" title={`hold ${key} and drag a card or operation to move it without switching tools`}>
          or {key}-drag
        </span>
      )}
      <button
        className="mini"
        onClick={onResetLayout}
        disabled={!moved || !movable}
        title={movable ? "restore the generated layout, cards and operations alike (undoable)" : locked}
      >
        reset
      </button>
      {foldable > 0 && (
        <button
          className={`mini toggle${folded === null ? "" : " on"}`}
          aria-pressed={folded !== null}
          onClick={onToggleFolds}
          title={folded !== null
            ? "tensors left out of the picture: views, products before a bias, and biases. They still count in every figure. Press to show them all, or the +n on one operation. One with a tile, or that the inspected plan reaches, is drawn meanwhile"
            : "leave views, products before a bias, and biases out of the picture. Figures stay the same"}
        >
          {folded === null ? `fold ${foldable}` : `${folded} folded`}
        </button>
      )}
    </div>
  );
}
