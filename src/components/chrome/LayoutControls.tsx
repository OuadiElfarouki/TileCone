import React from "react";
import { useStore } from "../../state/store";
import { layoutDisplaced } from "../../view/graph/node-layout";
import { activeCanvasTool, layoutMovable } from "../../view/workspace";
import { moveModifierKey } from "../hooks/useMoveModifier";

/**
 * The layout group: the way back to the generated layout, and what is folded away.
 *
 * Arrange, which moves nodes, is chosen beside the view (`ViewModeBar`). Holding
 * Ctrl/Cmd borrows it for one drag, so a single card can be moved aside in the
 * middle of reading. That is the common case, so it is written here rather than
 * left in a tooltip.
 *
 * `reset` belongs here rather than beside the zoom buttons: it restores
 * generated placement, which is this group's subject, while zoom and fit change
 * only where the viewport is pointed and leave every node where it was. The
 * group rides the canvas for the same reason the grid settings do - the canvas
 * is what it acts on, and unlike either side panel it never collapses out from
 * under a live gesture.
 *
 * `tidy` closes the empty space that folding a group or moving nodes left, and
 * keeps the arrangement; `reset` drops it.
 *
 * Both also re-fit the view, which is viewport state the canvas owns, so
 * the actions arrive as callbacks rather than being read from the store here.
 */
export function LayoutControls({
  onResetLayout, onTidyLayout, onToggleFolds, foldable, folded,
}: {
  onResetLayout: () => void;
  /** Closes the picture's empty bands; null when it has none. */
  onTidyLayout: (() => void) | null;
  onToggleFolds: () => void;
  /** How many tensors can be folded away. */
  foldable: number;
  /** How many are out of the picture, or null when the reader shows them all. None are
   * while tiles or the plan are about every folded tensor. */
  folded: number | null;
}): React.ReactElement {
  const arranging = useStore((s) => activeCanvasTool(s) === "arrange");
  const movable = useStore((s) => layoutMovable(s.inspectorTab));
  const moved = useStore(layoutDisplaced);
  /* The Plan view keeps the arrangement as it stands, so reset is unavailable
     there rather than hidden: the group keeps its place, and says why. */
  const locked = "the Plan view keeps cards and operations where they are; switch to Dependencies to move them";
  const key = moveModifierKey();

  return (
    <div className="layout-controls">
      <span className="setup-kicker">layout</span>
      {/* The bar has room for the hint or for the fold button on one line; the
          Arrange button's title says the same. */}
      {movable && !arranging && !foldable && (
        <span className="layout-hint" title={`hold ${key} and drag a card or operation to move it without switching tools`}>
          {key}-drag moves
        </span>
      )}
      <button
        className="mini"
        onClick={onTidyLayout ?? undefined}
        disabled={!onTidyLayout || !movable}
        title={!movable ? locked : onTidyLayout
          ? "close the empty space, keeping cards and operations in the order you arranged them (undoable)"
          : "no empty space to close; folding a group or moving nodes away can leave some"}
      >
        tidy
      </button>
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
