import React from "react";
import { useStore } from "../../state/store";
import { activeCanvasTool, canvasHint, layoutMovable, type InspectorTab } from "../../view/workspace";
import { moveModifierKey } from "../hooks/useMoveModifier";
import { CANVAS_SLOT_ID } from "./OnCanvas";
import { ShapeReading } from "./ShapeReading";

export const VIEWS = [
  {
    id: "dependencies",
    label: "Dependencies",
    hint: "what the drawn tiles need, feed and share: exact, or bounded with its reason named",
  },
  /* A second class, and a second promise. A plan figure rests on a declared
     tiling rather than on the drawn region, and it is exact for that tiling or
     bounded with its reason. Fusion and materialization are choices the plan
     states, so nothing here is modelled behind the reader's back. */
  {
    id: "plan",
    label: "Plan",
    hint: "how a declared tiling divides the work: exact for that tiling, or bounded",
  },
] as const satisfies readonly { id: InspectorTab; label: string; hint: string }[];

/**
 * What the canvas edits, beside the view and the line saying what a press does.
 * Tiles is where the canvas rests: Escape returns to it, and the Plan view, which
 * keeps the arrangement as it stands, has no other.
 */
function ToolSwitch(): React.ReactElement {
  const tool = useStore(activeCanvasTool);
  const movable = useStore((s) => layoutMovable(s.inspectorTab));
  const setCanvasTool = useStore((s) => s.setCanvasTool);
  return (
    <div className="tool-switch" role="group" aria-label="canvas tool">
      <button
        className={`mini toggle${tool === "tiles" ? " on" : ""}`}
        aria-pressed={tool === "tiles"}
        // Pressed already in the Plan view, where it must not forget the remembered tool.
        onClick={() => { if (tool !== "tiles") setCanvasTool("tiles"); }}
        title="draw and edit tiles on the tensors (Esc)"
      >
        tiles
      </button>
      <button
        className={`mini toggle${tool === "arrange" ? " on" : ""}`}
        aria-pressed={tool === "arrange"}
        disabled={!movable}
        onClick={() => setCanvasTool("arrange")}
        title={movable
          ? `move cards, operations and groups from anywhere on them, and right-click one for its options, without drawing a tile. Hold ${moveModifierKey()} to move one without switching`
          : "the Plan view keeps cards and operations where they are; switch to Dependencies to arrange them"}
      >
        arrange
      </button>
    </div>
  );
}

/**
 * The Dependencies / Plan switch, on the canvas it changes.
 *
 * The two views give one gesture two meanings: a drag draws a tile in one and
 * divides a tensor into tasks in the other, and the canvas paints different
 * things for each. So the switch sits where the gesture is made, beside a line
 * saying what a press does now, rather than in the inspector, which may be
 * collapsed while the canvas never is.
 *
 * Plain buttons rather than the ARIA tab pattern: tabs would promise roving
 * focus and arrow navigation, while arrows already move tiles and tasks. Both
 * buttons remain ordinary tab stops and expose their state through
 * `aria-pressed`.
 */
export function ViewModeBar(): React.ReactElement {
  const view = useStore((s) => s.inspectorTab);
  const setView = useStore((s) => s.setInspectorTab);
  const hint = useStore((s) =>
    canvasHint({
      inspectorTab: s.inspectorTab,
      canvasTool: s.canvasTool,
      planTiled: Object.keys(s.planTiles).length > 0,
      groupable: (s.resolved?.topo.length ?? 0) >= 2,
    })
  );
  return (
    <div className="view-mode-bar">
      <div className="view-mode-main">
        <div className="view-mode-switch" role="group" aria-label="view (P)">
          {VIEWS.map(({ id, label, hint: title }) => (
            <button
              key={id}
              id={`view-${id}`}
              aria-pressed={view === id}
              aria-controls={`ins-panel-${id}`}
              title={`${title} (P switches)`}
              onClick={() => setView(id)}
            >
              {label}
            </button>
          ))}
        </div>
        <ToolSwitch />
        <span className="view-mode-hint" role="status">
          {hint}
        </span>
      </div>
      <ShapeReading />
      {/* Controls for what plays on the cards, placed here by their owner. */}
      <div id={CANVAS_SLOT_ID} className="canvas-controls-slot" />
    </div>
  );
}
