/** The Dependencies panel shown with nothing drawn. */

import React, { useMemo } from "react";
import { fromBox } from "../../core/region";
import { startingTiles } from "../../view/tensor/seeds";
import { useStore } from "../../state/store";
import { activeCanvasTool } from "../../view/workspace";
import { useCanvasGrid } from "../hooks/useCanvasGrid";

/** Nothing drawn yet: teach the three relations instead of rendering empty tables. */
export function EmptyPanel(): React.ReactElement {
  const resolved = useStore((s) => s.resolved)!;
  const grid = useCanvasGrid();
  const viewCfgs = useStore((s) => s.viewCfgs);
  const layout = useStore((s) => s.baseLayout);
  const setSelection = useStore((s) => s.setSelection);
  const arranging = useStore((s) => activeCanvasTool(s) === "arrange");
  const starts = useMemo(
    () => startingTiles(resolved, grid, viewCfgs, layout),
    [resolved, grid, viewCfgs, layout]
  );

  return (
    <div className="empty-panel">
      <h2 className="panel-title">No tile drawn</h2>
      <p className="hint">
        {arranging ? <>Switch to <strong>tiles</strong> to draw</> : "Draw"} a tile on any tensor, and this panel answers three questions about it.
      </p>
      <dl className="empty-questions">
        <div>
          <dt>
            <span className="cone-arrow" aria-hidden>
              ↑
            </span>
            What it needs
          </dt>
          <dd>Everything upstream the tile requires.</dd>
        </div>
        <div>
          <dt>
            <span className="cone-arrow" aria-hidden>
              ↓
            </span>
            What it feeds
          </dt>
          <dd>Everything downstream the tile affects.</dd>
        </div>
        <div>
          <dt>
            <span className="cone-arrow" aria-hidden>
              ×
            </span>
            Co-access Surface
          </dt>
          <dd>
            Other operand elements combined with this tile in the same term, such as the entries of B multiplied by a selected row of A. Press <kbd>e</kbd> to show it.
          </dd>
        </div>
      </dl>
      {starts.length > 0 && (
        <>
          <div className="setup-kicker">or start from</div>
          <div className="empty-starts">
            {starts.map((start) => (
              <button
                key={start.tensorId}
                className="mini"
                onClick={() => setSelection(start.tensorId, fromBox(start.box), "replace")}
              >
                {resolved.tensors[start.tensorId].name} - {start.label}
              </button>
            ))}
          </div>
        </>
      )}
    </div>
  );
}
