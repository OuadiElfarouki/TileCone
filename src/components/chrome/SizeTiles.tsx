import React from "react";
import { useStore } from "../../state/store";
import type { CanvasGrid } from "../../view/tensor/axis-grid";
import { axisTile } from "../../view/tensor/tiling";
import { ExtentInput } from "./ExtentInput";

/**
 * A tile per named size, one row each. A row follows the slider until an extent
 * is typed, and then holds it on every card that draws the size, so one tiling
 * choice can be followed through the graph.
 */
export function SizeTiles({ sizes, grid }: {
  sizes: readonly { size: string; extent: number }[];
  grid: CanvasGrid;
}): React.ReactElement {
  const setAxisTile = useStore((s) => s.setAxisTile);
  const clearAxisTiles = useStore((s) => s.clearAxisTiles);
  const any = sizes.some(({ size }) => grid.axisTiles[size] !== undefined);
  return (
    <div className="size-tiles" role="group" aria-label="grid tile per axis">
      {sizes.map(({ size, extent }) => {
        const chosen = grid.axisTiles[size];
        const own = chosen !== undefined;
        return (
          <div className="size-tile" key={size}>
            <span className="size-tile-name" title={`${size} = ${extent}`}>{size}</span>
            <ExtentInput
              value={own ? Math.min(chosen, extent) : axisTile(extent, grid.gridTile)}
              max={extent}
              own={own}
              label={`grid tile for ${size}`}
              keeps={`keeps this tile for ${size} when the slider moves`}
              onCommit={(tile) => setAxisTile(size, tile)}
            />
            {own ? (
              <button className="mini" aria-label={`return ${size} to the slider`} title={`return ${size} to the slider`}
                onClick={() => setAxisTile(size, null)}>×</button>
            ) : <span className="muted" title="follows the slider">slider</span>}
          </div>
        );
      })}
      {any && <button className="mini size-tiles-reset" onClick={clearAxisTiles}>reset all</button>}
    </div>
  );
}
