import React, { useMemo } from "react";
import { useStore } from "../../state/store";
import {
  gridTileIndex,
  gridTileLabel,
  gridTileStops,
} from "../../view/tensor/tiling";
import { planesOf } from "../../view/tensor/seeds";
import { gridSizes, sliderPlanes } from "../../view/tensor/axis-grid";
import { useCanvasGrid } from "../hooks/useCanvasGrid";
import { SizeTiles } from "./SizeTiles";
import "./GridControls.css";

/**
 * The lattice and the snap: the settings that change what a gesture on the
 * canvas takes rather than the readout.
 *
 * They sit on the canvas because that is the only thing they act on: the grid
 * a card is ruled with and what a drag is cut to. The slider sets one tile for
 * every axis; the axes list beside it sets one named size on every card.
 * Both side panels collapse; the canvas does not, and snap in particular has
 * to stay reachable while a tile is being drawn.
 */
export function GridControls(): React.ReactElement | null {
  const resolved = useStore((s) => s.resolved);
  const grid = useCanvasGrid();
  const { gridTile, axisTiles } = grid;
  const viewCfgs = useStore((s) => s.viewCfgs);
  const setGridTile = useStore((s) => s.setGridTile);
  const snapToGrid = useStore((s) => s.snapToGrid);
  /* Plan drags always snap; their exact extents are edited in the Plan panel. */
  const planView = useStore((s) => s.inspectorTab === "plan");
  const planTiles = useStore((s) => s.planTiles);
  const setSnapToGrid = useStore((s) => s.setSnapToGrid);

  /* The setting reads as the tile it draws, `64×64`. Auto adds the extents it
     settled on, since axes of different lengths take different ones. */
  const detail = useMemo(() => {
    if (!resolved) return null;
    const planes = planesOf(resolved);
    const stops = gridTileStops(planes);
    const index = gridTileIndex(stops, gridTile);
    return { stops, index, label: gridTileLabel(stops[index], sliderPlanes(resolved, viewCfgs, axisTiles)) };
  }, [resolved, gridTile, axisTiles, viewCfgs]);
  const sizes = useMemo(() => (resolved ? gridSizes(resolved, viewCfgs, axisTiles) : []), [resolved, viewCfgs, axisTiles]);
  if (!resolved || !detail) return null;

  const auto = detail.stops[detail.index] === null;
  const chosen = Object.keys(axisTiles).length;
  // Counted on the button, so a card the slider does not move has its reason on screen.
  const axesLabel = chosen ? `axes · ${chosen}` : "axes";
  const sizeTiles = <SizeTiles sizes={sizes} grid={grid} />;
  const hasUntiled = Object.entries(resolved.tensors).some(([id, tensor]) => tensor.producer && !planTiles[id]);
  // The Plan view's one control seeds untiled tensors; without any, an empty box would remain.
  if (planView && !hasUntiled) return null;

  const density = <>
    <span className="tile-settled" title={auto
      ? "tile extents in elements per axis, a power of two near a twentieth of each axis; a card with its own grid keeps it"
      : "the tile a click takes, in elements per axis, at most half a shorter axis; a card with its own grid keeps it"}
    >{detail.label}</span>
    <input
      type="range"
      min={0}
      max={Math.max(0, detail.stops.length - 1)}
      step={1}
      value={detail.index}
      onChange={(event) => setGridTile(detail.stops[Number(event.target.value)])}
      aria-label={planView ? "new tile grid size" : "grid tile size"}
      aria-valuetext={detail.label}
      title="grid tile size, all tensors: auto, then finest to coarsest"
    />
  </>;

  return (
    <div className={`grid-controls${planView ? " plan-grid-controls" : ""}`}>
      {planView ? (
        <details className="grid-popover">
          <summary>New tile grid</summary>
          <div className="grid-popover-panel">
            <div className="grid-popover-density">{density}</div>
            {sizes.length > 0 && sizeTiles}
            <span className="muted">For untiled tensors. Existing plan tiles stay unchanged.</span>
          </div>
        </details>
      ) : <><span className="setup-kicker">grid</span>{density}</>}
      {!planView && <button
        className={`mini toggle${snapToGrid ? " on" : ""}`}
        aria-pressed={snapToGrid}
        onClick={() => setSnapToGrid(!snapToGrid)}
        title="snap a drawn box out to whole tiles; off cuts an exact element range"
      >
        snap
      </button>}
      {!planView && sizes.length > 0 && (
        <details className="grid-popover">
          <summary title="a grid tile for one axis, on every card that draws it">{axesLabel}</summary>
          <div className="grid-popover-panel">{sizeTiles}</div>
        </details>
      )}
    </div>
  );
}
