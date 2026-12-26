import React, { useMemo } from "react";
import { hasSymbolicShape } from "../../view/tensor/shape-label";
import { useStore } from "../../state/store";
import {
  gridTileIndex,
  gridTileLabel,
  gridTileStops,
} from "../../view/tensor/tiling";
import { planesOf } from "../../view/tensor/seeds";
import "./GridControls.css";

/**
 * The lattice, the snap, and how axes read - the three settings that change the
 * canvas rather than the readout.
 *
 * They sit on the canvas because that is the only thing they act on: the grid
 * a card is ruled with, what a drag is cut to, and how a card names its axes.
 * Both side panels collapse; the canvas does not, and snap in particular has
 * to stay reachable while a tile is being drawn.
 */
export function GridControls(): React.ReactElement | null {
  const resolved = useStore((s) => s.resolved);
  const gridTile = useStore((s) => s.gridTile);
  const setGridTile = useStore((s) => s.setGridTile);
  const snapToGrid = useStore((s) => s.snapToGrid);
  /* Plan drags always snap; their exact extents are edited in the Plan panel. */
  const planView = useStore((s) => s.inspectorTab === "plan");
  const planTiles = useStore((s) => s.planTiles);
  const setSnapToGrid = useStore((s) => s.setSnapToGrid);
  const axisMode = useStore((s) => s.axisMode);
  const setAxisMode = useStore((s) => s.setAxisMode);

  /* The setting reads as the tile it draws, `64×64`. Auto adds the extents it
     settled on, since axes of different lengths take different ones. */
  const detail = useMemo(() => {
    if (!resolved) return null;
    const planes = planesOf(resolved);
    const stops = gridTileStops(planes);
    const index = gridTileIndex(stops, gridTile);
    return { stops, index, label: gridTileLabel(stops[index], planes) };
  }, [resolved, gridTile]);
  if (!resolved || !detail) return null;

  const auto = detail.stops[detail.index] === null;
  const hasSemanticLabels = Object.values(resolved.tensors).some(hasSymbolicShape);
  const hasUntiled = Object.entries(resolved.tensors).some(([id, tensor]) => tensor.producer && !planTiles[id]);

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
    <div className="grid-controls">
      {planView ? hasUntiled && (
        <details className="new-tile-grid">
          <summary>New tile grid</summary>
          <div className="new-tile-grid-options">
            <div className="new-tile-grid-density">{density}</div>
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
      <button
        className={`mini toggle${axisMode === "symbolic" ? " on" : ""}`}
        aria-pressed={axisMode === "symbolic"}
        onClick={() => setAxisMode(axisMode === "symbolic" ? "numeric" : "symbolic")}
        disabled={!hasSemanticLabels}
        title="read compact shapes as semantic labels or numeric extents; hover a tensor name for all readings"
      >
        {axisMode === "symbolic" ? "labels" : "extents"}
      </button>
    </div>
  );
}
