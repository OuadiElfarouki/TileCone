import React, { useEffect, useMemo, useRef, useState } from "react";
import { useStore } from "../../state/store";
import {
  gridTileIndex,
  gridTileLabel,
  gridTileStops,
} from "../../view/tensor/tiling";
import { planesOf } from "../../view/tensor/seeds";
import { gridSizes, sliderPlanes } from "../../view/tensor/axis-grid";
import { useCanvasGrid } from "../hooks/useCanvasGrid";
import { useDismiss } from "../hooks/useDismiss";
import { SizeTiles } from "./SizeTiles";
import "./GridControls.css";

/** A panel dropped from a button of the strip. It closes as the menus do: on a
 * press elsewhere, or on Escape, which a field being edited takes first. */
function GridPopover({ label, title, children }: {
  label: string; title?: string; children: React.ReactNode;
}): React.ReactElement {
  const details = useRef<HTMLDetailsElement>(null);
  const [open, setOpen] = useState(false);
  useDismiss(open, [details], () => setOpen(false));
  useEffect(() => {
    if (!open) return;
    // Heard on the document, before the window's own Escape: leaving a field
    // drops focus outside the panel, and the next press must still reach it.
    const onKey = (event: KeyboardEvent) => {
      if (event.key !== "Escape" || event.defaultPrevented) return;
      event.preventDefault();
      event.stopPropagation();
      setOpen(false);
      details.current?.querySelector("summary")?.focus({ preventScroll: true });
    };
    document.addEventListener("keydown", onKey);
    return () => document.removeEventListener("keydown", onKey);
  }, [open]);
  return (
    <details className="grid-popover" ref={details} open={open} onToggle={(event) => setOpen(event.currentTarget.open)}>
      <summary title={title}>{label}</summary>
      <div className="grid-popover-panel">{children}</div>
    </details>
  );
}

/**
 * The lattice and the snap: the settings that change what a gesture on the
 * canvas takes rather than the readout.
 *
 * They sit on the canvas because that is the only thing they act on: the grid
 * a card is ruled with and what a drag is cut to. The slider sets one tile for
 * every axis; the axes list beside it sets one named size on every card.
 * Plan has no such setting: a tile there belongs to one tensor (`StudiedTile`).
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
      aria-label="grid tile size"
      aria-valuetext={detail.label}
      title="grid tile size, all tensors: auto, then finest to coarsest"
    />
  </>;

  return (
    <div className="grid-controls">
      <span className="setup-kicker">grid</span>
      {density}
      <button
        className={`mini toggle${snapToGrid ? " on" : ""}`}
        aria-pressed={snapToGrid}
        onClick={() => setSnapToGrid(!snapToGrid)}
        title="snap a drawn box out to whole tiles; off cuts an exact element range"
      >
        snap
      </button>
      {sizes.length > 0 && (
        <GridPopover label={axesLabel} title="a grid tile for one axis, on every card that draws it">
          <SizeTiles sizes={sizes} grid={grid} />
        </GridPopover>
      )}
    </div>
  );
}
