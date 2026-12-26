import React, { useEffect, useRef, useState } from "react";
import { parseTileExtent, steppedTile, TILE_STEP_KEYS } from "../../view/tensor/tile-stops";
import { ExtentLimit, STEP_HINT, TileStepper } from "../chrome/TileExtentField";
import { createPortal } from "react-dom";
import { MAX_CARD_SCALE, MIN_CARD_SCALE } from "../../view/tensor/tensor-view";

const contain = (event: React.SyntheticEvent) => event.stopPropagation();

/** A card's settings dialog: numeric edits committed once, on apply, with
 * native validation and modal focus. */
function CardDialog({ label, hint, onApply, onClose, children }: {
  label: string; hint: string; onApply: (form: HTMLFormElement) => void; onClose: () => void; children: React.ReactNode;
}): React.ReactElement {
  const dialog = useRef<HTMLDialogElement>(null);
  /** Whether the press began on the backdrop: a selection dragged out of the
   *  field ends there too, and must not dismiss the dialog. */
  const pressedBackdrop = useRef(false);
  useEffect(() => {
    const element = dialog.current!;
    element.showModal(); element.querySelector<HTMLInputElement>("input:not(:disabled)")?.select();
    return () => element.close();
  }, []);
  return createPortal(<dialog ref={dialog} className="card-dialog" role="dialog" aria-modal="true" aria-label={label}
    // The portal is outside the card in the DOM but inside it in React, so
    // events are contained here before they reach the card and graph handlers.
    onKeyDown={contain} onPointerMove={contain} onPointerUp={contain}
    onContextMenu={contain}
    onPointerDown={(event) => { event.stopPropagation(); pressedBackdrop.current = event.target === event.currentTarget; }}
    onClick={(event) => { event.stopPropagation(); if (pressedBackdrop.current && event.target === event.currentTarget) onClose(); }}
    onCancel={(event) => { event.preventDefault(); onClose(); }}>
    <form onSubmit={(event) => {
      event.preventDefault();
      if (event.currentTarget.reportValidity()) onApply(event.currentTarget);
    }}>
      {children}
      <p className="hint">{hint}</p>
      <div className="card-dialog-actions"><button type="button" onClick={onClose}>cancel</button><button type="submit" className="primary">apply</button></div>
    </form>
  </dialog>, document.body);
}

export function CardScaleDialog({ name, scale, onApply, onClose }: {
  name: string; scale: number; onApply: (scale: number) => void; onClose: () => void;
}): React.ReactElement {
  const input = useRef<HTMLInputElement>(null);
  return (
    <CardDialog label={`display size for ${name}`} onClose={onClose}
      onApply={() => onApply(Math.round(input.current!.valueAsNumber * 10) / 1000)}
      hint="100% is the automatic fit. Neighbours may limit the displayed size; “make room for this size” rearranges them.">
      <label>Display size · {name}<span className="card-dialog-field">
        <input ref={input} type="number" aria-label="display size percent" autoFocus required
          min={MIN_CARD_SCALE * 100} max={MAX_CARD_SCALE * 100} step="0.1" defaultValue={Number((scale * 100).toFixed(1))} /> %
      </span></label>
    </CardDialog>
  );
}

/** One tensor's grid, an extent per axis: the axis table's "grid" column,
 * reachable without drawing a tile first. Each field steps as every tile
 * extent does (`TileStepper`); the form's own validation still bounds what is
 * typed, and apply commits all axes at once. */
export function CardGridDialog({ name, axes, shape, tile, onApply, onClose }: {
  name: string; axes: readonly string[]; shape: readonly number[]; tile: readonly number[];
  onApply: (tile: number[]) => void; onClose: () => void;
}): React.ReactElement {
  const firstEditable = shape.findIndex((extent) => extent > 0);
  const [values, setValues] = useState(() => shape.map((extent, axis) => String(extent === 0 ? 1 : tile[axis])));
  const set = (axis: number, value: number) => setValues((old) => old.map((text, a) => (a === axis ? String(value) : text)));
  // A step starts from the field when it holds an extent within the axis.
  const from = (axis: number) => {
    const typed = parseTileExtent(values[axis]);
    return typed !== null && typed <= shape[axis] ? typed : tile[axis];
  };
  return (
    <CardDialog label={`grid for ${name}`} onClose={onClose}
      onApply={(form) => onApply([...form.querySelectorAll("input")].map((input) => input.valueAsNumber))}
      hint="Elements per tile on each axis, on this card only. “reset card grid” returns it to the canvas grid.">
      <div className="card-grid-title">Grid · {name}</div>
      <div className="card-grid-fields">{shape.map((extent, axis) => (
        <label key={axis}>{axes[axis]}
          <span className="tile-extent">
            <input type="number" className="tile-number" aria-label={`grid extent on ${axes[axis]}${extent === 0 ? ", empty axis" : ""}`}
              autoFocus={axis === firstEditable} disabled={extent === 0} required={extent > 0}
              min={1} max={Math.max(1, extent)} step={1} value={values[axis]}
              title={extent === 0 ? "an empty axis has no tiles" : `a whole number from 1 to ${extent}; ${STEP_HINT}`}
              onChange={(event) => {
                const typed = event.target.value;
                setValues((old) => old.map((text, a) => (a === axis ? typed : text)));
              }}
              onKeyDown={(event) => {
                const step = TILE_STEP_KEYS[event.key];
                if (!step || extent === 0) return;
                // The browser's own arrow steps count by one; these take the stops.
                event.preventDefault();
                const next = steppedTile(from(axis), extent, step);
                if (next !== null) set(axis, next);
              }} />
            {extent === 0 ? <span className="muted">empty</span> : <>
              <TileStepper value={from(axis)} extent={extent} label={`grid extent on ${axes[axis]}`} onStep={(next) => set(axis, next)} />
              <ExtentLimit extent={extent} />
            </>}
          </span>
        </label>
      ))}</div>
    </CardDialog>
  );
}
