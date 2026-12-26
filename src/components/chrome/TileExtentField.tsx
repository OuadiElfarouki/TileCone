import React from "react";
import { parseTileExtent, steppedTile, TILE_STEP_KEYS } from "../../view/tensor/tile-stops";
import { DraftField } from "./DraftField";

const always = () => true;

/**
 * ▴/▾ for one tile extent: each press moves to the next stop (`tileStops`) and
 * is applied at once. A button with nowhere to go is disabled and says why.
 * Out of the Tab order, as the parameter steppers are: the field itself takes
 * the arrow keys.
 */
export function TileStepper({ value, extent, allowed = always, label, onStep }: {
  value: number;
  extent: number;
  allowed?: (extent: number) => boolean;
  label: string;
  onStep: (extent: number) => void;
}): React.ReactElement {
  const up = steppedTile(value, extent, "up", allowed);
  const down = steppedTile(value, extent, "down", allowed);
  return (
    <span className="stepper">
      <button type="button" tabIndex={-1} aria-label={`increase ${label}`} disabled={up === null}
        title={up === null ? `no larger tile: ${extent} is the whole axis` : `${up}`}
        onClick={() => up !== null && onStep(up)}>▴</button>
      <button type="button" tabIndex={-1} aria-label={`decrease ${label}`} disabled={down === null}
        title={down === null ? "no smaller tile" : `${down}`}
        onClick={() => down !== null && onStep(down)}>▾</button>
    </span>
  );
}

/** The axis length beside a field, so the limit is in sight before it is reached. */
export const ExtentLimit = ({ extent }: { extent: number }): React.ReactElement => (
  <span className="tile-extent-of" title={`the axis is ${extent} long; a tile is at most that`}>of {extent}</span>
);

export const STEP_HINT = "▴/▾ or the arrow keys step through powers of two and divisors of the axis, Home and End go to 1 and the whole axis";

/**
 * One tile extent on an axis of `extent` elements: typed as any whole number up
 * to the axis, or stepped (`TileStepper`, ↑/↓, Home/End) through the stops,
 * as a spin button. `allowed` narrows both, for owners with a further limit.
 * A step is applied at once, as an explicit act; typing goes through the
 * draft (`DraftField`).
 */
export function TileExtentField({
  value, extent, allowed = always, apply, label, title, invalidTitle, className, showExtent = true,
}: {
  value: number;
  extent: number;
  allowed?: (extent: number) => boolean;
  apply: (value: number, explicit: boolean) => void;
  label: string;
  title: string;
  invalidTitle?: string;
  className: string;
  /** Off where the axis length is already shown beside the field. */
  showExtent?: boolean;
}): React.ReactElement {
  return (
    <span className="tile-extent">
      <DraftField
        value={String(value)}
        parse={(text) => {
          const parsed = parseTileExtent(text);
          return parsed !== null && parsed <= extent && allowed(parsed) ? parsed : null;
        }}
        apply={apply}
        step={(from, key) => {
          const step = TILE_STEP_KEYS[key];
          return step ? steppedTile(from, extent, step, allowed) : undefined;
        }}
        spin={{ now: value, min: 1, max: extent }}
        label={label}
        title={`${title}; ${STEP_HINT}`}
        invalidTitle={invalidTitle ?? `a whole number from 1 to ${extent}`}
        className={className}
        inputMode="numeric"
      />
      <TileStepper value={value} extent={extent} allowed={allowed} label={label} onStep={(next) => apply(next, true)} />
      {showExtent && <ExtentLimit extent={extent} />}
    </span>
  );
}
