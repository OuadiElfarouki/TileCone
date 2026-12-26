import React, { useEffect, useMemo, useRef, useState } from "react";
import { graphOutputs, type ResolvedGraph, type ResolvedTensor } from "../../core/graph";
import { checkTile } from "../../core/plan/plan";
import { useStore } from "../../state/store";
import { useCanvasGrid } from "../hooks/useCanvasGrid";
import { distinctAxisNames } from "../../view/tensor/shape-label";
import { proposedPlanTile } from "../../view/tensor/seeds";
import { DraftField } from "../chrome/DraftField";
import "./PlanTileControls.css";

export function parseTileExtent(text: string): number | null {
  if (!/^\s*\d+\s*$/.test(text)) return null;
  const value = Number(text);
  return Number.isSafeInteger(value) && value >= 1 ? value : null;
}

/** Validation includes the task count, which must also fit a safe integer. */
function validTile(graph: ResolvedGraph, id: string, tile: number[]): boolean {
  return checkTile(graph, id, tile) === null;
}

/** One field per axis of a tensor's plan tile, applied as a plan edit. */
export function PlanTileAxes({ tensor, tile, where = "", onApply }: {
  tensor: ResolvedTensor;
  tile: readonly number[];
  /** Tells these fields from the panel's to a reader who hears their names. */
  where?: string;
  /** What to do with a new tile; by default the tensor is retiled. */
  onApply?: (tile: number[]) => void;
}): React.ReactElement {
  const graph = useStore((s) => s.resolved)!;
  const setPlanTile = useStore((s) => s.setPlanTile);
  const names = distinctAxisNames(tensor);
  const following = useStore((s) => typeof s.planLinks[tensor.id] === "string");
  return (
    <div className="plan-tile-axes" role="group" aria-label={`${tensor.name} tile${where}`}>
      <span className="muted">tile</span>
      {tile.length === 0 ? <span className="muted">scalar</span> : tile.map((extent, axis) => (
        <label className="plan-tile-axis" key={axis}>
          <span>{names[axis]}</span>
          <DraftField
            value={String(extent)}
            parse={(text) => {
              const value = parseTileExtent(text);
              if (value === null) return null;
              const next = [...tile];
              next[axis] = value;
              return validTile(graph, tensor.id, next) ? value : null;
            }}
            apply={(value, explicit) => {
              if (value === extent && !(explicit && following)) return;
              const next = [...tile];
              next[axis] = value;
              if (onApply) onApply(next);
              else setPlanTile(tensor.id, next);
            }}
            label={`${tensor.name} tile ${names[axis]}${where}`}
            title={`tile extent on ${names[axis]}, of ${tensor.resolved[axis]}; Enter or leaving the field applies, Escape abandons`}
            invalidTitle="expected a positive whole number and a safe task count"
            className="box-range plan-tile-axis-field"
            inputMode="numeric"
          />
        </label>
      ))}
    </div>
  );
}

/** Drafts here are local until the complete tile is applied in one action. */
function NewTileForm({ graph, tensor, onAdded }: {
  graph: ResolvedGraph;
  tensor: ResolvedTensor;
  onAdded: () => void;
}): React.ReactElement {
  const grid = useCanvasGrid();
  const viewCfgs = useStore((s) => s.viewCfgs);
  const createPlanTile = useStore((s) => s.createPlanTile);
  const plan = useStore((s) => s.plan);
  const seed = useMemo(() => proposedPlanTile(graph, plan, tensor.id, grid, viewCfgs), [graph, plan, tensor.id, grid, viewCfgs]);
  // An untouched axis follows the proposal. Keep each typed field independent, so
  // a new proposal updates untouched axes without discarding a partial edit.
  const [edits, setEdits] = useState<Partial<Record<number, string>>>({});
  // A graph replacement can reuse the same tensor id with a different shape.
  useEffect(() => setEdits({}), [graph, tensor.id]);
  const draft = seed.map((value, axis) => edits[axis] ?? String(value));
  const names = distinctAxisNames(tensor);
  const parsed = draft.map(parseTileExtent);
  const complete = parsed.length === tensor.resolved.length && parsed.every((n) => n !== null);
  const tile = complete ? parsed as number[] : null;
  const valid = tile !== null && validTile(graph, tensor.id, tile);
  return (
    <form className="plan-new-tile-form" onSubmit={(event) => {
      event.preventDefault();
      if (!valid || !tile) return;
      onAdded();
      createPlanTile(tensor.id, tile);
    }}>
      <div className="plan-tile-axes" role="group" aria-label={`new ${tensor.name} tile`}>
        <span className="muted">tile</span>
        {draft.length === 0 ? <span className="muted">scalar</span> : draft.map((value, axis) => (
          <label className="plan-tile-axis" key={axis}>
            <span>{names[axis]}</span>
            <input
              className={`box-range plan-tile-axis-field${parseTileExtent(value) === null ? " invalid" : ""}`}
              value={value}
              inputMode="numeric"
              aria-label={`new ${tensor.name} tile ${names[axis]}`}
              aria-invalid={parseTileExtent(value) === null}
              title="positive whole-number tile extent"
              onChange={(event) => {
                const value = event.target.value;
                setEdits((old) => ({ ...old, [axis]: value }));
              }}
              onKeyDown={(event) => {
                if (event.key === "Escape") {
                  event.stopPropagation();
                  setEdits((old) => ({ ...old, [axis]: undefined }));
                  event.currentTarget.blur();
                }
              }}
            />
          </label>
        ))}
      </div>
      {complete && !valid && <span className="hint">The task count is too large.</span>}
      <button className="mini" type="submit" disabled={!valid}>tile</button>
    </form>
  );
}

/** Choose a produced tensor and its tile before making any plan gesture. */
export function AddPlanTensor(): React.ReactElement {
  const graph = useStore((s) => s.resolved)!;
  const planTiles = useStore((s) => s.planTiles);
  const available = Object.values(graph.tensors).filter((tensor) => tensor.producer && !planTiles[tensor.id]);
  const [selected, setSelected] = useState("");
  const chosen = available.find((tensor) => tensor.id === selected) ?? available[0];
  const details = useRef<HTMLDetailsElement>(null);
  return (
    <details className="plan-add-tensor" ref={details}>
      <summary>tile tensor</summary>
      {chosen ? (
        <>
          <label className="plan-add-tensor-select">
            <span className="muted">tensor</span>
            <select aria-label="tensor to tile" value={chosen.id} onChange={(event) => setSelected(event.target.value)}>
              {available.map((tensor) => <option value={tensor.id} key={tensor.id}>{tensor.name}</option>)}
            </select>
          </label>
          <NewTileForm key={chosen.id} graph={graph} tensor={chosen} onAdded={() => {
            // If keyboard focus was inside the form it is about to disappear.
            // Pointer-used buttons have already been released by the focus policy.
            if (details.current?.contains(document.activeElement)) details.current.querySelector("summary")?.focus();
          }} />
        </>
      ) : <p className="hint">Every produced tensor is tiled.</p>}
    </details>
  );
}

/**
 * The studied tensor's tile, on the canvas: the inspected task's tensor, or the
 * graph's result before anything is inspected. Any extent can be typed. Only
 * this tensor is set here; the ones it is computed from follow its tile.
 */
export function StudiedTile(): React.ReactElement | null {
  const graph = useStore((s) => s.resolved);
  const plan = useStore((s) => s.plan);
  const studied = useStore((s) => s.planTask?.tensorId);
  const viewCfgs = useStore((s) => s.viewCfgs);
  const setPlanTileAt = useStore((s) => s.setPlanTileAt);
  const setPlanTile = useStore((s) => s.setPlanTile);
  const grid = useCanvasGrid();
  const tensor = graph && (studied ? graph.tensors[studied] : graphOutputs(graph).find((output) => output.producer));
  const tile = useMemo(
    () => tensor && (plan?.families.get(tensor.id)?.tile ?? proposedPlanTile(graph, plan, tensor.id, grid, viewCfgs)),
    [graph, plan, tensor, grid, viewCfgs]
  );
  if (!tensor || !tile?.length) return null;
  return (
    <div className="grid-controls studied-tile"
      title={`${tensor.name}'s tile, in elements per axis. The tensors it is computed from follow it, unless you set their own.`}>
      <b>{tensor.name}</b>
      <PlanTileAxes tensor={tensor} tile={tile} where=" on the canvas"
        onApply={(next) => plan?.families.has(tensor.id) ? setPlanTile(tensor.id, next) : setPlanTileAt(tensor.id, next, next.map(() => 0))} />
    </div>
  );
}
