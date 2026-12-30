import { useEffect, useMemo, useRef, useState, type RefObject } from "react";
import type { ResolvedTensor } from "../../core/graph";
import type { TilePlan } from "../../core/plan/plan";
import { tilesBox } from "../../core/plan/tile-family";
import { fromBox, subtract } from "../../core/region";
import { useDark, useStore } from "../../state/store";
import { lensColor } from "../../view/reuse-lens";
import { dragAt, visibleApproximation } from "../../view/tensor/gesture";
import { HeatPaint, Layer, paintScale, PlanPaint, type GridGeom } from "../../view/tensor/grid";
import { buildLayers, buildPlanPaint, composeCardLayers } from "../../view/tensor/layers";
import { buildReplayPaint } from "../../view/tensor/replay-paint";
import { viewAxes, type ViewCfg } from "../../view/tensor/tensor-view";
import { editsTiles, keyboardTile, nextHue, partHue, partsOn } from "../../view/workspace";
import { useDebounced } from "../hooks/useDebounced";
import { cancelDeal, deal, holdPicture, prefersStill } from "./deal";
import { drawGrid } from "./draw-grid";
import type { useCardGesture } from "./useCardGesture";
import type { useLensPaint } from "./useLensPaint";

/**
 * How long the view must hold still before a card re-rasterises, in ms.
 *
 * Long enough that a continuous wheel gesture rasterises once at its end
 * rather than at each of the 32 paint buckets in an octave, short enough that
 * the sharper raster arrives while the reader is still looking at what they
 * zoomed to. Between the two the CSS transform scales the existing raster, so
 * the picture is never absent, only briefly softer.
 */
export const ZOOM_SETTLE_MS = 140;

/**
 * Draws a card's canvas: collects what the analysis, the plan, the replay and
 * the gesture in progress put on this tensor, and rasterises it. Returns the
 * two facts about that picture the card states in words.
 */
export function useCardPaint({
  tensor, cfg, geom, canvasRef, outRef, interactive, planView, plan, lens, gesture,
  slice, viewScale, renderScale, rasterize, rasterPixels,
}: {
  tensor: ResolvedTensor;
  cfg: ViewCfg;
  geom: GridGeom;
  canvasRef: RefObject<HTMLCanvasElement>;
  outRef: RefObject<HTMLCanvasElement>;
  interactive: boolean;
  planView: boolean;
  plan: TilePlan | null;
  lens: ReturnType<typeof useLensPaint>;
  gesture: Pick<ReturnType<typeof useCardGesture>, "drag" | "hoverCell" | "dragToBox" | "planPointer" | "planProposal">;
  /** The index of the slice shown, or null for a card that is not a deck. */
  slice: number | null;
  viewScale: number;
  renderScale: number;
  rasterize: boolean;
  rasterPixels?: number;
}) {
  const shape = tensor.resolved;
  const { rowAxis, colAxis } = viewAxes(shape, cfg);
  const { drag, hoverCell, dragToBox, planPointer, planProposal } = gesture;
  const selection = useStore((s) => s.selection);
  const backwardRes = useStore((s) => s.backwardRes);
  const forwardRes = useStore((s) => s.forwardRes);
  // Subscribe only to this tensor's preview entry. A hover query can touch a
  // subset of the graph; cards outside it retain `undefined` and do not render.
  const prev = useStore((s) => s.preview?.backward?.tensors.get(tensor.id));
  const prevForward = useStore((s) => s.preview?.forward?.tensors.get(tensor.id));
  const perBox = useStore((s) => s.perBox);
  const focusedBox = useStore((s) => s.focusedBox);
  // The heavier outline says which tile the keys act on, so it goes where they do.
  const keyTile = useStore((s) => (editsTiles(s) ? keyboardTile(s) : null));
  const hiddenBoxes = useStore((s) => s.hiddenBoxes);
  const direction = useStore((s) => s.direction);
  const showEntangled = useStore((s) => s.showEntangled);
  const entangledAll = useStore((s) => s.entangled);
  // Only the family's tensor and the ones some replayed task reaches repaint
  // on each frame. Unrelated cards keep selecting null and React.memo can
  // leave their canvases alone. The replay belongs to the Plan view, whose
  // paint it overlays.
  const replayPlayback = useStore((s) => {
    const playback = s.replayPlayback;
    return playback && s.inspectorTab === "plan" && (
      playback.replay.task.tensorId === tensor.id ||
      playback.replay.frames.some((frame) => frame.reach.has(tensor.id))
    ) ? playback : null;
  });
  const planSupply = useStore((s) => s.planSupply);
  /** The step of the inspected task being shown, while it is still that task
   * of that plan: what it reaches on this tensor, and whether one is shown. */
  const stepping = useStore((s) =>
    s.inspectorTab === "plan" && !!s.planStep && s.planStep.plan === s.plan && s.planStep.task === s.planTask
  );
  const stepRegion = useStore((s) =>
    s.inspectorTab === "plan" && s.planStep && s.planStep.plan === s.plan && s.planStep.task === s.planTask
      ? s.planStep.reach.get(tensor.id) ?? null
      : null
  );
  /** The tasks of this tensor a lineage row in the Plan view points at. */
  const lineage = useStore((s) =>
    s.inspectorTab === "plan" && s.lineageFocus?.tensorId === tensor.id ? s.lineageFocus : null
  );
  /**
   * The scale this card is rasterised for, which trails the scale it is shown
   * at while the view is moving.
   *
   * Zoom changes both of the paint inputs - the backing-store multiplier and
   * the fine paint bucket - and a wheel gesture crosses 32 buckets per octave,
   * so following it live re-rasterised every card in the graph dozens of times
   * for one gesture. The CSS transform scales what is already drawn in the
   * meantime, so nothing disappears; the raster catches up once the view
   * stops. The first value is taken as it arrives, so a card is never blank
   * and a headless caller sees exactly what it always did.
   */
  const [paintAt, setPaintAt] = useState({ view: viewScale, render: renderScale });
  const settlePaint = useDebounced(setPaintAt, ZOOM_SETTLE_MS);
  useEffect(() => {
    if (paintAt.view === viewScale && paintAt.render === renderScale) return;
    settlePaint({ view: viewScale, render: renderScale });
  }, [viewScale, renderScale, paintAt, settlePaint]);
  const drawScale = paintScale(paintAt.view);
  const paintRenderScale = paintAt.render;
  /** The slice last drawn, so a redraw knows whether it is a deal. */
  const dealtRef = useRef<number | null>(null);

  const parts = useMemo(() => partsOn(selection, tensor.id), [selection, tensor.id]);
  const hues = useMemo(
    () => selection?.parts.map((_, index) => partHue(selection.parts, index)) ?? [],
    [selection]
  );
  const newHue = useMemo(() => nextHue(selection?.parts ?? []), [selection]);
  /* One entry per (part, meeting operation) that lands on this card. A part can
     be entangled with this tensor at more than one node, and those are separate
     facts, so they are separate layers rather than a union. */
  const entangled = useMemo(
    () =>
      entangledAll?.flatMap((forPart, index) =>
        forPart
          .filter((e) => e.tensorId === tensor.id)
          .map((e) => ({ index, region: e.region }))
      ) ?? [],
    [entangledAll, tensor.id]
  );
  const isSelected = parts.length > 0;
  const back = backwardRes?.tensors.get(tensor.id);
  const fwd = forwardRes?.tensors.get(tensor.id);
  const dark = useDark();

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    if (!rasterize) {
      // Setting dimensions releases the previous backing store. Keep the DOM
      // canvas and its CSS geometry for focus, gestures, and graph placement.
      if (canvas.width !== 0) canvas.width = 0;
      if (canvas.height !== 0) canvas.height = 0;
      cancelDeal(canvas, outRef.current);
      dealtRef.current = null;
      return;
    }
    let layers: Layer[];
    let paint: PlanPaint | undefined;
    const dragRegion = drag ? fromBox(dragToBox(drag)) : null;
    // The box a click here would take, outlined; the Plan view has its own.
    const hoverRegion = !planView && !drag && hoverCell && interactive
      ? fromBox(dragToBox(dragAt(hoverCell)))
      : null;
    if (planView) {
      const planned = buildPlanPaint({
        tensorId: tensor.id,
        rowAxis,
        colAxis,
        dark,
        plan,
        supply: planSupply,
        proposed: tensor.producer ? planProposal : null,
        pointer: planPointer,
        recede: replayPlayback?.opacity ?? 0,
        step: stepRegion,
        stepping,
      });
      layers = planned.layers;
      paint = planned.paint;
      // A lineage row being pointed at outlines the tasks it names here, in
      // place of the inspected task's direct producers: solid where a task is
      // reached for certain, dashed where it is only possible. The two sets
      // are kept apart, since the strokes are translucent and would compound.
      const lineageFamily = lineage && plan?.families.get(tensor.id);
      if (lineage && lineageFamily)
        paint = {
          ...paint,
          tiles: [
            ...lineage.definite.boxes.map((b) => ({ box: tilesBox(lineageFamily, b), definite: true })),
            ...subtract(lineage.coordinates, lineage.definite).boxes
              .map((b) => ({ box: tilesBox(lineageFamily, b), definite: false })),
          ],
        };
    } else {
      layers = buildLayers({
        tensorId: tensor.id,
        dark,
        direction,
        isSelected,
        parts,
        partCount: selection?.parts.length ?? 0,
        hues,
        nextHue: newHue,
        perBox,
        hiddenBoxes,
        focusedBox,
        keyTile,
        back,
        fwd,
        prev,
        prevForward,
        dragRegion,
        hoverRegion,
        entangled,
        showEntangled,
      });
    }

    // Under the reuse lens this card shows counts instead of cones and
    // replay fills; its tiles keep their outlines (`composeCardLayers`).
    const heat: HeatPaint | undefined = lens?.complete
      ? { pieces: lens.pieces.map((p) => ({ box: p.box, color: lensColor(p.count, lens.max, dark) })), hatch: !lens.exact }
      : undefined;
    const replayed = replayPlayback && !lens
      ? buildReplayPaint({ tensorId: tensor.id, dark, playback: replayPlayback })
      : null;
    // The run's producer tiles take the place of the inspected task's, in
    // the same neutral outline.
    if (paint && replayed?.tiles.length) paint = { ...paint, tiles: replayed.tiles };
    layers = composeCardLayers({
      layers,
      replay: replayed?.layers ?? [],
      lens: !!lens,
      gesture: planView ? planPointer : dragRegion ?? hoverRegion,
    });
    // A redraw that changes the slice shown is a deal. Hold the old picture
    // before it is painted over, so it can leave while the new one arrives.
    // The deal is not cancelled by later repaints: a replay repaints within a
    // deal's length, and the front canvas can be redrawn while it moves. The
    // next deal, leaving the deck, or culling ends it.
    const last = dealtRef.current;
    dealtRef.current = slice;
    const way = slice !== null && last !== null && last !== slice && !prefersStill()
      ? (Math.sign(slice - last) as 1 | -1)
      : 0;
    const out = outRef.current;
    if (slice === null && last !== null) cancelDeal(canvas, out);
    const held = way !== 0 && !!out && holdPicture(canvas, out);
    drawGrid(canvas, shape, cfg, geom, layers, dark, paintRenderScale, drawScale, paint, rasterPixels, heat);
    if (held && out) deal(canvas, out, way as 1 | -1);
  }, [
    slice,
    back,
    rasterize,
    rasterPixels,
    cfg,
    dark,
    direction,
    drag,
    dragToBox,
    outRef,
    canvasRef,
    entangled,
    showEntangled,
    focusedBox,
    keyTile,
    fwd,
    geom,
    hiddenBoxes,
    isSelected,
    replayPlayback,
    lens,
    parts,
    hues,
    newHue,
    perBox,
    drawScale,
    prev,
    prevForward,
    paintRenderScale,
    selection?.parts.length,
    shape,
    tensor.id,
    planView,
    plan,
    planSupply,
    planPointer,
    rowAxis,
    colAxis,
    planProposal,
    tensor.producer,
    hoverCell,
    interactive,
    lineage,
    stepRegion,
    stepping,
  ]);

  // Exactness is carried by hatching on the canvas; this repeats it in the
  // header because an over-approximation must never be mistakable for ground
  // truth, and hatching is easy to miss on a small or sparsely covered card.
  const planDemand = planView
    ? [...(planSupply?.demand ?? []), ...(planSupply?.computes ?? [])].filter((d) => d.tensorId === tensor.id)
    : [];
  const approximation = planView
    ? visibleApproximation(...planDemand.map((d) => d.region))
    : visibleApproximation(
        back?.region,
        fwd?.region,
        ...(showEntangled
          ? entangled
              .filter(({ index }) => !hiddenBoxes.has(index))
              .map(({ region }) => region)
          : [])
      );

  return { isSelected, approximation };
}
