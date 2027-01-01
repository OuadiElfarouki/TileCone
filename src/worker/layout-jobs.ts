/** The jobs that place a graph. Apart from `analysis-jobs.ts`, whose plan jobs the
 * main realm also runs, so that the page does not load Dagre with them. */
import type { ResolvedGraph } from "../core/graph";
import { tryCompileDSL, type CompilerDiagnostic } from "../parse/compiler";
import type { CollapsedGroup } from "../view/graph/collapse";
import { buildBaseGraphLayout } from "../view/graph/base-layout";
import { cardPxIn, drawingScale, type DrawingScale } from "../view/tensor/drawing-scale";
import { tensorCardSize, type CardShapeView } from "../view/tensor/card-size";
import { planesOf } from "../view/tensor/seeds";
import { graphScale } from "../view/tensor/tiling";
import type { BaseGraphLayout, Arrangement, DrawnArrangement } from "../view/graph/graph-scene";
import type { CompileArtifact } from "./analysis-protocol";

/** Structural placement for a graph's card footprints: each card's chosen
 * plane and hidden-axis reading, keyed by tensor, default when absent. A graph
 * already placed names its `arrangement`, so a changed card neither turns nor folds it;
 * without one it is chosen from the default cards, whatever `views` holds. This job
 * uses no selection or viewport state and can run independently of query
 * analysis. */
export function layoutArtifact(
  graph: ResolvedGraph,
  graphPx: number,
  views: Record<string, CardShapeView> = {},
  arrangement?: Arrangement | DrawnArrangement,
): BaseGraphLayout {
  if (!arrangement && Object.keys(views).length)
    return layoutArtifact(graph, graphPx, views, layoutArtifact(graph, graphPx));
  const asked = arrangement && "scale" in arrangement ? arrangement.scale : undefined;
  const scaleFor = (folded: readonly string[], collapsed: readonly CollapsedGroup[]): DrawingScale =>
    asked ?? drawingScale(graph, graphPx, folded, collapsed);
  const placed = buildBaseGraphLayout(graph, (folded, collapsed) => {
    const scale = scaleFor(folded, collapsed);
    return (tensor) => tensorCardSize(tensor, cardPxIn(scale, tensor.id), views[tensor.id]);
  }, arrangement);
  return { ...placed, scale: scaleFor(placed.folded, placed.collapsed) };
}

/** Compile, infer, and structurally lay out a graph. Safe to call in a Worker
 * because every returned field is structured-cloneable. */
export function compileArtifact(source: string, arrangement?: Arrangement):
  | { ok: true; artifact: CompileArtifact; resolved: ResolvedGraph }
  | { ok: false; diagnostics: CompilerDiagnostic[] } {
  const result = tryCompileDSL(source);
  if (!result.ok) return result;
  const { graph, resolved } = result.program;
  const graphPx = graphScale(planesOf(resolved));
  const layout = layoutArtifact(resolved, graphPx, {}, arrangement);
  return {
    ok: true,
    resolved,
    artifact: { graph, resolved, graphPx, layout, warnings: result.program.warnings },
  };
}
