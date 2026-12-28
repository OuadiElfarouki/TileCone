/** The jobs that place a graph. Apart from `analysis-jobs.ts`, whose plan jobs the
 * main realm also runs, so that the page does not load Dagre with them. */
import type { ResolvedGraph } from "../core/graph";
import { tryCompileDSL, type CompilerDiagnostic } from "../parse/compiler";
import { buildBaseGraphLayout } from "../view/graph/base-layout";
import { tensorCardSize, type CardShapeView } from "../view/tensor/card-size";
import { viewAxes } from "../view/tensor/tensor-view";
import { graphScale, planeExtents } from "../view/tensor/tiling";
import type { BaseGraphLayout, Arrangement, DrawnArrangement } from "../view/graph/graph-scene";
import type { CompileArtifact } from "./analysis-protocol";

const graphPlanes = (resolved: ResolvedGraph): { rows: number; cols: number }[] =>
  Object.values(resolved.tensors).map((tensor) => {
    const shape = tensor.resolved;
    const { rowAxis, colAxis } = viewAxes(shape);
    return planeExtents(shape, rowAxis, colAxis);
  });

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
  return buildBaseGraphLayout(graph, (tensor) => tensorCardSize(tensor, graphPx, views[tensor.id]), arrangement);
}

/** Compile, infer, and structurally lay out a graph. Safe to call in a Worker
 * because every returned field is structured-cloneable. */
export function compileArtifact(source: string, arrangement?: Arrangement):
  | { ok: true; artifact: CompileArtifact; resolved: ResolvedGraph }
  | { ok: false; diagnostics: CompilerDiagnostic[] } {
  const result = tryCompileDSL(source);
  if (!result.ok) return result;
  const { graph, resolved } = result.program;
  const graphPx = graphScale(graphPlanes(resolved));
  const layout = layoutArtifact(resolved, graphPx, {}, arrangement);
  return {
    ok: true,
    resolved,
    artifact: { graph, resolved, graphPx, layout, warnings: result.program.warnings },
  };
}
