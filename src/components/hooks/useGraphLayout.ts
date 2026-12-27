import { useEffect, useRef, useState } from "react";
import type { ResolvedGraph } from "../../core/graph";
import type { BaseGraphLayout, LayoutDirection } from "../../view/graph/graph-scene";
import type { CardShapeView } from "../../view/tensor/card-size";
import { analysisWorkerAvailable, cancelLayout, isAnalysisCancelled, layoutInWorker } from "../../state/analysis-worker-client";

type LayoutRequest = Parameters<typeof layoutInWorker>[0];

/** Place a graph where there is no Worker. The job is loaded on use because it
 * brings in Dagre, which a page with a Worker never runs. */
const layoutHere = async ({ graph, graphPx, views, direction }: LayoutRequest): Promise<BaseGraphLayout> =>
  (await import("../../worker/layout-jobs")).layoutArtifact(graph, graphPx, views, direction);

/** Commit only the current layout request. Keep the previous placement usable
 * while a remap runs, and isolate it from the plan/reuse worker queue. `views`
 * holds the cards whose footprint is not the default one. `direction` is the one
 * the graph is already laid out in, or null to choose it. */
export function useGraphLayout(
  graph: ResolvedGraph | null,
  defaultLayout: BaseGraphLayout | null,
  graphId: number | null,
  graphPx: number,
  views: Record<string, CardShapeView>,
  direction: LayoutDirection | null,
) {
  const needsLayout = !!graph && (!defaultLayout || Object.keys(views).length > 0 ||
    // A size edit keeps the direction, which the new build may not have chosen.
    (direction !== null && defaultLayout.direction !== direction));
  type Request = { graph: ResolvedGraph; views: typeof views; graphPx: number };
  const [completed, setCompleted] = useState<(Request & { layout: BaseGraphLayout }) | null>(null);
  const [failed, setFailed] = useState<(Request & { message: string }) | null>(null);
  const [attempt, setAttempt] = useState(0);
  const matches = (request: Request | null) => request?.graph === graph && request.views === views && request.graphPx === graphPx;

  // Read by the next request and never the reason for one: it changes with the
  // graph, or records what a finished request chose.
  const directionRef = useRef(direction);
  directionRef.current = direction;

  useEffect(() => {
    if (!graph || !needsLayout) return;
    let live = true;
    const request = { graph, views, graphPx };
    setFailed(null);
    const place = analysisWorkerAvailable() ? layoutInWorker : layoutHere;
    void place({ ...request, graphId, direction: directionRef.current ?? undefined }).then((layout) => {
      if (live) setCompleted({ ...request, layout });
    }).catch((error: unknown) => {
      if (!live) return;
      if (isAnalysisCancelled(error)) setAttempt((n) => n + 1);
      else setFailed({ ...request, message: error instanceof Error ? error.message : String(error) });
    });
    return () => { live = false; cancelLayout(); };
  }, [graph, needsLayout, graphId, graphPx, views, attempt]);

  return {
    layout: needsLayout && completed?.graph === graph ? completed.layout : defaultLayout,
    pending: needsLayout && !matches(completed) && !matches(failed),
    error: matches(failed) ? failed!.message : null,
  };
}
