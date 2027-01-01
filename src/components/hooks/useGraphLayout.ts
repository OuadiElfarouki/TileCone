import { useEffect, useRef, useState } from "react";
import type { ResolvedGraph } from "../../core/graph";
import type { BaseGraphLayout, DrawnArrangement } from "../../view/graph/graph-scene";
import type { CardShapeView } from "../../view/tensor/card-size";
import { analysisWorkerAvailable, cancelLayout, isAnalysisCancelled, layoutInWorker } from "../../state/analysis-worker-client";

type LayoutRequest = Parameters<typeof layoutInWorker>[0];

/** Place a graph where there is no Worker. The job is loaded on use because it
 * brings in Dagre, which a page with a Worker never runs. */
const layoutHere = async ({ graph, graphPx, views, arrangement }: LayoutRequest): Promise<BaseGraphLayout> =>
  (await import("../../worker/layout-jobs")).layoutArtifact(graph, graphPx, views, arrangement);

const keyOf = (arrangement: DrawnArrangement | null): string | null =>
  arrangement && JSON.stringify({
    direction: arrangement.direction, folded: arrangement.folded, collapsed: arrangement.collapsed,
    framed: arrangement.framed ?? [], scale: arrangement.scale,
  });

/** Commit only the current layout request. Keep the previous placement usable
 * while a remap runs, and isolate it from the plan/reuse worker queue. `views`
 * holds the cards whose footprint is not the default one. `arrangement` is what
 * the graph is to be laid out as, or null to choose it. */
export function useGraphLayout(
  graph: ResolvedGraph | null,
  defaultLayout: BaseGraphLayout | null,
  graphId: number | null,
  graphPx: number,
  views: Record<string, CardShapeView>,
  arrangement: DrawnArrangement | null,
) {
  const key = keyOf(arrangement);
  const needsLayout = !!graph && (!defaultLayout || Object.keys(views).length > 0 ||
    // Tensors were folded or shown, a group collapsed or expanded, or a size edit kept
    // what the new build did not choose.
    (key !== null && keyOf(defaultLayout) !== key));
  type Request = { graph: ResolvedGraph; views: typeof views; graphPx: number; key: string | null };
  const [completed, setCompleted] = useState<(Request & { layout: BaseGraphLayout }) | null>(null);
  const [failed, setFailed] = useState<(Request & { message: string }) | null>(null);
  const [attempt, setAttempt] = useState(0);
  const matches = (request: Request | null) => request?.graph === graph && request.views === views && request.graphPx === graphPx && request.key === key;

  // The caller records what a first layout chose, which asks for nothing new.
  const settled = matches(completed) || (matches(completed && { ...completed, key }) && keyOf(completed!.layout) === key);

  useEffect(() => {
    if (!graph || !needsLayout || settled) return;
    let live = true;
    const request = { graph, views, graphPx, key };
    const drawn = key ? JSON.parse(key) as DrawnArrangement : null;
    setFailed(null);
    const place = analysisWorkerAvailable() ? layoutInWorker : layoutHere;
    void place({ ...request, graphId, ...(drawn ? { arrangement: drawn } : {}) }).then((layout) => {
      if (live) setCompleted({ ...request, layout });
    }).catch((error: unknown) => {
      if (!live) return;
      if (isAnalysisCancelled(error)) setAttempt((n) => n + 1);
      else setFailed({ ...request, message: error instanceof Error ? error.message : String(error) });
    });
    return () => { live = false; cancelLayout(); };
  }, [graph, needsLayout, settled, graphId, graphPx, views, key, attempt]);

  // What is on screen stays there until its successor is ready. An earlier request's
  // result is not it when the default layout was drawn since.
  const drawnRef = useRef<{ graph: ResolvedGraph | null; layout: BaseGraphLayout | null } | null>(null);
  const current = !needsLayout ? defaultLayout : settled ? completed!.layout : null;
  useEffect(() => { if (current) drawnRef.current = { graph, layout: current }; }, [graph, current]);

  return {
    layout: current ?? (drawnRef.current?.graph === graph ? drawnRef.current.layout : defaultLayout),
    pending: needsLayout && !settled && !matches(failed),
    error: matches(failed) ? failed!.message : null,
  };
}
