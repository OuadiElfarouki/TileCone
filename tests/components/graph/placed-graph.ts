import { useStore } from "../../../src/state/store";
import { layoutArtifact } from "../../../src/worker/layout-jobs";

/** Apply `source` with the placement a compile Worker would have returned.
 * Placement is asynchronous in the graph view, and a static render does not
 * wait for it. */
export function applyPlaced(source: string): void {
  useStore.getState().applyDSL(source);
  const { resolved, graphPx } = useStore.getState();
  useStore.setState({ baseLayout: resolved && layoutArtifact(resolved, graphPx) });
}
