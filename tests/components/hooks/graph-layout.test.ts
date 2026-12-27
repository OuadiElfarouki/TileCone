import { afterEach, describe, expect, it, vi } from "vitest";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { useGraphLayout } from "../../../src/components/hooks/useGraphLayout";
import * as jobs from "../../../src/worker/layout-jobs";

afterEach(() => { vi.restoreAllMocks(); vi.unstubAllGlobals(); });

describe("graph layout render", () => {
  it("keeps placement usable without running Dagre in a browser render", () => {
    const compiled = jobs.compileArtifact("X = Tensor(4, 32, 256)\nY = relu(X)\n");
    if (!compiled.ok) throw new Error(compiled.diagnostics[0].message);
    const { resolved, artifact } = compiled;
    vi.stubGlobal("Worker", class {});
    const layout = vi.spyOn(jobs, "layoutArtifact").mockImplementation(() => { throw new Error("layout on UI thread"); });
    function Probe() {
      const state = useGraphLayout(resolved, artifact.layout, 42, artifact.graphPx, { X: { axes: [0, 1] } }, null);
      expect(state.layout).toBe(artifact.layout);
      expect(state.pending).toBe(true);
      return null;
    }
    renderToStaticMarkup(createElement(Probe));
    expect(layout).not.toHaveBeenCalled();
  });

  it("reports a page without Worker support as pending until the job has run", () => {
    const compiled = jobs.compileArtifact("X = Tensor(4, 32, 256)\nY = relu(X)\n");
    if (!compiled.ok) throw new Error(compiled.diagnostics[0].message);
    const { resolved, artifact } = compiled;
    vi.stubGlobal("Worker", undefined);
    const seen: ReturnType<typeof useGraphLayout>[] = [];
    function Probe({ layout }: { layout: typeof artifact.layout | null }) {
      seen.push(useGraphLayout(resolved, layout, null, artifact.graphPx, {}, null));
      return null;
    }
    renderToStaticMarkup(createElement(Probe, { layout: null }));
    renderToStaticMarkup(createElement(Probe, { layout: artifact.layout }));
    expect(seen).toEqual([
      { layout: null, pending: true, error: null },
      { layout: artifact.layout, pending: false, error: null },
    ]);
  });
});
