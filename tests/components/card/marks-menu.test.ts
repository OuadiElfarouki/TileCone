import { beforeEach, expect, it, vi } from "vitest";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { TensorCard } from "../../../src/components/card/TensorCard";
import { useStore } from "../../../src/state/store";

const probe = vi.hoisted(() => ({ anchor: null as object | null, checked: [] as (readonly string[])[], entries: 0 }));
vi.mock("../../../src/components/chrome/OptionsMenu", () => ({
  useOptionsMenu: () => ({ anchor: probe.anchor, onContextMenu: () => {} }),
  OptionsMenu: ({ spec }: { spec: unknown[] }) => { probe.entries = spec.length; return null; },
}));
vi.mock("../../../src/components/hooks/useOperationGroupMenu", () => ({
  useOperationGroupMenu: (ids: readonly string[]) => {
    probe.checked.push(ids);
    return { spec: [{ kind: "action", id: "group", label: "Group", title: "" }], handlers: { action: {}, choice: {} } };
  },
}));
vi.mock("../../../src/state/store", async (original) => {
  const actual = await original<typeof import("../../../src/state/store")>();
  return { ...actual, useStore: Object.assign(
    (selector: (state: ReturnType<typeof actual.useStore.getState>) => unknown) => selector(actual.useStore.getState()), actual.useStore,
  ) };
});

const S = () => useStore.getState();
const render = () => {
  probe.checked.length = 0;
  renderToStaticMarkup(createElement(TensorCard, { tensor: S().resolved!.tensors.Y, px: 4, sharedPx: 4, renderScale: 1, viewScale: 1, withMarks: true }));
  return { checked: probe.checked, entries: probe.entries };
};

beforeEach(() => {
  S().applyDSL("X = Tensor(8)\nY = relu(X)\nZ = relu(Y)\n");
  S().markOperations(["elementwise_Y", "elementwise_Z"], false);
});

/* The check walks the graph, and every card drawn with the marks would repeat it. */
it("checks the marks for a card drawn with them only while its menu is open", () => {
  vi.spyOn(console, "error").mockImplementation(() => {});
  probe.anchor = null;
  const closed = render();
  expect(closed.checked).toEqual([[]]);
  const own = closed.entries;
  probe.anchor = { x: 0, y: 0, align: "start" };
  const open = render();
  expect(open.checked).toEqual([["elementwise_Y", "elementwise_Z"]]);
  expect(open.entries).toBeGreaterThan(own);
});
