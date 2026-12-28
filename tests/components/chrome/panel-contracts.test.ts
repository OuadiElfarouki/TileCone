import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { PanelFrame } from "../../../src/components/chrome/PanelFrame";
import { ShortcutsDialog } from "../../../src/components/chrome/ShortcutsDialog";
import { SidePanel } from "../../../src/components/chrome/SidePanel";
import { useStore } from "../../../src/state/store";

// Static renders should observe the live test store, matching the inspector's
// render-contract tests. Actions remain the real Zustand implementation.
vi.mock("../../../src/state/store", async (importOriginal) => {
  const actual = await importOriginal<typeof import("../../../src/state/store")>();
  return { ...actual, useStore: Object.assign(
    (selector: (state: ReturnType<typeof actual.useStore.getState>) => unknown) =>
      selector(actual.useStore.getState()),
    actual.useStore
  ) };
});

const S = () => useStore.getState();
let restoreConsoleError = () => {};

beforeEach(() => {
  S().applyDSL("X = Tensor(8)\nY = relu(X)\n");
  useStore.setState({
    panelCollapsed: { left: false, right: false },
    panelW: { left: 330, right: 300 },
  });
  // React warns about useLayoutEffect during server rendering. These tests
  // inspect markup only; focus transitions require browser-level coverage.
  const consoleError = vi.spyOn(console, "error").mockImplementation(() => {});
  restoreConsoleError = () => consoleError.mockRestore();
});

afterEach(() => restoreConsoleError());

describe("panel accessibility contracts", () => {
  it("connects source errors to the editor and announces them", () => {
    S().applyDSL("Y = relu(Missing)\n");
    const html = renderToStaticMarkup(createElement(SidePanel));

    expect(html).toContain('<aside class="side-panel" aria-label="Graph source and operations">');
    expect(html).toContain('aria-invalid="true"');
    expect(html).toContain('aria-describedby="source-status"');
    expect(html).toContain('aria-errormessage="source-status"');
    expect(html).toContain('id="source-status" role="alert" aria-live="assertive"');
  });

  it("unmounts collapsed contents and exposes an adjustable open separator", () => {
    useStore.setState({ panelCollapsed: { left: true, right: false } });
    const collapsed = renderToStaticMarkup(createElement(
      PanelFrame,
      {
        side: "left",
        label: "source",
        children: createElement("span", null, "transient panel content"),
      }
    ));
    expect(collapsed).not.toContain("transient panel content");
    expect(collapsed).toContain("show source");

    useStore.setState({ panelCollapsed: { left: false, right: false } });
    const open = renderToStaticMarkup(createElement(
      PanelFrame,
      {
        side: "left",
        label: "source",
        children: createElement("span", null, "transient panel content"),
      }
    ));
    expect(open).toContain("transient panel content");
    expect(open).toContain('role="separator" tabindex="0" aria-label="source panel width"');
    expect(open).toContain('aria-valuenow="330"');
  });

  it("lists a group's members together and offers no grouping for one operation", () => {
    const single = renderToStaticMarkup(createElement(SidePanel));
    expect(single).toContain('class="operation-row');
    expect(single).not.toContain("Ctrl/Cmd-click");
    expect(single).not.toContain("aria-keyshortcuts=\"Control+Enter");

    S().applyDSL("X = Tensor(8)\nA = relu(X)\nB = relu(X)\nC = relu(A)\n");
    const ids = (names: string[]) => S().resolved!.topo
      .filter((node) => names.includes(S().resolved!.tensors[node.outputs[0]].name)).map((node) => node.id);
    S().createOperationGroup(ids(["A", "C"]), "Group 1");
    expect(S().operationGroups).toHaveLength(1);
    const html = renderToStaticMarkup(createElement(SidePanel));
    expect(html).toContain("Shift-click to mark the operations between");
    // Rows stay plain buttons: marking is a description, not a pressed state.
    expect(html).not.toContain("aria-pressed");
    expect(html).toContain('aria-keyshortcuts="Control+Enter Meta+Enter Shift+Enter Shift+F10"');
    // C follows A inside the group, ahead of B, which the topological order puts between them.
    const at = (name: string) => html.indexOf(`<code>${name} = relu(`);
    expect(at("A")).toBeGreaterThan(html.indexOf("<strong>Group 1</strong>"));
    expect(at("A")).toBeLessThan(at("C"));
    expect(at("C")).toBeLessThan(at("B"));
    // The arrow discloses the group; the name selects it and says when it is selected.
    expect(html).toMatch(/class="operation-group-disclosure"[^>]*aria-expanded="true"[^>]*aria-label="fold Group 1"/);
    expect(html).toContain('aria-label="select Group 1"');
    S().setSelectedGroup(ids(["A"])[0]);
    const chosen = renderToStaticMarkup(createElement(SidePanel));
    expect(chosen).toContain('class="operation-group selected');
    expect(chosen).toContain('aria-label="select Group 1, selected"');
    // A member selected instead marks the header apart from the group being selected.
    S().setSelectedOp(ids(["C"])[0]);
    const holding = renderToStaticMarkup(createElement(SidePanel));
    expect(holding).toContain('class="operation-group contains-selected');
    expect(holding).not.toContain('class="operation-group selected');
    expect(holding).toContain('aria-label="select Group 1, contains selected operation"');
  });

  it("shows the store's marks on rows and how much of a group they cover on its header", () => {
    S().applyDSL("X = Tensor(8)\nA = relu(X)\nB = relu(X)\nC = relu(A)\n");
    const id = (name: string) => S().resolved!.topo.find((node) => S().resolved!.tensors[node.outputs[0]].name === name)!.id;
    S().createOperationGroup([id("A"), id("C")], "Group 1");
    const heading = (html: string) => html.match(/<div class="operation-group-heading"[^>]*>/)![0];
    const markedRows = (html: string) => html.match(/class="operation-row[^"]*range-selected/g)?.length ?? 0;
    expect(heading(renderToStaticMarkup(createElement(SidePanel)))).not.toContain("data-marked");

    S().toggleOperationMarks([id("A")]);
    const some = renderToStaticMarkup(createElement(SidePanel));
    expect(heading(some)).toContain('data-marked="some"');
    expect(some).toContain('aria-description="partly marked for grouping"');
    expect(markedRows(some)).toBe(1);

    // Ctrl/Cmd-click on the header's name toggles the members as one unit.
    S().toggleOperationMarks(S().operationGroups[0].nodeIds);
    const all = renderToStaticMarkup(createElement(SidePanel));
    expect(heading(all)).toContain('data-marked="all"');
    expect(markedRows(all)).toBe(2);
    S().toggleOperationMarks(S().operationGroups[0].nodeIds);
    expect(heading(renderToStaticMarkup(createElement(SidePanel)))).not.toContain("data-marked");

    // A folded group is marked whole, and its header says so without any rows.
    S().toggleOperationGroup(id("A"));
    S().markOperations([id("C")], false);
    const folded = renderToStaticMarkup(createElement(SidePanel));
    expect(heading(folded)).toContain('data-marked="all"');
    expect(markedRows(folded)).toBe(0);
  });

  it("opens the name field only for a rename begun in the list", () => {
    S().applyDSL("X = Tensor(8)\nA = relu(X)\nC = relu(A)\n");
    const ids = S().resolved!.topo.map((node) => node.id);
    S().createOperationGroup(ids, "Group 1");
    S().setRenamingGroup({ key: ids[0], surface: "canvas" });
    expect(renderToStaticMarkup(createElement(SidePanel))).not.toContain('aria-label="Group name"');
    S().setRenamingGroup({ key: ids[0], surface: "list" });
    const html = renderToStaticMarkup(createElement(SidePanel));
    expect(html).toContain('aria-label="Group name"');
    expect(html).toContain('value="Group 1"');
  });

  it("marks the shortcut sheet as modal", () => {
    const html = renderToStaticMarkup(createElement(ShortcutsDialog, {
      open: true,
      onClose: () => {},
    }));
    expect(html).toContain('role="dialog" aria-modal="true"');
    expect(html).toContain('aria-labelledby="shortcut-title"');
  });
});
