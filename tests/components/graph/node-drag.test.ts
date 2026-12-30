import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import React, { createElement, isValidElement, ReactNode } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { GraphView } from "../../../src/components/graph/GraphView";
import { useStore } from "../../../src/state/store";
import { applyPlaced } from "./placed-graph";

vi.mock("../../../src/state/store", async (importOriginal) => {
  const actual = await importOriginal<typeof import("../../../src/state/store")>();
  return { ...actual, useStore: Object.assign(
    (selector: (state: ReturnType<typeof actual.useStore.getState>) => unknown) =>
      selector(actual.useStore.getState()),
    actual.useStore
  ) };
});

type OpProps = React.HTMLAttributes<HTMLDivElement>;

function findByClass(node: ReactNode, wanted: string): OpProps | undefined {
  if (Array.isArray(node)) {
    for (const child of node) {
      const found = findByClass(child, wanted);
      if (found) return found;
    }
  } else if (isValidElement<{ className?: string; children?: ReactNode }>(node)) {
    if (node.props.className?.split(" ").includes(wanted)) return node.props;
    return findByClass(node.props.children, wanted);
  }
}

const findOp = (node: ReactNode) => findByClass(node, "op-node");

// Capture the actual JSX handlers with React providing the hooks. This tests
// handler wiring and store effects, not the browser's pointer-capture behavior.
function operationProps(): OpProps {
  let props: OpProps | undefined;
  function Probe() {
    props = findOp(GraphView());
    return null;
  }
  renderToStaticMarkup(createElement(Probe));
  expect(props).toBeDefined();
  return props!;
}

/** The first tensor card's slot, which owns the card's move gesture, probed as
 *  `operationProps` probes the operation node. */
function cardProps(): OpProps {
  let props: OpProps | undefined;
  function Probe() {
    props = findByClass(GraphView(), "card-slot");
    return null;
  }
  renderToStaticMarkup(createElement(Probe));
  expect(props).toBeDefined();
  return props!;
}

/** The canvas container, which owns the pan and the background click. */
function canvasProps(): OpProps {
  let props: OpProps | undefined;
  function Probe() {
    props = findByClass(GraphView(), "graph-canvas");
    return null;
  }
  renderToStaticMarkup(createElement(Probe));
  expect(props).toBeDefined();
  return props!;
}

const arrow = (key: string, shiftKey = false) => ({
  key, shiftKey, ctrlKey: false, metaKey: false, altKey: false,
  preventDefault: vi.fn(), stopPropagation: vi.fn(),
}) as unknown as React.KeyboardEvent<HTMLDivElement>;

const pointer = (x: number, held: { ctrlKey?: boolean; metaKey?: boolean; shiftKey?: boolean } = {}) => ({
  pointerId: 1, button: 0, clientX: x, clientY: 0, target: null,
  ctrlKey: false, metaKey: false, shiftKey: false, ...held,
  currentTarget: { hasPointerCapture: vi.fn(() => true), releasePointerCapture: vi.fn(), setPointerCapture: vi.fn(), contains: vi.fn(() => true), focus: vi.fn() },
  preventDefault: vi.fn(), stopPropagation: vi.fn(),
}) as unknown as React.PointerEvent<HTMLDivElement>;

beforeEach(() => {
  applyPlaced("X = Tensor(8)\nY = relu(X)\n");
  useStore.getState().setCanvasTool("tiles");
  useStore.getState().setSelectedOp(null);
  // Layout effects do not run in this handler-only server-render harness.
  vi.spyOn(console, "error").mockImplementation(() => {});
});

afterEach(() => { vi.restoreAllMocks(); });

describe("pressing a node under the Tiles tool", () => {
  it("selects an operation without moving it, keeping the follow-up handlers", () => {
    const props = operationProps();
    props.onPointerDownCapture!(pointer(0));
    props.onPointerDown!(pointer(0));
    expect(useStore.getState().selectedOp).toBe("elementwise_Y");
    expect(useStore.getState().dragging).toBe(false);
    expect(useStore.getState().nodeOffsets).toEqual({});
    for (const name of ["onPointerMove", "onPointerUp", "onPointerCancel", "onLostPointerCapture"] as const)
      expect(props[name]).toBeTypeOf("function");
  });

  /* The press has to reach the canvas inside, which draws the tile. */
  it("leaves a press on a card to the card", () => {
    const event = pointer(0);
    cardProps().onPointerDownCapture!(event);
    expect(useStore.getState().dragging).toBe(false);
    expect(event.stopPropagation).not.toHaveBeenCalled();
    expect(event.preventDefault).not.toHaveBeenCalled();
  });
});

describe("moving a node by pointer", () => {
  it.each(["card", "operation"])("leaves portaled menu presses outside the %s DOM to the menu", (node) => {
    useStore.getState().setCanvasTool("arrange");
    const props = node === "card" ? cardProps() : operationProps();
    const event = pointer(0);
    vi.mocked(event.currentTarget.contains).mockReturnValue(false);
    props.onPointerDownCapture!(event);
    expect(event.preventDefault).not.toHaveBeenCalled();
    expect(event.stopPropagation).not.toHaveBeenCalled();
    expect(event.currentTarget.setPointerCapture).not.toHaveBeenCalled();
    expect(useStore.getState().dragging).toBe(false);
    expect(useStore.getState().selectedOp).toBeNull();
  });

  it.each(["card", "operation"])("focuses a moved %s for subsequent keyboard nudges", (node) => {
    useStore.getState().setCanvasTool("arrange");
    const props = node === "card" ? cardProps() : operationProps();
    const event = pointer(0);
    props.onPointerDownCapture!(event);
    expect(event.currentTarget.focus).toHaveBeenCalledWith({ preventScroll: true });
    props.onPointerUp!(event);
    const key = arrow("ArrowUp");
    Object.assign(key, { target: event.currentTarget, currentTarget: event.currentTarget });
    props.onKeyDown!(key);
    expect(Object.values(useStore.getState().nodeOffsets)[0].dy).toBeLessThan(0);
  });

  it.each([
    ["card", "ctrlKey"],
    ["card", "metaKey"],
    ["operation", "ctrlKey"],
    ["operation", "metaKey"],
  ] as const)("borrows the Arrange tool for one %s drag while %s is held", (node, key) => {
    const props = node === "card" ? cardProps() : operationProps();
    const depth = useStore.getState().workspaceHistory.length;
    const press = pointer(0, { [key]: true });
    props.onPointerDownCapture!(press);
    expect(press.stopPropagation).toHaveBeenCalled();
    expect(useStore.getState().dragging).toBe(true);

    props.onPointerMove!(pointer(5, { [key]: true }));
    props.onPointerUp!(pointer(5, { [key]: true }));
    expect(useStore.getState().dragging).toBe(false);
    expect(Object.values(useStore.getState().nodeOffsets)[0].dx).toBeGreaterThan(0);
    expect(useStore.getState().workspaceHistory).toHaveLength(depth + 1);
    expect(useStore.getState().canvasTool).toBe("tiles");
    expect(press.currentTarget.focus).not.toHaveBeenCalled();
    // A borrowed press is a move or a marking click, neither of which probes.
    if (node === "operation") expect(useStore.getState().selectedOp).toBeNull();
    expect(useStore.getState().operationMarks.ids).toEqual([]);
  });

  it("moves a card from a plain press under the Arrange tool", () => {
    useStore.getState().setCanvasTool("arrange");
    const props = cardProps();
    const press = pointer(0);
    props.onPointerDownCapture!(press);
    expect(press.stopPropagation).toHaveBeenCalled();
    props.onPointerMove!(pointer(5));
    props.onPointerUp!(pointer(5));
    expect(Object.keys(useStore.getState().nodeOffsets)).toEqual(["t:X"]);
  });

  it.each(["onPointerUp", "onPointerCancel", "onLostPointerCapture"] as const)(
    "%s finishes an active gesture after switching back to select",
    (finish) => {
      useStore.getState().setCanvasTool("arrange");
      const props = operationProps();
      const depth = useStore.getState().workspaceHistory.length;
      props.onPointerDownCapture!(pointer(0));
      props.onPointerMove!(pointer(5));
      expect(useStore.getState().dragging).toBe(true);
      expect(Object.keys(useStore.getState().nodeOffsets)).toHaveLength(1);

      useStore.getState().setCanvasTool("tiles");
      props[finish]!(pointer(5));
      expect(useStore.getState().dragging).toBe(false);
      if (finish === "onPointerUp") {
        expect(useStore.getState().workspaceHistory).toHaveLength(depth + 1);
        useStore.getState().undoWorkspace();
      } else {
        expect(useStore.getState().workspaceHistory).toHaveLength(depth);
      }
      expect(useStore.getState().nodeOffsets).toEqual({});
    }
  );
});

/* The Plan view keeps the arrangement as it stands: no press, borrowed
   modifier or arrow key moves a node there, whatever the remembered tool. */
describe("nodes in the Plan view", () => {
  afterEach(() => { useStore.getState().setInspectorTab("dependencies"); });

  it.each(["card", "operation"])("does not move a %s under the Arrange tool", (node) => {
    useStore.getState().setCanvasTool("arrange");
    useStore.getState().setInspectorTab("plan");
    const props = node === "card" ? cardProps() : operationProps();
    for (const held of [{}, { ctrlKey: true }, { metaKey: true }]) {
      const press = pointer(0, held);
      props.onPointerDownCapture!(press);
      expect(useStore.getState().dragging).toBe(false);
      props.onPointerMove!(pointer(5, held));
      props.onPointerUp!(pointer(5, held));
    }
    props.onKeyDown!(arrow("ArrowUp"));
    expect(useStore.getState().nodeOffsets).toEqual({});
    expect(useStore.getState().canvasTool).toBe("arrange");
  });

  it("gives a card no focus stop for nudging, and moves again back under Dependencies", () => {
    useStore.getState().setCanvasTool("arrange");
    useStore.getState().setInspectorTab("plan");
    expect(cardProps().tabIndex).toBeUndefined();
    useStore.getState().setInspectorTab("dependencies");
    const props = cardProps();
    props.onPointerDownCapture!(pointer(0));
    props.onPointerMove!(pointer(5));
    props.onPointerUp!(pointer(5));
    expect(Object.keys(useStore.getState().nodeOffsets)).toEqual(["t:X"]);
  });
});

describe("moving a node by keyboard", () => {
  beforeEach(() => useStore.getState().setCanvasTool("arrange"));

  it("nudges a card one step per press, each its own undo entry", () => {
    const depth = useStore.getState().workspaceHistory.length;

    // Each press is rendered before the next, as in the app: a move starts from the drawn scene.
    cardProps().onKeyDown!(arrow("ArrowRight"));
    cardProps().onKeyDown!(arrow("ArrowDown"));
    const moved = Object.values(useStore.getState().nodeOffsets)[0];
    expect(moved.dx).toBeGreaterThan(0);
    expect(moved.dy).toBeGreaterThan(0);
    expect(useStore.getState().workspaceHistory).toHaveLength(depth + 2);

    useStore.getState().undoWorkspace();
    expect(Object.values(useStore.getState().nodeOffsets)[0].dy).toBe(0);
  });

  it("travels eight times as far with Shift", () => {
    // Upwards, where this row of nodes leaves the card open space to move into.
    const props = cardProps();
    props.onKeyDown!(arrow("ArrowUp"));
    const step = Object.values(useStore.getState().nodeOffsets)[0].dy;
    expect(step).toBeLessThan(0);

    useStore.getState().resetNodeLayout();
    props.onKeyDown!(arrow("ArrowUp", true));
    expect(Object.values(useStore.getState().nodeOffsets)[0].dy).toBe(step * 8);
  });

  /* A nudge is the drag's motion sampled once, so it inherits the collision
     sweep: the operation node sits to this card's right in a left-to-right
     layout, and a long press lands against it rather than through it. */
  it("stops a nudge at a neighbour instead of tunnelling through it", () => {
    const props = cardProps();
    props.onKeyDown!(arrow("ArrowRight", true));

    const dx = Object.values(useStore.getState().nodeOffsets)[0].dx;
    expect(dx).toBeGreaterThan(0);
    expect(dx).toBeLessThan(8 * 8);
  });

  it("leaves keys that are not a bare arrow to whoever else wants them", () => {
    const props = cardProps();
    const event = arrow("ArrowRight");
    (event as { ctrlKey: boolean }).ctrlKey = true;
    props.onKeyDown!(event);
    props.onKeyDown!(arrow("Home"));

    expect(useStore.getState().nodeOffsets).toEqual({});
    expect(event.preventDefault).not.toHaveBeenCalled();
  });

  /* Selection stays keyboard-accessible under the Tiles tool; only the move
     tool gives the arrows to a node. A card takes no focus at all there, so Tab
     goes on to its name. */
  it("gives a node the keys only under the Arrange tool", () => {
    useStore.getState().setCanvasTool("tiles");
    const locked = operationProps();
    expect(locked.tabIndex).toBe(0);
    locked.onKeyDown!(arrow("ArrowUp"));
    const card = cardProps();
    expect(card.tabIndex).toBeUndefined();
    card.onKeyDown!(arrow("ArrowUp"));
    expect(useStore.getState().nodeOffsets).toEqual({});

    useStore.getState().setCanvasTool("arrange");
    const unlocked = operationProps();
    expect(unlocked.tabIndex).toBe(0);
    unlocked.onKeyDown!(arrow("ArrowUp"));
    expect(cardProps().tabIndex).toBe(0);
    cardProps().onKeyDown!(arrow("ArrowUp"));
    expect(Object.keys(useStore.getState().nodeOffsets).sort()).toEqual(["n:elementwise_Y", "t:X"]);
    expect(useStore.getState().nodeOffsets["n:elementwise_Y"].dy).toBeLessThan(0);
  });
});


describe("selecting operations on the canvas", () => {
  it.each(["tiles", "arrange"] as const)("selects without recentering or drawing a tile (tool: %s)", (tool) => {
    useStore.getState().setCanvasTool(tool);
    const before = useStore.getState().selection;
    const props = operationProps();
    props.onClick!({ target: null, stopPropagation: vi.fn() } as unknown as React.MouseEvent<HTMLDivElement>);
    expect(useStore.getState().selectedOp).toBe("elementwise_Y");
    expect(useStore.getState().focusNode).toBeNull();
    expect(useStore.getState().selection).toBe(before);
    expect(operationProps().className).toContain("selected");
  });

  it.each(["Enter", " "])("selects with %s under the Tiles tool", (key) => {
    operationProps().onKeyDown!(arrow(key));
    expect(useStore.getState().selectedOp).toBe("elementwise_Y");
    expect(useStore.getState().nodeOffsets).toEqual({});
  });

  /* Moving the view is not choosing something else: a pan keeps the selected
     operation, and so does a cancelled press. A click on empty canvas clears it. */
  it("keeps the operation through a pan and clears it on a background click", () => {
    useStore.getState().setSelectedOp("elementwise_Y");
    const canvas = canvasProps();
    canvas.onPointerDown!(pointer(100));
    canvas.onPointerUp!(pointer(160));
    expect(useStore.getState().selectedOp).toBe("elementwise_Y");

    canvas.onPointerDown!(pointer(100));
    canvas.onPointerCancel!(pointer(100));
    expect(useStore.getState().selectedOp).toBe("elementwise_Y");

    canvas.onPointerDown!(pointer(100));
    canvas.onPointerUp!(pointer(101));
    expect(useStore.getState().selectedOp).toBeNull();
  });

  it("leaves the substitute button's press to its own handler", () => {
    const event = pointer(0);
    Object.assign(event, { target: { closest: () => ({}) } });
    operationProps().onPointerDown!(event);
    expect(useStore.getState().selectedOp).toBeNull();
    expect(event.preventDefault).not.toHaveBeenCalled();
  });
});

describe("node drag transaction boundaries", () => {
  it.each(["onPointerUp", "onPointerCancel", "onLostPointerCapture"] as const)(
    "ignores %s from another pointer", (finish) => {
      useStore.getState().setCanvasTool("arrange");
      const props = operationProps();
      const press = pointer(0);
      props.onPointerDownCapture!(press);
      props.onPointerMove!(pointer(5));
      const other = pointer(20);
      Object.assign(other, { pointerId: 2 });
      props[finish]!(other);
      expect(useStore.getState().dragging).toBe(true);
      expect(press.currentTarget.releasePointerCapture).not.toHaveBeenCalled();
      props.onPointerCancel!(press);
      expect(useStore.getState().nodeOffsets).toEqual({});
      expect(press.currentTarget.releasePointerCapture).toHaveBeenCalledWith(1);
    }
  );

  it("commits the release position even without a preceding move event", () => {
    useStore.getState().setCanvasTool("arrange");
    const props = operationProps();
    const depth = useStore.getState().workspaceHistory.length;
    props.onPointerDownCapture!(pointer(0));
    props.onPointerUp!(pointer(5));
    expect(Object.values(useStore.getState().nodeOffsets)[0].dx).toBeGreaterThan(0);
    expect(useStore.getState().workspaceHistory).toHaveLength(depth + 1);
    useStore.getState().undoWorkspace();
    expect(useStore.getState().nodeOffsets).toEqual({});
  });

  it.each(["card", "operation"])("ignores the keys on a %s while it is dragged, so one undo takes the drag back", (node) => {
    useStore.getState().setCanvasTool("arrange");
    const props = node === "card" ? cardProps() : operationProps();
    const depth = useStore.getState().workspaceHistory.length;
    props.onPointerDownCapture!(pointer(0));
    props.onPointerMove!(pointer(5));
    const dragged = useStore.getState().nodeOffsets, marks = useStore.getState().operationMarks;
    const key = arrow("ArrowUp");
    props.onKeyDown!(key);
    props.onKeyDown!(arrow("Enter"));
    expect(key.preventDefault).toHaveBeenCalled();
    expect(useStore.getState().nodeOffsets).toEqual(dragged);
    expect(useStore.getState().operationMarks).toBe(marks);
    props.onPointerUp!(pointer(5));
    expect(useStore.getState().workspaceHistory).toHaveLength(depth + 1);
    useStore.getState().undoWorkspace();
    expect(useStore.getState().nodeOffsets).toEqual({});
  });

  it.each(["onPointerUp", "onPointerCancel"] as const)(
    "does not apply an old drag to a replacement graph on %s", (finish) => {
      useStore.getState().setCanvasTool("arrange");
      const props = operationProps();
      props.onPointerDownCapture!(pointer(0));
      props.onPointerMove!(pointer(5));
      applyPlaced("X = Tensor(16)\nY = relu(X)\n");
      const before = useStore.getState();
      props.onPointerMove!(pointer(10));
      props[finish]!(pointer(10));
      expect(useStore.getState().nodeOffsets).toEqual(before.nodeOffsets);
      expect(useStore.getState().workspaceHistory).toEqual(before.workspaceHistory);
      expect(useStore.getState().dragging).toBe(false);
    }
  );
});

/* Marking needs two operations; a graph of one offers no grouping. */
describe("marking operations on the canvas", () => {
  beforeEach(() => {
    applyPlaced("X = Tensor(8)\nY = relu(X)\nZ = relu(Y)\n");
    useStore.getState().setCanvasTool("tiles");
    useStore.getState().setSelectedOp(null);
    useStore.getState().clearOperationMarks();
  });
  const click = (held: { ctrlKey?: boolean; metaKey?: boolean; shiftKey?: boolean } = {}) =>
    ({ ...pointer(0, held), detail: 1 }) as unknown as React.MouseEvent<HTMLDivElement>;

  it("takes a click without a press as its own after a cancelled Ctrl-drag, and drops the drag's own click", () => {
    const props = operationProps();
    const cancelledDrag = () => {
      props.onPointerDownCapture!(pointer(0, { ctrlKey: true }));
      props.onPointerMove!(pointer(5, { ctrlKey: true }));
      props.onPointerCancel!(pointer(5, { ctrlKey: true }));
    };
    cancelledDrag();
    props.onClick!(click({ ctrlKey: true }));
    expect(useStore.getState()).toMatchObject({ selectedOp: null, operationMarks: { ids: [] } });
    cancelledDrag();
    props.onClick!({ ...click(), detail: 0 } as React.MouseEvent<HTMLDivElement>);
    expect(useStore.getState()).toMatchObject({ selectedOp: "elementwise_Y", operationMarks: { ids: [] } });
  });

  it.each(["ctrlKey", "metaKey"] as const)("marks on a %s press released inside the click slop, without probing", (key) => {
    const props = operationProps();
    props.onPointerDownCapture!(pointer(0, { [key]: true }));
    expect(useStore.getState().dragging).toBe(true);
    props.onPointerMove!(pointer(3, { [key]: true }));
    props.onPointerUp!(pointer(3, { [key]: true }));
    // The click that follows the release was already decided by it.
    props.onClick!(click({ [key]: true }));
    expect(useStore.getState().operationMarks.ids).toEqual(["elementwise_Y"]);
    expect(useStore.getState().selectedOp).toBeNull();
    expect(useStore.getState().nodeOffsets).toEqual({});
  });

  it("moves and marks nothing on a Ctrl press that leaves the click slop", () => {
    const props = operationProps();
    props.onPointerDownCapture!(pointer(0, { ctrlKey: true }));
    props.onPointerMove!(pointer(12, { ctrlKey: true }));
    props.onPointerUp!(pointer(12, { ctrlKey: true }));
    props.onClick!(click({ ctrlKey: true }));
    expect(useStore.getState().operationMarks.ids).toEqual([]);
    expect(Object.values(useStore.getState().nodeOffsets)[0].dx).toBeGreaterThan(0);
  });

  it("marks on a Ctrl-click where no move can start, as in the Plan view", () => {
    useStore.getState().setInspectorTab("plan");
    try {
      const props = operationProps();
      props.onPointerDownCapture!(pointer(0, { ctrlKey: true }));
      props.onPointerDown!(pointer(0, { ctrlKey: true }));
      expect(useStore.getState().selectedOp).toBeNull();
      props.onClick!(click({ ctrlKey: true }));
      expect(useStore.getState().operationMarks.ids).toEqual(["elementwise_Y"]);
    } finally {
      useStore.getState().setInspectorTab("dependencies");
    }
  });

  it("probes and seeds on a plain click, and the next Ctrl-click marks both", () => {
    useStore.getState().markOperations(["elementwise_Z"], false);
    const props = operationProps();
    props.onPointerDownCapture!(pointer(0));
    props.onPointerDown!(pointer(0));
    props.onClick!(click());
    expect(useStore.getState().selectedOp).toBe("elementwise_Y");
    expect(useStore.getState().operationMarks.ids).toEqual([]);
    useStore.getState().toggleOperationMarks(["elementwise_Z"]);
    expect([...useStore.getState().operationMarks.ids].sort()).toEqual(["elementwise_Y", "elementwise_Z"]);
  });

  it("marks the range on a Shift press under the Arrange tool that does not move", () => {
    useStore.getState().setCanvasTool("arrange");
    // What a plain click on Z leaves: Z probed and seeded.
    useStore.getState().setSelectedOp("elementwise_Z");
    useStore.getState().seedOperationMarks(["elementwise_Z"]);
    const props = operationProps();
    props.onPointerDownCapture!(pointer(0, { shiftKey: true }));
    props.onPointerUp!(pointer(1, { shiftKey: true }));
    expect([...useStore.getState().operationMarks.ids].sort()).toEqual(["elementwise_Y", "elementwise_Z"]);
    expect(useStore.getState().nodeOffsets).toEqual({});
  });

  it("toggles marks with Ctrl+Enter and leaves a plain Enter to probe", () => {
    const props = operationProps();
    const key = (held: { ctrlKey?: boolean; shiftKey?: boolean }) => {
      const event = { ...arrow("Enter"), ...held };
      return Object.assign(event, { target: event, currentTarget: event }) as unknown as React.KeyboardEvent<HTMLDivElement>;
    };
    props.onKeyDown!(key({ ctrlKey: true }));
    expect(useStore.getState().operationMarks.ids).toEqual(["elementwise_Y"]);
    expect(useStore.getState().selectedOp).toBeNull();
    props.onKeyDown!(key({}));
    expect(useStore.getState().operationMarks.ids).toEqual([]);
    expect(useStore.getState().selectedOp).toBe("elementwise_Y");
  });

  it("lets a background click clear the marks with the probe", () => {
    useStore.getState().markOperations(["elementwise_Y"], false);
    const canvas = canvasProps();
    canvas.onPointerDown!(pointer(100));
    canvas.onPointerUp!(pointer(101));
    expect(useStore.getState().operationMarks.ids).toEqual([]);
  });
});
