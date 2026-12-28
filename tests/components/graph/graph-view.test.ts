import { isPrimaryPress } from "../../../src/components/pointer";
import { compileDSL } from "../../../src/parse/compiler";
import { focusOperation, focusRequest } from "../../../src/view/workspace";
import { describe, expect, it } from "vitest";
import { canSelectOperation, edgePresentation, visibleEntangledTensorIds } from "../../../src/components/graph/GraphView";
import { canStartGraphPan } from "../../../src/components/graph/useGraphViewport";
import {
  centredOn,
  fittedTransform,
  graphZoomBounds,
  isBackgroundClick,
  lowZoomBound,
  membersFrame,
  operandFrame,
} from "../../../src/view/graph/viewport";

const target = (blocked: boolean) => ({
  closest: (selector: string) => {
    expect(selector).toContain(".card-slot");
    expect(selector).toContain(".op-node");
    expect(selector).toContain(".layout-controls");
    return blocked ? {} : null;
  },
});

describe("graph viewport pan hit-testing", () => {
  it("accepts the canvas and inner layout background", () => {
    expect(canStartGraphPan(null)).toBe(true);
    expect(canStartGraphPan(target(false))).toBe(true);
  });

  it("leaves tensor cards, operation nodes, and controls in charge of their gestures", () => {
    expect(canStartGraphPan(target(true))).toBe(false);
  });
});

describe("background click versus pan", () => {
  const press = { x0: 100, y0: 100 };

  it("reads a release within a few pixels of the press as a click", () => {
    expect(isBackgroundClick(press, { clientX: 100, clientY: 100 })).toBe(true);
    expect(isBackgroundClick(press, { clientX: 103, clientY: 102 })).toBe(true);
  });

  it("reads a longer travel as a pan", () => {
    expect(isBackgroundClick(press, { clientX: 140, clientY: 100 })).toBe(false);
    expect(isBackgroundClick(press, { clientX: 100, clientY: 96 })).toBe(true);
    expect(isBackgroundClick(press, { clientX: 100, clientY: 94 })).toBe(false);
  });
});

describe("operation select hit-testing", () => {
  const pressTarget = (onOwnClick: boolean) => ({
    closest: (selector: string) => {
      expect(selector).toContain(".expand-btn");
      return onOwnClick ? {} : null;
    },
  });

  it("selects from anywhere on an operation's box", () => {
    expect(canSelectOperation(null)).toBe(true);
    expect(canSelectOperation(pressTarget(false))).toBe(true);
  });

  /* The operation's chevron substitutes the primitive subgraph, a click of its
     own that a select on the same press would swallow. */
  it("leaves the substitute button its click", () => {
    expect(canSelectOperation(pressTarget(true))).toBe(false);
  });
});

describe("connector stacking", () => {
  it("puts inactive context behind cards and active connectors in front", () => {
    expect(edgePresentation(true, false)).toEqual({ className: "edge dim", layer: "behind" });
    expect(edgePresentation(true, true)).toEqual({ className: "edge hot", layer: "front" });
    expect(edgePresentation(false, false)).toEqual({ className: "edge", layer: "front" });
  });
});

describe("entanglement visibility", () => {
  const entries = [
    [{ tensorId: "B", nodeId: "left" }],
    [
      { tensorId: "C", nodeId: "right" },
      { tensorId: "D", nodeId: "right" },
    ],
  ];

  it("restores entangled tensor cards without including hidden tiles", () => {
    expect(visibleEntangledTensorIds(entries, new Set([1]), true)).toEqual(new Set(["B"]));
  });

  it("restores no cards while the view is disabled", () => {
    expect(visibleEntangledTensorIds(entries, new Set(), false)).toEqual(new Set());
  });
});

describe("graph viewport fit", () => {
  /* The axis that limited the scale keeps the 20px margin exactly; the slack on
     the other is split, rather than collecting below and to the right. */
  it("centres the fitted scene, translating negative scene origins", () => {
    const tf = fittedTransform(
      { left: -100, top: -50, width: 400, height: 200 },
      { width: 440, height: 300 }
    );

    expect(tf.k).toBe(1);
    const left = tf.x + -100 * tf.k;
    const right = 440 - (tf.x + (-100 + 400) * tf.k);
    const top = tf.y + -50 * tf.k;
    const bottom = 300 - (tf.y + (-50 + 200) * tf.k);

    expect(left).toBe(20);
    expect(right).toBe(20);
    expect(top).toBe(bottom);
    expect(top).toBe(50);
  });

  /* The view switch sits over the top of the canvas and the controls over the
     bottom. A fitted scene keeps its margins inside what they leave, so no bar
     covers a card's title; the zoom-out floor reads the same insets. */
  it("fits the scene between the overlay bars", () => {
    const scene = { left: 0, top: 0, width: 400, height: 1000 };
    const viewport = { width: 1000, height: 500 };
    const insets = { top: 40, bottom: 44 };
    const tf = fittedTransform(scene, viewport, undefined, insets);
    expect(tf.k).toBeCloseTo((500 - 40 - 44 - 40) / 1000);
    expect(tf.y).toBeCloseTo(40 + 20);
    expect(500 - (tf.y + 1000 * tf.k)).toBeCloseTo(44 + 20);
    const bounds = { min: 1, max: 4 };
    expect(lowZoomBound(scene, viewport, bounds, insets)).toBeCloseTo(fittedTransform(scene, viewport, bounds, insets).k);
  });

  it("keeps the smallest tensor legible and stops where supersampling stops", () => {
    const bounds = graphZoomBounds([
      { kind: "tensor", w: 120, h: 35 },
      { kind: "tensor", w: 300, h: 200 },
      { kind: "op", w: 64, h: 20 },
    ]);
    expect(bounds.min).toBe(14 / 35);
    expect(bounds.max).toBe(4);
  });

  it("fits the entire scene even below the manual legibility floor", () => {
    const tf = fittedTransform(
      { left: 0, top: 0, width: 10_000, height: 10_000 },
      { width: 400, height: 300 },
      { min: 0.4, max: 4 }
    );
    expect(tf.k).toBeLessThan(0.4);
    // Height limited the scale here, so the vertical margin is the 20px one and
    // the horizontal slack is shared.
    expect(tf.y).toBe(20);
    expect(300 - (tf.y + 10_000 * tf.k)).toBeCloseTo(20);
    expect(tf.x).toBeCloseTo(400 - (tf.x + 10_000 * tf.k));
    expect(tf.x + 10_000 * tf.k).toBeLessThanOrEqual(380);
    expect(tf.y + 10_000 * tf.k).toBeLessThanOrEqual(280);
  });

  /* The companion to the rule above. Since a fitted view may sit below the
     manual floor, zooming out has to be allowed back down to it, from wherever
     the user has zoomed to. The clamp therefore takes no current scale: keyed
     to one, zooming in past the floor raised the floor and left the overview
     reachable only through `fit`, with the zoom-out button still live. */
  it("lets zoom-out return to a fitted view below the legibility floor", () => {
    const scene = { left: 0, top: 0, width: 10_000, height: 10_000 };
    const viewport = { width: 400, height: 300 };
    const bounds = { min: 0.4, max: 4 };
    const fitted = fittedTransform(scene, viewport, bounds).k;

    expect(lowZoomBound(scene, viewport, bounds)).toBeCloseTo(fitted);
    expect(lowZoomBound(scene, viewport, bounds)).toBeLessThan(bounds.min);
  });

  /* An operation row centres its operator, so the seam takes any node and puts
     its middle in the middle - a tensor card and a 70x30 op node alike. */
  it("puts a node's centre in the middle of the viewport", () => {
    const viewport = { width: 1000, height: 600 };
    for (const node of [
      { x: 0, y: 0, w: 70, h: 30 },
      { x: 400, y: 250, w: 300, h: 200 },
    ]) {
      for (const k of [0.2, 1, 2.5]) {
        const { x, y } = centredOn(node, viewport, k);
        expect(x + (node.x + node.w / 2) * k).toBeCloseTo(viewport.width / 2);
        expect(y + (node.y + node.h / 2) * k).toBeCloseTo(viewport.height / 2);
      }
    }
  });

  it("keeps the ordinary floor when the scene fits above it", () => {
    const scene = { left: 0, top: 0, width: 200, height: 150 };
    const viewport = { width: 1200, height: 800 };
    const bounds = { min: 0.4, max: 4 };
    expect(lowZoomBound(scene, viewport, bounds)).toBe(0.4);
  });
});

describe("which presses start a gesture", () => {
  it("is the primary button alone: a secondary press is the context menu's", () => {
    expect(isPrimaryPress({ button: 0 })).toBe(true);
    expect(isPrimaryPress({ button: 1 })).toBe(false);
    expect(isPrimaryPress({ button: 2 })).toBe(false);
  });
});

describe("framing an operation with its operands", () => {
  const node = (kind: "op" | "tensor", id: string, x: number, y: number, w = 100, h = 80) =>
    ({ kind, id, x, y, w, h });
  const scene = {
    nodes: [
      node("tensor", "A", 0, 0),
      node("tensor", "B", 0, 200),
      node("op", "mm", 160, 120, 40, 30),
      node("tensor", "C", 260, 100),
      node("tensor", "Far", 3000, 0),
    ],
  };

  it("bounds the operation, what it reads and what it writes, and nothing else", () => {
    expect(operandFrame(scene, { id: "mm", inputs: ["A", "B"], outputs: ["C"] }))
      .toEqual({ left: 0, top: 0, width: 360, height: 280 });
  });

  it("fits that frame far tighter than the whole scene", () => {
    const viewport = { width: 1000, height: 600 };
    const frame = operandFrame(scene, { id: "mm", inputs: ["A", "B"], outputs: ["C"] })!;
    const whole = { left: 0, top: 0, width: 3100, height: 280 };
    expect(fittedTransform(frame, viewport).k).toBeGreaterThan(2 * fittedTransform(whole, viewport).k);
  });

  it("is null for an operation the scene does not place", () => {
    expect(operandFrame(scene, { id: "missing", inputs: ["A"], outputs: ["C"] })).toBeNull();
  });
});

describe("framing a group", () => {
  const node = (kind: "op" | "tensor", id: string, x: number, y: number, extra: object = {}) =>
    ({ kind, id, x, y, w: 40, h: 30, ...extra });
  const members = [
    { id: "a", inputs: ["X"], outputs: ["T"] },
    { id: "b", inputs: ["T"], outputs: ["Y"] },
  ];

  it("bounds every expanded member and the drawn cards they read and write", () => {
    const scene = { nodes: [
      node("tensor", "X", 0, 0), node("op", "a", 0, 100), node("tensor", "T", 0, 200),
      node("op", "b", 0, 300), node("tensor", "Y", 100, 400), node("tensor", "Far", 900, 900),
    ] };
    expect(membersFrame(scene, members)).toEqual({ left: 0, top: 0, width: 140, height: 430 });
  });

  it("bounds a collapsed group's node, by its key or its calls, without the cards it hides", () => {
    const scene = { nodes: [
      node("tensor", "X", 0, 0), node("op", "group:a", 0, 100, { group: "a", calls: ["a", "b"] }),
      node("tensor", "Y", 0, 200), node("tensor", "Far", 900, 900),
    ] };
    expect(membersFrame(scene, members)).toEqual({ left: 0, top: 0, width: 40, height: 230 });
  });

  it("is null when no member is placed", () => {
    expect(membersFrame({ nodes: [node("tensor", "X", 0, 0)] }, members)).toBeNull();
  });
});

describe("the operation focus goes to", () => {
  const graph = compileDSL("A = Tensor(4, 4, dtype=float32)\nB = Tensor(4, 4, dtype=float32)\nC = matmul(A, B)\nD = relu(C)\n").resolved;
  const opOf = (tensorId: string) => graph.tensors[tensorId].producer!.nodeId;
  const part = (tensorId: string) => ({ tensorId, box: [{ lo: 0, hi: 1 }, { lo: 0, hi: 1 }] });
  const base = {
    resolved: graph, selectedOp: null, selectedGroup: null, inspectorTab: "dependencies" as const,
    planTask: null, selection: null, analysisGroup: null,
  };

  it("is the selected operation when there is one", () => {
    expect(focusOperation({ ...base, selectedOp: opOf("D"), selection: { parts: [part("C")] } })).toBe(opOf("D"));
  });

  it("is the selected group's first member, which a collapsed group's node stands for", () => {
    expect(focusOperation({ ...base, selectedGroup: opOf("C"), selection: { parts: [part("D")] } })).toBe(opOf("C"));
  });

  it("falls back to what computes the active tile group, or the inspected task under Plan", () => {
    expect(focusOperation({ ...base, selection: { parts: [part("C"), part("D")] }, analysisGroup: "C" })).toBe(opOf("C"));
    expect(focusOperation({ ...base, inspectorTab: "plan", planTask: { tensorId: "D" } })).toBe(opOf("D"));
  });

  it("is none with nothing selected, drawn or inspected", () => {
    expect(focusOperation(base)).toBeNull();
  });

  it("asks for a selected group as a group, and for anything else as an operation with its operands", () => {
    expect(focusRequest({ ...base, selectedGroup: opOf("C"), selection: { parts: [part("D")] } }))
      .toEqual({ kind: "group", id: opOf("C") });
    expect(focusRequest({ ...base, selectedOp: opOf("D") })).toEqual({ kind: "op", id: opOf("D"), frame: "operands" });
    expect(focusRequest(base)).toBeNull();
  });
});
