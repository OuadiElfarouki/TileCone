import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { useKeyboard, FIT_GRAPH_EVENT, spaceIsReplays, TOGGLE_REPLAY_EVENT } from "../../../src/components/hooks/useKeyboard";
import { familyReplay } from "../../../src/core/plan/replay";
import { useStore } from "../../../src/state/store";
import { fromBox } from "../../../src/core/region";

vi.mock("react", async (importOriginal) => ({
  ...await importOriginal<typeof import("react")>(),
  useEffect: (effect: () => unknown) => { effect(); },
}));

let onKey: (event: KeyboardEvent) => void;
const showShortcuts = vi.fn();
const dispatchEvent = vi.fn();

beforeEach(() => {
  vi.stubGlobal("window", {
    addEventListener: (type: string, listener: typeof onKey) => {
      if (type === "keydown") onKey = listener;
    },
    removeEventListener: vi.fn(),
    dispatchEvent,
  });
  useStore.getState().applyDSL("X = Tensor(8)\nY = relu(X)\n");
  useStore.getState().setCanvasTool("arrange");
  useKeyboard({ shortcutsOpen: false, showShortcuts, closeShortcuts: vi.fn() });
});

afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
  vi.clearAllMocks();
});

const target = (owner: "node" | "menu" | "field" | "canvas") => ({
  tagName: owner === "field" ? "TEXTAREA" : "DIV",
  closest: (selector: string) => {
    if (owner === "node" && selector.includes("[data-node-move]")) return {};
    if (owner === "menu" && selector.includes('[role="menu"]')) return {};
    return null;
  },
}) as unknown as HTMLElement;

const key = (name: string, owner: "node" | "menu" | "field" | "canvas" = "node", primary = false) => ({
  key: name, target: target(owner), ctrlKey: primary, metaKey: false,
  altKey: false, shiftKey: false, repeat: false, defaultPrevented: false,
  preventDefault: vi.fn(),
}) as unknown as KeyboardEvent;

describe("global shortcuts with movable node focus", () => {
  it("undoes a node move without requiring focus to leave the node", () => {
    const s = useStore.getState();
    s.setNodeOffset("t:X", { dx: 8, dy: 0 });
    s.commitNodeMove("t:X", { dx: 0, dy: 0 });
    const event = key("z", "node", true);
    onKey(event);
    expect(useStore.getState().nodeOffsets).toEqual({});
    expect(event.preventDefault).toHaveBeenCalled();
  });

  it("keeps Fit and Help available", () => {
    onKey(key("f"));
    expect(dispatchEvent.mock.calls[0][0].type).toBe(FIT_GRAPH_EVENT);
    onKey(key("?"));
    expect(showShortcuts).toHaveBeenCalledOnce();
  });

  it("leaves arrow keys to the node without moving a tile", () => {
    useStore.getState().setSelection("X", fromBox([{ lo: 0, hi: 1 }]), "replace");
    const selection = useStore.getState().selection;
    const move = vi.spyOn(useStore.getState(), "nudgeSelection");
    const event = key("ArrowRight");
    onKey(event);
    expect(move).not.toHaveBeenCalled();
    expect(useStore.getState().selection).toBe(selection);
    expect(event.preventDefault).not.toHaveBeenCalled();
  });

  it("edits no tile under Arrange, wherever the focus is, and does under Tiles", () => {
    const s = useStore.getState();
    s.setSelection("X", fromBox([{ lo: 0, hi: 1 }]), "replace");
    const selection = useStore.getState().selection;
    for (const name of ["ArrowRight", "Delete", "Backspace", "h"]) onKey(key(name, "canvas"));
    expect(useStore.getState().selection).toBe(selection);
    expect(useStore.getState().hiddenBoxes.size).toBe(0);
    s.setCanvasTool("tiles");
    onKey(key("Delete", "canvas"));
    expect(useStore.getState().selection).toBeNull();
  });

  it.each(["menu", "field"] as const)("preserves shortcut ownership for a %s", (owner) => {
    const undo = vi.spyOn(useStore.getState(), "undoWorkspace");
    onKey(key("z", owner, true));
    onKey(key("f", owner));
    onKey(key("?", owner));
    expect(undo).not.toHaveBeenCalled();
    expect(dispatchEvent).not.toHaveBeenCalled();
    expect(showShortcuts).not.toHaveBeenCalled();
  });
});

/* Escape backs out of the innermost mode, and under the Arrange tool the tool is
   that mode - unless a gesture is in flight, which cancels itself and is the
   whole of the press. */
/* Alt+← steps back along followed producers in the Plan view. Alt+← and Alt+→
   are claimed everywhere else too, since on some platforms they are the
   browser's Back and Forward. */
describe("Alt + arrow", () => {
  const alt = (name: string) => ({ ...key(name, "canvas"), altKey: true }) as KeyboardEvent;
  beforeEach(() => {
    useStore.getState().setCanvasTool("tiles");
    useStore.getState().setInspectorTab("dependencies");
    useStore.getState().setSnapToGrid(false);
    useStore.getState().setSelection("Y", fromBox([{ lo: 0, hi: 2 }]), "replace");
  });

  it("steps back along followed producers in the Plan view", () => {
    const s = useStore.getState();
    s.applyDSL("X = Tensor(8)\nY = relu(X)\nZ = relu(Y)\n");
    s.setInspectorTab("plan");
    s.setPlanTile("Y", [2]);
    s.setPlanTileAt("Z", [2], [0]);
    s.followPlanTask({ tensorId: "Y", coord: [0] });
    const event = alt("ArrowLeft");
    onKey(event);
    expect(useStore.getState().planTask).toEqual({ tensorId: "Z", coord: [0] });
    expect(event.preventDefault).toHaveBeenCalled();
  });

  it("claims Back and Forward in the Dependencies view, changing nothing", () => {
    const selection = useStore.getState().selection;
    for (const name of ["ArrowLeft", "ArrowRight"]) {
      const event = alt(name);
      onKey(event);
      expect(event.preventDefault).toHaveBeenCalled();
    }
    expect(useStore.getState().selection).toBe(selection);
  });
});

/* The reuse lens is an overlay on one card, so it is the innermost thing
   Escape can take down - before the Arrange tool, and alone. */
describe("Escape and the reuse lens", () => {
  it("takes the lens down first, leaving the tool", () => {
    useStore.getState().setReuseLens({ view: "dependencies", nodeId: "n", tensorId: "X" });
    const event = key("Escape");
    onKey(event);
    expect(useStore.getState().reuseLens).toBeNull();
    expect(useStore.getState().canvasTool).toBe("arrange");
    expect(event.preventDefault).toHaveBeenCalled();
  });
});

/* Space pauses or resumes a replay. A focused control keeps Space for itself,
   except the replay's own controls and its launcher, where focus is left
   after pressing them. */
describe("Space and the replay", () => {
  const element = (tagName: string, matches: string[] = []) => ({
    tagName, isContentEditable: false,
    closest: (selector: string) => (matches.some((m) => selector.includes(m)) ? {} : null),
  }) as unknown as HTMLElement;
  const space = (el: HTMLElement, repeat = false) => ({
    key: " ", target: el, ctrlKey: false, metaKey: false, altKey: false, shiftKey: false,
    repeat, defaultPrevented: false, preventDefault: vi.fn(),
  }) as unknown as KeyboardEvent;
  const toggles = () => dispatchEvent.mock.calls.filter(([e]) => e.type === TOGGLE_REPLAY_EVENT).length;

  beforeEach(() => {
    useStore.getState().setInspectorTab("plan");
    useStore.getState().setPlanTileAt("Y", [2], [0]);
    const s = useStore.getState();
    s.setReplayPlayback({ replay: familyReplay(s.plan!, s.planTask!), plan: s.plan!, visited: 1, paused: false, exiting: false, opacity: 1 });
  });
  afterEach(() => {
    useStore.getState().setReplayPlayback(null);
    useStore.getState().setInspectorTab("dependencies");
  });

  it("asks the replay to toggle, claiming the key once per press", () => {
    const event = space(element("DIV"));
    onKey(event);
    onKey(space(element("DIV"), true));
    expect(toggles()).toBe(1);
    expect(event.preventDefault).toHaveBeenCalled();
  });

  it("takes Space from the replay's controls and its scrubber", () => {
    onKey(space(element("BUTTON", ["[data-replay-keys]", "button"])));
    onKey(space(element("INPUT", ["[data-replay-keys]"])));
    expect(toggles()).toBe(2);
  });

  it("leaves Space to other controls and fields, and does nothing with no replay", () => {
    const button = space(element("BUTTON", ["button"]));
    onKey(button);
    onKey(space(element("TEXTAREA")));
    expect(button.preventDefault).not.toHaveBeenCalled();
    useStore.getState().setInspectorTab("dependencies");
    onKey(space(element("DIV")));
    expect(toggles()).toBe(0);
  });

  it("reads a target without an element's methods as the workspace", () => {
    expect(spaceIsReplays(null)).toBe(true);
    expect(spaceIsReplays(element("SUMMARY", ["summary"]))).toBe(false);
  });
});

describe("Escape and the Arrange tool", () => {
  it("returns to Tiles, including from a focused node", () => {
    const event = key("Escape");
    onKey(event);
    expect(useStore.getState().canvasTool).toBe("tiles");
    expect(event.preventDefault).toHaveBeenCalled();
  });

  it("only cancels a drag in flight, keeping the tool", () => {
    useStore.getState().setDragging(true);
    onKey(key("Escape"));
    expect(useStore.getState().canvasTool).toBe("arrange");
    useStore.getState().setDragging(false);

    // A node drag cancels itself on the same press and says so by preventing it.
    const handled = { ...key("Escape"), defaultPrevented: true } as KeyboardEvent;
    onKey(handled);
    expect(useStore.getState().canvasTool).toBe("arrange");

    onKey(key("Escape"));
    expect(useStore.getState().canvasTool).toBe("tiles");
  });

  it("leaves an open menu to cancel itself", () => {
    onKey(key("Escape", "menu"));
    expect(useStore.getState().canvasTool).toBe("arrange");
  });

  /* The Plan view has no Arrange tool in effect, so Escape releases the task and
     the remembered tool is left for the Dependencies view. */
  it("releases the inspected task in the Plan view and keeps the tool for later", () => {
    const s = useStore.getState();
    s.setInspectorTab("plan");
    s.planTaskAt("Y", [0]);
    expect(useStore.getState().planTask).not.toBeNull();
    onKey(key("Escape"));
    expect(useStore.getState().planTask).toBeNull();
    expect(useStore.getState().canvasTool).toBe("arrange");
    useStore.getState().setInspectorTab("dependencies");
  });
});


describe("one Escape ends one thing", () => {
  const S = () => useStore.getState();
  beforeEach(() => {
    S().applyDSL("X = Tensor(8, 8)\nY = relu(X)\nZ = relu(Y)\n");
    S().setCanvasTool("tiles");
  });
  const op = () => S().resolved!.topo[0].id;

  it("cancels a drag and keeps the operation being moved", () => {
    S().setCanvasTool("arrange");
    S().setSelectedOp(op());
    onKey({ ...key("Escape"), defaultPrevented: true } as KeyboardEvent);
    expect(S()).toMatchObject({ canvasTool: "arrange", selectedOp: op() });
  });

  it("unwinds the marks, then Arrange, then the selection", () => {
    S().setCanvasTool("arrange");
    S().setSelectedOp(op());
    S().markOperations(S().resolved!.topo.map((node) => node.id), false);
    onKey(key("Escape"));
    expect(S().operationMarks.ids).toEqual([]);
    expect(S()).toMatchObject({ canvasTool: "arrange", selectedOp: op() });
    onKey(key("Escape"));
    expect(S()).toMatchObject({ canvasTool: "tiles", selectedOp: op() });
    onKey(key("Escape"));
    expect(S().selectedOp).toBeNull();
  });

  it("ends a resize without leaving Arrange, and a resize drag without ending the resize", () => {
    S().setResizingTensor("Y");
    onKey({ ...key("Escape"), defaultPrevented: true } as KeyboardEvent);
    expect(S().resizingTensor).toBe("Y");
    onKey(key("Escape"));
    expect(S()).toMatchObject({ resizingTensor: null, canvasTool: "arrange" });
  });

  it("lets go of a drawn tile with the operation it lit, and keeps the tile", () => {
    S().setSelection("Y", fromBox([{ lo: 0, hi: 2 }, { lo: 0, hi: 2 }]), "replace");
    expect(S().selectedOp).toBe(op());
    const tiles = S().selection;
    onKey(key("Escape"));
    expect(S()).toMatchObject({ selectedOp: null, editBox: null });
    expect(S().selection).toBe(tiles);
  });

  it("leaves a field, or a menu, without letting go of the operation", () => {
    S().setSelectedOp(op());
    onKey(key("Escape", "menu"));
    const field = key("Escape", "field");
    Object.assign(field.target as object, { blur: vi.fn() });
    onKey(field);
    expect(S().selectedOp).toBe(op());
  });
});


describe("a graph whose source is pending", () => {
  it.each(["draft", "building"])("blocks workspace shortcuts while %s", (reason) => {
    const s = useStore.getState();
    s.setSelection("Y", fromBox([{ lo: 0, hi: 2 }]), "replace");
    const selection = useStore.getState().selection;
    const history = useStore.getState().workspaceHistory;
    const direction = s.direction;
    if (reason === "draft") s.setDraftText("");
    else useStore.setState({ compiling: true });
    const undo = vi.spyOn(useStore.getState(), "undoWorkspace");
    for (const name of ["ArrowRight", "Delete", "h", "u", "d", "e", "Escape"])
      onKey(key(name, "canvas"));
    onKey(key("z", "canvas", true));
    expect(undo).not.toHaveBeenCalled();
    expect(useStore.getState().selection).toBe(selection);
    expect(useStore.getState().workspaceHistory).toBe(history);
    expect(useStore.getState().direction).toBe(direction);
    expect(useStore.getState().canvasTool).toBe("arrange");
    onKey(key("f", "canvas"));
    onKey(key("?", "canvas"));
    expect(dispatchEvent.mock.calls[0][0].type).toBe(FIT_GRAPH_EVENT);
    expect(showShortcuts).toHaveBeenCalledOnce();
    useStore.setState({ compiling: false });
  });
});


it.each([false, true])("keeps tile shortcuts active for parameter edits while compiling=%s", (compiling) => {
  const source = "M = 8\nX = Tensor(M)\nY = relu(X)\n";
  const s = useStore.getState();
  s.applyDSL(source);
  s.setCanvasTool("tiles");
  s.setSelection("Y", fromBox([{ lo: 0, hi: 2 }]), "replace");
  s.setDraftText(source.replace("M = 8", "M = 16"));
  useStore.setState({ compiling });
  const move = vi.spyOn(useStore.getState(), "nudgeSelection");
  const event = key("ArrowRight", "canvas");
  onKey(event);
  expect(move).toHaveBeenCalledOnce();
  expect(event.preventDefault).toHaveBeenCalled();
  useStore.setState({ compiling: false });
});

it("carries along the actual stride-one axis when the drawn plane is remapped", () => {
  const s = useStore.getState();
  s.applyDSL("X = Tensor(2, 3, 4)\nY = relu(X)\n");
  s.setCanvasTool("tiles");
  s.setSnapToGrid(false);
  s.setViewCfg("Y", { projection: false, unfold: "across", axes: [2, 1] });
  const last = [{ lo: 0, hi: 1 }, { lo: 2, hi: 3 }, { lo: 3, hi: 4 }];
  s.setSelection("Y", fromBox(last), "replace");
  onKey(key("ArrowRight", "canvas")); // axis 1 has stride 4, so it clamps.
  expect(useStore.getState().selection!.parts[0].box).toEqual(last);
  onKey(key("ArrowDown", "canvas")); // axis 2 has stride 1, so it carries.
  expect(useStore.getState().selection!.parts[0].box).toEqual([
    { lo: 1, hi: 2 }, { lo: 0, hi: 1 }, { lo: 0, hi: 1 },
  ]);
});
