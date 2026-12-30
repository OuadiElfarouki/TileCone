import { beforeEach, describe, expect, it } from "vitest";
import { dismissOperationOnPointer } from "../../../src/components/hooks/useOperationSelection";
import { isChoosingPress } from "../../../src/components/pointer";
import { useStore } from "../../../src/state/store";

const press = (target: unknown, button = 0, ctrlKey = false) => ({ target: target as EventTarget, button, ctrlKey });

beforeEach(() => {
  useStore.getState().applyDSL("X = Tensor(8)\nY = relu(X)\n");
  useStore.getState().setSelectedOp("elementwise_Y");
});

describe("dismissing the operation selection", () => {
  it("a press outside the list and the canvas keeps the marks", () => {
    useStore.getState().applyDSL("X = Tensor(8)\nY = relu(X)\nZ = relu(Y)\n");
    const ids = useStore.getState().resolved!.topo.map((node) => node.id);
    useStore.getState().toggleOperationMarks(ids);
    dismissOperationOnPointer(press({ closest: () => null }));
    expect(useStore.getState().operationMarks.ids).toEqual(ids);
  });

  it.each([".op-node", ".operation-row", ".operation-list", '[role="menu"][aria-label="operation options"]'])("keeps presses inside %s", (surface) => {
    const target = { closest: (selectors: string) => selectors.split(", ").includes(surface) ? {} : null };
    dismissOperationOnPointer(press(target));
    expect(useStore.getState().selectedOp).toBe("elementwise_Y");
  });

  /* A press on the canvas background may be a pan, and one on its controls a
     zoom; the canvas decides those at release. A card is a choice of its own. */
  const onCanvas = (inCard: boolean) => ({
    closest: (selectors: string) =>
      selectors === ".graph-canvas" || (inCard && selectors === ".card-slot") ? {} : null,
  });

  it("leaves presses on the canvas background and its controls to the canvas", () => {
    dismissOperationOnPointer(press(onCanvas(false)));
    expect(useStore.getState().selectedOp).toBe("elementwise_Y");
  });

  it("clears on a press on a card", () => {
    dismissOperationOnPointer(press(onCanvas(true)));
    expect(useStore.getState().selectedOp).toBeNull();
  });

  it("keeps it for a right-click, which only opens a menu", () => {
    dismissOperationOnPointer(press(onCanvas(true), 2));
    dismissOperationOnPointer(press({ closest: () => null }, 2));
    expect(useStore.getState().selectedOp).toBe("elementwise_Y");
  });

  it("counts Ctrl+click as a right-click on macOS alone", () => {
    expect(isChoosingPress({ button: 0, ctrlKey: true }, true)).toBe(false);
    expect(isChoosingPress({ button: 0, ctrlKey: true }, false)).toBe(true);
    expect(isChoosingPress({ button: 0, ctrlKey: false }, true)).toBe(true);
  });

  it("outside presses clear selection", () => {
    const target = { closest: () => null };
    dismissOperationOnPointer(press(target));
    expect(useStore.getState().selectedOp).toBeNull();
  });
});
