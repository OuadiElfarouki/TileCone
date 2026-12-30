import { useEffect } from "react";
import { useStore } from "../../state/store";
import { isChoosingPress } from "../pointer";

/** Operation nodes and Ops rows are two surfaces for the same selection, as are a
 * collapsed group's node (an `.op-node` too) and its header, and a
 * press anywhere else lets it go - except on the graph canvas outside a card.
 * A press on its background may start a pan and one on its controls a zoom,
 * which change where the reader is looking rather than what they chose, so the
 * canvas decides at release (`GraphView`). A press on a card still lets go. A
 * right-click chooses nothing, so it lets go of nothing. */
export function dismissOperationOnPointer(event: Pick<PointerEvent, "target" | "button" | "ctrlKey">): void {
  if (!isChoosingPress(event)) return;
  const target = event.target as Element | null;
  if (target?.closest?.('.op-node, .operation-row, .operation-list, [role="menu"][aria-label="operation options"]')) return;
  if (target?.closest?.(".graph-canvas") && !target.closest(".card-slot")) return;
  dismiss();
}

/** An operation or a group: whichever the reader chose. */
function dismiss(): void {
  const state = useStore.getState();
  if (state.selectedOp !== null) state.setSelectedOp(null);
  if (state.selectedGroup !== null) state.setSelectedGroup(null);
}

/** Clear the visual selection without consuming another control's click. A press
 * elsewhere leaves the marks: they survive panel clicks, such as those in the plan
 * panel, and only Escape, a plain click on an operation or a graph change clears
 * them. Escape is `useKeyboard`'s, so that it ends one thing per press. */
export function useOperationSelection(): void {
  useEffect(() => {
    // Capture also sees presses handled by fields, menus or drags.
    document.addEventListener("pointerdown", dismissOperationOnPointer, true);
    return () => document.removeEventListener("pointerdown", dismissOperationOnPointer, true);
  }, []);
}
