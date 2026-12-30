import type { GroupFocus } from "../hooks/useOperationGroupMenu";

/** How long to wait for the element, in ms: a layout in the Worker can take a moment. */
const WAIT_MS = 3000;

/** A group's handle on the canvas: its frame's label while unfolded, its node while folded. */
export const labelSelector = (key: string) => `.group-frame-label[data-group="${CSS.escape(key)}"]`;
const groupNodeSelector = (key: string) => `.group-node[data-group="${CSS.escape(key)}"]`;
/** The node that draws an operation, alone or folded with others. A folded group's
 * node also names its members, and is what ungrouping removes. */
const operationSelector = (id: string) => `.op-node:not(.group-node)[data-unit~="${CSS.escape(id)}"]`;

/**
 * Moves focus to the element matching `selector` once it is drawn, if what had
 * it, `origin`, went away with the change. Folding or unfolding a group removes
 * the node or label its menu was opened on, which would leave focus on the page;
 * the group's other handle takes it instead. Gives up when the reader has focused
 * something else meanwhile, so focus is never taken from where they put it. With
 * `leave`, focus moves even from an `origin` that is still drawn.
 */
function focusWhenDrawn(selector: string, origin: Element | null, leave = false): void {
  const until = performance.now() + WAIT_MS;
  const step = () => {
    const active = document.activeElement;
    if (active && active !== document.body && active !== origin) return;
    const target = document.querySelector<HTMLElement>(selector);
    if (target) {
      if (!leave && origin !== document.body && origin?.isConnected) return;
      // The canvas positions its content itself; scrolling it into view would shift the graph.
      target.focus({ preventScroll: true });
      return;
    }
    if (performance.now() < until) requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
}

/** Where focus goes after the canvas group menu changed a group: the node drawing
 * the first operation of one ungrouped, also from the card of a tensor drawn with
 * the marks, or the handle that one folded or unfolded has now. */
export const canvasGroupFocus: GroupFocus = {
  ungrouped: (id) => focusWhenDrawn(operationSelector(id), document.activeElement, true),
  disclosed: (key, folded) => focusWhenDrawn((folded ? groupNodeSelector : labelSelector)(key), document.activeElement),
};
