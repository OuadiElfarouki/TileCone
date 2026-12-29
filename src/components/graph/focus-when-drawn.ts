/** How long to wait for the element, in ms: a layout in the Worker can take a moment. */
const WAIT_MS = 3000;

/**
 * Moves focus to the element matching `selector` once it is drawn. Folding or
 * unfolding a group from its arrow on the canvas removes the arrow with the
 * frame or node it sits on, which would leave focus on the page; the group's
 * other handle takes it instead. Gives up when the reader has focused something
 * else meanwhile, so focus is never taken from where they put it.
 */
export function focusWhenDrawn(selector: string, origin: Element | null): void {
  const until = performance.now() + WAIT_MS;
  const step = () => {
    const active = document.activeElement;
    if (active && active !== document.body && active !== origin) return;
    const target = document.querySelector<HTMLElement>(selector);
    if (target) {
      // The canvas positions its content itself; scrolling it into view would shift the graph.
      target.focus({ preventScroll: true });
      return;
    }
    if (performance.now() < until) requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
}

/** Focus an operation's node on the next frame: where focus goes when the group holding it is ungrouped. */
export const focusOperationNode = (id: string): void => {
  requestAnimationFrame(() => document.querySelector<HTMLElement>(`.op-node[data-op="${CSS.escape(id)}"]`)?.focus());
};
