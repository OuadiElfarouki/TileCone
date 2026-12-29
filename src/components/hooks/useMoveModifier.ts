import { useEffect, useState } from "react";

/**
 * Whether an event carries the modifier that borrows the Arrange tool: Ctrl, or
 * Cmd, the same pair the primary shortcuts accept. A press decides from its own
 * event (`pressGesture`) rather than from the held state below, because the event is always
 * right and the held state can miss a key pressed while the window was elsewhere.
 */
export const borrowsArrange = (event: { ctrlKey: boolean; metaKey: boolean }): boolean =>
  event.ctrlKey || event.metaKey;

/**
 * The key to name when telling the reader how to borrow the Arrange tool. Both
 * work everywhere, but on macOS Ctrl+click is a right-click and opens the card
 * menu, so the key that works there is ⌘, and naming "Ctrl/Cmd" leaves the
 * reader to find that out.
 */
export function moveModifierKey(
  nav: { platform?: string; userAgent?: string } | undefined =
    typeof navigator === "undefined" ? undefined : navigator
): "⌘" | "Ctrl" {
  return /Mac|iPhone|iPad|iPod/.test(nav?.platform || nav?.userAgent || "") ? "⌘" : "Ctrl";
}

/**
 * Whether Ctrl/Cmd is held, so the canvas can show the Arrange tool before the
 * press that uses it, as design tools change the cursor while the key is down.
 *
 * Every key and pointer event reports the modifiers, so each one resyncs the
 * state rather than counting presses and releases. Losing window focus clears
 * it: the release then lands somewhere this cannot hear.
 */
export function useMoveModifier(): boolean {
  const [held, setHeld] = useState(false);
  useEffect(() => {
    const sync = (event: KeyboardEvent | PointerEvent) => setHeld(borrowsArrange(event));
    const release = () => setHeld(false);
    window.addEventListener("keydown", sync);
    window.addEventListener("keyup", sync);
    window.addEventListener("pointermove", sync);
    window.addEventListener("blur", release);
    return () => {
      window.removeEventListener("keydown", sync);
      window.removeEventListener("keyup", sync);
      window.removeEventListener("pointermove", sync);
      window.removeEventListener("blur", release);
    };
  }, []);
  return held;
}
