import { moveModifierKey } from "./hooks/useMoveModifier";

/**
 * Whether a press starts a gesture: the primary mouse button, or a pen or
 * touch contact, which report as button 0. A secondary press belongs to the
 * context menu, and a middle press to the browser, so neither may draw a
 * tile, pan, or drag a node on its way there.
 */
export const isPrimaryPress = (event: { button: number }): boolean => event.button === 0;

/**
 * Whether a click ends a press. One raised by assistive technology or a script
 * has no press before it, so nothing recorded at an earlier press applies to it.
 */
export const clickHasPress = (event: { detail: number; nativeEvent?: object }): boolean =>
  event.detail !== 0 || !!(event.nativeEvent as Partial<PointerEvent> | undefined)?.pointerType;

/**
 * Whether a press chooses what it lands on, so that what was chosen before it is
 * let go. A press that opens a context menu does not: the menu may act on the
 * present selection, and closing it unused should leave everything as it was. On
 * macOS that includes Ctrl+click, which reports the primary button.
 */
export const isChoosingPress = (event: { button: number; ctrlKey: boolean }, mac = moveModifierKey() === "⌘"): boolean =>
  isPrimaryPress(event) && !(mac && event.ctrlKey);
