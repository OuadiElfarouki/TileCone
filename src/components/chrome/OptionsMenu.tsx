/**
 * The one rendering of a menu described as data (`view/menu.ts`): settings and
 * actions that are occasional rather than part of reading what they belong to.
 *
 * A menu opens from a right-click on its owner - or, from the keyboard, the
 * Menu key or Shift+F10, which raise the same event - and, where the owner has
 * room for one, from a ⋯ button. The owner stays a readout, and its settings
 * are one gesture away instead of permanently on screen.
 *
 * The menu renders into the document body at fixed coordinates, so neither a
 * scrolling panel nor the graph's transform can clip or scale it. It carries
 * `role="menu"`, which the global key bindings stand down for: the arrows walk
 * its entries rather than moving the inspected tile.
 */

import React, { useEffect, useId, useLayoutEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";
import type { MenuHandlers, MenuSpec } from "../../view/menu";
import { useDismiss } from "../hooks/useDismiss";

/** Where a menu opens: its top-left corner, or its top-right for `end`. */
type Anchor = { x: number; y: number; align: "start" | "end" };

export type OptionsMenuState = {
  anchor: Anchor | null;
  /** The ⋯ button, when the owner has one: a press on it is not a press outside. */
  triggerRef: React.RefObject<HTMLButtonElement>;
  /** Open below an element, right edges aligned: the ⋯ button's placement. */
  openBelow: (element: HTMLElement) => void;
  /**
   * The owner's context-menu handler. Opens at the pointer for a pointer, and
   * below the focused element for the Menu key or Shift+F10.
   */
  onContextMenu: (event: React.MouseEvent) => void;
  close: (refocus: boolean) => void;
  /** What the menu was opened from, which focus goes back to: its anchor on the page. */
  owner: () => HTMLElement | null;
};

export function useOptionsMenu(enabled = true): OptionsMenuState {
  const [anchor, setAnchor] = useState<Anchor | null>(null);
  // Focus goes back where it came from, whichever way the menu was opened.
  const returnTo = useRef<HTMLElement | null>(null);
  const triggerRef = useRef<HTMLButtonElement>(null);
  useEffect(() => {
    if (!enabled) {
      setAnchor(null);
      returnTo.current = null;
    }
  }, [enabled]);
  const open = (next: Anchor) => {
    if (!enabled) return;
    returnTo.current = document.activeElement instanceof HTMLElement ? document.activeElement : null;
    setAnchor(next);
  };
  return {
    anchor: enabled ? anchor : null,
    triggerRef,
    openBelow: (element) => {
      const r = element.getBoundingClientRect();
      open({ x: r.right, y: r.bottom + EDGE, align: "end" });
    },
    onContextMenu: (event) => {
      // A text field keeps the browser's own menu: copy and paste live there.
      if ((event.target as HTMLElement).closest("input, textarea")) return;
      event.preventDefault();
      // A right-click reports the secondary button at the element under the
      // pointer. The Menu key and Shift+F10 raise the event on the focused
      // element without it, at a position browsers choose differently - Chrome
      // puts it inside the element, where the menu would cover what it is for.
      const target = event.target as HTMLElement;
      const fromKeyboard = event.button !== 2 && target === document.activeElement;
      if (fromKeyboard) {
        const r = target.getBoundingClientRect();
        open({ x: r.left, y: r.bottom + EDGE, align: "start" });
      } else open({ x: event.clientX, y: event.clientY, align: "start" });
    },
    owner: () => returnTo.current,
    close: (refocus) => {
      setAnchor(null);
      const target = returnTo.current;
      returnTo.current = null;
      if (refocus && target?.isConnected) target.focus();
    },
  };
}

const EDGE = 4;
const ENTRY = "[role=menuitem], [role=menuitemradio]";

/**
 * The menu is a surface of its own: nothing done in it means anything to what
 * lies behind it. It renders through a portal, and React bubbles a portal's
 * events to the owner and the owner's ancestors - without this, a press in a
 * card's menu would start a pan of the graph, and a right-click would reopen
 * the menu through its owner. The wheel needs none of this: the canvas listens
 * for it in the DOM, where the menu is outside the canvas.
 */
const contain = (e: React.SyntheticEvent) => e.stopPropagation();

/** Why a disabled entry does not apply, and the entry it is said about. */
type Refusal = { reason: string; entry: HTMLElement };

/**
 * The reason a disabled entry gives, beside it. The browser's own tooltip comes
 * late, is easy to miss and never shows for the keyboard; a line in the menu is
 * there for readers who never tried the entry. It goes right of the menu, left
 * where there is no room, and below the entry on a screen with room for neither.
 */
function RefusalPopup({ reason, entry }: Refusal): React.ReactElement {
  const ref = useRef<HTMLDivElement>(null);
  const [at, setAt] = useState<{ left: number; top: number } | null>(null);
  useLayoutEffect(() => {
    const menu = entry.closest("[role=menu]");
    if (!ref.current || !menu) return;
    const { width, height } = ref.current.getBoundingClientRect();
    const item = entry.getBoundingClientRect();
    const beside = menu.getBoundingClientRect();
    const right = beside.right + EDGE, left = beside.left - EDGE - width;
    const fits = right + width <= window.innerWidth - EDGE ? right : left >= EDGE ? left : null;
    const top = fits === null ? item.bottom + EDGE : item.top;
    setAt({
      left: fits ?? Math.max(EDGE, Math.min(item.left, window.innerWidth - EDGE - width)),
      top: Math.max(EDGE, Math.min(top, window.innerHeight - EDGE - height)),
    });
  }, [reason, entry]);
  return (
    <div ref={ref} role="tooltip" className="options-refusal" style={at ?? { left: 0, top: 0, visibility: "hidden" }}>
      {reason}
    </div>
  );
}

/** The ⋯ button that opens a menu, for an owner with room for one. */
export function OptionsMenuButton({
  menu,
  label,
}: {
  menu: OptionsMenuState;
  label: string;
}): React.ReactElement {
  return (
    <button
      ref={menu.triggerRef}
      className={`mini options-trigger${menu.anchor ? " on" : ""}`}
      aria-label={label}
      aria-haspopup="menu"
      aria-expanded={!!menu.anchor}
      title={`${label} (or right-click)`}
      onClick={(e) => (menu.anchor ? menu.close(false) : menu.openBelow(e.currentTarget))}
    >
      ⋯
    </button>
  );
}

export function OptionsMenu<A extends string, C extends string = never>({
  menu,
  label,
  spec,
  handlers,
}: {
  menu: OptionsMenuState;
  /** Names the menu for assistive technology, e.g. "axis options". */
  label: string;
  spec: MenuSpec<A, C>;
  handlers: MenuHandlers<A, C>;
}): React.ReactElement | null {
  const { anchor, close, triggerRef, owner } = menu;
  const listRef = useRef<HTMLUListElement>(null);
  const [place, setPlace] = useState<{ left: number; top: number } | null>(null);
  const groupId = useId();
  const [refusal, setRefusal] = useState<Refusal | null>(null);
  // The menu opens with its first entry focused, which is not the reader trying it.
  const walked = useRef(false);
  useEffect(() => {
    walked.current = false;
    setRefusal(null);
  }, [anchor]);

  // Keep the whole menu on screen: flip above the anchor, or pull it left,
  // when it would run past the viewport's edge.
  useLayoutEffect(() => {
    const list = listRef.current;
    if (!anchor || !list) {
      setPlace(null);
      return;
    }
    const { width, height } = list.getBoundingClientRect();
    let left = anchor.align === "end" ? anchor.x - width : anchor.x;
    let top = anchor.y;
    if (left + width > window.innerWidth - EDGE) left = window.innerWidth - EDGE - width;
    if (top + height > window.innerHeight - EDGE) top = Math.max(EDGE, anchor.y - height);
    setPlace({ left: Math.max(EDGE, left), top });
  }, [anchor]);

  // Focus moves in once the menu is placed: until then it is hidden while it
  // is measured, and a hidden element cannot take focus. Left on the owner,
  // the arrows would reach the global bindings and move the tile.
  const placed = place !== null;
  useEffect(() => {
    if (placed) listRef.current?.querySelector<HTMLElement>(ENTRY)?.focus();
  }, [placed]);

  // A press anywhere else closes the menu, and so does anything that moves the
  // page under a fixed menu. The menu's own trigger toggles it on click.
  useDismiss(!!anchor, [listRef, triggerRef], () => close(false), { onMove: true, owner });

  if (!anchor || !spec.length) return null;
  // A menu may hold only items, so a line of information describes the menu
  // instead: it is read out when the menu opens, and the arrows pass over it.
  const infoId = (i: number) => `${groupId}-info-${i}`;
  const described = spec.flatMap((entry, i) => entry.kind === "info" ? [infoId(i)] : []).join(" ");

  const onKeyDown = (e: React.KeyboardEvent) => {
    const entries = [...(listRef.current?.querySelectorAll<HTMLElement>(ENTRY) ?? [])];
    const at = entries.indexOf(document.activeElement as HTMLElement);
    const go = (i: number) => {
      e.preventDefault();
      walked.current = true;
      entries[(i + entries.length) % entries.length]?.focus();
    };
    // Entries are walked in reading order, a choice's options included, so
    // either pair of arrows moves through a row of options or down the list.
    if (e.key === "ArrowDown" || e.key === "ArrowRight") go(at + 1);
    else if (e.key === "ArrowUp" || e.key === "ArrowLeft") go(at - 1);
    else if (e.key === "Home") go(0);
    else if (e.key === "End") go(entries.length - 1);
    else if (e.key === "Escape") {
      e.preventDefault();
      close(true);
    } else if (e.key === "Tab") close(false);
  };

  /** What an entry says of itself: what it does, or, when it does not apply, why
   * not, as soon as the reader points at it, presses it or walks to it. */
  const about = (title: string, disabled?: boolean) => {
    if (!disabled) return { title };
    const show = (e: React.SyntheticEvent<HTMLElement>) => setRefusal({ reason: title, entry: e.currentTarget });
    const hide = () => setRefusal(null);
    return {
      "aria-disabled": true,
      "aria-description": title,
      onPointerEnter: show,
      onPointerLeave: hide,
      onFocus: (e: React.FocusEvent<HTMLElement>) => { if (walked.current) show(e); },
      onBlur: hide,
      onClick: show,
    };
  };

  return createPortal(
    <>
      <ul
        ref={listRef}
        className="options-menu"
        role="menu"
        aria-label={label}
        aria-describedby={described || undefined}
        style={place ?? { left: anchor.x, top: anchor.y, visibility: "hidden" }}
        onKeyDown={(e) => {
          contain(e);
          onKeyDown(e);
        }}
        onContextMenu={(e) => {
          contain(e);
          e.preventDefault();
        }}
        onPointerDown={contain}
        onPointerMove={contain}
        onPointerUp={contain}
        onClick={contain}
      >
        {spec.map((entry, i) => {
          if (entry.kind === "separator") return <li key={i} role="separator" className="options-separator" />;
          if (entry.kind === "info")
            return <li key={i} id={infoId(i)} role="none" aria-hidden="true" className="options-info" title={entry.title}>{entry.label}</li>;
          if (entry.kind === "action")
            return (
              <li key={entry.id} role="none">
                <button
                  role="menuitem"
                  className="options-item"
                  onClick={() => {
                    close(true);
                    handlers.action[entry.id]();
                  }}
                  {...about(entry.title, entry.disabled)}
                >
                  {entry.label}
                </button>
              </li>
            );
          const labelId = `${groupId}-${entry.id}`;
          return (
            <li key={entry.id} role="none" className="options-choice">
              <span id={labelId} className="options-choice-label">{entry.label}</span>
              <span role="group" aria-labelledby={labelId} className="options-choice-values">
                {entry.options.map((option) => (
                  <button
                    key={option.value}
                    role="menuitemradio"
                    className={`options-value${option.checked ? " on" : ""}`}
                    aria-checked={option.checked}
                    onClick={() => {
                      if (!option.checked) handlers.choice[entry.id](option.value);
                    }}
                    {...about(option.title, option.disabled)}
                  >
                    {option.label}
                  </button>
                ))}
              </span>
            </li>
          );
        })}
      </ul>
      {refusal && <RefusalPopup {...refusal} />}
    </>,
    document.body
  );
}
