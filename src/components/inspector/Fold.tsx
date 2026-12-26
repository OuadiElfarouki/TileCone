import React, { useEffect, useId, useRef, useState } from "react";

/**
 * A panel section that opens from its heading. The heading stays, with a short
 * note of what is inside and any actions, so a closed section still says what
 * it would answer. The contents stay mounted while closed: some of them draw
 * on the cards, and what the reader set in them is kept.
 */
export function Fold({
  title,
  note,
  actions,
  label,
  lead,
  closed,
  startOpen = false,
  openRequest,
  children,
}: {
  title: React.ReactNode;
  note?: React.ReactNode;
  actions?: React.ReactNode;
  /** The section's accessible name, where the heading's text is not enough. */
  label?: string;
  /** Shown under the heading whether or not the section is open. */
  lead?: React.ReactNode;
  /** Shown only while the section is closed: what must not leave the screen
   *  with the contents, such as the switch of something still drawn. */
  closed?: React.ReactNode;
  startOpen?: boolean;
  /** A changing request opens the section and brings its heading into view. */
  openRequest?: number;
  children: React.ReactNode;
}): React.ReactElement {
  const [open, setOpen] = useState(startOpen);
  const id = useId();
  const heading = useRef<HTMLButtonElement>(null);
  useEffect(() => {
    if (!openRequest) return;
    setOpen(true);
    heading.current?.focus({ preventScroll: true });
    heading.current?.scrollIntoView({ block: "nearest" });
  }, [openRequest]);
  return (
    <section className="ins-section" aria-label={label}>
      <div className="ins-title with-action">
        <button ref={heading} className="fold-toggle" aria-expanded={open} aria-controls={id} onClick={() => setOpen(!open)}>
          <span className="fold-mark" aria-hidden>{open ? "▾" : "▸"}</span>
          <span>{title}</span>
        </button>
        <span className="ins-title-actions">
          {note && <span className="fold-note">{note}</span>}
          {actions}
        </span>
      </div>
      {lead}
      {!open && closed}
      <div id={id} className="fold-body" hidden={!open}>{children}</div>
    </section>
  );
}
