import React, { useRef, useState } from "react";
import { useStore } from "../../state/store";

/**
 * A folded group's name, edited in place on its node when Rename group (or
 * Group) was chosen from the canvas menu. Enter and a blur save, Escape keeps
 * the old name; either way the edit ends and the store's rename state is cleared.
 */
export function CanvasGroupName({ groupKey, name, onEnd }: {
  groupKey: string;
  name: string;
  onEnd: (refocus: boolean) => void;
}): React.ReactElement {
  const renameGroup = useStore((s) => s.renameOperationGroup);
  const [draft, setDraft] = useState(name);
  /* Enter and Escape end the edit before the input loses focus, and the blur
     that follows must not save a second time or undo the cancel. */
  const ended = useRef(false);
  const end = (save: boolean, refocus: boolean) => {
    if (ended.current) return;
    ended.current = true;
    // The store ignores an empty name, which keeps the old one.
    if (save) renameGroup(groupKey, draft);
    const current = useStore.getState().renamingGroup;
    if (current?.key === groupKey && current.surface === "canvas") useStore.getState().setRenamingGroup(null);
    onEnd(refocus);
  };
  return (
    <input
      className="group-name-field" aria-label="Group name" autoFocus value={draft}
      onFocus={(event) => event.currentTarget.select()}
      onChange={(event) => setDraft(event.target.value)}
      onBlur={() => end(true, false)}
      onKeyDown={(event) => {
        // The node's own keys (Enter selects, arrows move) stay out of the field.
        event.stopPropagation();
        if (event.key !== "Enter" && event.key !== "Escape") return;
        // The document's Escape would clear the marks.
        event.preventDefault();
        end(event.key === "Enter", true);
      }} />
  );
}
