import React from "react";
import { DraftField } from "./DraftField";

/**
 * One tile extent. Where the extent is inherited, Enter is a deliberate act and
 * keeps it as the owner's own even when the value is unchanged; leaving the
 * field is not, so tabbing through the fields changes nothing.
 */
export function ExtentInput({ value, max, own, label, keeps, onCommit }: {
  value: number;
  max: number;
  /** The extent was chosen here rather than inherited from the canvas grid. */
  own: boolean;
  label: string;
  /** What Enter does with an inherited value. */
  keeps: string;
  onCommit: (value: number) => void;
}): React.ReactElement {
  return (
    <DraftField
      value={String(value)}
      parse={(text) => {
        const parsed = Number(text.trim());
        return Number.isSafeInteger(parsed) && parsed >= 1 && parsed <= max ? parsed : null;
      }}
      apply={(parsed, explicit) => {
        if (parsed !== value || (explicit && !own)) onCommit(parsed);
      }}
      label={label}
      title={own
        ? "Enter or leaving the field applies, Escape abandons"
        : `Enter or leaving the field applies, Escape abandons; Enter ${keeps}`}
      invalidTitle={`a whole number from 1 to ${max}`}
      className={`axis-extent${own ? " own" : ""}`}
      inputMode="numeric"
    />
  );
}
