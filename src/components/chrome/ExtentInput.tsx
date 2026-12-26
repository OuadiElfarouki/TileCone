import React from "react";
import { TileExtentField } from "./TileExtentField";

/**
 * One canvas grid extent. Where the extent is inherited, Enter and a step are
 * deliberate acts and keep it as the owner's own even when the value is
 * unchanged; leaving the field is not, so tabbing through the fields changes
 * nothing.
 */
export function ExtentInput({ value, max, own, label, keeps, onCommit, showExtent }: {
  value: number;
  max: number;
  /** The extent was chosen here rather than inherited from the canvas grid. */
  own: boolean;
  label: string;
  /** What Enter does with an inherited value. */
  keeps: string;
  onCommit: (value: number) => void;
  showExtent?: boolean;
}): React.ReactElement {
  return (
    <TileExtentField
      value={value}
      extent={max}
      apply={(parsed, explicit) => {
        if (parsed !== value || (explicit && !own)) onCommit(parsed);
      }}
      label={label}
      title={own
        ? "Enter or leaving the field applies, Escape abandons"
        : `Enter or leaving the field applies, Escape abandons; Enter ${keeps}`}
      className={`axis-extent${own ? " own" : ""}`}
      showExtent={showExtent}
    />
  );
}
