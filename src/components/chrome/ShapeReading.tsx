import React, { useMemo } from "react";
import { useStore } from "../../state/store";
import { type AxisMode, hasSymbolicShape } from "../../view/tensor/shape-label";

const READINGS: readonly { mode: AxisMode; label: string; title: string }[] = [
  { mode: "symbolic", label: "names", title: "write shapes with axis names and symbols, such as [M × K]" },
  { mode: "numeric", label: "sizes", title: "write shapes as numbers, such as [256 × 512]" },
];

/** How every card writes its shape. Absent where the two readings are the same. */
export function ShapeReading(): React.ReactElement | null {
  const resolved = useStore((s) => s.resolved);
  const axisMode = useStore((s) => s.axisMode);
  const setAxisMode = useStore((s) => s.setAxisMode);
  const differs = useMemo(() => !!resolved && Object.values(resolved.tensors).some(hasSymbolicShape), [resolved]);
  if (!differs) return null;
  return (
    <div className="shape-reading" role="group" aria-label="how shapes are written">
      <span className="setup-kicker">shapes</span>
      {READINGS.map(({ mode, label, title }) => (
        <button key={mode} className={`mini${axisMode === mode ? " on" : ""}`} aria-pressed={axisMode === mode} title={`${title}; hover a tensor name for all readings`}
          onClick={() => setAxisMode(mode)}>{label}</button>
      ))}
    </div>
  );
}
