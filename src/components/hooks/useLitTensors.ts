import { useMemo } from "react";
import { useStore } from "../../state/store";
import { involvedTensorIds } from "../../view/workspace";

/**
 * The tensors the current answer lights, read by the canvas and the Operations
 * list alike so the two never disagree about what is active.
 *
 * Outside the Plan view it is the cones asked for (`involvedTensorIds`). The
 * Plan view lights the inspected task's tensor, the ones it reads and the untiled
 * ones it computes, so the graph shows what the cards show; a replay adds what
 * its runs reach, which at depth reaches past them.
 */
export function useLitTensors(): ReadonlySet<string> {
  const backwardRes = useStore((s) => s.backwardRes);
  const forwardRes = useStore((s) => s.forwardRes);
  const perBox = useStore((s) => s.perBox);
  const hiddenBoxes = useStore((s) => s.hiddenBoxes);
  const selection = useStore((s) => s.selection);
  const direction = useStore((s) => s.direction);
  const planView = useStore((s) => s.inspectorTab === "plan");
  const planSupply = useStore((s) => s.planSupply);
  // The replay's frames, not its playback: they change once per replay rather
  // than on every step, so neither view re-renders with each run.
  const replay = useStore((s) => (s.inspectorTab === "plan" ? s.replayPlayback?.replay ?? null : null));
  return useMemo(
    () => planView
      ? new Set([
          ...(planSupply
            ? [
                planSupply.task.tensorId,
                ...planSupply.demand.map((d) => d.tensorId),
                ...planSupply.computes.map((c) => c.tensorId),
              ]
            : []),
          ...(replay ? replay.frames.flatMap((frame) => [...frame.reach.keys()]) : []),
        ])
      : involvedTensorIds(selection, backwardRes, forwardRes, perBox, hiddenBoxes, direction),
    [backwardRes, direction, forwardRes, hiddenBoxes, perBox, selection, planView, planSupply, replay]
  );
}
