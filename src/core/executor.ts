import {
  BoundedCone,
  PropResult,
  propagateBackward,
  propagateForward,
  propagateWithin,
  Selection,
} from "./propagate";
import { canonicalize, Region } from "./region";
import { ResolvedGraph } from "./graph";

export type QueryDirection = "backward" | "forward" | "both";

export type SymbolicQuery = Selection & {
  direction?: QueryDirection;
};

/**
 * A query that stops at a frontier (see `propagateWithin`). The direction is
 * required rather than defaulted: a frontier is usually a stage's whole
 * boundary, and a default is how a caller gets the other half of it.
 */
export type BoundedQuery = Selection & {
  direction: "backward" | "forward";
  frontier: readonly string[];
};

export type SymbolicQueryResult = {
  selection: Selection;
  direction: QueryDirection;
  backward: PropResult | null;
  forward: PropResult | null;
};

export type ExecutionErrorCode =
  | "EXEC_UNKNOWN_TENSOR"
  | "EXEC_DIRECTION"
  | "EXEC_REGION_RANK"
  | "EXEC_REGION_BOUNDS"
  | "EXEC_REGION_PRECISION"
  | "EXEC_FRONTIER";

export class ExecutionError extends Error {
  constructor(
    public code: ExecutionErrorCode,
    message: string
  ) {
    super(message);
    this.name = "ExecutionError";
  }
}

/** Validate and defensively copy a selection before it enters propagation. */
export function validateSelection(graph: ResolvedGraph, selection: Selection): Selection {
  const tensor = graph.tensors[selection.tensorId];
  if (!tensor)
    throw new ExecutionError("EXEC_UNKNOWN_TENSOR", `unknown tensor "${selection.tensorId}"`);

  const shape = tensor.resolved;
  if (!selection.region.exact && selection.region.reasons.length === 0)
    throw new ExecutionError(
      "EXEC_REGION_PRECISION",
      "an inexact selection must explain why it is an over-approximation"
    );
  const boxes = selection.region.boxes.map((box, boxIndex) => {
    if (box.length !== shape.length)
      throw new ExecutionError(
        "EXEC_REGION_RANK",
        `tensor "${selection.tensorId}" has rank ${shape.length}, but box ${boxIndex} has rank ${box.length}`
      );
    return box.map((interval, axis) => {
      const { lo, hi } = interval;
      if (
        !Number.isSafeInteger(lo) ||
        !Number.isSafeInteger(hi) ||
        lo < 0 ||
        hi < lo ||
        hi > shape[axis]
      )
        throw new ExecutionError(
          "EXEC_REGION_BOUNDS",
          `tensor "${selection.tensorId}" box ${boxIndex}, axis ${axis}: ` +
            `[${lo}, ${hi}) is outside [0, ${shape[axis]})`
        );
      return { lo, hi };
    });
  });
  const region: Region = canonicalize({
    boxes,
    exact: selection.region.exact,
    reasons: selection.region.reasons.slice(),
  });
  return { tensorId: selection.tensorId, region };
}

/** Execute one dependency query against a resolved graph. */
export function executeQuery(
  graph: ResolvedGraph,
  query: SymbolicQuery
): SymbolicQueryResult {
  const selection = validateSelection(graph, query);
  const direction = query.direction ?? "backward";
  if (direction !== "backward" && direction !== "forward" && direction !== "both")
    throw new ExecutionError("EXEC_DIRECTION", `unknown query direction "${String(direction)}"`);
  return {
    selection,
    direction,
    backward:
      direction === "backward" || direction === "both"
        ? propagateBackward(graph, selection)
        : null,
    forward:
      direction === "forward" || direction === "both"
        ? propagateForward(graph, selection)
        : null,
  };
}

/**
 * Execute one frontier-bounded query against a resolved graph.
 *
 * A frontier naming a tensor that does not exist is refused rather than
 * ignored. Ignored, it would stop nothing, and the cone would run past the
 * boundary it was asked to respect - reporting demand on tensors the stage
 * never reads, with nothing to say so.
 */
export function executeBoundedQuery(graph: ResolvedGraph, query: BoundedQuery): BoundedCone {
  const selection = validateSelection(graph, query);
  const { direction, frontier } = query;
  if (direction !== "backward" && direction !== "forward")
    throw new ExecutionError(
      "EXEC_DIRECTION",
      `a bounded query runs "backward" or "forward", not "${String(direction)}"`
    );
  if (!Array.isArray(frontier))
    throw new ExecutionError("EXEC_FRONTIER", "frontier must be a list of tensor ids");
  for (const id of frontier as unknown[])
    if (typeof id !== "string" || !graph.tensors[id])
      throw new ExecutionError("EXEC_FRONTIER", `frontier names unknown tensor "${String(id)}"`);
  return propagateWithin(graph, selection, direction, frontier);
}
