/**
 * How an operation, a fold node, a folded group and an unfolded group's frame say
 * what state they are in. They are all nodes to the reader, so the class names
 * and the words come from here, and `styles.css` draws a state one way for all:
 * on the border, never inside the node.
 */
export type NodeState = {
  /** Takes part in the answer, or there is no answer to take part in. */
  hot: boolean;
  selected: boolean;
  /** A group that holds the selected operation without being selected itself. */
  containsSelected?: boolean;
  moving: boolean;
  /** A neighbour refused its last move. */
  blocked: boolean;
  mark: "all" | "some" | "none";
  /** Lies between the marked operations, so that they cannot form a group. */
  inTheWay?: boolean;
};

export const nodeStateClass = (state: NodeState): string => [
  !state.hot && "dim",
  state.selected ? "selected" : state.containsSelected && "contains-selected",
  state.moving && "moving",
  state.blocked && "blocked",
  state.mark === "all" ? "marked" : state.mark === "some" && "marked-some",
  state.inTheWay && "in-the-way",
].filter(Boolean).map((name) => ` ${name}`).join("");

/** The state as the end of an accessible name. */
export const nodeStateLabel = ({ selected, containsSelected, mark, inTheWay }: NodeState): string => [
  selected ? "selected" : containsSelected && "contains the selected operation",
  mark === "all" ? "marked" : mark === "some" && "partly marked",
  inTheWay && "lies between the marked operations",
].filter(Boolean).map((words) => `, ${words}`).join("");

/** The state as lines of a tooltip. */
export const nodeStateHint = ({ selected, containsSelected, inTheWay }: NodeState): string =>
  `${!selected && containsSelected ? "\ncontains the selected operation" : ""}${
    inTheWay ? "\nlies between the marked operations" : ""}`;
