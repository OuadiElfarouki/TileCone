/** The replay's depth and slice controls, and its transport on the canvas. */
import React from "react";
import type { TaskRef } from "../../core/plan/plan";
import type { ResolvedTensor } from "../../core/graph";
import type { FamilyReplay } from "../../core/plan/replay";
import { hiddenAxes } from "../../view/tensor/tensor-view";
import { axisName } from "../../view/tensor/shape-label";
import { taskName } from "../../view/plan-work";
import type { ReplayPlayback } from "../../view/workspace";
import { useStore } from "../../state/store";
import { OnCanvas } from "../chrome/OnCanvas";
import type { PlanReplayControl } from "./usePlanReplay";

/** @internal What a replay at its depth walks, for the family's explanation. */
export function replayExplanation(playback: ReplayPlayback | null, name: string, nameOf: (tensorId: string) => string): string {
  if (!playback)
    return "A replay walks this family's tasks on the cards in listing order, which is not an execution order; full strength marks what each shares with this task, and outlines are the producer tiles.";
  const { frames, depth, steps, stepTensors, scope, task } = playback.replay;
  const runs = frames.length < steps;
  const feeders = stepTensors.map(nameOf).join(" or ");
  const unit = runs ? "run" : depth > 1 ? "step" : "task";
  const through = depth > 2 ? ` through ${depth - 2} level${depth > 3 ? "s" : ""} of producers` : "";
  /* Every step of one task is inside that task's reach, so there is no
     sharing to mark: the explanation says why it is one task instead. */
  if (scope.of === "task")
    return `Only task ${taskName(name, task.coord)} is replayed, ${runs ? `its ${steps} steps in ${frames.length} runs` : `its ${steps} steps`}: ${scope.reason}. Each step is a ${feeders} task feeding it${through}, in listing order, which is not an execution order. A step moves with the parts of the other operands it is combined with in the task it feeds, and what its task reads is drawn fainter; outlines are the producer tiles.`;
  const { whole } = playback;
  const all = whole ? "The" : "All";
  const kept = whole
    ? ` Only runs that meet the slice on ${name}'s card are walked, ${steps} of the family's ${whole.steps} ${depth > 1 ? "steps" : "tasks"}.`
    : "";
  return `${depth > 1
    ? `${runs ? `${all} ${steps} steps in ${frames.length} runs` : `${all} ${steps} steps`}, each a ${feeders} task feeding the ${name} tasks ${depth > 2 ? `through ${depth - 2} level${depth > 3 ? "s" : ""} of producers ` : ""}in listing order, which is not an execution order. A step moves with the parts of the other operands it is combined with in the task it feeds, and what its task reads is drawn fainter.`
    : `${runs ? `${all} ${steps} tasks in ${frames.length} runs,` : `${all} ${steps} tasks`} in listing order, which is not an execution order.`} Full strength marks what each ${unit} shares with this task; outlines are the producer tiles.${kept}`;
}

/** How many tasks (or steps) a run holds: one number, or the range when the
 *  family does not divide evenly. */
const runSize = (frames: FamilyReplay["frames"], stepped: boolean): string => {
  const sizes = frames.map((frame) => (stepped ? frame.steps : frame.tasks));
  const low = Math.min(...sizes);
  const high = Math.max(...sizes);
  return low === high ? `${low}` : `${low}–${high}`;
};

/**
 * A replay's transport, on the canvas it plays on: step, play or pause, scrub,
 * clear, and where the replay is. The listing order is said every time in
 * short: a replay walks the grid row by row, and read as an execution order it
 * would claim a schedule nobody declared.
 */
export function ReplayStatus({
  playback,
  name,
  nameOf,
  replay,
}: {
  playback: ReplayPlayback;
  name: string;
  nameOf: (tensorId: string) => string;
  replay: PlanReplayControl;
}): React.ReactElement {
  const { frames, depth, steps, stepTensors } = playback.replay;
  const current = frames[playback.visited - 1];
  const runs = frames.length < steps;
  const stepped = depth > 1;
  const unit = runs ? "run" : stepped ? "step" : "task";
  /* A step deeper than 1 is a path, read as what feeds what: the family's task,
     then the producer task feeding it, and so on upstream. */
  const pathName = (path: TaskRef[]) => path.map((t) => taskName(nameOf(t.tensorId), t.coord)).join(" ← ");
  const { scope, task } = playback.replay;
  const fed = scope.of === "task" ? `task ${taskName(name, task.coord)} only` : name;
  const subject = stepped ? `${stepTensors.map(nameOf).join(" or ")} tasks feeding ${fed}` : `${name} tasks`;
  const last = playback.visited >= frames.length;
  return (
    <OnCanvas>
      <div className="plan-replay-controls tc-slider" role="group" aria-label="replay controls" data-replay-keys>
        <span className="replay-subject">replay · {subject}{playback.whole && " on this slice"}</span>
        <button
          className="mini"
          onClick={() => replay.seek(playback.visited - 1)}
          disabled={playback.visited <= 1}
          aria-label={`previous ${unit}`}
          title={`previous ${unit}`}
        >
          ‹
        </button>
        {playback.paused ? (
          <button
            className="mini"
            onClick={replay.play}
            aria-label={last ? "play again" : "play"}
            title={last ? "play again from the first " + unit : "play on from here"}
          >
            ▶
          </button>
        ) : (
          <button className="mini" onClick={replay.pause} aria-label="pause" title="pause on this run">
            ❚❚
          </button>
        )}
        <button
          className="mini"
          onClick={() => replay.seek(playback.visited + 1)}
          disabled={last}
          aria-label={`next ${unit}`}
          title={`next ${unit}`}
        >
          ›
        </button>
        <input
          type="range"
          min={1}
          max={frames.length}
          step={1}
          value={playback.visited}
          onChange={(e) => replay.seek(Number(e.currentTarget.value))}
          aria-label={`replay ${unit}`}
          aria-valuetext={`${playback.visited} of ${frames.length}`}
        />
        {replay.slices === "choice" && (
          <button
            className={`mini toggle${replay.sliceOnly ? " on" : ""}`}
            aria-pressed={replay.sliceOnly}
            onClick={() => replay.setSliceOnly(!replay.sliceOnly)}
            title={replay.sliceOnly
              ? `walking only the slice on ${name}'s card; move its sliders to walk another, or turn this off to walk every slice`
              : `walk only the slice ${name}'s card shows now`}
          >
            this slice
          </button>
        )}
        <button className="mini" onClick={replay.clear} aria-label="clear replay" title="clear the replay from the cards">
          clear
        </button>
        {current && (
          <span className="replay-where" role="status">
            {stepped
              ? current.steps === 1
                ? pathName(current.firstPath)
                : `${pathName(current.firstPath)} to ${pathName(current.lastPath)}`
              : current.tasks === 1
                ? `Task ${taskName(name, current.first.coord)}`
                : `Tasks ${taskName(name, current.first.coord)} to ${taskName(name, current.last.coord)}`}{" "}
            · {playback.visited} of {frames.length}
            {runs && ` · ${runSize(frames, stepped)} ${stepped ? "steps" : "tasks"} per run`}
            {" "}· listing order, not execution order
          </span>
        )}
      </div>
    </OnCanvas>
  );
}

/**
 * How far upstream a replay of this family follows the plan: 1 is the
 * family's own tasks, and each level adds the tasks producing the tiles the
 * last one reads. Offered only where the plan has such tasks, and remembered
 * per family.
 *
 * The depth changes what one step is, not how much is shown around it, so the
 * control says which tasks a step visits. The producers are named once a
 * replay at this depth has found them.
 */
export function ReplayDepth({ tensorId, name, nameOf, replay }: {
  tensorId: string;
  name: string;
  nameOf: (tensorId: string) => string;
  replay: PlanReplayControl;
}): React.ReactElement {
  const setReplayDepth = useStore((s) => s.setReplayDepth);
  const found = replay.playback?.replay.depth === replay.depth ? replay.playback.replay.stepTensors : null;
  const levels = replay.depth - 1;
  const unit = replay.depth === 1
    ? `${name} tasks`
    : `${found?.length ? found.map(nameOf).join(" or ") : "producer"} tasks ${levels} level${levels === 1 ? "" : "s"} up, each with the ${levels === 1 ? `${name} ` : ""}task it feeds`;
  return (
    <div className="plan-replay-depth" role="group" aria-label="replay depth">
      <span className="muted">depth</span>
      {Array.from({ length: replay.depthLimit }, (_, i) => i + 1).map((level) => (
        <button
          key={level}
          className={`mini toggle${level === replay.depth ? " on" : ""}`}
          aria-pressed={level === replay.depth}
          onClick={() => setReplayDepth(tensorId, level)}
          title={level === 1
            ? "step through this family's tasks: what each reads and computes"
            : `step through the tasks ${level - 1} level${level > 2 ? "s" : ""} of producers up, each with what it is combined with in the task it feeds`}
        >
          {level}
        </button>
      ))}
      <span className="muted">· steps through {unit}</span>
    </div>
  );
}

/**
 * Which slices a replay of this family walks: every one, or the one its card
 * shows. It sits with the depth because both say what a replay will walk, so
 * it can be chosen before one starts; the transport repeats it as a toggle
 * beside the cards. Where the card shows every slice at once the choice stays
 * visible but disabled, saying what would enable it.
 */
export function ReplaySlices({ tensor, replay }: {
  tensor: ResolvedTensor;
  replay: PlanReplayControl;
}): React.ReactElement | null {
  const cfg = useStore((s) => s.viewCfgs[tensor.id]);
  if (replay.slices === "none" || !cfg) return null;
  const { name, resolved: shape } = tensor;
  const only = replay.sliceOnly;
  const blocked = replay.slices === "all-shown"
    ? `${name}'s card shows every slice at once; set it to slice to walk one`
    : replay.slices === "one-task"
      ? "this replay covers one task only"
      : null;
  const note = replay.slices === "all-shown"
    ? `${name}'s card is not in slice`
    : blocked ?? `walks every slice of ${name}`;
  const shown = hiddenAxes(shape, cfg).map((axis) => `${axisName(tensor, axis)} ${cfg.sliders[axis]}`).join(", ");
  return (
    <div className="plan-replay-depth" role="group" aria-label="replay slices">
      <span className="muted">slices</span>
      <button
        className={`mini toggle${only ? "" : " on"}`}
        aria-pressed={!only}
        onClick={() => replay.setSliceOnly(false)}
        title={`walk ${name}'s tasks on every slice, turning the cards as the replay goes`}
      >
        all
      </button>
      <button
        className={`mini toggle${only ? " on" : ""}`}
        aria-pressed={only}
        disabled={blocked !== null}
        onClick={() => replay.setSliceOnly(true)}
        title={blocked ?? `walk only the slice ${name}'s card shows; its sliders choose which`}
      >
        this slice
      </button>
      <span className="muted" title={blocked ?? undefined}>· {only ? `${name} at ${shown}` : note}</span>
    </div>
  );
}
