/** The replay's depth control and its transport on the canvas. */
import React from "react";
import type { TaskRef } from "../../core/plan/plan";
import type { FamilyReplay } from "../../core/plan/replay";
import { taskName } from "../../view/plan-work";
import type { ReplayPlayback } from "../../view/workspace";
import { useStore } from "../../state/store";
import { OnCanvas } from "../chrome/OnCanvas";
import type { PlanReplayControl } from "./usePlanReplay";

/** @internal What a replay at its depth walks, for the family's explanation. */
export function replayExplanation(playback: ReplayPlayback | null, name: string, nameOf: (tensorId: string) => string): string {
  if (!playback)
    return "A replay walks this family's tasks on the cards in listing order, which is not an execution order; full strength marks what each shares with this task, and outlines are the producer tiles.";
  const { frames, tasks, depth, steps, stepTensors, scope, task } = playback.replay;
  const runs = frames.length < steps;
  const feeders = stepTensors.map(nameOf).join(" or ");
  const unit = runs ? "run" : depth > 1 ? "step" : "task";
  const through = depth > 2 ? ` through ${depth - 2} level${depth > 3 ? "s" : ""} of producers` : "";
  /* Every step of one task is inside that task's reach, so there is no
     sharing to mark: the explanation says why it is one task instead. */
  if (scope.of === "task")
    return `Only task ${taskName(name, task.coord)} is replayed, ${runs ? `its ${steps} steps in ${frames.length} runs` : `its ${steps} steps`}: ${scope.reason}. Each step is a ${feeders} task feeding it${through}, in listing order, which is not an execution order. A step moves with the parts of the other operands it is combined with in the task it feeds, and what its task reads is drawn fainter; outlines are the producer tiles.`;
  return `${depth > 1
    ? `${runs ? `All ${steps} steps in ${frames.length} runs` : `All ${steps} steps`}, each a ${feeders} task feeding the ${name} tasks ${depth > 2 ? `through ${depth - 2} level${depth > 3 ? "s" : ""} of producers ` : ""}in listing order, which is not an execution order. A step moves with the parts of the other operands it is combined with in the task it feeds, and what its task reads is drawn fainter.`
    : `${runs ? `All ${tasks} tasks in ${frames.length} runs,` : `All ${tasks} tasks`} in listing order, which is not an execution order.`} Full strength marks what each ${unit} shares with this task; outlines are the producer tiles.`;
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
        <span className="replay-subject">replay · {subject}</span>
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
