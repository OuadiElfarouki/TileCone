/**
 * Machines a budget can be taken from.
 *
 * A preset supplies defaults for numbers the engineer states - the bytes a task
 * may hold of its operands at a time, and the SM count the time bound spreads
 * the compute rate over. It is not a machine model (docs/STAGING.md).
 */

import type { Budget } from "./sweep";

export type MachinePreset = Readonly<{
  name: string;
  /** Shared memory one block may allocate, in bytes: the default step budget. */
  stepBytes: number;
  /**
   * The default SM count for the time bound's largest-task term: a task runs
   * on one SM, so its rate is at most the compute rate over this count
   * (`view/plan-time.ts` `timeBoundRates`). A stated count replaces it.
   */
  sms?: number;
}>;

export const MACHINE_PRESETS: readonly MachinePreset[] = [
  {
    name: "RTX PRO 6000 Blackwell Workstation Edition",
    stepBytes: 99 * 1024,
    sms: 188,
    // The shared-memory size is user-stated; confirm it with
    // cudaDevAttrMaxSharedMemoryPerBlockOptin.
  },
];

/** The budget a new workspace starts with: the first preset's, and no bound on
 * the accumulator. */
export const DEFAULT_BUDGET: Budget = Object.freeze({ stepBytes: MACHINE_PRESETS[0].stepBytes });
