# Documentation map

This index is the retention policy for TileCone documentation. A document not classified here is
not part of the maintained project record.

## Current and maintained

- [Roadmap](roadmap.md) tracks the product priorities, acceptance checks and first-use work.

- [`../README.md`](../README.md) - introduction: product purpose, setup, the two views, the core
  correctness invariant, and short DSL and API examples.
- [`../SYSTEM.md`](../SYSTEM.md) - canonical implemented architecture, boundaries, invariants, and
  extension guidance.
- [`CONCRETE_REGIONS.md`](CONCRETE_REGIONS.md) - current decision record for retaining concrete box
  algebra instead of adopting a general symbolic/polyhedral engine.
- [`OVERLAPPING_BOXES.md`](OVERLAPPING_BOXES.md) - current decision record for storing region boxes
  as a possibly-overlapping union rather than a disjoint partition, and the measurement rule that
  makes it safe. Supersedes the disjoint representation described in `IDEA.md` §2.1.
- [`UI_CONTRACTS.md`](UI_CONTRACTS.md) - the visual contract: scenarios to run by hand and what must
  be true after each, for the behaviours that live in pixels, gestures and timing rather than in
  the test suite. Each entry carries the reason it exists, so a later change can tell a regression
  apart from a deliberate retarget.
- [`first-use-sessions.md`](first-use-sessions.md) - the script for watching a new user attempt the
  five journeys that define 1.0, and what counts as a pass. Its controls, examples and sources must
  match the app, so a change to one of them updates the script.
- [`../python/README.md`](../python/README.md) - the optional PyTorch exporter: usage, supported
  operations, limits and development commands.

These documents must describe the code that exists now. Behavioral or architectural changes should
update the relevant document in the same change.

The proposals, history and working notes below refer to local files. A fresh clone includes only
the maintained guides above.

## Local proposals

- `CONSOLIDATION_2027.md` covers attention cost correctness,
  placement, layout work, notebook startup and shared contracts across the app.
- `CONSOLIDATION.md` - the work that follows the review of the Staging result
  and the review before 1.0: correctness fixes, `SYSTEM.md` corrections, the structure of the plan
  subsystem, and the first-use sessions. Each item carries its state.
- `pytorch_py_milestone/` - the plan for exporting small PyTorch computations as DSL.
  `PYTHON_INTEGRATION.md` holds the contract, the steps and their state, `RECORD.md` what was built and
  checked, `the_idea.md` the intent, and `p2_0/DECISIONS.md` the capture comparison and its decisions.
  `PYTHON_INTEGRATION_original.md` is the plan it replaced, kept for its history.

A proposal moves to "Current and maintained" or "Historical" once it is built or dropped.

## Local history, retained deliberately

- `ONNX_IMPORT.md` - importing ONNX (and later torch) graphs. Dropped: TileCone
  analyses a graph of at most one layer written in its DSL, and an importer adds its own
  obligation, proving that the translated graph keeps the original's dependencies. The JSON graph
  import and the dtype-widening marker built for it were removed with it.
- `IDEA.md` - original build specification. It is useful for design intent but contains
  superseded types, counts, and UI decisions.
- `UI_REFACTOR.md` - execution record for the prototype-driven UI port. It keeps
  the rationale and rejected alternatives; it is not an active backlog.
- `NEXT_FEATS.md` - the direction proposal toward GPU execution plans. Its plan and
  tiling-interface capabilities (§1-§2) became `STAGING.md`, which replaced its build order (§9);
  ownership, persistent workers, readiness and buffer lifetime (§3-§5) are not planned work.
- `STAGING.md` - the design of the Staging release: iteration-space tiling, staged
  reductions, the sweep under a stated byte budget, closed forms and the time bound, with the scope
  rule that only figures holding for every kernel implementing a tiling are shown. Built;
  `SYSTEM.md` describes the result, including the later changes its text marks.

Historical documents receive only status or provenance corrections. Rewriting their body to match
today's code would destroy the history they are retained to preserve.

## Local-only references

`design_handoff_tilecone_workspace/` and `deisgn_handof_two/` are upstream prototype/handoff
bundles and remain ignored by Git. Their miniature engines are not production code. The second
bundle carries the inspector restructure; keep both locally while visual comparison is still
useful, and do not copy their implementation into `src/`.

`what_i_want_ui.md` holds the author's own notes on the interface. It is input to UI work, not a
description of it.

## Disposable; do not track

- `TileConeFUllPrototype.html` - an older 892 KB bundled prototype with a superseded design system.
- `on_symbolics.md` - a garbled conversation capture superseded by `CONCRETE_REGIONS.md`.
- `dependency_multiplicity.md` - a conversation capture on read multiplicity, which is built and
  described in `SYSTEM.md`.
- `repairs_sweep*.md`, `pre_shipping_*.md`, `design_handof_three.md`, `design_handof_four.md`,
  `design_handof_five.md`, `dsl_improvements/`, `ui_improvements/` and `product/` - point-in-time
  reviews and audit reports whose completed findings now live in code, tests, and `SYSTEM.md`.
  They are the same genre, each dated against a commit that has since moved on, and a reader who
  mistakes one for current guidance is reading a plan rather than the system. A finding still
  wanted becomes an item in `CONSOLIDATION.md` or a proposal of its own.

These are ignored to prevent accidental commits. They may be deleted locally once they are no
longer useful as scratch history.
