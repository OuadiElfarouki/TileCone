# TileCone roadmap

The next milestone is to observe new users working through the [five first-use journeys](first-use-sessions.md).
No participant sessions have been recorded yet. Automated journeys verify the controls, while
participants must explain the results unaided.

## P0 · Understanding a plan

The three priorities come from the December product review. A kernel author should be able to find the inputs of a tile, compare two ways of producing it and account for the difference.

| Priority | Acceptance check | State |
| --- | --- | --- |
| Inspector hierarchy | In Plain GEMM, read both input slices without scrolling at 1280×800 and 760×800. In Plan, see the selected task before search controls. Keep precise editing and keyboard access. | Verified |
| Kept plans | Keep two 64×64 plans with different K chunks. Compare largest step and accumulator under one budget. Restore chunk, order and dtype, undo, share and reopen. Reject invalid snapshots atomically. | Verified |
| Explain changes | For the fusion experiment identify repeated work and changes to logical traffic. Widen Y and explain the change. Never infer a saving from two bounds or an omitted output. | Verified |

### Verification

The original P0 verification passed typecheck, lint, 2,314 unit tests and 41 Chromium journeys. The first browser run exposed a closed rates disclosure after installing a sweep result. Keeping the disclosure mounted during evaluation fixed it.

- Plain GEMM at both widths showed both operands above the axis controls. With K set to 256 the largest step fell from 128 KB to 64 KB under the shared 99 KB budget.
- In the two-matmul example, fusing H saved 256 KB of writes and added 33.55M recomputed FLOPs. The panel identified two Y tasks computing H[0:64, 0:512]. From P2, the current plan's saving is stated with its cost: the largest step grows from 208 KB to 272 KB, over the 99 KB budget. The example search requires an exact increase for both the family and the named intermediate. In the two-branch concat regression, H stays at 524,288 repeated FLOPs and G rises from 64 to 128. The example must name G or omit the slice. A finer grid alone can spread the same repeated work across more tasks. Missing an example never establishes that repetition is absent.
- Regression tests cover [snapshots](../tests/state/kept-steps.test.ts), [sharing](../e2e/share.e2e.ts), [comparison evidence](../tests/view/plan-work.test.ts) and [reading order](../tests/components/inspector/reading-order.test.ts).

## P1 · Acting on the result

| Priority | Acceptance check | State |
| --- | --- | --- |
| Tile edits | Widen a GEMM tile. Identify the unchanged input, added columns, extra FLOPs and reuse. Undo the edit. Above 12 tiles explain why only the previous range is shown. | Implemented · [browser checks](../e2e/tile-edit.e2e.ts) |
| Budget suggestions | Apply a measured K chunk to bring a 128 KB step within 99 KB. Undo it. Open the search by keyboard without starting it. | Implemented · [browser checks](../e2e/plan-steps.e2e.ts) |
| First-use sessions | A new user completes each journey unaided and explains the outcome in their own words. | Awaiting participants |

Use the [moderator guide and scorecard](first-use-sessions.md) with one participant at a time.
Record anonymised observations outside version control. Look for repeated hesitation and incorrect
explanations, then retest affected journeys after any changes.

### Decisions to revisit after observation

- Inspect whether readers find added and removed slices in the inspector. The canvas already uses
  several region markings. Try additional highlighting only if readers struggle to locate changes.
- Check whether readers can connect a repeated slice to the two tasks in the explanation.
- Profile budget suggestions on larger graphs before moving the chunk search to a worker.

## P2 · PyTorch exporter

Selected on 2026-12-26, ahead of the first-use findings. An optional Python package translates a small
PyTorch computation into TileCone DSL and rejects what it cannot represent.

The first module to serve is attention: which part of Q, K and V one output tile needs. Its export
has 30 tensors. The fitted view shows 13 cards and folds the other 17 into neighbouring operations.

| Step | State |
| --- | --- |
| Capture study and [exporter](../python/README.md) | Implemented: arithmetic, reductions, linear layers, views, softmax, normalization and attention |
| 1. Random comparison with PyTorch as a maintained test | Implemented |
| 2. Attention, including `scaled_dot_product_attention` without a mask or with `is_causal=True` | Implemented |
| 3. Number operands in the DSL | Implemented |
| 4. Fold views and biases until attention is readable at 1440x900 | Implemented, [first-use session](first-use-sessions.md#optional-pytorch-journey-attention) pending |
| 5. Open an export in the browser | [Verified with local .tc files](../e2e/source-files.e2e.ts) |

Physical memory layout analysis remains a proposal. Review first-use findings before choosing it.

## Maintenance

Split `SYSTEM.md` by subsystem when its sections can move with their cross-references and ownership
intact. Keep the [documentation map](README.md) as the entry point for maintained guides.
