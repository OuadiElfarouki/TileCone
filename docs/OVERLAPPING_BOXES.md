# Decision: region boxes may overlap

**Status:** accepted and current. Supersedes the disjoint-representation choice recorded in
`IDEA.md` §2.1 and stated in the old header of `src/core/region.ts`.

A `Region` stores a union of axis-aligned boxes that **may overlap**. `canonicalize` normalizes it
only in union-preserving ways - drop empties, drop boxes contained in another, merge boxes that
agree on every axis but one - run to a fixpoint. It never splits a box on overlap.

## What it replaced

`canonicalize` used to disjointify: split every overlap so that no element appeared in two boxes.
That made `count` a plain sum of volumes, which was the reason for it.

It also destroyed the only structure the boxes carried. When one tensor is read through two operand
slots - `C = matmul(A, A)` - the backward mapping contributes a row band and a column band of `A`,
and they share a square. Splitting clipped that square out of one band:

```
selected  C[64:128, 32:96]

disjoint (what was reported)      overlapping (what is reported now)
  A[0:64,   32:96]                  A[64:128, 0:256]     row band, left operand
  A[64:128, 0:256]                  A[0:256,  32:96]     column band, right operand
  A[128:256, 32:96]
  -> "3 boxes"                      -> "2 boxes · 4,096 shared"
```

`A[0:64, 32:96]` is not a region anything reads. It is the part of the column band that happens to
sit above the row band. The user was being shown an artifact of the storage representation, and the
copyable slice expressions named regions that were not operands of anything.

The domain argument is the deciding one. This tool exists to describe what a kernel loads, and what
a kernel loads is an offset and an extent. Two overlapping loads are two loads; the overlap between
them is reuse, which is a quantity the product wants. A plus-shape is not a load and has no name.

## What it cost

Measured, not estimated. Across every built-in example the two representations produce identical
output except where overlap genuinely exists; 503 of 504 existing tests passed unmodified, the
brute-force oracle suite among them, because the represented *set* never changed.

- **One real bug, in the FLOP estimate.** `computeMetrics` summed `flopsFor` per box, which
  double-counts a shared element. Fixed by disjointifying at that loop; a chained shared-operand
  case moved from 9216 back to the correct 9152.
- **The canvas fill.** Each rect is composited at the layer's alpha, so overlap would have painted
  darker and made alpha mean multiplicity by accident - on the one channel the renderer
  deliberately holds constant. `drawGrid` disjointifies the layer region before computing fill
  rects. The painted result is pixel-identical to before.
- **The canvas borders, which is the opposite call.** The emphasis outline and the ruled region's
  hairline delimiter are perimeter marks, and they take the *stored* boxes. Drawing them from the
  split form put the three fragments straight back on screen the moment a tile was selected -
  outlining `A[0:64, 32:96]`, which is not a region anything reads, at exactly the moment the user
  asked to look closely. Strokes can overlap without compositing into a new value, so the two bands
  simply cross. `drawGrid` builds both rect lists per layer for this reason.
- **One test deleted.** It asserted that no box spanned the axis - that is, it asserted the
  pathology was present. What it was really protecting (that `coversAxisFully` reads the union) is
  now covered by a case that still genuinely needs it.

## What it then exposed

Keeping boxes whole made regions that overlap ordinary rather than exceptional, and that put weight
on two routines which turned out not to carry it. Both were corrected in the follow-up; both had
been wrong before this change and merely harder to reach.

- **`count` over-reported past the box cap, and the readouts with it.** It measured by calling
  `disjointify` and summing volumes, but splitting falls back to a bounding box once fragmentation
  exceeds `MAX_BOXES`. `count` then summed *that*. On thirty-two crossing bands over a 512x512
  tensor the fallback collapses to one box, so the answer was 262,144 against a true 61,440 - a
  4.3x over-report of elements, and of the byte figure and percentage derived from it. `count` now
  measures with a recursive sweep that never materializes fragments and therefore has no cap to
  fall back to. Reported numbers change for fragmented regions; they were wrong before.
- **`coversAxisFully` under-reported from rank 3 up.** It anchored a probe line at each box's lower
  corner, and a covering cross-section need not contain any corner - two rank-3 boxes can share a
  cell that is neither one's origin. It never made a false claim, so the one-sided contract held,
  but it withheld true contraction notes. It now performs the same sweep as `count`, existentially
  and with an early exit.

Neither was introduced by keeping boxes whole. Both were latent, and both are the kind of defect a
representation change surfaces by making the rare case common.

`points` uses an explicit disjoint partition. `count` now measures the union with an exact recursive
sweep, avoiding both fragment growth and the disjoint form's box-count fallback.

## The rule this creates

> **Cardinality is measured on the set.** Boxes describe a region; they do not count it. Summing
> box volumes double-counts the overlap.

Consumers that need explicit non-overlapping pieces call `disjointify`: `points` and the canvas
fill. Cardinality consumers call `count`; uniform FLOP formulas multiply that cardinality directly,
while nonlocal operations use their region-aware formula. Consumers that name, draw outlines for,
or attribute regions use the stored boxes.
`regionOverlap` gives `{unique, summed}`, matching the vocabulary `partsOverlap` already used for
selection parts.

This also unifies two models that were needlessly different. Selection parts were already an
ordered list of possibly-overlapping boxes whose set questions were answered on demand. Regions now
work the same way; they differ only in how much identity survives normalization, since parts are
never normalized at all and boxes may still merge into a neighbour.

## Known limits

- **Merging still erases identity.** Two boxes agreeing on every axis but one are fused, so a box
  is not a stable handle on a particular operand's contribution. Full provenance - labelling each
  box with the node and operand slot that produced it - is now cheap to add, because contributions
  are no longer destroyed at birth, but it is not implemented.
- **A box count is no longer an upper bound on disjoint pieces.** Anything reasoning about
  fragmentation cost must disjointify first.
- **The cap guards a different failure.** It used to bound split explosion; it now bounds
  accumulated contributions. It is reached later than before, not sooner.

## Revisit when

Reconsider only if a workload shows box counts growing because contributions that would previously
have been split-and-merged now accumulate instead. The fix in that case is a better merge rule, not
a return to splitting.
