# Decision: keep dependency regions concrete

**Status:** accepted and current.

TileCone represents dependencies as concrete unions of axis-aligned integer boxes. It does not use
a parametric Presburger or general polyhedral representation.

## Why

The interactive UI ultimately renders concrete tensor extents. A symbolic result would still need
to be instantiated at the active parameter bindings before it could be drawn, while substantially
increasing the cost and complexity of union, intersection, propagation, and canonicalization.
That trade is poorly matched to pointer-driven queries that are expected to re-propagate in
milliseconds.

The current domain also has an explicit safety contract: an exact region equals the true dependency
set, while an inexact region is a marked conservative superset with a reason. Representation limits
therefore reduce precision visibly; they do not silently produce a false dependency claim.

## Known limits

Axis-aligned boxes cannot compactly represent relations between axes, such as the diagonal in
`einsum("ii->i", X)`. Fragmented mappings may also reach enumeration or box-count caps. These cases
remain exact while enumeration is affordable and otherwise fall back to a disclosed conservative
bound.

If real workloads show frequent approximation from independent striding, the next incremental
domain should be strided intervals: `{lo + k·step}` per axis. That would cover strided slices and
dilated spatial mappings without introducing a relational solver. It would not solve coupled-axis
relations such as diagonals; those would require a genuinely relational domain and a separate
architecture decision.

## Revisit when

Reconsider this decision only if approximation telemetry or representative model graphs show that
marked conservative bounds materially prevent useful analysis. Implementation elegance alone is
not sufficient reason to replace the current domain.
