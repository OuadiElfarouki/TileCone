# UI contracts

What the interface must keep doing. Each entry is a thing to *look at*, not a unit test - these
are the behaviours that live in pixels, gestures and timing, where an automated suite either cannot
reach or would only assert the implementation back to itself.

**How to use this.** Run the scenario, check the expectation. If a change makes an expectation
false, that is either a regression or a deliberate decision that has to be recorded - edit the
contract in the same change, and say why in the commit. A contract that quietly stops holding is
worse than no contract, so prefer deleting an entry with a reason over leaving it failing.

Every entry carries a **Why**. That is the part that survives refactors: it says what the
behaviour is *for*, so a later change can tell the difference between breaking a rule and
retargeting one.

```bash
npm run dev      # http://localhost:5173
```

Scenarios reference the built-in examples by name: **Plain GEMM**, **Shared operand (A @ A)**,
**Multi-head attention**, **KV-cache decode step**, **Conv2d 3x3 stride 2 (stacked)**,
**Reshape trap**, **Layernorm + residual**, **Cumsum**. Between them they cover exact and approximate propagation,
degenerate axes, and long chains.

---

## A. The picture is never a lie

This section outranks every other. A failure here is a correctness bug, not a UI bug.

### A1 · An over-approximation is always marked
**Do.** Load **Reshape trap** and **Conv2d 3x3 stride 2 (stacked)**. Select a tile on an input and
follow the cones through the graph.
**Expect.** Every card whose highlight is approximate shows the dashed `/` hatch over the region
*and* the `≈` badge in its header. The inspector's approximation section names a reason.
**Why.** `exact: false` means the region is a strict superset. A hatch that can be missed on a
small or sparsely covered card is why the header repeats it as a badge - two independent marks for
one fact, deliberately.

### A2 · Approximation is never rounded away
**Do.** With an approximate region visible, zoom out until the region is only a few pixels across.
**Expect.** The region still reads as present. Direction and density may degrade to a flat solid
(see B5), but the region never disappears, and the header `≈` never disappears.
**Why.** Over-stating extent is the safe direction; a vanished region reads as "no dependency",
which is the one thing the tool must never say falsely.

### A3 · Partial never becomes complete
**Do.** In **Multi-head attention**, select a tile that spans only part of a contraction axis.
**Expect.** The downstream row says *partial* with a detail clause naming what else is needed. It
says partial even where the region feeding it is approximate.
**Why.** `partial` may over-warn, never under-warn. An approximate backward region can produce a
phantom residue, which can only ever add a warning, not remove one.

---

## B. What the card paint means

One perceptual channel per fact. If two facts start sharing a channel, the encoding is broken even
when each one looks fine alone.

### B1 · Direction is fill geometry
**Do.** Select a tile in the middle of a chain (**Layernorm + residual** works well) with both
cones on (`u` and `d` both active).
**Expect.** Upstream regions are a uniform solid fill. Downstream regions are a diagonal ruling.
This holds whether both cones are shown or only one.
**Why.** Hue is spent on box identity, so direction has to live in fill geometry. It must not
depend on how many directions happen to be visible - a single-direction view still has to say
which direction it is.

### B2 · Two tiles that reach the same place cross, not hide
**Do.** Select two tiles on the same tensor (drag one, then drag a second) whose downstream cones
overlap. In **Plain GEMM**, one tile plus a whole row does it.
**Expect.** In the shared area the two rulings cross at different angles. Neither is erased by the
other.
**Why.** Overlap is a real fact - both tiles feed those elements - and hue cannot show it, because
the two hues paint over each other. The angle is the only channel left. Angles are drawn from
twelve slots matching the per-box attribution cap, so no two attributable boxes share one.

### B2a · Overlapping boxes in one cone paint at one strength
**Do.** Load **Shared operand (A @ A)** and look at the highlight on `A`. The row band and the
column band come from one selected tile, and they cross.
**Expect.** The crossing square is exactly as strong as the rest of the band. No darker patch.
**Why.** A region's boxes may overlap, and each is filled at the layer's alpha. Painting the shared
elements twice would composite darker and make alpha mean *how many boxes cover this point* - by
accident, on the channel this renderer holds constant on purpose (B7). `drawGrid` disjointifies the
layer before it paints, so overlap is invisible in the ink and stated in the panel instead (F7).

### B2b · A border traces the region, not the split
**Do.** With **Shared operand (A @ A)** loaded, select the tile on `C` and focus it in the
inspector so the cone on `A` is emphasised. Do the same for a downstream cone, whose ruled regions
carry a hairline delimiter.
**Expect.** Two bordered rectangles that cross - one full-width row band, one full-height column
band - one drawn over the other. **Not three.** No border encloses the corner region above the row
band on its own.
**Why.** The fill is split so it cannot composite twice (B2a), but a border is a different kind of
mark: it says *this is the region*, and the region is the two bands an operand reads. Tracing the
split form would outline `A[0:64, 32:96]`, which nothing reads, at precisely the moment the user
asked to look closely. Strokes can overlap without summing into a new value, so they simply cross.
Both perimeter marks - the emphasis outline and the ruled delimiter - follow this rule.

### B3 · Approximation stays its own texture
**Do.** Find a region that is both downstream *and* approximate (**Cumsum**, or **Reshape trap**
downstream of the reshape).
**Expect.** The solid downstream ruling and the dashed 45° hatch are both visible, crossing. The
hatch is distinguishable by slope *and* by being broken rather than continuous.
**Why.** These are independent facts that co-occur often. Folding one into the other would make a
region that is both indistinguishable from a region that is one.

### B4 · Thin marks never grow
**Do.** Select a single element, or a 1-wide row, on a large tensor. Look at it and at its cones.
**Expect.** The mark stays about as wide as one element. No perimeter stroke, no ruling - a solid
fill at reduced alpha. Emphasis (focusing the box) does not thicken it.
**Why.** A 2px stroke on a zero-width rect paints a bar where one element exists. Below roughly
3px of screen extent, both the outline and the ruling are dropped rather than allowed to invent
area. This is the rule that D58 in the ship review existed to fix; it is easy to reintroduce.

### B5 · Degradation is one degradation
**Do.** Zoom out on a card with downstream regions until the rulings can no longer resolve.
**Expect.** The ruling gives way to a solid fill at reduced alpha - visibly quieter than an
upstream solid, so the two do not become confusable. The same fallback appears for a thin region
at any zoom.
**Why.** There is exactly one degraded state, whatever forced it. Two different-looking fallbacks
would read as two different meanings.

### B6 · The ruling holds its size on screen
**Do.** Zoom the graph from fitted out to maximum, watching a downstream region.
**Expect.** Line spacing and weight stay roughly constant *on screen* - the ruling does not
compress into a wash when zooming out or spread into stripes when zooming in. No seam or beat
pattern appears where the ruling meets the tile lattice.
**Why.** Spacing is reserved for a supplied-share measurement. A spacing that changes with zoom
could never carry a quantity, so this has to hold before the quantity lands.

### B7 · Spacing carries nothing yet
**Do.** Select one tile that fully determines a downstream tensor and one that only partly feeds
it. Compare the two rulings.
**Expect.** They are spaced identically. Completed-versus-partial is stated on the inspector row,
not in the paint.
**Why.** Density is a placeholder until the engine exposes a supplied-share number. Reading it as
a quantity today would be reading a constant. **This entry is expected to change** - when the
measurement lands, it becomes "spacing tightens with the supplied share", and B6 is what makes it
trustworthy.

### B8 · The legend is where the reading happens
**Do.** Look at the **What it needs** and **What it feeds** headings in the inspector.
**Expect.** Each carries a small chip painted in its own treatment - solid for needs, ruled for
feeds - matching the cards.
**Why.** Three fill vocabularies are unlearnable from the canvas alone. The section head is the
legend at the exact moment the rows below it are being read.

### B9 · Combined-with is a texture, not a slope
**Do.** Load **Plain GEMM**, select a tile on `A`, press `e`.
**Expect.** The region on `B` is painted in *dots*, not lines. Toggle needs and feeds on and off:
the dots stay, and are never mistaken for a cone at a new angle or for the approximation hatch.
**Why.** Entanglement is a third *relation*, not a third direction. A ruling at another slope would
read as another tile's downstream cone, and the slopes are already spoken for by box index.

### B10 · The stipple survives the fill it lands on
**Do.** Write `X = Tensor(8, 8)` / `W = Parameter(8, 8)` / `Y = matmul(X, W)` / `Z = matmul(Y, X)`.
Select a tile on `Y` with needs shown, and press `e`. Look at `X`, which is both upstream of the
selection and multiplied against it.
**Expect.** Where the dots fall on the needs fill they are drawn in the card surface colour and
read as knocked-out holes; where they fall on bare card they are in the tile's hue. Both parts of
the one region are visible.
**Why.** Hue means *which tile*, so a stipple and the needs fill under it are the same colour by
design - and same-hue dots on a near-opaque same-hue ground are nothing. This is the common case,
not an edge one: any operand that also sits upstream of the selection lands here.

### B11 · A stipple too small to draw does not become a fill
**Do.** Fit the graph, then select a tile whose combined-with region is a thin band - a few
elements on its short axis - and press `e`. Zoom out further until the dots disappear.
**Expect.** The region takes a *dotted hairline* around each box. It never becomes a solid fill,
however faint.
**Why.** A solid fill in the tile's hue is the **needs** mark. Borrowing it would answer the third
question in the first question's encoding, and entanglement's answer is characteristically a thin
band, so this is the default view rather than a corner of it. Alpha cannot carry it either: alpha
already means hidden-axis coverage.

---

## C. The tile lattice

### C1 · Tiles are a reading aid, not the resolution
**Do.** With snap off, drag a selection that ends part-way through a tile.
**Expect.** The painted region ends exactly where the selection ends - a crisp edge mid-cell, not
a half-lit cell and not a rounded-out tile.
**Why.** Quantising the fill would read as "partly selected" when the truth is "these exact
elements". The lattice is drawn over the top and never quantises the marks.

### C2 · A grid of one means one element
**Do.** Set the grid to `1×1`. Then cycle `1×1` → a coarse stop → `1×1`.
**Expect.** The readout says `1×1`, and each card's right-click menu (under **arrange**) `grid 1×1` unless the
tensor has a grid of its own. Drawing, hover, starter
tiles and arrow movement all operate one element at a time. No coarse stride survives the round
trip.
**Why.** The setting is semantic, not a best-effort rendering request. A large tensor may be too dense to
draw every boundary - the drawn boundaries thin out (C3), the semantics never do.

### C3 · The lattice is drawn wherever it is used
**Do.** Sweep the grid slider across its range on a large tensor, at several zoom levels,
including below 50%. With snap on, drag a band and release it.
**Expect.** The lattice is visible at every zoom where snapping is active. Zooming out thins it
rather than removing it: drawn boundaries stride by powers of two, so every line that remains is a
real tile boundary. It disappears only when the whole card is too small to divide at all. Under
the pointer the card outlines, in the next tile's hue, exactly the box a click would take, snapped
or not, at every zoom; the rubber band replaces it during a drag.
**Why.** Invisible snapping is indistinguishable from a broken gesture. The drawn lines are a
subset of the snapping boundaries, not all of them, so a released edge can land between two drawn
lines; deriving the tile from the viewport would make the same drag select a different range at a
different zoom. The hover outline closes the gap instead: the tile a click takes is always shown.

### C4 · The grid re-lattices without resizing
**Do.** Move the grid slider back and forth.
**Expect.** Cards keep their size and position; only the lattice inside them changes. The graph
does not reflow.
**Why.** Card size is a property of the tensor's shape and the graph's scale, never of the tile.
A reflow on a reading-aid change would move the thing being read.

### C5 · An axis of one length is gridded alike on every card
**Do.** Load **Multi-head attention**, press **8 folded** to show every card, and under **arrange** right-click Qp and Qh to compare their `grid` lines, then
click once on each card's `seq` rows. Change a size parameter that only some tensors use (`D`),
then compare the `grid` lines of tensors without `D` before and after. Set the grid to
`16×16` and click on both cards again.
**Expect.** `seq = 128` takes the same tile on every card that draws it, so the two clicks select
the same rows; Qh's tile is rectangular, `grid 8×2`, because its other axis is 32 long. The setup
strip reads `auto` with the least and greatest tile it settled on, and each card's right-click
menu states its own. Tensors without `D` keep their tiles when `D` changes. At `16×16` every
axis of 32 or more takes 16; a shorter one takes at most half its length.
**Why.** The tile is a property of an axis's length and the setting, nothing else. A square tile
from each tensor's smaller axis gave `seq` 8 on one card and 2 on the next, and a fit-to-pixels
rule tied every tile to the largest tensor, so an edit anywhere re-gridded everything. The strip
states the tile as `16×16` because that is how a tiling is chosen, and because a bare count of
elements reads as the tile's total; it used to state tiles per axis, which hid
the size and read `≈20` where every power-of-two axis had 16.

### C5a · A tile chosen for an axis holds on every card that draws it
**Do.** Load **Plain GEMM**, open **axes** beside the grid slider and type 24 for `M`. Click A and C.
Move the slider. Under **arrange**, right-click C, choose **set this card's grid…** and enter 32 for `M`; then reset it.
Load **Multi-head attention** and open **axes**.
**Expect.** A and C are both cut every 24 rows, with a last tile of 16 and every line where a tile
ends; `N`, also 256 long, keeps the slider's tile. The button reads `axes · 1` and the slider moves
`K` and `N` alone. C's own grid changes C and nothing else, and resetting it returns C to 24. Each
row says `slider` until an extent is typed, and × returns it. In the attention graph `H*D` is one
row whatever an axis is called. Changing `M`'s size keeps its tile; loading another graph drops it.
**Why.** Tiling a dimension cuts it in the same places wherever it appears, and seeing that carry
through the graph is what the grid is for. The list belongs to the canvas: a field shown for one
tensor that changed the others would hide its reach, so the axis table and the card menu stay local.

### C5d · A tile extent steps through powers of two and divisors, within its axis
**Do.** Build `S = 77`, `X = Tensor(S, S)`, `Y = relu(X)` and open **axes**. With `S` at 4, press
↑ twice, ▴ once and ▾ once, then End and Home. Type 5 and press ↑; type 78. Repeat in the Plan tile
fields, the **tile tensor** form, the inspector's axis table and **set this card's grid…**.
**Expect.** `S` takes 7, 8, 11, 8, then 77 with ▴ disabled, then 1 with ▾ disabled. 5 is accepted,
and ↑ from it gives 7. 78 is marked and not applied. Every field shows `of 77` beside it, except the
axis table, whose extent column already says so. A step applies at once, as Enter does, and a step on
a row that follows the slider keeps the tile as that size's own. In Plan, a stop that would give an
unsafe task count is skipped. The dialog's steps change its fields, and apply commits them.
**Why.** Typing alone hid the limit until it was passed and made trying 4, 8 and 16 three edits.
The stops are the powers of two below the axis, which kernels tile by, its divisors, which leave no
short last tile, and the whole axis: powers of two alone would put 12 heads out of reach in whole
tiles, and a slider per row would repeat the grid slider's look with another meaning. Typing still
reaches any extent, because a tile is a quantity (L14). ↑/↓/Home/End are the spin button's keys;
← and → stay with the caret.

### C5b · Shapes are read as names or sizes from the canvas bar
**Do.** Press **sizes**, then **names**, at the end of the bar holding Dependencies and Plan. Repeat at
1280 and 760 wide, and during a replay.
**Expect.** Every card's shape changes, `[M × K]` to `[256 × 512]`, and nothing else does. Both options
are visible and the one in force is marked. The control keeps the top right corner; on a narrow
canvas the hint drops below. It is absent where the two readings are the same.
**Why.** The reading is about shapes, not the grid it used to sit beside, and a single button that
named the current state did not say what pressing it would do.

### C5c · Grid controls stay usable on narrow canvases and empty axes
**Do.** At 760×800 open **axes**. In a graph with sixteen named sizes,
scroll the axes list to each end. In Dependencies open the card grid of a slice `E = X[0:0, :]`.
**Expect.** The panel fits inside the canvas. The wheel scrolls the list and leaves graph zoom
alone even at the ends, and Ctrl+wheel or a pinch over the panel does not zoom the page (E6). The empty axis is disabled at one and marked empty. Focus starts on
the first editable field and applying a change preserves the empty axis.
**Why.** A clipped label or a wheel event taken by the canvas makes the grid hard to edit.
An empty axis has no cells and must not block valid edits on the other axes.

---

## D. Selection, ranges and the keyboard

### D1 · A typed range is authoritative
**Do.** With snap **on**, type a range that is off the lattice into the inspector's range fields.
**Expect.** It is accepted exactly as typed. Nothing rounds it. Toggling snap or changing the grid
afterwards does not rewrite it.
**Why.** Snap governs future gestures, not stored state. Silently editing a number the user typed
is the fastest way to lose their trust in every other number on screen.

### D1a · Every typed field edits the same way
**Do.** In a tile's range field, a tensor's tile extent in the Axes table, and a plan's tile
extents: type a new value and press Escape; type one and press Enter; type nonsense and press
Enter; then, with the caret in a field, press `Alt + 1`. Click into a tile's range field.
**Expect.** Escape restores the value and leaves the field, applying nothing. Enter applies. An
unparsable draft is marked invalid and kept for correction. `Alt + 1` collapses the left panel
with the caret still in the field. Clicking a range field does not pin its row.
**Why.** Three fields that each handled keys their own way swallowed the panel shortcuts and
could never be left with Escape. One field component makes the three behave as one.

### D2 · The first nudge aligns, the rest step
**Do.** Create an off-lattice box with snap off, turn snap on, then press an arrow key repeatedly.
**Expect.** The first press moves the leading edge onto the next boundary *in that direction*
without changing the box's width. Later presses move a whole tile. `Shift` + arrow uses the larger
stride. Works in all four directions.
**Why.** A box drawn under an older lattice has to be recoverable with the keyboard without being
resized to do it.

### D3 · Carry follows the stride-one axis and never shrinks a tile
**Do.** On a 2D tensor, place a one-element tile at the last column and move right. On an unfolded
`[2, 3, 4]` tensor, place it at `[0, 2, 3]`, move right, then left. Repeat with snapping, a wider
tile, a remapped plane, and Shift. Try the same movement in the Plan view.
**Expect.** The stride-one direction advances through row-major valid placements: the next row
after its last column, and the next panel only after the plane's last row and column. The 3D
example goes to `[1, 0, 0]`; left borrows back to `[0, 2, 3]`. A remapped plane carries along the
arrow drawing the actual stride-one axis, which may be up/down. Other axes clamp at their own
boundaries. Drawn tiles retain their extents, including at short tails. The arrows move one tile
at a time: no group moves as a whole. The first/last tensor placements stop without adding no-op undo entries. Plan
steps use the family grid, whose tail tasks may be shorter as declared by the plan.
**Why.** Carry is tensor-stride arithmetic rather than a jump between visually adjacent panels;
moving a drawn range must preserve the question it asks.

### D3a · A carried tile remains visible and undo reveals its original slice
**Do.** In slice mode, move the last tile of a plane forward into the next slice, then undo. Repeat
with an inspected Plan task. In unfold mode, pin a tile and carry it between panels.
**Expect.** The slice controls follow the carried tile/task and undo reveals the restored one.
An unfolded carry retains the tile's pin and focus without changing its view settings. Parts on
other tensors and disabled peer parts retain their identities and enablement. Held arrows remain
one undo step; Shift advances eight placements after any initial off-grid alignment.
**Why.** A correct movement hidden on another slice would look like a missing tile or failed undo.

### D4 · Held arrows are one undo step
**Do.** Hold an arrow key so the selection auto-repeats a long way, then press `Ctrl/Cmd + Z` once.
**Expect.** One undo returns to where the movement started, not one repeat back.
**Why.** History is capped at 40 entries; letting auto-repeat fill it would evict the real steps.

### D5 · Modifiers are exact
**Do.** Press `Ctrl/Cmd + Shift + Z`. Press `Ctrl + F`. Press `Alt + F`.
**Expect.** None of them do anything. Redo is not implemented, so the shift chord must not fall
through to undo; the browser's own find must not be stolen by the fit binding.
**Why.** A plain letter binding that ignores modifiers hijacks established chords. The manifest
declares which modifiers each binding wants and matching is exact.

### D6 · Typing is never a shortcut
**Do.** Click into the DSL source and type text containing `u`, `d`, `f`, `h`, `[`, `]`.
**Expect.** The characters are inserted; no view toggles. `Alt + 1` / `Alt + 2` still work from
inside the field, and `Ctrl/Cmd + Enter` runs the draft.
**Why.** Panel toggles do not modify field contents, so they stay global. Everything else defers
to the field.

### D7 · Escape has one order of precedence, and one press ends one thing
**Do.** Open the shortcut sheet and press `Esc`. Then start a drag and press `Esc` mid-gesture.
Under **arrange**, select an operation, Ctrl/Cmd-click a second one, drag a node and press `Esc`
mid-drag, then three times more. Press `Esc` with a tile pinned. In the Plan view, press `Esc` with
a task inspected. Press `Esc` in a source field with an operation selected.
**Expect.** In order: the dialog, menu or field closes; the gesture in progress cancels, leaving the
prior state intact; the reuse lens or a resize ends; the marks clear; **arrange** returns to
**tiles**; the inspected task is released while every tiling stays; the tile or operation is let go.
Each press does only the first that applies: cancelling a drag or leaving **arrange** keeps the
selected operation. A tile or task goes together with the operation it lit. Escape never clears the
whole selection and never clears a tiling.
**Why.** Clearing tiles is the inspector's explicit "clear all", and clearing a tiling is the plan
list's. Cancel must not be a destructive action wearing a cancel label. The selection used to go with
whatever else a press ended, because a second listener let go of it: cancelling a drag also lost the
operation being placed.

### D8 · Hiding removes paint and nothing else
**Do.** Focus a tile and press `h`. Draw another tile on the same tensor, undo that, and remove a
tile listed above the hidden one.
**Expect.** Its cones disappear from every card and its contribution leaves the merged numbers.
Its own faint selection rectangle stays, so it can be brought back. The tile stays hidden through
every edit that leaves it alone, whatever number it takes; cutting into it, replacing it or clearing
the tiles ends that.
**Why.** A probe you cannot see is a probe you cannot move back. A tile that comes back because
another was drawn changes the merged numbers without anyone asking for it.

### D8a · The keys go where the reader is working
**Do.** Drag the grid slider, then draw a tile and press an arrow. Click into the source
editor, draw a tile, and press an arrow and `d`. Pick an example with the mouse and press ↓. Then
Tab to the grid slider and press an arrow; then press on a card and press an arrow again.
**Expect.** After the slider, the editor or the picker, a press on a card returns the keys to the
workspace: the arrow moves the tile, `d` toggles **What it feeds**, ↓ does not reopen the picker,
and nothing is typed into the source. A slider reached with Tab shows its focus ring and takes the
arrows until the next press elsewhere. Collapsing a panel with the mouse leaves nothing focused,
and `Alt + 1` while typing in the right panel leaves the caret in its field.
**Why.** Whatever holds focus decides what a key does. A slider or button kept by the pointer held
the arrows with no sign of it, and a press on the canvas - which cancels the browser's default to
keep text from being selected - left the source editor holding the letters.

### D8b · The arrows move the tile just placed, until a press elsewhere
**Do.** Draw a tile on C, then a second on C, and press an arrow. Click the canvas background and
press an arrow. Click the first tile's row in the list and press an arrow, then press on another
card, an operation, and the source panel in turn, pressing an arrow after each. Draw a tile exactly
over an existing one. Load an example and press an arrow.
**Expect.** After the second draw only the second tile moves; the first stays where it was. It is
outlined heavier than the other tiles on its card while it is the one the arrows move. After the
background click the arrows move nothing, and Delete and `h` do nothing, while the readout still
analyses both tiles together. Clicking a row makes that tile the one the arrows move, and a press on
another card, an operation or the source panel lets it go; presses on its own card and in the
inspector do not. Panning the canvas keeps it. Drawing over an existing tile adds nothing and
selects that tile. A right-click keeps it. Under **arrange** the keys act on no tile. An example's starter tile moves with the arrows as soon as it loads. Escape lets
the tile go as it lets go of a pin.
**Why.** The arrows act on what the reader last pointed at. Moving every tile on a tensor after one
was drawn moved tiles the reader had finished placing. The keyboard's tile is not the pin: pinning
narrows the analysis to one tile, and drawing a second tile is usually done to compare the two.

### D8c · Alt+← and Alt+→ never navigate the browser away
**Do.** Load **Plain GEMM** and press Alt+← and Alt+→ on the workspace, with a tile and with none.
Open the Plan view with no followed producer and press Alt+←.
**Expect.** Nothing changes and the browser stays on the page. In the Plan view with a followed
producer, Alt+← steps back along the trail (L12).
**Why.** Alt+← and Alt+→ are Back and Forward in some browsers, and leaving the page loses the
workspace. They used to grow and shrink the keyboard tile with a Growth readout; that lens was
removed because editing the range or redrawing the tile reaches the same comparison without a
separate mode, control set and shortcut.

### D9 · The analysed group follows deliberate acts, never the pointer
**Do.** With tiles on two tensors, pin one on the first. Draw a tile on the second. Then click the
first tensor's group header, and move the pointer back down across the second group's rows.
**Expect.** Drawing moves the whole readout to the tensor drawn on and releases the pin. Clicking a
group header moves it back and keeps it there while the pointer crosses other groups' rows: those
rows still light up and their tile still emphasises on the canvas, but the header stays marked
*analysed below* and no number under it changes. Escape returns to that group, not to an earlier one.
**Why.** A hover is a preview, and a preview that changes what the panel is *about* makes the
pointer an editor. The group header sits inside the hovered list, so hover-scoping also made it
unreachable - the pointer had to cross other rows to get there, and each crossing undid the click.
A pin is itself a group choice, so a draw must release it or the panel keeps describing the tile
the reader just left.

---

## E. The graph surface

### E1 · A connector crossing a card stays whole
**Do.** Drag a card over a connector that belongs to a *different* pair of nodes, and release.
**Expect.** For an active query, the connector remains continuously visible across the card - it
reads as a crossing, not a broken link. This holds *during* the drag as well as after it.
**Why.** A connector that vanishes under a plate reads as a graph that changed. The moving card is
lifted only above its peers, never above the active connector layer.

The one exception is a card's name and shape, which stand in front of connectors on a small plate in the
canvas colour, except on a card being dragged. Top to bottom, every connector into a card passes through its header, and it would otherwise
strike out the text.

### E1a · A connector ends on the grid, not on the card's box
**Do.** Load **Layernorm + residual**, expand the layernorm node into its definition, and look at
its mean and variance vectors; then load **Reshape trap** and look at `F [16]`. Move a vector card around its operations with
Ctrl/Cmd-drag, above, beside and below.
**Expect.** Every connector touches the grid it belongs to: the side of a tall vector at its middle,
the end of a wide one, the top or bottom when it arrives from above or below. None stops in the
empty space beside a narrow grid under a wide header label, or above a short grid at the height of
its header.
**Why.** A card's box is as wide as its header label and as tall as its header rows, so a connector
anchored on the box ended short of a narrow or short grid, and moving the card changed whether it
happened to reach. The grid is the tensor; the label above it is not.

### E2 · Dim context stays out of the way
**Do.** With a selection active, look at connectors that are not part of the answer.
**Expect.** They pass *behind* the cards. They do not draw faint strokes across a card canvas the
user is reading.
**Why.** The layer split is by meaning: only connectors in the current answer earn the right to
cross the data. Dim means "not part of this answer", not "faint mark over your data".

### E3 · One tool edits tiles, the other arranges the graph
**Do.** With **tiles** on, drag across a card's header and across its canvas, right-click it, and
press an operation. Return to **tiles** and press one with Ctrl/Cmd, with Shift, and with the right
button. Under **tiles** again, hold Ctrl (Cmd on macOS) and drag a card by its canvas and an operation by its label.
Then choose **arrange** beside the view switch, click a card, hover a card and an operation, drag a
card by its canvas, header and name, and right-click it. Press `Esc` mid-drag, then again. Press Alt
during a drawing drag, and Ctrl between pressing and releasing an operation. Draw a tile, choose **arrange**, press an arrow, Delete and
`h` with the focus on the canvas and on an operation, and click a row of **Operations**. Select an
operation, right-click a card and press `Esc`. Alt-click a tensor with no tile.
**Expect.** The switch shows which tool is on, and the line beside it says what a press does. A
graph opens in **tiles**; a tool chosen before is remembered. Under **tiles** nothing moves: the
canvas draws a tile, and a right-click on a card opens no menu. Operations and groups belong to
**arrange**: a press that selects or marks one on the canvas, or opens its menu, switches there, and
the line and the switch say so. The highlight of the operation that made a drawn tile is the tile's
and stays under **tiles**. A Ctrl/Cmd-drag borrows the tool and does not switch. The layout group reads `⌘-drag moves` on macOS
and iOS and `Ctrl-drag moves` elsewhere, except in a graph with something to fold, where the fold
button has its place and the tooltip of **arrange** says it. While Ctrl/Cmd is held the cursor over
every node is a grab hand, and the drags move the nodes without drawing a tile. Under **arrange** no
press draws, cuts or moves a tile. The node under the pointer takes a grey border - a card's grid
outline, an operation's box - which stays grey while it moves and replaces the accent of a selected
node rather than ringing it a second time. A press anywhere on a card or operation moves it, the
canvas shows no hover preview, and a right-click opens the card's menu. A
card whose menu or size dialog is open takes the same grey border, at full opacity even when dimmed,
and loses it when the menu closes. Tab reaches cards only under **arrange**, and the arrows move the
focused node. The first `Esc` cancels the drag and keeps the tool; the second returns to **tiles**. A
key pressed or released during a gesture changes nothing: the drag still draws, the operation is
selected and not marked, and an arrow, Enter or Space pressed while a node is dragged is ignored, so one undo takes the
drag back. After a cancelled drag, a click raised by assistive technology acts as any other. Under **arrange** the keys move, remove and hide no tile, no tile is
outlined as the one they act on, and an **Operations** row selects and frames its operation, as a
press on its node selects it, without placing a tile. A right-click keeps the selected operation and
the keyboard's tile, and closing the menu leaves both. Cutting where there is no tile draws nothing
and adds no undo step. With nothing drawn, the inspector says to switch to **tiles**.
**Why.** Every press on a tensor under **tiles** edits the analysis, so arranging a graph with it
left stray tiles behind. Two tools are enough: a separate tool for selecting would be **arrange**
without its drag. **tiles** is where the canvas rests because reading what a tile needs is what the
app is for. A node selected under **tiles** left the reader placing nodes with a tool that draws on
the next press, and a card's menu there offered its layout in the middle of drawing; picking a node
is arranging, so it says so. The cost is one more press to set up a card. A tool that kept tiles from the pointer but not from the keyboard or the list let
arranging replace the analysis the reader was arranging the graph to show. Opening a menu is not a
choice, so it must not undo one. A small grip is a target that vanishes at low zoom, and a header drag competes with the
clicks the header owns. Borrowing is the common way to move one node, so it is written on the canvas
in the key that works there: Ctrl+click on macOS is a right-click.

### E3b · Nothing moves in the Plan view
**Do.** Choose **arrange**, then open the Plan view. Press and drag a card and an operation, with and
without Ctrl/Cmd held, Tab toward a card, press the arrows, press **tiles**, and hover **arrange**, **tidy** and **reset**. Then
return to Dependencies.
**Expect.** In the Plan view **tiles** reads pressed, and **arrange**, **tidy** and **reset** are disabled, each
with a tooltip saying the Plan view keeps the arrangement, and the modifier hint is not shown. No press, modifier or arrow moves a node,
holding Ctrl/Cmd shows no grab cursor, a card takes no Tab stop, and `Esc` releases the inspected
task. An operation can still be selected and a right-click still opens a card's or a group's menu,
since there is no **arrange** to go to, and neither changes the remembered tool. Back under Dependencies, **arrange** is pressed again and nodes move as before.
**Why.** The Plan view is where tiles are drawn and tasks inspected on the arrangement as it
stands; a press there divides a tensor or picks a task. The tool preference is the reader's, so
the view suspends it rather than switching it off.

### E3a · Only the primary button starts a gesture
**Do.** Right-click, then middle-click, on a card's canvas, on its header, and on the graph
background.
**Expect.** No tile is drawn, no card moves, and the view does not pan. A right-click on a card
opens its view menu under **arrange** and nothing under **tiles**; on the background the browser's own menu appears.
**Why.** A secondary press belongs to the context menu. A canvas that drew a tile on the way to it
turned every right-click into an edit.

### E4 · Collision is hard and legible
**Do.** Push a card into another card, and into an operation node. Then swap a card's rows and
columns (or slice or unfold it) so it grows next to a neighbour, and Ctrl/Cmd-drag both cards.
**Expect.** It stops without overlapping. The blocked state is visibly marked, and the node's
tooltip names what is blocking. A card whose footprint changes stays where it was drawn, and one
that grew moves to the nearest place clear of its neighbours, and of the frame of a group it is not in, rather than
laid over them. A group whose cards grew gives way as one, and the operations around it stay. Should two nodes ever
overlap, either can still be dragged away from the other; only a new overlap is refused.
**Why.** A silent refusal to move is indistinguishable from a broken drag, and a pair of nodes
frozen together by their own overlap is that refusal with no way out. Nodes that jump on a size edit
lose the reader's place, and one card in a frame's way used to send the whole group elsewhere.

### E5 · The world is unbounded, fit finds everything
**Do.** Drag a card far above and left of the graph's origin, then press `f`. Repeat on a graph
much wider than it is tall, and on one much taller than wide.
**Expect.** The fitted view includes it. Nothing is clipped or lost off-origin. The scene sits in
the middle of the viewport on both axes: whichever axis limited the scale keeps its 20px margin,
and the slack on the other is split evenly instead of collecting below and to the right. Room that a
move, a fold or an unfold leaves empty at the edge of the graph is not part of the view.
**Why.** There is no wall; scene bounds include negative positions. A clamp and a fit that
disagree lose cards permanently. Centring only ever grows a margin, so the reason the 20px exists -
keeping overview labels inside the viewport - still holds.

### E6 · Zoom stops where reading stops
**Do.** Zoom out repeatedly, then in repeatedly. Press `f` on a very wide graph, zoom in past the
point where cards become readable, then zoom all the way back out. Repeat with Ctrl held, or with a
trackpad pinch.
**Expect.** Zooming out stops before tensor cards become unreadable; zooming in stops at the
supersampling cap. Fit can go below the legibility floor to include the whole scene; zooming in
from there is gradual, without jumping to the manual floor, and zooming back out returns to the
fitted scale rather than stopping at the floor. The zoom-out button stops having an effect only
where zooming out is genuinely finished. Ctrl+wheel and a pinch zoom the graph alone: the browser's
page zoom does not change.
**Why.** Bounds come from tensor legibility at the low end and canvas backing scale at the high
end. Operators do not vote - cards are what gets inspected. The low clamp is a property of the
scene, not of the gesture: keyed to the current scale, zooming in past the floor raises the floor
and strands the overview behind `f`, which is not discoverable from a button that does nothing. A
page that zooms with the graph also scales the panels, which the gesture did not ask for.

### E6a · The zoom floor names itself
**Do.** Press `f` on a wide graph and read the zoom percentage. Zoom in one step, then back out.
**Expect.** At the fitted scale the readout says `fit`, not a percentage. One step in it shows a
number again; back out it returns to `fit`. The exact percentage stays available in the tooltip.
**Why.** `12%` at the floor is a number with no reference - twelve percent of what, and why will it
not go lower. Naming the scale the gesture is resting against makes both ends of the range
self-explanatory.

### E7 · Focus moves the viewport once, and shows the move
**Do.** Click a tensor reference in **What it needs** or **What it feeds**. Use Enter to open the initially closed
**Operations** list below the editor, then click a row. Close the list and open the sample
picker at 1440×900. The source panel still gives the menu its full height so every sample fits.
At 1280×420 only the menu should scroll. Collapse a panel afterwards. Pan away and click the same row again. Start a
drag or a wheel while the view is still moving.
**Expect.** A tensor reference centres that tensor; an operation row centres the **operator**, not
the tensor it writes, while its starter tile still lands on the first output (under **arrange** it
places none, E3). The graph slides
there in one continuous movement - no second jump, no page scroll, no drift from the scaled canvas.
Collapsing a panel afterwards keeps the view where focus put it. Clicking the same row again
centres it again. A wheel, drag or zoom during the slide takes over immediately rather than
fighting it. With reduced motion set at the OS level the view arrives at once.
**Why.** The viewport belongs to the graph view alone; a card scrolling itself into view fights it.
A view that changes without showing the movement leaves the reader to work out what moved and which
way. The row names an operation, so that is what the viewport goes to - the tensor is where the
cone has to begin, which is a different question. Centring is a deliberate position like a pan, so
a later resize must not treat the view as still fitted.

### E8 · Hover is cheap and stable
**Do.** Sweep the pointer quickly across several tensor canvases. Then jiggle within one cell.
**Expect.** Readouts and previews follow smoothly. Unrelated cards do not flicker or redraw.
Repeated frames inside one logical cell do not re-render. Toggle needs, feeds, both and figures-only: hover paint follows the same direction filter, with solid needs and ruled feeds.
**Why.** Previews are selected per tensor and the paint effect declares its real dependencies. A
hover that redraws the graph makes the graph feel broken.

### E9 · Operand order is on the edge, not inferred from position
**Do.** Load **Plain GEMM** and **Shared operand (A @ A)**. Look at the links entering each
operation with more than one input.
**Expect.** Each carries `arg0`, `arg1`, … near the operation end. In `matmul(A, A)` the one tensor
has two labelled links, not one. Zooming out, the labels shrink with the links rather than holding
their screen size, and disappear once they are too small to read; zooming back in restores them.
**Why.** `matmul(A, B)` and `matmul(B, A)` are different computations, and layout gives no reliable
cue which operand is which. Where a tensor fills two slots the distinction is invisible without it -
and that is exactly the graph where the two answers differ.

An operand written as a number has no link, so the operation's own label shows it in its position:
`subtract(1, ·)` and `subtract(·, 1)`. A long number is cut to four digits and an ellipsis; the tooltip has
all of it. Zoomed out, where labels are enlarged and `arg0` disappears, the label is the name alone. The number keeps its position in the count: in `add(X, 0.5, Y)` the links are `arg0` and `arg2`,
on the canvas and in the plan panel.

### E10 · An entangled card lights without joining the path
**Do.** Select a tile, press `e`, and watch a card that is entangled with it but not in either cone.
**Expect.** The card returns to full opacity so its stipple is legible. Its connectors stay dim, and
no operation node heats.
**Why.** Dimming is "not part of the answer", and an unreadable card cannot carry a third answer.
But entanglement is not a graph path: heating the edges would claim a route through the graph that
the relation does not describe.

### E11 · A long graph uses the height of the canvas
**Do.** Fit **SwiGLU feed-forward**, then **Plain GEMM**. In the first, under **arrange**, right-click a card and change the axes it
draws, move a card, and open the share link in a new window. Resize the window and collapse the panels.
**Expect.** SwiGLU runs top to bottom, at 46% instead of 30% at 1440x900, with connectors leaving the bottom of
one grid and entering the next from above. Plain GEMM stays left to right. Nothing but a new build turns a
graph: not a card's axes, a size edit, the window or a panel. The link opens with every card where it was, and a link
made before this rule opens left to right.
**Why.** With both panels open the canvas is taller than wide, and a layer laid out as one row was too small to
read. A direction that followed the window would move every card while the reader resizes it.

### E11a · Operation groups organize the sidebar

**Do.** Open **Operations** on Multi-head attention. Click the `Qp` row, then
Ctrl/Cmd-click `Q4` and `Qh`, and right-click one of them. Press Escape to close the menu and again to clear the selection. Repeat the
selection with Tab and Ctrl/Cmd+Enter, open the menu with Shift+F10, and choose **Group**.
Type a name, then fold and unfold it with its arrow and with **Fold on canvas** / **Unfold on canvas** in its menu, click its name, rename and ungroup it. Also try `Qp` with `Scores`,
`Kp` with `Qp`, a Shift-click from `Qp` to `Qh`, Ctrl/Cmd-click on a group's name, and right-click
an unmarked row and an unmarked canvas node. Undo the
edits, and reopen a saved workspace with a folded group.

**Expect.** Ctrl/Cmd-click toggles individual rows and Shift-click (Shift+Enter) marks the
operations on a path between the last clicked one and this one, neither moving the active
tile: from `Qp` to `Qh` that is `Qp`, `Q4` and `Qh`, not the `K` and `V` rows the list shows
between them, because the list interleaves independent branches. Ctrl/Cmd-click on a group's
name toggles its members, and Shift-click on it marks the operations between the anchor and
them; the header shows when all its members are marked, as a row does, and when only some
are. The marks are the ones the canvas shows (`operationMarks`). Escape clears the marks
before it clears the probe, and marks made elsewhere scroll their row, or their folded
group's header, into view in the panel without opening the section or the group. As in file
managers and layer panels, the first Ctrl/Cmd-click after a plain click also marks the
plain-clicked row, so clicking `Qp` and Ctrl-clicking `Q4` and `Qh` marks all three; a plain
click alone marks nothing. Right-click on a row or node that is not marked opens its menu without
marking it, with **Group** disabled; pointing at the entry, or walking to it with the arrows, says
why in a popup beside the menu, and no line of the menu does. The marks stay as they were. One operation cannot form a
group, and a mark on it would show a selection that nothing can act on. **Group** requires
two or more ungrouped operations connected through tensors among themselves, with no other
operation between them; otherwise it is disabled and its popup says why, naming the operations
in between (`Q4, Qh` for `Qp` with `Scores`) or calling the selection independent (`Kp` with
`Qp`). Operations the canvas draws as one node, a fold such as `einsum +2`, are refused too,
whole or in part, because the group's frame would hold that single node; the popup says to
unfold the layout first. The rule reads the folds the canvas draws, so the list and the canvas
answer alike. The new group appears as one block where its first operation was listed, named
"Group N" with the name ready to edit. **Ungroup** and **Rename group** are available on a
group header or a selection within one group. Escape closes the menu or the name field and
returns focus to its trigger. Children are indented and retain the operation-row probe from E7.
The header's arrow and the menu's **Fold on canvas** / **Unfold on canvas** fold and unfold the
group, and its name selects the group. Creating a group and folding it stay two steps. A header is highlighted while its group is
selected or holds the selected operation. Choosing an operation or a group on the canvas, or
by a tile, scrolls its row, or the header of the folded group holding it, into view in the
panel without scrolling the page, and unfolds nothing. Undo reverts creating, renaming,
ungrouping, unfolding and folding, and preserves the active probe and plan. Saving and reopening restores names, members and disclosure. Substituting `softmax`
with its primitive subgraph, or editing the source, keeps every group that still fits and
names any it removed; loading another example starts without groups. With fewer than two
operations no grouping is offered.

**Why.** The reason for a refusal is an answer to trying the entry. As a line of the menu it was
read on every right-click of a node, by readers who were not grouping. Every disabled entry of every
menu answers in the same way. Readers can find a named stage in a long listing and unfold it to inspect the
individual operations. Seeding the selection from the plain-clicked row matches what readers expect from other
list selections; marking on every plain click would leave a mark behind each probe. The rule
follows the graph rather than list position because the
topological order interleaves independent branches, so a stage such as one projection is
rarely a run of consecutive rows. Disclosure also arranges the canvas (E11b), so it is undone
like folding. A group the reader folded stays folded while they explore, so revealing
scrolls to it instead of opening it.

### E11b · A folded group is one node on the canvas, and a black box

**Do.** On Multi-head attention, group `Qp`, `Q4` and `Qh` (E11a) and fold it. Click its node,
then press Escape. Tile `Out`, switch the direction between backward, forward and both, and hover
the node. Open the Plan view, tile `Out` and inspect a task that reads `Qh`. Double-click the
node, then choose **Unfold on canvas** in its right-click menu and undo, then group `Q4`, `Qh` and `Scores` instead while the graph is folded (E12).

**Expect.** The group is drawn as one node with its name and "3 ops"; `Qp` and `Q4`, made and read
only inside it, have no cards, while `X`, `Wq` and `Qh` are drawn with one link each to or from the
node. Clicking the node selects the group, highlights its header and selects no operation; Escape
clears it. With a tile on `Out` the node stays folded: it is lit like a card in the cone, its
second line counts the hidden tensors in use beside its operations, and its tooltip names each with its role, backward and
forward apart, entangled regions, and in the Plan view the task's reads, computes and writes; the
plan's tilings of hidden tensors are listed apart and not counted, since a tiling is configured
rather than reached by the question asked. A hidden over-approximated region gives the node `≈` and a dashed border, in
the Plan view too. While the selected operation is a member, the node says it contains it,
distinct from the group being selected. The node takes its states as an operation node does, on the
border: thin accent when pointed at or holding the selected operation, thick accent when selected,
grey while moved, warning when blocked, and never a fill; only the stacked outline behind it differs,
and it looks the same in every state. An unfolded group's frame and label take the same states on
their borders. Neither the node nor the label draws an arrow or any other control: **Fold on
canvas** and **Unfold on canvas** in the menu fold and unfold the group on the canvas and in the list,
and undo reverts it; double-clicking does nothing. Folding and unfolding change only
the group: every other card keeps its centre, the node takes the frame's centre and the frame
opens where the node was, pushing aside only the nodes in its way. What is folded sets the scale of the cards
(G1, H7), so cards can change size about their centres, and one that would cover a neighbour is moved clear, an unfolded
group with all it holds. This happens over about 250 ms (at once with
reduced motion), without the view moving; undo gives back the earlier positions exactly. Focus moves
to the node or the frame's label, and after **Ungroup** to the node that draws the group's first operation, a
fold that takes it in included. Zoomed out, the label keeps
`≈` first, then the active count, then the name, then "N ops", as a fold's name gives way to its
count; where nothing fits, the node's stacked outline still marks it as a group. With the group selected, `O` frames the node, or, once unfolded, all its members and
their tensors. Every figure, list and tile is the
same folded and unfolded. No fold crosses the group's edge: with the graph folded, the `Qp`
card is drawn and its operation stays outside the group's node.

Each outside tensor has one link to the node however many times its members read it.

**Why.** A reader who has organized a graph into stages explores tiles against that picture, so the
app never opens a folded group for them; a group opened by a tile would move every card. The
node says what it hides instead, so the picture is still never a lie. A group is a selection of its
own because the last of its operations is not what it stands for. It is a node to the reader, so one
set of rules draws and handles both kinds (`operationNodeProps`, `nodeStateClass`). The canvas had
arrows for folding, which repeated the menu, took part of the press area that selects and moves the
group, and were a 2-3 px target at the fitted zoom; the list keeps its arrow, the usual control of a row that opens. Disclosure moves only the group, and shows the
move, so the reader keeps their place in a picture they may have arranged by hand.


### E11c · Marks and moves on the canvas follow what is drawn

**Do.** On Multi-head attention, unfold the graph and group `Qp`, `Q4` and `Qh`. Ctrl/Cmd-drag `Qp`
far below its frame, then fast across another frame through the gap between its members. Ctrl/Cmd-drag
the frame's label, then drag it under **arrange**, pressing Shift during the drag and releasing the
mouse before Shift. Click and drag the frame's empty area.
Ctrl/Cmd-click `Qp` and `Q4` and Ctrl/Cmd-drag `Q4`, then the `Qp` tensor card; right-click that card
and the `Q4` card. Shift-drag from empty canvas over `Qp`, once
pressing Escape before the release. Fold the group, focus its node under **arrange** and press
an arrow. Fold the graph again, click the Q projection's fold node and Ctrl/Cmd-click `Scores`; then
click `Scores`, click empty canvas and Ctrl/Cmd-click the fold node. Click the fold node again and
Shift-click `Kp`, then `Vp`. Click `Qp`, press Escape and Shift-click `Scores`. Open an exported PyTorch attention, click
the Q projection's fold node, Shift-click the softmax and right-click the matmul between them. Open the
Plan view and inspect a task.
**Expect.** A member's move stops where its frame would grow over another node, and the stored
offset is the drawn displacement. A node stops at a frame however fast it is dragged. A Shift
pressed during a drag does not keep the drag from ending on release: one undo step, and nothing
is left moving. The label moves everything the frame holds as one undo step, and is held as any node:
the open hand closes at the press and opens on release. The frame's empty area is canvas under either
tool: a click there selects no group, a drag pans and a Shift-drag draws the rectangle. A
move continues from what is drawn, also where an offset carried from another arrangement had the
frame's members drawn back. A drag on a marked node, or on a tensor the
marks' preview shows, moves every marked node and those tensors, and nothing else; the marks stay.
The previewed tensor's menu offers what the marks do, headed by how many are marked, above its own
entries, headed by its name; a tensor outside the preview has only its own. A Shift-drag draws
a dashed rectangle and marks the operations of every node it touches (Ctrl/Cmd adds them); Escape
drops it and the marks are unchanged. The arrows move the folded group and keep the group
selected, not an operation. The fold node's plain click and a Ctrl/Cmd-click on `Scores` mark all
four operations, as two Ctrl/Cmd-clicks do; after the click away only the fold's three are marked. Both Shift-clicks range from the whole fold.
After Escape lets go of `Qp`, the Shift-click marks `Scores` alone. The range to the softmax marks the
matmul's node whole, with the transpose of K drawn inside it, and **Group** is offered. A range in the
Operations list marks only the rows between; a fold node it marks in part offers the marks' menu, with
the reason when they cannot form a group.
In the Plan view the Operations list dims and lights the same operations as the canvas.
**Why.** The picture is never a lie: an offset that the scene then draws elsewhere is a stored
position nobody can see, and a frame over an outside node says it holds it. A move checked against
nodes alone missed the frame, which grows with its members. A seed is what the reader clicked, so a
fold node seeds all of what it shows, and it lasts only while that click's probe does; a dismissed
probe that joins the next marks, or starts the next range, is a selection the reader cannot
see. A range follows paths, but the canvas has no way to show which operation of a node is missing, so
it takes nodes whole. A move's result must not depend on how often the pointer reports, and a gesture that began
must end. A frame can be most of what is on screen, and while its empty area was a handle too, a press
meant to pan or to let go of a selection took the group instead; one visible handle says what it moves. Two views of one answer
light the same operations. Everything drawn with the marks' trail answers a drag and a right-click
alike, so a tensor that looks part of the marks does not move alone or lack their actions; marking on the
canvas selects **arrange**, where its menu opens. It is still a
tensor, so its own entries stay in the same menu.

### E12 · A graph too long to read is drawn folded, and says so
**Do.** Load **Multi-head attention**, then **Reshape trap**. In the first, press `+2` on an operation, undo, and
press **8 folded** twice. Click `Qp` in the operation list, then remove its tile. Tile `Out` in the Plan view and
inspect a task.
**Expect.** Attention opens with 12 of its 20 cards. An operation that hides tensors says how many calls it holds
besides the one it names, wherever a label fits, and its tooltip lists them. A product and its bias are hidden or shown
together. `+2` shows that operation's tensors, the
button shows or hides all, and both are undoable. `Qp` is drawn while it has a tile, and the button counts what is hidden at the moment. Cards the reader moved keep their
offsets through folding and showing. In the Plan view every folded tensor
the task reads or computes is drawn; a folded group stays a black box (E11b). A fold that an operation group's boundary cuts, or that lies inside a folded group (E11b), is not counted by the button; it returns when the group is unfolded or removed. Every figure, list and tile is the same folded and unfolded. An operation
hiding a tensor whose region is over-approximated shows `≈` and, at every zoom, a dashed border. One that
could be substituted with its primitives offers that once its tensors are shown. Reshape trap, which fits, is drawn whole and offers **fold 1**.
**Why.** Views and biases are most of an attention layer's cards and little of what a reader asks about. Left out
silently they would make the picture false, so the operation that hides them carries the count and the bound.

---

## F. The inspector

### F1 · The two questions are symmetric and independently collapsible
**Do.** In Plain GEMM, confirm that both input slices fit above the axes at 760×800 and
1280×800. In attention, expand a longer group with Enter. Groups of up to three rows appear in full.
Longer groups show two rows initially, so opening a group always reveals at least two more.
Expanding a group leaves the total and paint unchanged.
Toggle **What it needs** and **What it feeds** from their headings, and with `u` / `d`.
**Expect.** Collapsing a question removes the same paint from the graph. Both can be collapsed at
once, leaving an explicitly labelled figures-only view - not an empty panel.
**Why.** The heading *is* the view control. Panel and canvas must never disagree about what is
being asked.

### F1a · The third question is independent of the other two
**Do.** With a selection, cycle `u`, `d` and `e` in every combination, including all three off.
**Expect.** `e` never changes what needs and feeds show, and they never change what it shows.
Combined-with paints in the figures-only view too.
**Why.** Needs and feeds are alternatives along one axis - directions of one cone - and share a
control for that reason. What a tile is *combined with* is a different question, and folding it into
the same control would make it an alternative to answers it is a peer of. A reader comparing what a
tile reads against what it is multiplied against needs both at once.

### F1b · One tensor in two slots gives two answers
**Do.** Load **Shared operand (A @ A)**, select a band on `A`, press `e`, and read the
combined-with rows.
**Expect.** Two rows, both naming `A`, with different regions - one for `A` as the left operand,
one as the right. They are not merged.
**Why.** As the left operand the band meets rows; as the right, columns. Reporting their union
would state something true of neither, and this is the graph the relation exists to explain.

### F1c · "Nothing" is an answer
**Do.** Build a graph with a `concat`, select a tile on one of its inputs, press `e`.
**Expect.** The section says so plainly - not an empty list, not a bound, not a spinner.
**Why.** A concat places its operands side by side and never combines them, so a kernel may write
the pieces independently. That is information the reader wants, and it is different from "we could
not work it out", which is what an approximate region says instead.

### F2 · Severity is readable at a glance
**Do.** Find a selection with notes of differing severity.
**Expect.** Severity reads as rule weight on the left of each note - heavier means harder
constraint - in muted, warning and error ink. It is legible without hovering; hover and screen
readers still get the word and the rank.
**Why.** A rank the model computes and the reader cannot see is not communicated. Weight is the
vocabulary this UI already uses.

### F3 · Accent means active, nowhere else
**Do.** Scan the whole interface for the accent colour (magenta in light, amber in dark).
**Expect.** It appears only on active controls, the button that carries out what was entered (**run**, a
dialog's **apply**), slider handles, focus rings and hot edges. No static text, badge or
note carries it.
**Why.** Accent is the one colour reserved for meaning. A static mark wearing it reads as
clickable - and it must stay outside the categorical data hues so a hot edge is never mistaken for
a cone.

### F3a · The third question is typeset as a peer
**Do.** Open the inspector with a selection. Compare the three section headings.
**Expect.** **Co-access Surface** is set at the same size, weight and ink as **What it
needs** and **What it feeds**, carries its own legend chip (a dot field), and sits beside them
rather than among Cost, Reuse and Notes.
**Why.** Type hierarchy is a claim about rank. The engine holds that entanglement is a third
answer, not a supporting detail of the other two; set one step down among the metrics, the panel
says the opposite, and the reader believes the type.

### F3b · A cost figure that is a bound says so
**Do.** Select a tile whose cone is approximate anywhere - **Reshape trap** or a strided
**Conv2d** - and read the Cost block.
**Expect.** Every *count* is prefixed `≤`; the heading carries `≈`, and a line names the reasons
and says which marker means what. With an exact cone there is no prefix on anything.
**Why.** The totals are measured over the cone's regions, so a widened region makes each an upper
bound. Every other surface refuses to present an over-approximation as truth; the totals were the
one place a bound was printed as a count. `≤` and not `≈`: a region is never a *subset* of the
truth, so the figure can only be overstated, and the relation is exactly "no more than".

### F3d · No figure assumes an execution the reader did not state
**Do.** Draw a tile on **Plain GEMM**, then on **Layernorm + residual**, and read the whole panel.
Switch to Plan.
**Expect.** The view switch reads Dependencies, Plan. No intensity, no fused or unfused row and no
sampled estimate appears under Dependencies; FLOPs and bytes there describe what the tiles need.
Intensity appears only in a plan's figures, for a tiling the reader declared.
**Why.** An earlier Cost model view showed a fused and an unfused intensity over the drawn tiles.
Its fused figure mixed two different savings - keeping intermediates on chip, and two drawn tiles
sharing an operand band - so two GEMM tiles in one row read higher than two far apart for a reason
nothing on screen named. It also kept every intermediate on chip whatever its size. A plan states
both choices: what is tiled is written, what is not is computed by the tasks that read it, and
each task reads its own demand.

### F3e · Tiles are grouped by tensor, and only one group is analysed
**Do.** In **Layernorm + residual**, draw a tile on one tensor, then one on a
different tensor. Read the tiles list, then everything under it. Hover a tile in the other group.
**Expect.** The list splits into one container per tensor, each headed by the tensor's name and
its tile count. Exactly one group is marked as analysed and carries the accent; the other's rows
are dimmed. The tile header, both cone sections, Cost, Shared graph-input demand, Operand reuse
and the notes all describe the analysed group alone - its tile count, its totals, its tensor name - and never a figure summed
across the two. Hovering a tile in the other group moves the analysis to that group.
**Do also.** Draw two tiles on C, then one on D. Select the C header: both C tiles are analysed.
Hover D and leave the list: analysis returns to merged C. Pin D, then select the C header:
the pin clears and merged C returns. Group headers remain selectable past the attribution cap.
Footprint bars must match the scoped counts and never include D's attribution while reading C.
The combined-with section also excludes other groups. With C selected and no local tile focus,
hidden-axis scrub controls target C, even if D was drawn last; the arrows move no tile until one
is drawn, hovered, or clicked in the list (D8b).
The header's element count is the union of enabled tiles, not the sum of their volumes; hiding
one updates it. Above the attribution cap it counts all group tiles, matching the merged analysis.
Range editors occur only in the tile rows, including when there is just one tile overall.
There is no ordinary hover/pin or group-selection instruction block under Tiles; cap warnings remain.
**Why.** This inspector chooses a single output tensor as its analysis scope. Cross-tensor union
does not inherently double-count work, but multi-output execution needs additional semantics.
Group selection is independent of tile focus and falls back when its tensor is no longer selected.
The canvas and the operations list stay selection-wide on purpose: those describe *the tiles*, each
cone drawn in its own hue, and no merged claim is made there. Only the panel aggregates, so only
the panel has to be grouped.

### F3f · The reuse lens draws a row's counts on its operand
**Do.** Load **Conv2d 3x3 stride 2 (stacked)** and, under Operand reuse, click the figures of the
`Y1` row. Hover the shaded part of Y1's card, then click the `X` row's figures and hover X. Switch
the theme. Press Escape. Then load **Experiment: tile size and reuse**, click `A`'s figures under
"Operand reuse in this task", and switch to Dependencies.
**Expect.** Y1's card loses its cone paint and shows a 5×5 violet patch: the middle element darkest
in light mode and lightest in dark mode, the cross lighter, the corners lightest in light mode. Its
tooltip reads `4 uses` at the middle, `2 uses` on the cross and `1 use` at a corner. The row's
figures are outlined, and a legend under it shows the ramp with `0 → 4 uses per element`. X shows
the stride-2 overlap as a lattice of stronger rows and columns, `0 → 32` in the legend; a
projected cell reads the count over every channel. Only one row is on at a time. Escape clears the
lens and the card's cones return. In the experiment, A's task band is one shade and the legend
reads `128 uses per element, wherever it is read`; switching view clears it. A tile drawn on the
shaded card keeps its outline and corner marks but no fill, and a replay started under a Plan lens
runs on every card but the shaded one. Shrinking the analysed tile until the shaded operand is used
once keeps its row, switch and legend (`1 use per element`) rather than folding it into the
single-use line. Closing **Operand reuse in this task** in Plan keeps that one row under the heading
while the lens is on, with its legend, and clicking its figures there clears the shading.
**Why.** A footprint says which elements a tile needs and the figures say how often, but two
footprints of one size can play different roles, and only drawing the count per element shows
which elements carry the reuse. The count is the row's, over the row's scope, so the picture and
the figures cannot disagree, and it replaces the cones on that card rather than adding to them: the
card already carries fills, rulings, stipples and hatches. Colour runs from zero, so 32 beside 64
looks half as strong. The shading is explained only by its row, so the row stays while the shading does.

### F3g · An edited tile says what the edit changed
**Do.** In **Plain GEMM**, draw a tile and set its range to `[64:128, 0:64]`, then to `[64:128, 0:128]`.
Press the right arrow, then undo until the tile is as you drew it. Edit it again, then draw a second
tile. In **Multi-head attention**, set a tile of `Out` to `[0, 17, 0:128]` and then to
`[0, 17:25, 0:128]`. In a graph with a `concat`, move a tile of the result off one operand.
**Expect.** Under the range the row reads `was [64:128, 0:64]`. At the end of each row's head line, A reads
`unchanged` and B `50% reused`, with the slices gained and lost and their bytes on hover. The cost figures
carry signed changes (`+4.19M` FLOPs), and A's reuse reads `128 uses per element, was 64`. Moved by an
arrow key, B reads the share that carries over (`0% reused` once it is clear of where it was) and the
totals read `±0`, not `unchanged`: the amount is equal and the elements are not. A partial share never
reads 0% or 100%, and a shrunk tile reads `100% reused`, which is not `unchanged`. A held arrow key is one edit, compared with where it started. Undo goes back to the
edit before, and a tile as it was drawn has no marks; drawing or removing one clears them. In attention
every graph input reads `unchanged`, and a folded list counts what it hides (`12 more tensors · 6
changed`). An operand that drops to a single use keeps its earlier count on the **Used once** line
(`A → C (was 8)`). Where the reuse section opens on one line, these marks are behind **show all**. A
tensor off the list is named under the rows: `no longer needed`, or `not needed now, over-approximated
before` where the earlier readout gave a superset, since what was needed of it is not known. With several tiles, pointing at the
edited one compares it alone and leaving compares the merged group; pointing at another shows no marks.
An over-approximated row reads `change not known`, and so does a figure that is a bound; the tooltip
says which readout was the bound, or what the figure was. Both GEMM slices still fit without scrolling
(F1): the marks add no line, and `was` adds one.
**Why.** The question an edit asks is what it changed, and a reader had to remember the earlier rows to
answer it. The row states the share reused rather than bytes gained and lost: a tile mostly moves at a
fixed size, so the byte delta read `+x −x` with the same x on every row it touched, while the share says
what carries over from one tile to the next, as a kernel stepping from tile to tile keeps it. Two bounds cannot show a change (A1). The baseline is what undoing that edit restores, so
there is no second state to set, store or explain. The change is in words and not in a new paint: the cards already
carry fills, rulings, stipples and hatches, and drawing a second tile over the first shows on them what
the two share. Colour here means a tile or an active control (F3), so a change is set in the text colour
and an unchanged row recedes.

---

### F4 · A budget mark is a word, and only where the figure proves it
**Do.** Load **Experiment: fusion and recomputation**, open Plan, set the budget's step to `4 KB`
and then to `99 KB`. Also enter `99999` in each budget field, press Enter, then Tab; focus and leave each again. Read the lines under each tiled tensor.
**Expect.** Beside "largest step" and "accumulator" a bordered word says `within` or `over`; with
no accumulator limit that figure has no word. The typed `99999` remains exactly 99999 bytes through Enter and blur, including after restoring a saved budget. On a graph whose step is only an upper bound
(**Reshape trap**, tiled past the reshape), a figure under the limit still says `within`, and one
over it has no word at all.
**Why.** The budget is a number the reader states and the mark is a comparison, not a model of a
kernel. A word reads without colour and survives a screenshot. An upper bound under the limit
proves the true figure is under it; an upper bound over the limit proves nothing, and saying
`over` there would present a bound as a fact (A1).

### F4a · Steps are declared where the tiling is, and named as the source named them
**Do.** In the same example, type `64` in the chunk field under **Y**, then `all`.
**Expect.** The line reads `chunk K [64] of 512`, then `8 steps per task`, with `K` the symbol the
source sized the axis with, not the operation's internal label. `all` (or the axis's extent)
returns it to one step and leaves nothing declared, so such a plan cannot be kept twice. A tensor produced by a softmax or an elementwise operation reads "one
step per task", with the reason on hover. Each change is one undo step.
The **accumulate in** select beside the chunks lists the dtypes of the result's kind of number in
the source's spelling; choosing `float16` halves the accumulator figure, and choosing the
default again leaves nothing declared. With two reduced axes an **order** field takes the axis
names, outermost first, and refuses anything but each axis once.
Where a task computes causal attention, its own or fused into it, `without the scores of causal attention`
follows the largest step, and **Steps** says it beside the task's own. Under the sweep's rows and under kept
plans one line says it for a graph that has the operation.
**Why.** A chunk is part of the plan, like a tile extent, so it is edited beside it and undone
with it. The loop label of a `matmul` is a name the reader never wrote. The order and the
accumulator dtype are declarations the store, links and the sweep already carried; a
declaration that cannot be made or seen in the panel would be state the picture hides.
Causal attention is one operation and its scores are no tensor, so no byte figure can have them. A step marked
`within` could be read as all that a kernel holds (A1).
Edits whose combined step count exceeds the safe integer range are refused to keep step
navigation valid. FLOP or accumulator byte counts outside that range display as `unknown`.

### F4f · A step over the budget comes with the chunk that fits
**Do.** In **Plain GEMM**, tile `C` at 64×64 in Plan with the default 99 KB budget. Read the line under
**largest step**, press **use**, then undo. Then set the tile to 256×256 and the budget to `1023`. Then load
**SwiGLU feed-forward** and tile `Out` at 8×16 with the budget back at `99 KB`.
**Expect.** Beside 128 KB `over`, the line reads `chunk K 256 fits: 2 steps of up to 64.0 KB`.
**use** declares it: the field reads 256, the step reads 64 KB `within`, and the line goes. One undo
brings back the whole axis and the line. Press Enter on **explore alternatives**. The budget search
opens and its heading receives focus. No search starts until the user chooses what to search.
Closing it and using the shortcut again must work. With several reduced axes only those whose chunk would change
are named, and a declared order and accumulator dtype stay as they are. At 1023 bytes it reads `no chunk
fits: at chunk 1 a step still reads 1.0 KB`, with no button. For SwiGLU it says the chunks were not all
checked and what the next would take to measure. Where a chunking of fewer steps was left untried, the
button's tooltip says that others may take fewer. A step within the budget, one whose bound proves
neither, and a tensor with nothing to chunk have no line.
**Why.** `over` alone left the reader to find a chunk by trying them. The chunk offered is measured over
every task and step like the figure above it, so using it cannot leave the row `over`, and it is the one
the sweep gives the same tile. A chunk not checked is not called one that does not fit (F4c). Nothing
unmeasured is suggested: a materialized intermediate can be larger than what it is computed from, and a
tile narrowed along a softmax's axis still reads all of it. The sweep measures plans of both kinds.

### F4b · The step shown in the panel is the step painted on the cards
**Do.** With chunk `64` on **Y**, click a tile of **Y** and move the Steps slider.
**Expect.** On each operand's card the step's slice is the solid needs fill at full strength with
an outline, in the task's hue, and the rest of what the task reads is the same fill much fainter.
The panel's slices and the painted boxes are the same regions. A task taken in one step paints as
before. During a family replay the step is not drawn; it returns when the replay clears.
**Why.** A step is a part of the task's demand, so it takes the demand's own fill and hue (B1)
and differs only in strength. Two encodings for one fact would have to be learned twice. The
replay's subject is the run, and two moving things on one card would compete. Whole-task fused computations remain available under **Computed over the whole task**; opening it exposes materialize actions and changing the step does not close it.

### F4d · A closed form states its condition, and has a figure only where a task has it
**Do.** With a symbolic GEMM (`M`, `K`, `N`) tiled `32 × 24` and chunk `16`, open **closed
forms** under **Y**. Then set the first tile extent past `M`.
**Expect.** "a full tile and chunk" lists `2 · tile[M] · chunk[K] · tile[N]` FLOPs per step and
the other per-step and per-task laws, under a line stating what must hold; each has `= ` and its
figure at this plan, rounded, with the exact integer on hover. "the whole tensor" lists the sums
over all tasks, which equal the plan's totals. With a tile extent past its axis the full-tile
rows keep their expressions, show no figure, and a line says no tile is full; the sums keep
theirs. A tensor the forms do not cover gives the reason instead of rows.
**Why.** A full-tile law is conditional: printed beside a number no task has, it would be a
figure that says the wrong thing about this plan (A). The sums are unconditional, so they always
have one.

### F4e · The time bound is a bound, and says what it rests on
**Do.** Under the plan's totals expand **Time bound and hardware rates** and type `1 T` in **compute** and `1 G` in **memory**; then clear
one; then inspect a plan whose FLOPs read `≤`.
**Expect.** `time ≥` with both terms and which is the larger, and a sentence that it is a lower
bound under the stated rates and not a run time. With one rate the bound stands and is called
partial. Where the plan's work is only an upper bound the term reads "not established" and the
line reads "no bound". With neither rate there is no time line. Kept plans show none. With
the compute rate stated, a third term reads `largest task ≥ …`, and a sentence says it assumes a
task runs on one SM at the compute rate over the SM count, which reads `188 (preset)` and names
the preset until a count is typed in **SMs**, then says "stated". On a GEMM tiled as one task
that term is the largest. Times are rounded down. A partial bound names the terms not established
and the rates not stated.
**Why.** An upper bound on work cannot bound time from below, and one stated rate bounds only
its own term. The line names what was stated so the number is not read as a prediction (A).
The largest-task term was added because the two totals do not change when one task does all the
work, so without it a single-task plan looked as fast as a parallel one; its assumption is not
forced by the tiling, so the line states it. The SM count is editable because a typed rate may
be another machine's peak, and the preset's count would then make the term larger than a lower
bound. A lower bound rounded up would overstate what was established, so times round down.

### F4c · A sweep says what it did not look at
**Do.** Run **every fusion choice** on **Multi-head attention** with the default budget.
**Expect.** Under the rows: how many plans are unbeaten and how many tile extents were measured,
then one sentence for each limit that left something out - fusion choices not reached or not
considered, extents with too many tasks. The row equal to the current plan reads `current`; if
there is none, a line says the current plan is not among them and acknowledges search limits. Changing an installed row's accumulator dtype or reduction order removes `current`; spelling out effective defaults keeps it. A sweep run with an accumulator dtype or order declared keeps it in every row, so using a row does not reset it, and the "not among these rows" line names a change of order or dtype since the sweep ran among its reasons. A row selected by a capped chunk search says so, with a caveat that untried chunkings may improve it even when a fitting chunking was found. A sweep that measured nothing says
that, and does not say that no plan is within the budget. Under the rows a line says how they are
ordered: with no rate stated, by recomputed FLOPs, bytes moved and the largest task, "not by
speed"; with a rate stated, by the time bound, with a `time ≥` column, and when the sweep found
more unbeaten plans than it lists, that only the listed rows are ordered. A `largest` column shows
the largest task's FLOPs; task count is shown but is not what rows are compared on.
Closed, the heading reads `8 plans`, `8 of 20 plans` when not all are listed, `none fit`,
`nothing measured` or `search failed`, with `partial search` added when a limit left something out.
On `X = Tensor(2048, dtype=float16)`, `H = relu(X)`, `S = H[::2]`, `Y = relu(S)` it reads `nothing measured`.
**Why.** The rows are acted on. A list that looked complete while most fusion choices were never
searched would be a picture that lies by omission (A). A list sorted by a key reads as a ranking;
before the order line, the first row was usually one task computing everything, which looked like a
recommendation and was only the plan that moves the fewest bytes. A closed heading of `0 found` had
the same fault: it read as a finding about the budget where nothing had been measured.

The inspector collapse control stays above the scrolling content so section help buttons remain reachable. At the narrowest panel width, rank-4 tile fields wrap and work figures stay together rather than breaking inside a number.

### F7 · A cone's boxes are the regions it reads, and they add up
**Do.** Load **Shared operand (A @ A)** and read the `A` row under **What it needs**.
**Expect.** Two boxes under the row's `slices` label - `[64:128, 0:256]` and `[0:256, 32:96]`, a
row band and a column band, each an offset and an extent. Not three fragments. A row lists its
boxes there however many it has, one per line, so the head line holds only the tensor's name and
marks (changed with the row layout: a single box used to sit beside the name and several below). The row's `size` line reads
`56.0 KB · 43.8% · 2 boxes · 4,096 shared`, and 4,096 is exactly the 64×64 square where the two
bands cross.
**Why.** `A` is read through both operand slots of the matmul, and those two bands are what the
operands actually read. Splitting them apart to keep the boxes disjoint would report a region
(`A[0:64, 32:96]`) that nothing reads. The percentage and the byte figure count the shared square
once, so the listed boxes sum past the total - `N shared` is what reconciles them, and it is a real
quantity: those elements are read twice. See `docs/OVERLAPPING_BOXES.md`.

## G. Scale and degenerate shapes

### G1 · A shared dimension is one length everywhere
**Do.** In **Plain GEMM** (`C[M,N] = A[M,K] @ B[K,N]`), compare `A`'s width with `B`'s height.
**Expect.** They are drawn at the same physical length, because both are `K`. The one exception, besides
a card resized by hand, is a weight that only folded groups read (H7): it is small, in its own proportions,
and its menu states the ratio, such as `display scale ÷2.49`. Unfolding the group returns it to the common scale.
**Why.** Scale is a property of the graph, not of each card. Per-card budgets make one contraction
axis read as two different lengths, which is the comparison the tool exists to support. A weight of a folded
group has nothing to be compared with, since the tensor it multiplies is hidden, and at full size it set the
height of the whole picture.

### G2 · Degenerate axes do not pin the graph
**Do.** Load a graph containing a tensor with an axis of extent 1 (**KV-cache decode step**).
**Expect.** It draws at a fixed small width. Other cards keep a sensible scale - the whole graph is
not forced to a per-element cap by it.
**Why.** An axis of extent 1 has no length to preserve.

### G3 · Very large tensors soften rather than break
**Do.** Author a very wide tensor in the source panel and zoom in.
**Expect.** The card renders. At extreme sizes it may look softer, but it never renders blank.
**Why.** Backing-store resolution is clamped below the canvas limit; a canvas over the limit paints
nothing at all, so softening is the chosen failure.

### G4 · Higher-rank tensors say which view they are showing
**Do.** Under **arrange**, on a rank-3+ tensor, right-click the card and choose each `hidden` reading in turn:
`project`, `slice`, `unfold →`, `unfold ↓` and, with two hidden axes, `unfold ▦`. In slice, scrub
with `[` and `]` and drag a slider both ways. In projection, give the tensor a tile narrower than a
hidden axis and scrub again. Unfolded, drag from one panel into another.
**Expect.** The reading is labelled on the card (`∪ batch·head`, `slice batch·head`,
`unfold batch·head →`) and is never a button on it. Only a slice card has sliders; it is drawn as a
deck whose sheets are the slices still to come in row-major order, thinning to none on the last, and
stepping forward deals the front card away while stepping back deals the earlier one on top. In
projection, a drag selects the full extent of the hidden axes; in slice, only the slider's index.
Unfolded, every hidden index is a panel, slowest axis outermost with wider gaps between outer
blocks, and a drag selects the box its two corners bound on every axis, panels included. Scrubbing
moves the first hidden axis with a position: every one in slice mode, in projection only one the
tensor's tile makes meaningful (the label's tooltip names it), and none when unfolded. With the
pointer stationary over the canvas, keyboard scrubbing clears the previous hover text and cone
until the pointer moves again. Share a slice at a nonzero batch/head index, and an unfolded card,
and reopen them: the reading and all indices return. A tensor with more than 256 hidden indices
offers unfold disabled, with the reason. In projection, overlapping screen regions from disjoint
batch slices have their hidden coverage summed before opacity is applied, so full batch coverage is
as strong as a single full-span box.
**Why.** A projection gesture that quietly selected one slice would promise a union and deliver a
slice. An unfold that ordered panels any other way than the strides would show the tensor in an
order it is not stored in.

---

### G4a · A card's drawn axes are chosen on the card
**Do.** Under **arrange**, right-click a rank-4 card. Choose another axis for the rows, then for the columns, then
swap, then draw the default plane. Tab to the card's name and press Shift+F10. Open the Axes
section of a tile on that tensor.
**Expect.** The menu opens at the pointer, or beside the name from the keyboard, with a row of axis
names for the rows and one for the columns, the drawn pair in accent. A choice applies at once and
the menu stays open; choosing the axis the other role holds swaps them. The card prints the pair it
draws, and a tile studied on it stays on screen. "draw default plane" is disabled, with its reason,
while the card draws the last two axes. A rank-1 card has no such menu. The Axes section only
shades the axes the card does not draw; it has no control for them.
**Why.** Which axes a card draws is the tensor's display setting, whatever tile is studied, so it is
set on the card. Placed in the tile's table it read as a property of the tile, and choosing a role
per axis hid that each choice also moved another axis.

## H. Persistence

### H1 · A share link restores the whole workspace
**Do.** Move several cards, make a multi-tile selection across more than one tensor, set the grid and
snap, switch shape view. Copy the link, open it in a new tab.
**Expect.** Source, every selection part *in order*, cone direction, grid, snap, shape view and
card positions all come back together.
**Why.** Part order assigns hues and footprint rows, so it is load-bearing, not cosmetic. A
half-restored workspace is worse than a fresh one.

### H2 · Restoration is transactional
**Do.** Open a link whose selection does not fit the graph (hand-edit a range past a bound), one
whose source no longer compiles, and one with its end cut off. Do it in a fresh browser, and again
with a workspace already saved. Then **open** a workspace file whose source does not compile.
**Expect.** The canvas falls back to the saved workspace, or to a built-in example, cleanly: no
half-restored graph, no selection pointing at elements that do not exist. A notice under the source
says that the link failed, why, and what the canvas shows. A link that could be read leaves its
source in the editor, with the compiler's errors when it has any, and **recover** brings back the
workspace saved before. A file that fails names the reason and changes nothing.
**Why.** Every part is validated before any state is committed. Without the notice, the reader takes
the fallback for what the link was meant to show. The DSL keeps no aliases, so a rename can leave
an old link's source needing an edit, which takes the source and its errors on screen.

### H3 · Move, tidy and reset are ordinary undo steps
**Do.** Move cards, use **reset** beside fit, then `Ctrl/Cmd + Z`. Group the attention half of an
exported transformer block, fold it, move a weight sideways, press **tidy**, then `Ctrl/Cmd + Z`.
Move a card, fold a group elsewhere, then use the fold button; do it again with the workspace exported
and opened before the last step. Move the first card far back, press **tidy** and use the fold button.
Group two operations and press **reset**.
**Expect.** Reset returns every card to the generated layout and re-fits. Undo restores the moved
layout. Reset is disabled when there is nothing to reset; a card moved back by hand to its generated
position, from where a fold or a size change had held it, is something to reset, since folding tensors would show the move again. Tidy closes the empty space the folded group
left and re-fits: every node keeps its order along the layout and its place across it, no two come
closer than the layout's own gap between ranks, and a frame moves with what it holds. It is disabled
when no such space is left, as on any generated layout, framed groups included. Both are disabled in
the Plan view. Folding or unfolding tensors keeps every card the reader moved displaced as they moved
it, less what **tidy** closed, whatever groups were folded, sizes changed or space tidied in between,
and also after a reload, a link or a file. A gap **tidy** closed stays closed, whichever side of it was moved, or both.
**Why.** Recovery actions that cannot themselves be undone are traps. Folding in place keeps the
reader's picture but leaves it as long as it was, so a folded block stayed too small to read; reset
closed the space only by dropping the arrangement. The layout leaves up to half a gap more beside a
frame; counting that as space offered a tidy that moved nodes a few pixels. Folding tensors used to
drop every offset once anything had held the graph in place, moves made by hand among them. Empty space across the layout is left alone, since a
long connector may run through it.

### H4 · Expanding a composite is undoable, and says what it costs
**Do.** Load **Layernorm + residual**, add a comment line to the source and run it. Hover the
expand control on the `normalize` node and read its tooltip, then click it. Then `Ctrl/Cmd + Z`.
**Expect.** The tooltip names the operation and states that it rewrites the source. After the
click, the composite is replaced by its primitive subgraph and the source is generated DSL. Undo
restores the graph **and the text as written**, comment included.
**Why.** This is the largest action in the app behind the smallest affordance in it, and half its
effect lands in the source panel, which may be collapsed to a rail where none of it is visible. An
edit that discards hand-written work with no visible trace and no way back is not a feature.

### H5 · A source file opens on its output
**Do.** With the Plan view open, **open** `tests/fixtures/pytorch/multi_head.tc`, then reload. Open a file with a
misspelled function, one of blanks only, one that is not UTF-8 and one over 4 MB, then a valid one. Open the
attention file again and type in the source before it has been read.
**Expect.** The file's source is in the editor and on the canvas, folded, with one tile on the output and the
Dependencies view open. On a folded graph, or one that fits below 75%, that tile covers at least a quarter of
each drawn axis, and so does the output offered by **or start from** in the empty panel. Reload brings back
the same tile. Each bad file names its reason and changes nothing: graph, draft and tiles stay as they were,
and the next file opens. Typing during the read cancels the open and keeps the typed draft.
**Why.** An exported file is the way from Python to the app, and its first view should already answer a
question. A single lattice tile of a large output is too small to see at the fitted scale. A file that half
opens, or that replaces an unrun draft, loses work.

### H6 · A page written by the Python package
**Do.** In a notebook, run `tilecone.show` on an attention module, and type in the next cell while the output
starts. Run the Plan view's sweep, open **source**, and press **export**. Save the notebook, reopen it, and look
at the output without running the cell. Show a second program below the first.
**Expect.** The output opens on a tile of the program's result, with the source panel closed. Typing stays in the
notebook. The sweep answers and **export** downloads the workspace. Nothing on screen mentions autosave, and
there is no **share**. The reopened notebook shows the output again, and each output keeps its own program. A
program that does not compile opens the source panel on its errors.
**Why.** The output is there to answer a question about the cell above it. A notebook's frame has no storage and no
address, so a warning about saving would be noise, and a link copied from it would open nothing.

### H7 · A PyTorch module's parts are groups on the canvas
**Do.** Run `tilecone.show` on a pre-norm transformer block at 1440×900, on a module that calls the same
submodule twice, and on a short one such as a normalization before an MLP. Unfold a group from its menu.
**Expect.** The block opens with `attn` and `mlp` each folded into one node. Zoomed out to fit, their names and
active counts are not cut. The two calls are two groups, the second marked `(2)`. Two modules of one class that a
function finds by itself, which have no paths, are marked `#1` and `#2`. The short module's MLP has a
frame and is not folded. A linear layer with its bias is no group of its own. The names and shapes of all the
block's cards are readable, since the weights that `attn` and `mlp` read are small. Unfolding `mlp` returns its
weights to the scale of the other cards. **Unfold on canvas**, renaming and
ungrouping work as on any group (E11a, E11b), and **export** keeps the groups.
**Why.** An exported block has tens of operations with generated names. The author's own names for its parts are
what lets a reader find their way, and they are lost when only the DSL is kept.

---

## I. Chrome

### I1 · Both themes are first-class
**Do.** Toggle the theme with cards, cones, hatches, connectors and the inspector all populated.
**Expect.** Nothing becomes illegible. Hue identity survives; chrome stays outside the data hues in
both themes.
**Why.** The palette's contrast and colour-blindness validation is recorded per theme in
`palette.ts`; a colour added to one theme only silently leaves that validation.

### I1a · One look and one response per kind of control
**Do.** Hover, hold, Tab to and disable one control of each kind, in both views and both themes. Open
**axes**, press Escape, open it again and press on a card. Type in a parameter field and press
Escape. With **arrange** on, drag a card.
**Expect.** A button takes the pointer cursor, a darker border on hover and a grey fill while held;
disabled, it is faded with the default cursor and does not react. An option or toggle in force wears
the 2px accent frame; the Dependencies/Plan switch alone is filled, because it changes what the whole
canvas means. A disclosure is a muted label after a ▸ or ▾, ink on hover; a button that drops a panel
has a ▾ after its label. A field is mono on grey, Enter applies and Escape restores. A number that
steps has ▴/▾ beside it, the same pair for parameters and tile extents (C5d). A slider is a
hairline and a round handle with a horizontal resize cursor; the cards' are smaller and grey at rest.
Menus and dropped panels float on a shadow and close on Escape or a press elsewhere. Over a tensor the
cursor is a crosshair where a drag draws, a pointer where a press picks a plan task and the default on
a graph input in Plan. A node shows an open hand under **arrange** and a closed one while it is dragged.
**Why.** A control is learned once. When the same kind looked or answered differently by section,
each section had to be tried to find out what it did, and a disabled button that still reacted
looked broken. The rules live at the top of `styles.css`, so a new control gets them by default.

### I2 · Panels collapse to rails, and the graph does not notice
**Do.** Collapse each side panel with `Alt + 1` / `Alt + 2` and by dragging the strip, from a fitted
view and again after panning and zooming somewhere deliberate. Then resize the window in both states.
**Expect.** Both panels collapse to a rail and reopen, and through all of it the graph does not move
a pixel on screen - not the fitted view, not the panned one, and not for a single frame on the way.
Watch for a flash in particular: the scene must never appear at the displaced position and then
correct itself. Collapsing the left panel reveals empty space beside the graph rather than sliding
the graph into it. A *window* resize still re-fits a view that has not been touched, and still
leaves a moved one alone.
**Why.** Two different things moved the graph here. The left panel's edge is this container's origin,
so opening or closing it slid the whole world by the panel's width - a coordinate-system artifact,
now cancelled in the same commit that changes the width, before the browser paints. Cancelling it
from a `ResizeObserver` instead is not enough and is what the flash was: that fires after paint, so
the shift was still drawn and then undone. And re-fitting on any resize answered "how much room do I
want beside the graph" by moving the graph. A window resize genuinely changes what "show me all of
it" means, so that one still re-fits; a panel does not.

### I2a · A resize that will collapse looks like one
**Do.** Drag a panel's resize strip slowly inward, past the minimum width, and watch before
releasing.
**Expect.** Once releasing would collapse the panel, its content fades and its inner edge lights.
Drag back out and both return.
**Why.** The preview clamps at the minimum while the commit tests the raw pointer width, so the
panel stops moving while the pointer keeps going — and 64px later, letting go makes it vanish. The
only other signal is a tooltip on a 4px strip, and tooltips do not appear mid-drag.

### I2b · The collapse control never lands on the panel's own content
**Do.** Look at the collapse chevron on each panel, at the widest and narrowest panel width.
**Expect.** Both sit on the panel's *inner* edge - the one facing the canvas - each pointing the way
its panel will go. Neither touches its panel's heading, and neither is jammed against the resize strip.
**Why.** Panel content starts at the outer edge, so a chevron there lands on the panel's own title,
which is what it did on the left. The heading rows reserve the width back in padding, so the
clearance is layout rather than a hope that the title happens to be short.

### I3 · The shortcut sheet cannot drift
**Do.** Open the sheet with `?` and with the `?` control beside the zoom buttons. Cross-check every
binding against the app.
**Expect.** Every listed binding works and every working binding is listed, including ones owned by
local controls such as `Ctrl/Cmd + Enter` in the source editor, and the pointer gestures that take a
modifier: Alt-drag to cut, Ctrl/Cmd-click, Shift-click and Shift-drag to mark, Ctrl/Cmd-drag to move.
**Why.** One manifest drives key matching *and* the sheet, so they cannot disagree - but a binding
added outside the manifest would break that silently. This scenario is what catches it.

### I4 · Identity is never colour alone
**Do.** View the app in greyscale (browser dev tools, or a screenshot converted to greyscale).
**Expect.** Direction is still readable - solid versus ruled. Approximation is still readable -
dashed hatch. Selection identity degrades gracefully to angle.
**Why.** Hue carries box identity and cannot also be the fallback for everything else. Pattern is
the one channel that survives greyscale, thumbnails and screenshots.

### I4a · Every error in the source is reported at once
**Do.** In the source panel write several independent mistakes on different lines - a shape
mismatch, an unknown tensor name, a reduction with no axis - and run.
**Expect.** All of them are listed, one per line, in source order, each naming its own line. Fixing
one and re-running does not reveal a new one that was there all along.
**Expect.** A line that fails to parse does not produce a second error on every later line that
uses the name it was binding.
**Why.** One error per compile puts the author on a fix-and-recompile loop whose length is the
number of mistakes they made. Cascaded errors are worse than silence: they bury the one line that
has to change.

### I4b · A diagnostic underlines the part that is wrong
**Do.** Write `Y = matmul(A, Nope)`, then `Y = reduce(X, fn=sum, axes=[1], keepdims=true)`, then
`Y = nosuchop(X)`.
**Expect.** The first marks `Nope`, the second `keepdims=true`, the third `nosuchop` - not the whole
statement. A shape mismatch between two operands still marks the statement, because that error is
about the pairing rather than either operand.
**Why.** The narrowest span that is *certainly* about the error is the one that points at the fix.
Widening it past that is guessing, and a diagnostic that marks a whole line when it knows the token
has thrown information away.

### I5 · Picking an example proposes, run commits
**Do.** Open the example menu in the left panel and choose a different example. Look at the canvas,
the operation list, the run button and the menu itself before pressing run. Then run it. Scroll the
menu with the wheel and with the arrow keys.
**Expect.** Choosing fills the editor and clears the graph, the operation list and any selection;
`run` becomes live and the status says the source is not built. The menu names the chosen example
but does not mark it as the running one until it has been run. Wheeling at either end of the menu
does not scroll the panel behind it, and arrow keys move the highlight without moving the selected
tile.
**Why.** Loading an example used to build it immediately, which made the menu the commit point and
left no step at which the source could be read before it ran. The accent marks what is on the
canvas, so it cannot be claimed by a source that has not been built.

---

## J. Limits and caps

These are the deliberate ceilings. Each should degrade visibly and honestly, never silently.

### J1 · Past three tiles, hue runs out
**Do.** Select four or more tiles.
**Expect.** The fourth onward share a neutral colour, and the panel says so. Their downstream
rulings still differ by angle.
**Why.** Three is the largest set clearing all-pairs contrast on both card surfaces. Angle is what
keeps the neutral boxes separable after hue stops.

### J2 · Past twelve tiles, attribution is dropped
**Do.** Select more than twelve tiles.
**Expect.** Edit one range. Its row still shows the previous range and the merged-region notice
explains why the dependency and cost changes are unavailable. Per-box attribution stops; cones fall back to one hue per direction. Direction encoding
survives - upstream solid, downstream ruled.
**Why.** Above that count, per-box propagation costs more than the distinction is worth. The
fallback still has to answer the two questions.

### J3 · A wide cone stops classifying rather than guessing
**Do.** Select a tile whose forward cone reaches more than 24 downstream tensors.
**Expect.** The contribution report reports itself capped. Rows do not claim completed-or-partial
verdicts that were never computed.
**Why.** Each probe is a full backward propagation. Bounding the count up front is what keeps a
big graph responsive; a missing verdict must read as missing, not as complete.

### J4 · Undo is bounded and says nothing false
**Do.** Make more than 40 workspace changes, then undo repeatedly.
**Expect.** The oldest steps are gone; undo stops cleanly at the end of history rather than
misbehaving.
**Why.** The cap exists; it should be reached quietly.

---

## Fast pass

When time is short, run **A1**, **B1**, **B2**, **B4**, **B10**, **C3**, **E6**, **E7**, **D2**,
**D5**, **H4**.
Those cover the correctness invariant, the encoding that carries meaning, the viewport behaviours
most recently reworked - the strided lattice, the zoom clamp and the focus glide - and the keyboard
rules most easily broken by a refactor. **B10** and **H4** join them as the newest surfaces: the
stipple is the one mark in the encoding that can vanish into another relation's, and expansion is
the one action that rewrites work the user typed.

The entanglement entries (**B9**–**B11**, **E10**, **F1a**–**F1c**, **F3a**) have never been walked
against a browser - they were verified through the pure layer seam and the canvas command recorder,
which cannot see a colour against the colour behind it. Walk them first on any build where the
paint has moved.


## K. Refinement checks

### K1 · Zoom preserves reading aids and tiny marks
**Do.** Inspect a single-element selection at the first and last element at 0.3×, then zoom to 4×.
**Expect.** The mark retains at least one screen pixel unless the whole canvas is smaller. Lattice
lines and card borders stay hairlines; cells below five screen pixels stride to a coarser power of
two rather than disappearing (C3).
The coordinate tooltip stays at its normal screen size.
**Why.** Minimum visibility and line density are screen-space judgements.

### K2 · Approximate solid fills have contrasting dashes
**Do.** Inspect an approximate upstream region in both themes and compare with downstream paint.
**Expect.** Solid fills carry surface-coloured dashed hatching; ruled fills carry crossing coloured
dashes. Below the hatch threshold, the header's `≈` remains the approximation indicator.
**Why.** Painting the same hue onto a solid fill gives the hatch too little contrast.


### K3 · Seeds have external corner marks
**Do.** In Plain GEMM, type `[64, 64]` for C, then `[255, 255]`, and zoom out.
Repeat with a narrow line and multiple selection parts, in both themes.
**Expect.** Small corners distinguish the seed from its solid upstream highlights without
widening the fill. Corners stay screen-sized and clip at the tensor edge; they follow each
part's hue and fade with focus/visibility. Whole-canvas selections keep the card outline.
**Why.** Seed identity needs a geometric cue where a thin mark cannot contain a perimeter.

### K4 · Overview labels borrow only available space
**Do.** Fit Multi-head attention with both panels open. Zoom in across 75%, then back out, pausing
around 60% and 40%. Drag a card close above another and inspect the lower card's name, and watch
the operator labels between the cards.
**Expect.** Tensor names enlarge to 10 screen pixels where the scene has room, down to 20% zoom;
below that they shrink with the graph rather than growing against it, and vanish once unreadable.
A name may use free space beside its card even if the shape cannot fit. At 1280×800 check that
the three `permute_dims` cards for Q, K and V retain their distinct suffixes. Longer names truncate
with an ellipsis and retain their full tooltip. Crowded names stay small instead of covering
another node. Operator labels get the same enlargement and may extend past their node box, since
the box is sized for the label at 100%; they sit across the node, or in the gap above or below it,
and are dropped rather than drawn over a neighbour; a dropped operator label leaves the box empty
rather than showing its 100% text, except that a folded operation shows its count alone where that fits. Tensor names win any contest for the same
space. Where there is room for a second line, the
shape is under the name, and the two may be wider than the card; switching between names and sizes moves
neither. Where the shape finds no room, the name alone may still be wider than the card, so that `permute_dims_1`
and `permute_dims_2` stay apart. `≈` follows the enlarged name, and the count of a reuse shading takes the place of the shape. The line naming hidden axes gives way to them once it is too small to read. Tile and role return at 75%. The canvas and graph layout do not move merely to enlarge
labels.
**Why.** Readability must not weaken the collision contract or make zoom change graph structure. A
dense graph at its fitted scale has no free space for operator labels at all - around 20% they are
all dropped, and that is the honest outcome rather than a failure: getting them there would mean
covering cards, which is a different decision.

## L. The plan view

A plan is a declared tiling: one task per tile, each computing its tile completely. A tiled tensor
is written to memory, and a task computes any untiled tensor it needs itself. This view answers
what one task reads, what it computes, who supplies it, and what the plan costs, so it reuses the
card vocabulary rather than adding to it.

### L1 · The lattice is the plan's, and absence of one is an answer
**Do.** Set a grid under Dependencies and enter the Plan view with nothing tiled, then tile a
tensor. Compare a produced tensor with a graph input.
**Expect.** Before anything is tiled, every produced tensor shows a faint proposed cover at the
extents a click would use, and graph inputs show nothing. That cover is the canvas grid until something downstream is tiled, and
then the tile the downstream tasks read (L5b). A tiled tensor's lattice is its own tiling, and the
grid does not touch it.
**Why.** In this view the lines a reader counts are tasks. Showing the display lattice would invite
counting the wrong thing, and no lattice says "no tasks here", which is the difference between a
tensor that has producers and one that does not. The proposed cover is what makes the difference
visible before the first click, and fainter because it is an offer rather than part of the plan.

### L2 · What a task reads or computes is the needs fill
**Do.** Inspect a task and look at the tensors it reads, then clear the tiling of one of them.
**Expect.** The demand is a solid fill in the task's hue, the same mark a Backward Cone uses. A
widened demand is hatched, and the card header carries `≈`. An untiled tensor the task computes
carries the same fill, with no lattice and no producer outlines, and stays lit on the graph.
**Why.** Both are the task's backward cone within the plan. A separate mark would make one relation
look like two, and A1 applies here as everywhere; the lattice and the outlines already say which
tensors are read from producer tasks.

### L3 · A needed producer tile is outlined, and partial use shows inside it
**Do.** Tile `C` 64×64 and `Y` 96×64 in the two-matmul chain, then inspect `Y (0, 0)`.
**Expect.** Eight `C` tiles are outlined in neutral ink. The first four are filled edge to edge;
the next four are half filled, and the panel says `50% of tile`.
**Why.** Mismatched tilings raise the question of how much of a fetched tile is actually used. The
outline is the tile that must be computed and the fill is the part read, so the gap between them
is visible without reading a number.

### L4 · A producer that is only possible is dashed
**Do.** Inspect a task whose demand is over-approximated, such as a `gather` with no index values.
**Expect.** Its producer outlines are dashed and their rows carry `≈`, with the reason in the
tooltip. A producer reached through exact demand stays solid.
**Why.** A plan must not show a dependency it cannot prove in the same mark as one it can.

### L5 · Plan chrome stays outside the data hues
**Do.** Compare a producer tile outline with the task's own tile.
**Expect.** Tile outlines and the lattice are neutral ink. Hue appears only on the task and what it
reads.
**Why.** Hue on a card means "this tile", as everywhere else. A coloured producer outline would
read as a second selection.

### L5a · A tensor is divided once, by drawing
**Do.** In the Plan view, drag a rectangle across an untiled produced tensor. Drag again across the
same tensor, now that it is tiled. Then clear its tiling under **Tiled tensors** and drag once more.
**Expect.** The first drag divides the tensor at the extents drawn and inspects the task it began
in. The second changes nothing about the tiling and only inspects the task under the press. After
clearing, a drag divides it again, at whatever extents that drag draws. Hovering outlines the tile
a press would take. With M=256 and a grid extent of 24, a short drag inside rows 240–255
keeps a plan extent of 24, and so does a drag along those rows over several columns: each axis
takes a new extent only where the drag leaves its first tile. The last task covers 16 rows because the tensor ends there. Hidden axes get one element each.
**Do.** With M=256 and a grid extent of 24, clear the tiling and drag from row 247 up to row 233.
**Expect.** The outline and tooltip cover rows `216:256` during the drag. On release the new
tile height is 40. The inspector shows `240:256` at the press and the hover outline and
tooltip show `200:240` at the release, even with Dependencies snap off.
**Why.** The press chooses the task to study while the pointer previews the next click.
A tiling is the subject of the whole view, and every figure beside it is about that
tiling. Redrawing in place would move the lattice under a reader mid-study and silently change what
the numbers mean, so a different tiling is a deliberate act: clear this one, or type the extents.

### L5c · A plan drag always snaps
**Do.** Turn **snap** off under Dependencies, then switch to the Plan view and divide a tensor by
drawing.
**Expect.** The snap control is absent in the Plan view, where it would have no effect.
The extents that result are whole cells of the lattice on screen, never the raw pointer extents.
**Why.** A plan extent is a quantity, not a highlight. `73 x 128`, from wherever a pointer happened
to stop, is not a tiling anyone chose, and every figure in the view would carry it.

### L5b · Tiling a consumer tiles what it reads
**Do.** With nothing tiled, click a tile of a tensor whose operation reads another produced tensor.
Do it again after a reload with the **tile tensor** form at the same extents.
**Expect.** Both ways give the same plan: both tensors are tiled, and the Reads section names
producer tasks straight away rather than reporting that the tensor it reads is not tiled. The added
extents are what one consumer task reads: a `matmul` operand takes the task's rows and its whole
contracted axis, and a convolution's takes the stride and leaves the halo out. They appear under
**Tiled tensors** marked `follows Y`. An operand that was fused stays fused while other tasks are
inspected.
**Why.** An untiled tensor is computed inside every task that reads it, so tiling the consumer alone
would open on a task that recomputes its whole upstream graph and names no producer. Starting from
one operation per task shows the interface the view is about. A tile taken from the canvas grid
said nothing about the operation and cut a contracted axis no task reads in parts. It is a default, not a claim:
removing the family fuses that tensor into the consumer (L9). Which control was used says nothing
about the plan wanted, so it must not change the plan made.

### L5d · A producer tile follows, is fixed, or is fused, and says which
**Do.** Tile `Y = relu(H)` at 64 rows from the canvas fields. Set `H`'s rows to 8 under **Tiled
tensors**, then set `Y` to 8 rows and then to 32. Press **follow Y** on `H`, then **fuse**.
**Expect.** `H` reads `follows Y` and takes 64 rows. After its edit it reads `fixed` and keeps 8
rows through both changes of `Y`, including the one where `Y` gives it 8. **follow Y** gives it 32
rows and moves it with `Y` again, in one undo step. Fused, it is listed as `fused` with **follow Y**,
and a later first division of `Y` leaves it fused. Pressing Enter in a follower's field fixes it at
that tile. Undo, share links, workspace files and kept plans restore who sets each tile; a link the
restored tiles do not support is dropped, leaving that tile fixed.
**Why.** A tile equal to what its consumer gives may still be chosen, so whether a tile follows is
recorded rather than read off its extents, and shown. Following is a suggestion derived from demand,
one producer tile per consumer task. A reader studying another division, such as a `matmul` operand
cut along the contracted axis so one consumer task reads several producer tasks, sets it by hand
and it stays.

### L6 · The arrows step the task, and only in this view
**Do.** With focus outside any text field, press the arrows, then Shift with an arrow, then undo.
Switch to Dependencies and press the arrows again.
**Expect.** Here they step the task one tile, Shift eight, and the step undoes. Under Dependencies
they move the drawn tile instead. While focus is in a tile-extents field they do neither.
**Why.** The keys act on the unit the visible panel names, which is the same rule that keeps tile
edits inside Dependencies.

### L6a · Undo brings back the view its step belongs to
**Do.** Divide a tensor in the Plan view, switch to Dependencies, and press undo.
**Expect.** The Plan view returns with the tiling gone. An undo that restores only a tile edit
leaves the view where it was.
**Why.** One history holds both kinds of edit, so a step back can restore something the visible
panel does not show. Undo then looks as if it did nothing and the change is found later by
accident.

### L6b · One tensor, one entry, however many slots read it
**Do.** Inspect a task of `matmul(X, X)` with `X` tiled.
**Expect.** `X` appears once under Reads, labelled with both slots, with a slice line per slot and
one list of producer tasks. The first few producers are listed with a control for the rest, and
the count above the list is the full one.
**Why.** The producers and the supplier are facts about the tensor, not about a slot. Listed per slot they were printed twice, and a long list buried the
figures under it.

### L7 · A producer leads back to itself
**Do.** Click one of the producer tasks listed under Reads.
**Expect.** It becomes the inspected task, its tensor comes into view, and the demand and outlines
move to its own inputs.
**Why.** A task is only an explanation if its parts can be opened in turn.

### L8 · A plan is evaluated whole or not at all
**Do.** Inspect a task in a plan of a few hundred tasks in all, then in one of several thousand.
Then lower a family past the budget of 4096 tasks.
**Expect.** Small plans report their figures immediately. Larger ones wait for **evaluate**, which
disappears once it has run. A family past the budget names its task count, and the plan then shows
no totals.
**Why.** A sum over part of a family or a plan is a lower bound on its total, and every other figure
in this app is exact or an upper bound. Refusing is the honest option.

### L9 · Fusing is clearing a tiling
**Do.** In the two-matmul chain tile `C` and `Y` 64×64 and inspect `Y (1, 0)`. Press **fuse**
beside `C`, then **materialize** beside `C` under "Computed in this task".
**Expect.** With `C` tiled, the whole plan reports 24 tasks, 32 dependencies and nothing
recomputed. After clearing it, `Y (1, 0)` reads `A` and `B` (labelled `of C`) and `W`, lists `C`'s
row band under "Computed in this task", and its FLOPs grow by that band's work. The plan reports 8
tasks, no dependencies and `C`'s whole FLOPs as recomputed, because two `Y` column tiles compute
each band of `C`. **materialize** tiles `C` again, at 64 rows and its whole other axis, which is what a `Y` task reads. The whole-plan rows stay in the same
order throughout. Beside `Y`, a graph output, the button reads **stop writing** instead of **fuse**.
**Why.** Whether a tensor reaches memory is the one fusion decision a plan makes, and it is made by
tiling. The recomputed row is the price of fusing and the read and written rows are what it saves;
holding the rows fixed is what lets two plans be read one after the other. The buttons name the
consequence, not the list edit: a `×` read as dismissing a row, and untiling an output does not
fuse it into anything.

Visual check on 2026-09-06: Plain GEMM in light and dark, interior and far-edge single-element
seeds, and fitted Multi-head attention. Browser DOM measurements confirmed 12px label boxes
with no overlaps against neighboring card/operation bounds for the enlarged attention labels.
The remaining manual scenarios above are regression guidance, not a claim that every variant
was exercised in that session.

Not yet visually checked (2026-09-07): the strided lattice (C3, K1), fit centring on both axes
(E5), zoom-out returning to the fitted scale (E6), the focus glide and operator centring (E7),
operator overview labels (K4), and the example menu (I5). These rest on unit tests and on measured
geometry - label acceptance was measured at 15/15 and 18/18 around 50-70% zoom and 0/15 and 2/18 at
the fitted scale of the two largest examples - which is not the same as having been looked at.

Visual check on 2026-09-20 (section L, after the gesture work): the proposed cover on produced
tensors with nothing tiled and bare graph inputs, the hover outline, a drag dividing Y into whole
drawn cells, a second drag over the tiled Y inspecting a task without changing its extents,
clearing and redrawing giving a rectangular 136x40 tiling while the grid control stayed square,
the snap control disabled with its reason, tiling a consumer bringing its produced input with it,
and the detail slider leaving both the extents and the inspected task untouched. Not re-checked: the
dark-theme pass below, which predates the gesture work.

### L10 · Kept plans line up with the current one
**Do.** In a plan of a few dozen tasks, press **keep**. Clear a tiling and press **keep** again, then
change an extent. Hover a kept figure, then press **restore** on the first kept plan and undo.
**Expect.** The whole-plan rows gain a column per kept plan, `P1` and `P2`, with `current` last,
and the rows keep their order. A kept figure's tooltip states it against the current plan as a
percentage, marked `~` when either figure is a bound, followed by the figure's reasons. Keeping a
plan that tiles only an intermediate adds a "not written" row naming the output it skips. **keep** is disabled for a configuration already kept and once two are kept.
Restore changes the tiling, step declarations and ownership together. Undo returns all three to their previous values.
Keep a plan where H follows Y and press **fix** on H without changing its tile. **Keep** stays
disabled because the figures are identical. **Restore** is enabled and returns H to following Y
without moving the inspected task. Undo fixes H again.
Keep Plain GEMM at 64×64, change K from all to 256 and keep again. With a 99 KB budget,
the largest step row reads 128 KB over against 64 KB within, and the line under P1 says the chunk
that changed and that the step is now within the budget. Share, reopen and restore each.
Changing order or accumulator dtype also distinguishes plans. The budget stays common.
Compare the fusion experiment. The change describes exact logical traffic and repeated work
only across matching outputs, and what it costs: from P2, widening Y removes the recomputation and
grows the largest step from 208 KB to 272 KB. A common exact slice can illustrate repetition, along
whichever axis repeats it, and names the extent that would put both tasks in one, calling the axis
what the tile field calls it. The slice is one the change added, removed or made worse: retiling Z
beside an unrelated Y that already repeats work names Z's slice or none, never Y's. This also holds when
Y gets a finer grid that leaves its recomputed FLOPs unchanged, as with two copies of the same
input in a concat. If the same output also consumes a second intermediate and only that second
intermediate has more repeated work, name the second one or omit the example. A family total alone
cannot distinguish those two contributions. Bounds alone
cannot prove a saving. A largest step or accumulator that could not be measured reads
`not measured`; a dash means the plan has none. Open **Time bound and hardware rates** and install a sweep row.
The disclosure stays open while the report refreshes.

**Why.** Equal total work can hide a step that exceeds the budget, and a sentence listing only
savings would hide what they were bought with. Two saved configurations
and the current one fit the inspector. Keeping a comparison leaves undo history alone.
A pair of tasks can demonstrate repetition without proving what caused every extra FLOP. An example
from a part of the graph that did not change would be true and still point at the wrong tensor.

### L10b · The Plan panel answers in order
**Do.** Load the fusion experiment at 1280×800 and scroll the Plan panel. Open and close **Steps**,
step with its slider, and press **replay** without opening "Across all 4 Y tasks".
**Expect.** The task and its **Reads** come first, then the tiled tensors with the budget, then the
whole plan and the kept plans. Steps, what the task computes, upstream, operand reuse, the family's
demand and the sweep are closed, each heading carrying a short note. A closed section keeps its
state, and the step it paints on the cards. The replay button, depth and slices are visible while the
family's figures are closed.
**Why.** Reads began 927 px down this panel, below every control and comparison, although it answers
the first question a reader has. The sections after the comparison answer narrower questions.

### L10a · Slice cards turn with a replay
**Do.** Build `A = Tensor(batch=2, head=4, m=200, k=64)`, `W = Tensor(batch=2, head=4, k=64, n=128)`,
`C = matmul(A, W)`. Set all three cards to `slice`, tile C 1×1×64×64 and press **replay**. While it
plays, drag C's head slider; then press ›, ▶ and **clear**. Replay again and click a tile on C
after the walk has left the first slice. Repeat with C projected, with C unfolded, and with reduced
motion. Replay once more, press **this slice** midway, move C's head slider, then press it again.
Clear, choose **slices · this slice** under "Across all 64 C tasks" and replay. Project C.
**Expect.** When the walk leaves a plane, each sliced card deals to the next slice as it does under
its own slider, the head slider moving and then the batch slider, so the active run is on screen at
every step. A slider the replay is moving has an accent thumb. Stepping back, or dragging the
transport backwards, deals the cards back. Moving a slider, `[` or `]`, or pressing a card's
canvas pauses the replay and leaves that card on the reader's slice; the next step, or ▶, turns it
again. Clearing returns each card to the slice it had, or the one chosen on it meanwhile. The click
inspects a task of the slice on screen, and the card stays there. Projected and unfolded cards do
not change view. With reduced motion the slices change without the deal.
With **this slice** on, C stays on the slice it showed and only the runs meeting it are walked: the
transport reads `replay · C tasks on this slice` and counts them (`5 of 8`), and A and W show what
they read. C's sliders move the replay to another slice at the same position, without pausing it.
Turning it off keeps the run and walks on through every slice. The choice holds for later replays;
the transport's button is absent where C shows every slice, or where a deeper replay covers one task
only. The same choice is under the family heading as **slices**, `all` or `this slice`, so it can be
made before a replay; it names the slice (`C at batch 1, head 1`), and is disabled with the reason
where the transport's button is absent. A family with a single slice has no such row.
**Why.** The walk used to pass out of the drawn plane and leave a slice card with only its trail,
which read as a replay that had stopped. The replay does not save the slices it shows because it is
not an edit: a link shared mid-replay carries the reader's view. A press pauses because the card
could otherwise turn between press and release and inspect a task the reader never pointed at.
**this slice** leaves the other runs out rather than only holding the cards still, since a walk
passing through slices nobody sees is the stopped-looking replay again; the operands still turn,
because a card held on another head would show nothing of the run. The choice sits with the depth
because both say what a replay will walk; on the transport alone it could not be found or set until
a replay was playing.

### L11 · A replay walks every task over the plan, holds its end, and can be stepped
**Do.** Tile a two-matmul chain, inspect a task, and press **replay** beside "Across all N tasks".
Then press it on a family of more than 48 tasks. Pause it, step with ‹ and ›, drag the slider,
let it reach the end, press ▶, then **clear**. Start another, step the task with an arrow key,
then start another and switch to Dependencies.
**Expect.** Each frame lights a run of tasks on the family's tensor and what that run reads and
computes on the others, in the plan's solid fill, with the part the inspected task also reads at
full strength. The runs walked so far stay as a faint trail that grows as one stretch of the grid,
with no gaps; the other cards show only the active run. The line under the heading names the run
and its position (`Task Y (0, 2) · 3 of 16`, or `Tasks C (0, 0) to C (0, 20) · 1 of 48` on a long
family) and says the order is a listing, not an execution order. When the last run has played, the
replay holds it with the trail and ▶ plays again from the first run. Pausing, ‹, › and the slider
stop on a run and keep it on screen. **clear** fades the whole trail out at once and no faint region
is left on any card. Stepping the task, changing a tiling or leaving the view fades it out as it
stands, and the plan underneath is unchanged.
**replay** is disabled while the family is being evaluated, and on a plan large enough to wait for
it, **evaluate** is disabled while a replay is being prepared, with a tooltip saying why: the two
share one query lane, and asking for both made each cancel the other until the replay gave up with
no message. While a replay plays the inspected
task's own fill is faint and its producer outlines are gone, so the run is the strongest mark; on a
tiled tensor the run's producer tiles are outlined instead. Where a tiled tensor upstream has tasks of
its own, **depth** offers 1 to the plan's limit, and deeper than 1 the step is a producer task. In
`X → F → Y`, `A`, `Z = Y @ A` with Y and Z tiled 1×1, Z at depth 2 replays 64 steps, `Z (0, 0) ← Y (0, 0)`
first: each lights one Y tile, the one element of A it is multiplied against within that Z task
(`A[j, 0]`, not A's column), and fainter, the F and X elements the Y task reads. A step count past
the budget declines with a message naming a smaller depth. Before that, a depth whose steps over the
whole family pass a limit, while the inspected task's do not, replays that task only: the transport
reads `replay · C tasks feeding task Y (1, 0) only`, and the family's "?" says why
(`stepping all 64 Out tasks exceeds 65536 traversal steps`).
**Why.** The overlap is the element-level picture of the family's duplicate demand: the elements
two tasks both read. Every frame is a run of the declared tiling's tasks, exact for it or bounded,
so the picture and the figures beside it describe the same plan. An earlier version sampled one
task per stretch of a long family and settled into a faint union of the samples; the gaps in that
trail and the union left behind read as a scattered pattern that described no part of the plan.
Row-major order is how the grid is listed; read as a schedule it would claim one nobody declared.
An earlier version also cleared the trail on its own at the end, with no way to stop it, so a run
noticed late was gone before it could be read.
Deeper replays used to be declined whenever the family's steps passed a limit, which on a finely
tiled attention layer was every depth past 3, although one task's walk fit and is the question a
deeper replay answers. Narrowing to that task is said in the transport, since a replay that
silently covered one task would read as the whole family's.

Visual check on 2026-10-03 (D1a, headless Chromium): every case in D1a on a tile's range field,
and both popovers closed by an outside press. The shared-demand rows read the same way under
Dependencies (`A 2.00× demand · 512 B duplicate`, `B no duplicate demand`) and in a plan
(`A 16.00× demand · 120.0 KB duplicate`), and the reuse sweep's sampled figures carry `~`.

Visual check on 2026-10-02 (D8a, G4, headless Chromium): every case in D8a, each reproduced
before the change and passing after it - the detail slider, a card's slice slider and the source
editor each released by a press on a card; a mouse-picked example not reopened by ↓; `Alt + 1`
leaving the caret in a right-panel field; mouse collapse and expand leaving nothing focused; a
tabbed slider ringed and taking the arrows; Escape still closing a menu after a mouse choice in
it. In projection with a tensor tile narrower than `batch`, the live slider answered `]`.

Visual check on 2026-10-02 (E3a, G4a, headless Chromium): a `[batch, seq, head, dim]` tensor
with one tile drawn. A middle-click on the canvas and a right-drag on the header left the tile and
the view as they were. A right-click on the canvas opened the card's menu at the pointer without
drawing; inert presses and a wheel inside it left the view alone; choosing `seq` for the rows kept
the menu open, printed `rows seq · cols dim`, and moved the `head` slider onto the tile; swap
closed it. Shift+F10 on the focused name opened it below the name with focus inside, the arrows
walked it without moving the tile, and "draw default plane" returned focus to the name. A rank-1
card opened no menu. Light and dark themes both checked.

Visual check on 2026-10-02 (L8, L10, headless Chromium): the chain `X[256,128] → H → Y` with
P1 (`H` 64×128, `Y` 64×64), P2 (`H` fused) and `Y` at 64×128 as current. In the dark theme the
comparison table, the kept list and the fill on the fused `H` read clearly. The tooltip text was
read from every kept cell: a percentage against the current plan where it has a non-zero figure,
none where it has zero. A 2×2 tiling of `Y` (8192 tasks) named its count as over the budget, gave
no totals, and left the kept columns readable with `–` for the current plan. The view switch reads
Dependencies, Cost model, Plan.

Visual check on 2026-09-28 (L10, headless Chromium): `X[64,32] → H → Y` with `H` 16×32 and `Y`
16×16 kept as P1, `H` fused kept as P2, and `Y` at 16×32 as current: three columns at the default
panel width, **keep** disabled at two, and **restore** bringing back P1's tiling. Not checked
visually: the percentage tooltips, the dark theme, and a panel narrower than the default.

Visual check on 2026-09-28 (L2, L8, L9, headless Chromium): the chain `X[256,128] → H → Y` at the
default 16×16 tiles. With `H` and `Y` tiled, 640 tasks waited for **evaluate**, which then showed a
work line per tensor and the whole-plan rows. Clearing `H` showed `X` and `W1` labelled `of H`, `H`
under "Computed in this task", its band filled with no lattice and lit on the graph, and the plan
at 128 tasks with recomputed work. Not checked visually: pressing **tile** in the browser (covered
by a store test), the dark theme, and a plan past the budget.

Visual check on 2026-09-19 (section L): the two-matmul chain at 256, tiled 64×64 on both sides,
in light and dark; the plan lattice, producer outlines, the needs fill and the task tile were read
from screenshots. Also checked: 96×64 against 64×64 for partial use, a `gather` with unknown
indices for dashed outlines, rank-4 `Scores` with hidden axes at one task per batch and head, the
arrow keys with focus on the canvas and inside a tile-extents field, and a 1024-task family behind
**evaluate**. Not checked visually: the plan lattice and outlines below 50% zoom, and the
dependency matrix past a few hundred cells.

### L12 · A task can be traced to the inputs, and followed back
**Do.** Enter `X = Tensor(4, 4)`, `F = reshape(X, shape=[16])`, `Y = reshape(F, shape=[2, 8])`,
`A = Tensor(8, 4)`, `Z = matmul(Y, A)`. In the Plan view tile Y 1×1 and click Z (0, 0). Read
**Reads** and **Upstream, to the inputs**, point at its Y row, then click a Y producer. Tile F 4
and follow an F producer. Use the trail above the task heading, then Alt+←.
**Expect.** Reads lists Y (arg0) before A (arg1). A carries a `graph input` badge and no sentence.
Under Y, `requires 8/16 tasks`. Upstream reads level 1 `Y requires 8/16 tasks` and `A graph
input`, level 2 `X graph input` and `F fused, computed by the tasks producing those tiles`; with F
tiled, F becomes `requires 2/4 tasks` at level 2 and X moves to level 3. Pointing at the Y row
outlines those eight tiles on Y's card. Following a producer shows `Z (0, 0) › Y (0, 3)` above the
heading; each crumb returns to its task and drops the ones after it, and Alt+← returns to the last.
Clicking a tile on a card, stepping with the arrows, or undoing leaves the trail behind, and
clicking back onto the trail's task does not bring it back. In a gather with unknown indices, the
lineage row reads `requires ≤4/4 tasks` and its outlines stay dashed.
**Why.** Operand order is the operation's, not the alphabet's. A graph input needs naming, not
explaining. Following a producer is a step into a task's dependencies, so the way back has to be
kept, and the full breakdown relates an output task to the tasks of any tensor above it without
replaying a whole family: each level is the whole tiles the previous level's producers compute.



### L14 · Plan tile sizes are explicit and independent
**Do.** Open Plan without touching the canvas and type 100 for `M` in the fields at the bottom of the
canvas. Click a tile of another produced tensor and look at the fields again. Open **tile tensor**, select a produced tensor and
enter different non-power-of-two extents on its named axes. Apply, edit one axis, abandon another
with Escape, and try zero. Start replay and edit the tile again.
**Expect.** The canvas fields name one tensor: the inspected task's, or the graph's result before any
task is inspected. Any extent is accepted, not only powers of two, and only that tensor is set; the
ones it reads follow unless set by hand (L5b, L5d). The panel shows the same values. In the form, untouched axes follow the
proposal, typed axes keep their drafts and Escape returns each to the proposal. Creation applies all axes in one edit. Existing axis fields apply on Enter or blur,
invalid values stay marked, Escape restores the value, and other axes keep their extents. Edge
tasks shorten to the remaining elements. Retiling ends the old replay. Scalars need no axis fields.
**Why.** A planning quantity must be directly editable; a global density slider cannot express
independent tensor axes, and a replay must never show frames from another tiling.

### I9 · A narrow workspace preserves a usable canvas and source focus
**Do.** Focus the source editor, resize between 1280 and 760 px, collapse and reopen the source,
and resize the inspector with the keyboard after saving a wider panel preference.
**Expect.** At 760 px the source sits above the canvas, with the inspector beside both. The
canvas remains at least 300 px wide with the default panels. Focus and saved panel preferences
survive viewport changes. The source rail reopens it; its irrelevant width separator is hidden.
The inspector separator reports its rendered width and responds on the first arrow press.
**Why.** Three full-height columns squeeze the canvas and clip controls; stacking preserves
access to the source without automatically collapsing a focused editor or replacing preferences.


### L15 · Loop-order names remain distinct after fallback
**Do.** Compile `k = 3`, `N = 4`, operands `Tensor(k, N, N)` and
`Y = einsum("jkl,jkl->", A, B)`. Tile Y, focus and leave its loop-order field,
then reverse the order.
**Expect.** The axes read `j, k, l`, never `k, k, l`; the unchanged field is valid
and reversing it applies `l, k, j`. A preferred name that collides with a fallback
uses loop labels throughout. Capped-search caveats count candidate tile extents,
which may exceed the number of returned rows after pruning and row limits.
**Why.** Each typed axis must identify exactly one loop, and candidate counts must
not claim that pruned plans are displayed.
