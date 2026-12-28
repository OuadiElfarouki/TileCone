# First-use sessions: the five 1.0 journeys

A script for watching someone who has never used TileCone attempt the five journeys that define
1.0. The browser suite (`npm run test:e2e`) already checks that the mechanics work. These sessions
check something it cannot: whether a person, unaided, reaches the right conclusion from what the
screen shows.

## What counts as a pass

A journey passes when the participant completes it **without help** and **explains the result
correctly in their own words**. Completing the steps but explaining the result wrongly is a fail:
it means the screen showed something that misled them, which is worse than something they could
not find.

The panel states some findings in words. Reading one aloud is not an explanation: the questions
below ask for a reason or a prediction that is not on the screen when they are asked. Trying the
prediction in the app is fine, as long as they say why it came out that way.

Record for each journey: completed unaided, completed after a hint, or not completed; whether the
explanation was correct; the time taken; and where they hesitated or went wrong.

## Setup

- **Participant:** familiar with matrix multiplication and tiling as ideas; has not used TileCone.
  One person per session, about 45 minutes.
- **Browser:** a fresh profile or private window, so no autosaved workspace greets them. Open the
  app at its start page.
- **Recording:** screen and voice, with consent. Ask them to think aloud.
- **Materials:** this page for you; the starting sources below, ready to paste. Do not show them
  the README, the example comments, or this page.
- **Avoid the experiment examples as starting points.** Their source comments state the answers
  ("33.55M of its 100.66M FLOPs are recomputed"). Use the plain sources below instead.

## How to moderate

- Read each task aloud as written, then stop talking.
- Do not name controls, point at the screen, or confirm a guess. If asked "is this right?", reply
  "what do you think it shows?"
- Give a hint only after two minutes of no progress, and log it. The hints are listed per
  journey, and each one is weaker than the answer.
- After each journey, ask the explanation question exactly as written.

## Journey 1: widen a GEMM tile

**Start:** open the example **Plain GEMM**. A tile of C is already selected.

**Task:** "Make this tile wider. Then tell me what the wider tile needs that the original did
not."

**Ask:** "Why did one input need nothing new? What would have changed if you had made the tile
taller instead?"

**Pass:** they widen the tile and say that A needs nothing new because a wider tile of C uses more
columns of B but the same rows of A, and that a taller one would need more rows of A and nothing
new of B. After the range in the tile's row is edited, the rows under **What it needs** read
`unchanged` for A and give the bytes B gained, so the observation alone is not a pass.

**Watch for:** whether they find the range field; what they make of a second tile, since dragging
on C adds one rather than replacing the first, and the panel then describes the two together;
whether they notice the marks and what `was` refers to; confusing footprint with work, since the
wider tile still does more arithmetic.

**Hint:** "The tile's row in the right panel says which part of C it covers."

## Journey 2: reuse shading

**Start:** continue from journey 1, or reopen **Plain GEMM**.

**Task:** "Show on the canvas how often each element of A is used by this tile."

**Ask:** "What exactly does the number on A's card count? Would the colour tell you if that
number doubled?"

**Pass:** they turn on the shading from the "Operand reuse in this tile" figures and say the count
is how many outputs of the matmul *within this tile* read each element of A: once per column of
the tile. They also say the colour is relative to the result, so the badge's number is what
compares across tiles.

**Watch for:** reading the count as memory loads or as reuse across the whole graph; expecting the
colour to darken when the tile grows; whether they find the `uses N` badge on the card.

**Hint:** "The figures under Operand reuse can be clicked."

## Journey 3: fuse an MLP intermediate

**Start:** paste and run this source, then open the **Plan** tab:

```
X = Tensor(256, 128, dtype=float16)
W1 = Parameter(128, 512, dtype=float16)
W2 = Parameter(512, 128, dtype=float16)

H = matmul(X, W1)
Y = matmul(H, W2)
```

**Task:** "Divide Y into 64×64 tasks, with H written to memory. Keep that plan. Then fuse H into
Y's tasks, tell me what changed, and bring back the first plan."

**Ask**, before they restore: "Would tasks twice as tall, 128×64, get rid of the extra work? What
about tasks half as wide, 64×32?"

**Pass:** they tile Y, keep the plan, fuse H, find the `recomputed` FLOPs, and restore the kept plan
with **restore**. They answer that taller tasks change nothing, because the tasks repeating rows of H
sit side by side in one row band, and that narrower ones make it worse, because more tasks then share
a band. The figures are 33.55M recomputed FLOPs at 64×64 and at 128×64, and 100.66M at 64×32. The
panel under the kept plans names two tasks that compute the same part of H and the width that would
put both in one task, so repeating that sentence is not a pass.

**Watch for:** finding where tiling is entered; whether "fuse" is understood as "compute inside the
consumer" rather than "delete"; whether the kept-plan comparison and the sentence under it are
noticed, and believed; whether they can say which figure got worse; whether a step marked `over`
draws them away from the task, since the chunk offered beside it is not part of this journey.

**Hint:** "Beside H in the plan's list of tensors there is a button that changes how it is
produced."

## Journey 4: change a dimension, read a warning, recover

**Start:** paste and run this source:

```
M = 32
K = 64
N = 64
A = Tensor(M, K, dtype=float16)
B = Tensor(N, 32, dtype=float16)
C = matmul(A, B)
```

**Task (part 1):** "The editor is telling you something about this program. What does it mean?
Then change N to 96 and run it."

**Task (part 2), once it fails:** "Get back to a program that works, in the way you think is
right."

**Ask:** "Why did the program work before, and what is the right way to say what you meant?"

**Pass:** they read the warning as "this only works because K and N happen to be equal",
predict or observe the error when N changes, and recover. A full pass is rewriting B's first axis
as `K` (or a derived symbol), not only setting N back. Along the way, they understand that the
canvas kept the last working graph while the source was broken.

**Watch for:** whether the warning reads as a problem or as noise; whether they click the warning
to find the code; what they do after editing makes a diagnostic out of date ("Edited since this
run"); whether they find the parameter controls under the editor.

**Hint:** "The warning names two expressions. Which one did you mean the matmul to share?"

## Journey 5: share and reproduce

**Start:** the state at the end of journey 3 (a plan with a kept alternative), or any journey's
end state.

**Task:** "Prepare a link to this exact view for a colleague. Open it as they would and tell me whether
anything is different."

**Pass:** they use **share**, open the link in a second browser or private window, and confirm the
source, tiles and their colours, plan and kept plans, and card sizes are the same.

**Watch for:** whether they expect the link to carry unrun edits (it carries the last built source
only; a workspace file from **export** keeps the draft too); whether they notice that a fresh window has nothing autosaved, so the link alone
restored the view.

**Hint:** "There is a control beside run."

## Optional PyTorch journey: Attention

Run separately from the five 1.0 journeys. After `uv sync --project python`
(see [the Python package](../python/README.md#development)), prepare a file from the repository
root before the session.

```sh
PYTHONPATH=python/tests uv run --project python python - <<'PYTHON'
import torch, tilecone
from fixtures import MultiHead

model = MultiHead(64, 4).eval()
tilecone.capture(model, (torch.ones(2, 16, 64),)).save("attention.tc")
PYTHON
```

At 1440×900, ask the participant to open `attention.tc` and leave the graph fitted.

> Which cards are Q, K and V? What are their shapes? Which parts does the selected output need?
> Predict what changes if you move the selection down four rows, then if you double its width.

**Pass.** Without zooming or help, the participant can read the cards and their shapes and trace
the three projections to `permute_dims_1`, `_2` and `_3`, each shaped `[2, 4, 16, 16]`.
For `add_4[0, 0:4, 0:16]`, only batch zero contributes. All four heads need Q rows 0–3 and every
row of K and V because each query attends to every key and combines all the values. Moving down
shifts only the Q rows. Widening the selection adds no Q, K or V elements because the output
projection already mixes every head and feature.

Record where the participant hesitates, especially over generated names and folded operations.
If stuck, suggest following `k_weight` to its projection and record that help separately.

## Session scorecard

Copy this table to a private note for each participant. Use a session code, the build revision,
date and viewport size. Keep recordings and identifying details out of the repository. Ask the
participant to open the shared link themselves in a private window. No message needs to be sent.

| Journey | Unaided / hinted / incomplete | Explanation correct? | Time | First hesitation, prediction or misunderstanding |
| --- | --- | --- | --- | --- |
| 1. Widen a GEMM tile | | | | |
| 2. Explain reuse shading | | | | |
| 3. Fuse and restore | | | | |
| 4. Recover from a dimension error | | | | |
| 5. Reproduce a workspace | | | | |

After scoring the five journeys, optionally ask the participant to bring the 128 KB step of a
64×64 Plain GEMM plan within 99 KB, undo the change and find other plans. Record whether they
discover the suggested chunk and **explore alternatives**. Keep this observation separate from
the five pass criteria.

## After the session

Ask, and note the answers verbatim:

1. "What would you use this for?"
2. "Where did you not trust what it showed you?"
3. "What did you expect to be able to do that you could not?"

## Reading the results

- **The same hesitation in two or more sessions** is a design problem in that journey. Fix the
  screen before adding anything new.
- **Completed but explained wrongly** points at wording or encoding: a label, a legend, a figure
  that suggests the wrong reading. These are the most valuable findings.
- **A hint that unblocks everyone** names something that should be visible without it.
- **Feature requests** go on a list for after 1.0. Five passing journeys define 1.0; they do not
  need to grow.
