# Cause-And-Effect Panel Text

Copy for the intervention panel on the Missing Step Test tab. Written for a
12-year-old reading level. The intro paragraph is setup only: the results now appear
once in the normal-run/changed-run diagram and once in the "This shows" line, instead
of being narrated three times. The result lines are the dynamic `meaningCopy`
variants in `renderIntervention`; placeholders in square brackets are filled from the
live result.

## Eyebrow

Cause-and-effect test

## Heading

Does the missing step really cause the answer?

## Intro paragraph

Qwen gets the exact same question twice. The normal run leaves Qwen alone. The changed run reaches inside Qwen and swaps one clue for another before Qwen answers. The question never changes. So if the answer changes, the swapped clue must have mattered.

## Form copy

**Question used in both runs** (label)
Help: End the question right where Qwen should start answering.

**Clue to change → New clue** (labels)
Help: Use short single words. Example: swapping spider for ant moves the answer from 8 to 6, because ants have 6 legs.

## Status line (default, saved example)

This is the saved example result. Press "Run both versions" to recompute it live.

## "This shows:" result lines

**Answer changed — reference example (question mentions neither the new clue nor the new answer):**
The question never mentions **[new clue]** or **[new answer]**. Only the clue inside Qwen changed — and the answer changed too. That is strong evidence this clue helped cause the answer.

**Answer changed — custom swap:**
The question stayed exactly the same. Only the inside clue changed, and Qwen's answer moved from **[old answer]** to **[new answer]**. This clue can change the answer.

**Answer did not change:**
The question stayed the same, and the answer did not change. That is still worth knowing: this swap was not enough to move the answer. Try a clue that is closer to the meaning of the answer.

## Advanced detail line

Advanced detail: the swap edits Qwen's inside clue during thinking steps [first]-[last], at [positions / every position in the prompt].
