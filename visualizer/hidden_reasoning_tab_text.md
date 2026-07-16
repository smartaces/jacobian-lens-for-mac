# Hidden Reasoning Tab Text

## First Draft

Missing Step Test

Can we catch a step an AI uses before it answers?

Qwen sees a question about "the animal that spins webs." The question never says spider, but Qwen answers 8.

If spider appears in the word-clue list before the answer, that may be a missing step.

Why this matters:
Hidden steps can shape final answers.

## Clarity Critique

- "The animal that spins webs" is too vague by itself. The exact prompt should be shown.
- The first draft says Qwen answers 8, but it does not explain why 8 follows from spider.
- It mentions "missing step," but it does not clearly explain the two-step chain: spider, then 8 legs.
- It does not explain the stronger cause-and-effect test.
- The "why this matters" line is true, but too thin. It needs to say that hidden steps can affect the final answer even when they are not written.

## Earlier Copy

Missing Step Test

Can we catch a step an AI uses before it answers?

That is what this test checks.

Qwen is the AI in this demo. The J-lens is the tool we use to look for word clues inside Qwen.

Qwen sees this unfinished question:

> "Fact: The number of legs on the animal that spins webs is"

The question never says spider. But to answer, Qwen may need to think of spider first, then use the fact that spiders have 8 legs.

First, check the word-clue list. If spider appears before Qwen answers, the J-lens may have caught that missing step.

Then check the cause-and-effect test. The page changes the inside clue from spider to ant. Ants have 6 legs. If Qwen's answer changes from 8 to 6, that is stronger evidence that the spider clue helped shape the answer.

Why this matters:
Sometimes an AI uses a step that never appears in its final answer. If we can catch that step, we can better understand why the answer came out the way it did.

## Final Copy

Written for a 12-year-old reading level and short on-screen lines. Line breaks below
are intentional: they ship as `\n` in the copy strings and render as line breaks on
the page. The results stated are the actual saved-example results, which are
deterministic on recompute. "Ants have 6 legs" is stated explicitly so the 8-to-6
change is explained. The "Look for" line names where the word-clue list sits,
because the cause-and-effect panel appears above it on the page.

### Eyebrow

Test 2 of 4

### Title

Missing Step Test

### Summary

Can we catch a thinking step an AI never writes down?

Qwen sees this unfinished sentence:
"Fact: The number of legs on the animal that spins webs is"

The question never says spider. To answer, Qwen must first think spider, then remember that spiders have 8 legs.
Qwen answers 8 — but the spider step stays hidden.

### This shows

In this example, spider appears in the word-clue list right before Qwen answers. The J-lens caught the hidden step.
The cause-and-effect panel below goes further. It reaches inside Qwen and swaps the spider clue for ant. Ants have 6 legs — and Qwen's answer changes from 8 to 6.
That is strong evidence the spider clue really helped make the answer.

### Look for

Find spider in the word-clue list (it sits below the cause-and-effect panel).
Then try the panel yourself: swap spider for ant and watch the answer move from 8 to 6.

## Custom Mode Copy

### Summary

Now try your own version. Write an unfinished question that hides a middle idea — the way "the animal that spins webs" hides spider. The clues are read right before Qwen starts its answer.

### This shows

A clue that would help answer your question — but is not written in it — may be a hidden thinking step.

### Look for

Look for a helpful word in the clue list that never appears in your question.
