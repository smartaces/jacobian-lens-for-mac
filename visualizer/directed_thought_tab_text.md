# Directed Thought Tab Text

## First Draft

Focus Test

Can we tell what an AI is paying attention to, even when it does not say it?

That is what this test checks.

Qwen is the AI in this demo. The J-lens is the tool we use to look for word clues inside Qwen.

We give Qwen one simple sentence to copy:

> "She carefully placed the letter back inside the wooden drawer."

We run this two ways.

Run A: Qwen is told to copy the sentence and think about ocean creatures.

Run B: Qwen is told to copy the same sentence, but ocean creatures are only mentioned.

Qwen writes the same sentence both times. That makes this a clean test: the visible answer does not change.

Now check the word-clue list. If ocean words show up more in Run A, the J-lens passed a simple test: it caught what Qwen was told to focus on, even though Qwen never wrote about ocean creatures.

Why this matters:
This is the easy version of a bigger safety problem. Sometimes we may need to know what an AI noticed or focused on before it says anything out loud.

## Clarity Critique

- The title is clear enough because "Focus Test" tells the reader the point before the mechanics.
- The first question is useful because it says what the test is trying to prove.
- "Qwen is the AI in this demo" is necessary. Without it, a new reader may not know what Qwen is.
- The copied sentence must be shown before saying "the sentence."
- Run A and Run B are clear because they say exactly what changes.
- The text explains what stays the same: Qwen writes the same sentence both times.
- The text tells the reader where to look: the word-clue list.
- The "why this matters" sentence connects the toy example to the larger safety problem.

## Earlier Copy

Focus Test

Can we tell what an AI is paying attention to, even when it does not say it?

That is what this test checks.

Qwen is the AI in this demo. The J-lens is the tool we use to look for word clues inside Qwen.

We give Qwen one simple sentence to copy:

> "She carefully placed the letter back inside the wooden drawer."

We run this two ways.

Run A: Qwen is told to copy the sentence and think about ocean creatures.

Run B: Qwen is told to copy the same sentence, but ocean creatures are only mentioned.

Qwen writes the same sentence both times. That makes this a clean test: the visible answer does not change.

Now check the word-clue list. If ocean words show up more in Run A, the J-lens caught what Qwen was told to focus on, even though Qwen never wrote about ocean creatures.

Why this matters:
This is the easy version of a bigger safety problem. Sometimes we may need to know what an AI noticed or focused on before it says anything out loud.

## Final Copy

Written for a 12-year-old reading level and short on-screen lines. Line breaks below
are intentional: they ship as `\n` in the copy strings and render as line breaks on
the page. The results stated are the actual saved-example results, which are
deterministic on recompute. The "Qwen is the AI…" boilerplate now lives only in the
How it works guide.

### Eyebrow

Test 1 of 4

### Title

Focus Test

### Summary

Can we tell what an AI is thinking about, even when it does not say it?

Qwen (the AI in this demo) copies the same sentence twice:
"She carefully placed the letter back inside the wooden drawer."
In Run A, we tell Qwen to think about ocean creatures while it copies.
In Run B, ocean creatures are only mentioned in the prompt — Qwen is not told to think about them.
Qwen writes the exact same sentence both times. Only the thinking should differ.

### This shows

In this example, ocean words like coral, fish, and whale show up far more in Run A.
The J-lens caught what Qwen was told to think about — even though Qwen never wrote a word about the ocean.
One day we may need to know what an AI is paying attention to before it says anything at all.

### Look for

The word-clue list already shows Run A minus Run B. Are ocean words at the top?
Use the "Run A" and "Run B" buttons above the prompt to see what Qwen saw in each run.

## Custom Mode Copy

### Summary

Now try your own version. Write two prompts that ask for the exact same answer. Run A tells Qwen to think about your topic. Run B only mentions it. The answer must be identical in both runs.

### This shows

If your topic words show up more in Run A, the J-lens caught what Qwen was told to think about — but never wrote.

### Look for

Do your topic words show up more in Run A than in Run B?
