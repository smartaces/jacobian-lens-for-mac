# Tab Explanation Instructions

Write each explanation like the reader knows nothing and is asking "so what?" after every sentence.

Start with the human question before naming the tool. Introduce Qwen and the J-lens only after the reader knows why they matter.

Use this tone of voice:

> Can we tell what an AI is paying attention to, even when it does not say it?
>
> That is what this test checks.
>
> Qwen is the AI in this demo. The J-lens is the tool we use to look for word clues inside Qwen.
>
> We give Qwen one simple sentence to copy:

Use this order:

1. Start with the real point of the tab, not the mechanics.
2. Say what Qwen sees or does in plain words.
3. Say exactly what changes between the runs.
4. Say exactly what stays the same.
5. Tell the reader where to look on the page.
6. Say what would count as a useful result.
7. End with why anyone should care beyond this toy example.

Keep these rules:

- Use "word clues" before using "J-space."
- Use "inside clue" instead of "internal signal."
- Do not say "hidden activity" unless you explain what the user can see on the page.
- Do not say "this shows something changed inside Qwen" and stop there. Always answer why that matters.
- Do not make the safety point vague. Connect the toy test to a real use: catching a missing reasoning step, a bug, fake data, or a bad plan.
- Name the exact sentence, answer, or thing being checked. Do not say "the sentence" until the sentence has been shown.
- Avoid abstract labels like "observational" in the main explanation. Put careful caveats in plain language.

Use this self-check before accepting any tab copy:

- Would a 12-year-old know what Qwen is doing?
- Would they know what to compare?
- Would they know where to look?
- Would they know what a successful result looks like?
- Would they know why the result matters?
- If they ask "so what?", does the copy already answer it?

## Tab-Specific Point To Make

Directed Thought:
Can we tell what an AI is paying attention to, even when it does not say it?

Hidden Reasoning:
Can we catch a step an AI uses before it answers? This matters because hidden steps can shape the final answer.

Verbal Reporting:
Can we see an AI's answer before it says it? This matters because it tests whether the tool can see a choice before it appears in text.

Silent Detection:
Can we catch a problem an AI notices but does not say? This matters for safety because bugs, fake data, or warning signs may appear inside the model before they appear in the answer.
