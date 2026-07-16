# Qwen J-space Explorer

This local explorer applies Anthropic's Jacobian Lens to `Qwen/Qwen3.5-4B`
on Apple MPS.

The model and lens download automatically on the first live run, from mirrors
pinned under the project owner's Hugging Face account so upstream changes
cannot break or alter results: [`JamesBentley/Qwen3.5-4B-mirror`](https://huggingface.co/JamesBentley/Qwen3.5-4B-mirror)
(Apache-2.0, mirrored from `Qwen/Qwen3.5-4B` at `851bf6e8`) and
[`JamesBentley/jacobian-lens-mirror`](https://huggingface.co/JamesBentley/jacobian-lens-mirror)
(MIT, mirrored from `neuronpedia/jacobian-lens` at `16a01f30`). Both are
public; no Hugging Face account or token is needed.

It includes four model-derived experiments:

- Directed thought: focus on ocean creatures versus a mention-only control.
- Hidden reasoning: the unspoken `spider` step in a question answered with `8`,
  followed by a real `spider`-to-`ant` intervention that changes the answer to `6`.
- Verbal reporting: a pre-answer readout compared with Qwen's chosen sport.
- Silent detection: an `IndexError` readout while the visible reply remains `OK`.

The page opens with saved results, so no model load is required until a user
chooses **Recompute live** or runs the editable cause-and-effect experiment.

The **How it works** tab gives a plain-language explanation of the response,
J-space concepts, best rank, Focus instruction, Mention-only control, and the
four experiment types. It also distinguishes between simply reading Qwen's
activity and changing that activity to test cause and effect.

Each experiment also has an **Example | Custom** switch. Custom runs use the
same local Qwen model and lens, but keep the protocol-specific controls:

- Directed thought compares two prompts against one identical supplied response.
- Hidden reasoning reads the final position of a prompt before Qwen generates a short response.
- Verbal reporting hides Qwen's generated response until the readout has been inspected.
- Silent detection holds the visible response fixed and analyses an exact input passage.

Custom inputs and the latest result are retained while switching between tabs.
They remain in browser memory only and are cleared when the page is reloaded.

In Directed Thought, the **Focus instruction** tells Qwen to actively hold a
topic in mind while copying the response. The **Mention-only control** includes
the same topic words but does not tell Qwen to focus on them. Because the
visible response is identical, the difference view highlights readouts
associated with the focus instruction rather than merely seeing the topic in
the prompt.

## Run

From this repository:

```bash
.venv/bin/python qwen_visualizer_app.py
```

Then open:

```text
http://127.0.0.1:8765/
```

The page opens instantly on saved example results — no download or model load
is needed to explore every tab.

The first time you run anything live (Run it live, a custom experiment, or the
cause-and-effect swap), the page asks before downloading the model (~9 GB) and
lens (~0.4 GB). They are cached once in `~/.cache/huggingface` and reused for
every later run. To do that download deliberately up front instead:

```bash
.venv/bin/python qwen_visualizer_app.py --download
```

Once the download is cached, you can add `--offline` to force local-only use.
The first fresh live run also loads Qwen into memory; later runs reuse that
loaded runtime.

Recomputation is deterministic: the same exact prompt produces the same result.
The interface displays the local completion time to confirm that a fresh
calculation finished.

Custom runs are never loaded from saved demo data. Clicking **Run custom
experiment** always performs a fresh local MPS analysis.

## Regenerate Saved Results

```bash
.venv/bin/python qwen_visualizer_app.py \
  --offline \
  --export-demos visualizer/qwen_demos.json
```

## What The Page Shows

The primary view contains the experiment prompt, Qwen's visible response, and
concept rows showing where words become readable across model layers. Each row
includes its best vocabulary rank and exact layer-position evidence.

Hidden Reasoning and Verbal Reporting display Qwen's actual generated short
answer. Their J-space view remains a single snapshot taken immediately
before that response begins; it is not recomputed for every generated token.
Directed Thought and Silent Detection show a fixed supplied response that is
analysed with teacher forcing.

The directed-thought result displays the difference between focus and control.
The other experiments display direct Jacobian-lens readouts over their selected
prompt or response positions.

Hidden Reasoning also contains a separate cause-and-effect panel. The normal
run answers `8`. The intervention exchanges the J-lens coordinates for
`spider` and `ant` across layers 12 through 28 and all prompt positions, while
leaving the rest of the residual activation unchanged. With the same prompt,
Qwen then answers `6`.

That panel is interactive. It shows the exact question sent to Qwen and lets
the user edit the question, the internal word to replace, and its replacement.
**Run both versions** performs a fresh normal run and a fresh changed run on
the local model. Short single-token words work best; for example, changing
`spider` to `dog` changes the same test answer from `8` to `4` on the included
Qwen model.

The collapsed **Advanced grid** contains the complete layer-by-position view.
It initially shows only analysed positions; **All prompt positions** restores
the full matrix. The final row is Qwen's actual model output rather than a
Jacobian transport.

## Interpretation

Directed Thought, Verbal Reporting, Silent Detection, and the ordinary concept
list in Hidden Reasoning are observational. They show information that the
lens can read, but do not prove that this information caused Qwen's response.

The `spider`-to-`ant` swap is different. It changes the internal signal and
checks whether the answer changes. The prompt contains neither `ant` nor `6`,
so the observed `8`-to-`6` change is evidence that the swapped signal had a
causal role in the answer. It remains one controlled example, not proof that
every word shown by the lens is used by Qwen.

The intervention follows the coordinate-swap method described by the
[Jacobian Lens paper](https://transformer-circuits.pub/2026/workspace/index.html)
and the repository's `data/experiments/README.md`.

## LM Studio Note

LM Studio `.gguf` models are not directly usable here. The Jacobian Lens needs
the Hugging Face/PyTorch model internals, including residual-stream activations
and individual transformer layers.
