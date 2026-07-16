# jlens — Jacobian lens for Mac

**See clues about what an AI is thinking — before it answers — on your own Mac.**

This project takes Anthropic's **Jacobian Lens** — a research tool that reads
"word clues" from inside a language model while it works — and makes it run on
Apple-silicon Macs, wrapped in a point-and-click explorer powered by a small
local model (Qwen3.5-4B). Everything runs on your machine.

![The Focus Test in the explorer: the word-clue list catches what Qwen was told to think about but never wrote](screenshots/focus-test.png)

🎥 **New to the idea?** Watch Anthropic's video
[The different levels of how Claude thinks](https://www.youtube.com/watch?v=rKV5JcALQoQ),
which explains the research this tool is built on — or read the
[paper](https://transformer-circuits.pub/2026/workspace/index.html).

## What you can try

Four guided experiments, written in plain language:

| Test | The question it answers |
|---|---|
| **Focus Test** | Can we tell what the AI is thinking about, even when it does not say it? |
| **Missing Step Test** | Can we catch a thinking step the AI never writes down? |
| **Early Answer Test** | Can we see the AI's answer before it says it? |
| **Silent Warning Test** | Can we catch a problem the AI notices but never mentions? |

The Missing Step tab also has a **cause-and-effect panel**: swap the "spider"
clue inside the model for "ant" and watch the answer change from 8 to 6 —
strong evidence the clue really shaped the answer. Every test also has a
Custom mode for trying your own prompts.

## Quick start

You need: an Apple-silicon Mac (M1 or newer, 16 GB memory recommended),
about 10 GB of free disk, and Python 3.10+.

```bash
git clone https://github.com/smartaces/jacobian-lens-for-mac.git
cd jacobian-lens-for-mac
uv sync                # or: python3 -m venv .venv && .venv/bin/pip install -e .
.venv/bin/python qwen_visualizer_app.py
```

Then open <http://127.0.0.1:8765> — the page works immediately, using saved
example results. No download, no account, no API key.

The first time you run something **live**, the app asks before downloading the
model (~9 GB, one time, cached forever after). Prefer to get the download out
of the way up front?

```bash
.venv/bin/python qwen_visualizer_app.py --download
```

The full explorer guide — including how each experiment works and how results
should be interpreted — is in
[QWEN_VISUALIZER_README.md](QWEN_VISUALIZER_README.md).

## Why this fork exists

[Anthropic's reference implementation](https://github.com/anthropics/jacobian-lens)
targets CUDA GPUs — its examples and walkthrough call `.cuda()` — and has no
Apple-silicon path. This fork exists to change that:

- runs the lens on Mac via **PyTorch MPS (Metal)**;
- adds the **local web explorer** with plain-language experiments;
- adds a **coordinate-swap intervention** module (the cause-and-effect test);
- loads the model and lens from **pinned mirrors**, so upstream changes cannot
  break or alter results.

This is an unofficial fork, not affiliated with Anthropic. The upstream repo
is a reference implementation — not maintained and not accepting
contributions — so improvements land here instead.

## The jlens library (upstream documentation)

The sections below are from the original project, for people who want to use
the library directly rather than through the explorer.

The Jacobian lens reads out what an internal activation is disposed to make
the model say. It linearly transports a residual-stream vector at any layer
and position into the final-layer basis, then decodes it with the model's own
unembedding into a ranked list of vocabulary tokens.

The transport is the average input–output Jacobian over a text corpus:

```
lens_l(h) = unembed( J_l @ h ), J_l = E[∂h_final / ∂h_l]
```

The expectation is over prompts, source positions, and all current-and-future
target positions in a generic web-text corpus; the precise estimator
(cotangents summed over target positions, then averaged over source positions)
is documented in the [`jlens.fitting`](jlens/fitting.py) module docstring.

### Install

```bash
pip install -e .
```

### Apply a pre-fitted lens

```python
import transformers, jlens

hf = transformers.AutoModelForCausalLM.from_pretrained("org/model").cuda()
tok = transformers.AutoTokenizer.from_pretrained("org/model")
model = jlens.from_hf(hf, tok)

lens = jlens.JacobianLens.from_pretrained("org/lens-repo", filename="model/lens.pt")
lens_logits, model_logits, _ = lens.apply(
    model, "Fact: The currency used in the country shaped like a boot is",
    positions=[-2])
for layer, logits in sorted(lens_logits.items()):
    print(layer, [tok.decode([t]) for t in logits[0].topk(5).indices])
```

(On a Mac, replace `.cuda()` with `.to("mps")` — see `mps_qwen_smoke.py` for a
complete working example.)

### Fit a lens on your own model

```python
lens = jlens.fit(model, prompts=my_prompts, checkpoint_path="out/ckpt.pt")
lens.save("out/jacobian_lens.pt")
```

The paper's lenses use 1000 sequences of 128 tokens from a pretraining-like
corpus. Quality saturates quickly (§9.3); ~100 prompts is usable. This is a
reference implementation and is not optimized; fitting time is dominated by
the model's own backward pass. Parallelize by running `fit()` on disjoint
slices and combining with `JacobianLens.merge()`.

### Walkthrough notebook

[`walkthrough.ipynb`](walkthrough.ipynb) is the end-to-end notebook: load a
model, load (or fit) a lens, apply it at a few layers, and render a slice
page.

Reading a slice page:

- Each cell shows the lens top-1 word at that (position, layer); the
  superscript is its rank over the full vocabulary.
- Click a cell to select a (position, layer) and pin its top-1 token; pinned
  tokens get rank-tracking charts and a rank heatmap.
- The bottom row (`L = n_layers − 1`) is the model's actual output.

## License and data

Code is released under the Apache License 2.0 — see [LICENSE](LICENSE).

The replication and lens-eval prompt sets in [`data/`](data/) are synthetic,
authored by Anthropic, and released under the same Apache License 2.0 as the
code. See the READMEs in [`data/experiments/`](data/experiments/) and
[`data/evaluations/`](data/evaluations/) for what each set contains.

The slice-vis pages use [d3](https://github.com/d3/d3) (ISC license), loaded
from the jsDelivr CDN with subresource integrity or inlined into
self-contained pages.

No model weights or text corpora are bundled. The explorer downloads
Qwen3.5-4B (Apache-2.0) and its pre-fitted lens (MIT) from pinned mirrors at
run time; models and datasets remain subject to their own licenses.
