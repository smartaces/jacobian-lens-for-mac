# Lightweight Jacobian Lens Visualizer Plan

## Scope

Use the already-tested small setup:

- Model: `Qwen/Qwen3.5-4B`
- Lens: `neuronpedia/jacobian-lens`, revision `qwen-n1000`
- Runtime: local Mac MPS via PyTorch
- Goal: a lightweight Neuronpedia-style readout, not a full clone of Neuronpedia

Do not target the larger `qwen3.6-27b` page yet.

## What The Visualizer Should Show

For a user-supplied prompt, show how the model's internal layers point toward output tokens.

Minimum useful display:

- Prompt tokens across the top
- Model layers down the side
- Per cell: the top Jacobian-lens token prediction for that layer/token position
- Hover or click detail: top `k` predicted tokens, scores/ranks, and decoded token text
- Final model row: actual final-layer predictions for comparison

Good first default:

- Position mode: all prompt tokens, plus final next-token position if practical
- Layer mode: selected layers first, then optional all layers
- `top_k`: 5
- Max prompt length: 64 or 128 tokens to keep the display fast and readable

## Data Pipeline

Create a small exporter script later, for example:

```text
export_jlens_view.py
```

Inputs:

- Prompt text
- Layers to inspect
- Token positions to inspect
- `top_k`
- Output JSON path

Output JSON shape:

```json
{
  "model": "Qwen/Qwen3.5-4B",
  "lens": "neuronpedia/jacobian-lens/qwen-n1000",
  "prompt": "Fact: The currency used in the country shaped like a boot is",
  "tokens": [
    {"index": 0, "id": 123, "text": "Fact"}
  ],
  "layers": [
    {
      "index": 24,
      "positions": [
        {
          "token_index": 10,
          "top": [
            {"token": " shaped", "token_id": 456, "rank": 1, "score": 12.3}
          ]
        }
      ]
    }
  ],
  "final_model": {
    "positions": []
  }
}
```

Use the existing `jacobian-lens` APIs first:

- Start with `JacobianLens.apply(...)` for a simple proof of data export.
- Use the repo's visualization utilities later if they give better all-token/all-layer slices.

## UI Shape

Keep the first visualizer static and boring in a good way:

- A single local HTML page
- A JSON file loaded into the page
- No server required unless browser file-loading rules get annoying
- Dense table/grid layout, closer to an inspection tool than a landing page

Suggested controls:

- Prompt selector
- Layer filter
- Token position filter
- `top_k` selector
- Toggle: Jacobian lens vs final model comparison

Suggested cell behavior:

- Default cell shows the top token.
- Color intensity shows confidence/score.
- Click opens a small detail panel with the top `k` tokens.

## Jspace Investigator Integration

Treat the visualizer as a data view first.

The investigator should not need to know how to run the model directly at first. A clean split:

1. Exporter produces JSON from Qwen + Jacobian lens.
2. Investigator reads JSON.
3. Investigator renders a token/layer grid.

Later, the investigator can call the exporter itself for new prompts.

## Local Model Storage

The current model is already downloaded in the normal Hugging Face cache:

```text
~/.cache/huggingface/hub/models--Qwen--Qwen3.5-4B
```

For a repeatable local workflow, a cleaner later step would be to save or snapshot the model into:

```text
<repo>/models/Qwen3.5-4B
```

Then the exporter can load from that explicit local path instead of relying on cache lookup.

## LM Studio Model Compatibility

Short answer: sometimes, but usually not for this Jacobian-lens workflow.

If an LM Studio model is a Hugging Face Transformers folder with files like:

- `config.json`
- `tokenizer.json`
- `model.safetensors` or sharded `model-00001-of-000xx.safetensors`

then it may be loadable directly with `transformers.from_pretrained(local_path)`.

If the LM Studio model is a `.gguf` file, then it is not directly useful for this `jacobian-lens` workflow. GGUF models are optimized for llama.cpp-style inference. They are good for chat and generation, but this project needs PyTorch/Hugging Face internals: residual streams, layers, hooks, and matching unembedding behavior.

Important distinction:

- LM Studio can serve chat completions from GGUF models.
- Jacobian lens needs access inside the model.
- A chat server API usually cannot provide the hidden layer activations needed here.

Best path for this visualizer:

- Use the already-working Hugging Face `Qwen/Qwen3.5-4B` local cache or an explicit local Transformers copy.
- Do not use LM Studio GGUF files for the first version.

## Milestones

1. Define JSON schema for one prompt.
2. Export one prompt with selected layers and top 5 tokens.
3. Render a static HTML grid from that JSON.
4. Add hover/click detail for top token candidates.
5. Add prompt/layer controls.
6. Wire the JSON view into jspace investigator.

## Risks

- Full all-token/all-layer views can get large, so start with short prompts.
- First model load is slow even when weights are local.
- MPS support works for the tested path, but some advanced operations may still fall back or be slower than CUDA.
- GGUF/LM Studio models are not a good fit unless converted back to a compatible Transformers layout, which is not the recommended first path.

