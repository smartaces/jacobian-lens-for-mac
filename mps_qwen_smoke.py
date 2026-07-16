from __future__ import annotations

import torch
import transformers

import jlens


# Same pinned mirrors as qwen_visualizer_app.py; see the note there.
MODEL_NAME = "JamesBentley/Qwen3.5-4B-mirror"
LENS_REPO = "JamesBentley/jacobian-lens-mirror"
LENS_REVISION = "main"
LENS_FILE = (
    "qwen3.5-4b/jlens/Salesforce-wikitext/"
    "Qwen3.5-4B_jacobian_lens_n1000.pt"
)


def main() -> None:
    if not torch.backends.mps.is_available():
        raise RuntimeError("MPS is not available to this Python process")

    device = torch.device("mps")
    print(f"torch={torch.__version__} device={device}")

    hf_model = transformers.AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        dtype=torch.float16,
    ).to(device)
    tokenizer = transformers.AutoTokenizer.from_pretrained(MODEL_NAME)
    model = jlens.from_hf(hf_model, tokenizer, compile=False)
    print(model)

    lens = jlens.JacobianLens.from_pretrained(
        LENS_REPO,
        filename=LENS_FILE,
        revision=LENS_REVISION,
    )
    print(lens)

    prompt = "Fact: The currency used in the country shaped like a boot is"
    layers = [
        model.n_layers // 4,
        model.n_layers // 2,
        model.n_layers // 4 * 3,
        model.n_layers - 2,
    ]
    lens_logits, model_logits, _ = lens.apply(
        model,
        prompt,
        layers=layers,
        positions=[-2],
    )

    def top5(logits: torch.Tensor) -> list[str]:
        return [tokenizer.decode([int(t)]) for t in logits[0].topk(5).indices]

    for layer in layers:
        print(f"L{layer:>3} J-lens: {top5(lens_logits[layer])}")
    print(f"model:       {top5(model_logits)}")


if __name__ == "__main__":
    main()
