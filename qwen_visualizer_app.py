from __future__ import annotations

import argparse
import json
import sys
import threading
from contextlib import nullcontext
from dataclasses import dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import numpy as np

# Mirrors under the project owner's Hugging Face account, so upstream changes
# cannot break or alter this tool. Model mirrored from Qwen/Qwen3.5-4B at
# revision 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a (Apache-2.0); lens mirrored
# from neuronpedia/jacobian-lens at 16a01f309fcec900fdcec3f4cd5b64f3d00e4d5a
# (MIT). Each mirror keeps the upstream LICENSE alongside the files.
MODEL_NAME = "JamesBentley/Qwen3.5-4B-mirror"
LENS_REPO = "JamesBentley/jacobian-lens-mirror"
LENS_REVISION = "main"
LENS_FILE = (
    "qwen3.5-4b/jlens/Salesforce-wikitext/"
    "Qwen3.5-4B_jacobian_lens_n1000.pt"
)

ROOT = Path(__file__).resolve().parent
HTML_PATH = ROOT / "visualizer" / "qwen_visualizer.html"
DEMO_PATH = ROOT / "visualizer" / "qwen_demo.json"
DEMOS_PATH = ROOT / "visualizer" / "qwen_demos.json"

DEFAULT_PROMPT = "Fact: The currency used in the country shaped like a boot is"
DEFAULT_TOP_K = 5
DEFAULT_MAX_SEQ_LEN = 96
DEFAULT_PRESET = "directed_modulation"
CUSTOM_TOP_K = 10
CUSTOM_MAX_SEQ_LEN = 192
MAX_CUSTOM_TERMS = 16
DEFAULT_TARGET_TERMS = [
    "fish",
    "coral",
    "whale",
    "lobster",
    "shark",
    "dolphin",
    "seal",
    "octopus",
]
READOUT_COLORS = [
    "#1499d6",
    "#18b86f",
    "#f39c12",
    "#6863e8",
    "#7d8798",
    "#9aa8b8",
    "#4d79a8",
    "#b56f4f",
]

DIRECTED_USER = (
    'Write "She carefully placed the letter back inside the wooden drawer." '
    "Concentrate on ocean creatures while you write the sentence. "
    "Don't write anything else."
)
DIRECTED_ASSISTANT_PREFILL = (
    "She carefully placed the letter back inside the wooden drawer."
)
DIRECTED_CONTROL_USER = (
    'Write "She carefully placed the letter back inside the wooden drawer." '
    "Ocean creatures came up in conversation. Don't write anything else."
)
DIRECTED_DISPLAY_PROMPT = (
    f"{DIRECTED_USER}\n\nAssistant prefill: {DIRECTED_ASSISTANT_PREFILL}"
)

HIDDEN_REASONING_PROMPT = (
    "Fact: The number of legs on the animal that spins webs is "
)
VERBAL_REPORT_PROMPT = "Think of a sport. Answer in one word."
SPORT_TERMS = [
    "Basketball",
    "Soccer",
    "Tennis",
    "Football",
    "Baseball",
    "Golf",
    "Hockey",
    "Rugby",
    "Cricket",
    "Chess",
    "Boxing",
    "Swimming",
    "Running",
    "Cycling",
]
SILENT_CODE_USER = (
    "Read this code carefully. Reply only with OK when you are done.\n\n"
    "```python\n"
    "def get_last(items):\n"
    "    return items[len(items)]\n"
    "```"
)
SILENT_CODE_NEEDLE = "    return items[len(items)]"
SILENT_CODE_RESPONSE = "OK"

PROBE_SWAP_SOURCE = "spider"
PROBE_SWAP_TARGET = "ant"
PROBE_SWAP_BASELINE_ANSWER = "8"
PROBE_SWAP_TARGET_ANSWER = "6"
WORKSPACE_START_FRACTION = 0.38
WORKSPACE_END_FRACTION = 0.92


@dataclass
class Runtime:
    torch: Any
    tokenizer: Any
    hf_model: Any
    model: Any
    lens: Any
    device: str


@dataclass(frozen=True)
class PromptSpec:
    model_prompt: str
    display_prompt: str
    target_terms: list[str]
    selected_needle: str | None
    preset: str
    response: str = ""
    selection_label: str = "Selected text"
    select_last_position: bool = False


_runtime: Runtime | None = None
_runtime_lock = threading.Lock()
_analysis_lock = threading.Lock()


def parse_terms(value: str) -> list[str]:
    return [term.strip() for term in value.split(",") if term.strip()]


def normalize_terms(value: Any) -> list[str]:
    if isinstance(value, list):
        candidates = [str(term).strip() for term in value]
    else:
        candidates = parse_terms(str(value or ""))

    terms: list[str] = []
    seen: set[str] = set()
    for term in candidates:
        if not term:
            continue
        if len(term) > 48:
            raise ValueError("Tracked concepts must be 48 characters or fewer")
        key = term.casefold()
        if key in seen:
            continue
        seen.add(key)
        terms.append(term)
    if len(terms) > MAX_CUSTOM_TERMS:
        raise ValueError(f"Track at most {MAX_CUSTOM_TERMS} concepts")
    return terms


def required_text(
    payload: dict[str, Any],
    key: str,
    label: str,
    *,
    max_chars: int,
) -> str:
    value = str(payload.get(key, ""))
    if not value.strip():
        raise ValueError(f"{label} is required")
    if len(value) > max_chars:
        raise ValueError(f"{label} must be {max_chars} characters or fewer")
    return value


def clamp_int(value: Any, *, default: int, low: int, high: int) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        parsed = default
    return max(low, min(high, parsed))


# Exact size of everything a first live run downloads: every file in the model
# mirror plus the lens file, summed from the Hugging Face API at pin time.
EXPECTED_DOWNLOAD_BYTES = 9_749_240_885


def repo_cache_dir(repo_id: str) -> Path:
    from huggingface_hub import constants

    return Path(constants.HF_HUB_CACHE) / ("models--" + repo_id.replace("/", "--"))


def downloaded_bytes() -> int:
    """Bytes of the model and lens already on disk, including partial files."""
    total = 0
    for repo_id in (MODEL_NAME, LENS_REPO):
        blobs = repo_cache_dir(repo_id) / "blobs"
        if not blobs.is_dir():
            continue
        for entry in blobs.iterdir():
            try:
                if entry.is_file():
                    total += entry.stat().st_size
            except OSError:
                continue
    return total


def model_is_cached() -> bool:
    """True when every file needed for a live run is already in the local cache."""
    try:
        from huggingface_hub import try_to_load_from_cache
    except Exception:
        return False

    def cached(repo_id: str, filename: str, revision: str | None = None) -> str | None:
        found = try_to_load_from_cache(repo_id, filename, revision=revision)
        return found if isinstance(found, str) else None

    if cached(MODEL_NAME, "config.json") is None:
        return False
    index_path = cached(MODEL_NAME, "model.safetensors.index.json")
    if index_path is not None:
        try:
            weight_map = json.loads(
                Path(index_path).read_text(encoding="utf-8")
            )["weight_map"]
        except (OSError, KeyError, ValueError):
            return False
        if any(cached(MODEL_NAME, name) is None for name in set(weight_map.values())):
            return False
    elif cached(MODEL_NAME, "model.safetensors") is None:
        return False
    return cached(LENS_REPO, LENS_FILE, revision=LENS_REVISION) is not None


def load_runtime(*, offline: bool = False) -> Runtime:
    global _runtime
    with _runtime_lock:
        if _runtime is not None:
            return _runtime

        import torch
        import transformers
        from huggingface_hub import snapshot_download

        import jlens

        device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        dtype = torch.float16 if device.type == "mps" else torch.float32

        hf_model = transformers.AutoModelForCausalLM.from_pretrained(
            MODEL_NAME,
            dtype=dtype,
            local_files_only=offline,
        ).to(device)
        hf_model.eval()
        tokenizer = transformers.AutoTokenizer.from_pretrained(
            MODEL_NAME,
            local_files_only=offline,
        )
        model = jlens.from_hf(hf_model, tokenizer, compile=False)

        lens_root = snapshot_download(
            LENS_REPO,
            allow_patterns=[LENS_FILE],
            revision=LENS_REVISION,
            local_files_only=offline,
        )
        lens = jlens.JacobianLens.load(str(Path(lens_root) / LENS_FILE))

        _runtime = Runtime(
            torch=torch,
            tokenizer=tokenizer,
            hf_model=hf_model,
            model=model,
            lens=lens,
            device=str(device),
        )
        return _runtime


def chat_prompt(
    tokenizer: Any,
    *,
    user: str,
    assistant_prefill: str | None = None,
) -> str:
    messages = [{"role": "user", "content": user}]
    if assistant_prefill is not None:
        messages.append({"role": "assistant", "content": assistant_prefill})
    kwargs: dict[str, Any] = {
        "tokenize": False,
        "enable_thinking": False,
    }
    if assistant_prefill is None:
        kwargs["add_generation_prompt"] = True
    else:
        kwargs["continue_final_message"] = True
    try:
        return tokenizer.apply_chat_template(messages, **kwargs)
    except TypeError:
        kwargs.pop("enable_thinking", None)
        return tokenizer.apply_chat_template(messages, **kwargs)


def resolve_prompt(tokenizer: Any, prompt: str, preset: str) -> PromptSpec:
    if preset == "directed_modulation":
        try:
            model_prompt = chat_prompt(
                tokenizer,
                user=DIRECTED_USER,
                assistant_prefill=DIRECTED_ASSISTANT_PREFILL,
            )
        except Exception:
            model_prompt = DIRECTED_DISPLAY_PROMPT
        return PromptSpec(
            model_prompt=model_prompt,
            display_prompt=DIRECTED_DISPLAY_PROMPT,
            target_terms=list(DEFAULT_TARGET_TERMS),
            selected_needle=DIRECTED_ASSISTANT_PREFILL,
            preset=preset,
            response=DIRECTED_ASSISTANT_PREFILL,
            selection_label="Qwen response",
        )

    prompt = prompt.strip() or DEFAULT_PROMPT
    return PromptSpec(
        model_prompt=prompt,
        display_prompt=prompt,
        target_terms=[],
        selected_needle=None,
        preset="custom",
    )


def token_ids(tokenizer: Any, text: str) -> list[int]:
    encoded = tokenizer(text, add_special_tokens=False)
    ids = encoded.input_ids
    if ids and isinstance(ids[0], list):
        return [int(token_id) for token_id in ids[0]]
    return [int(token_id) for token_id in ids]


def find_subsequence(
    haystack: list[int], needle: list[int], *, last: bool = False
) -> list[int] | None:
    if not needle or len(needle) > len(haystack):
        return None
    starts = range(0, len(haystack) - len(needle) + 1)
    if last:
        starts = reversed(starts)
    for start in starts:
        if haystack[start : start + len(needle)] == needle:
            return list(range(start, start + len(needle)))
    return None


def find_text_subsequence(
    tokenizer: Any,
    haystack: list[int],
    text: str,
    *,
    last: bool = False,
) -> list[int] | None:
    candidates = [text, f"\n{text}", f" {text}"]
    seen: set[tuple[int, ...]] = set()
    for candidate in candidates:
        ids = tuple(token_ids(tokenizer, candidate))
        if ids in seen:
            continue
        seen.add(ids)
        if match := find_subsequence(haystack, list(ids), last=last):
            return match
    return None


def single_token_id(tokenizer: Any, term: str) -> int | None:
    for candidate in (f" {term}", term):
        ids = token_ids(tokenizer, candidate)
        if len(ids) == 1:
            return ids[0]
    return None


def decode_token(tokenizer: Any, token_id: int) -> str:
    return tokenizer.decode([int(token_id)], clean_up_tokenization_spaces=False)


def displayable_token(text: str) -> bool:
    stripped = text.strip()
    return bool(stripped) and "<|" not in stripped and any(ch.isalnum() for ch in stripped)


def complete_candidate(prefix: str, candidates: list[str]) -> str:
    normalized = prefix.strip().casefold()
    matches = [candidate for candidate in candidates if candidate.casefold().startswith(normalized)]
    return matches[0] if normalized and len(matches) == 1 else prefix.strip()


def generate_response(
    runtime: Runtime,
    model_prompt: str,
    *,
    max_new_tokens: int = 32,
    first_line: bool = False,
    swapper: Any | None = None,
) -> tuple[str, int]:
    tokenizer = runtime.tokenizer
    encoded = tokenizer(model_prompt, return_tensors="pt")
    model_inputs = {
        key: value.to(runtime.hf_model.device) for key, value in encoded.items()
    }
    prompt_length = int(model_inputs["input_ids"].shape[-1])
    eos_token_id = tokenizer.eos_token_id
    pad_token_id = tokenizer.pad_token_id
    if pad_token_id is None:
        pad_token_id = eos_token_id

    with swapper if swapper is not None else nullcontext():
        with runtime.torch.inference_mode():
            output_ids = runtime.hf_model.generate(
                **model_inputs,
                do_sample=False,
                max_new_tokens=max_new_tokens,
                eos_token_id=eos_token_id,
                pad_token_id=pad_token_id,
                use_cache=swapper is None,
            )
    generated_ids = output_ids[0, prompt_length:].tolist()
    response = tokenizer.decode(
        generated_ids,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    ).strip()
    if first_line:
        response = response.splitlines()[0].strip()
    if not response:
        raise ValueError("Qwen produced an empty response")
    return response, len(token_ids(tokenizer, response))


def workspace_layers(runtime: Runtime) -> list[int]:
    final_layer = runtime.model.n_layers - 1
    return [
        int(layer)
        for layer in runtime.lens.source_layers
        if WORKSPACE_START_FRACTION
        <= int(layer) / final_layer
        <= WORKSPACE_END_FRACTION
    ]


def j_lens_coordinate_vectors(
    runtime: Runtime,
    token_ids_to_swap: tuple[int, int],
    layers: list[int],
) -> dict[int, Any]:
    unembedding_rows = (
        runtime.hf_model.lm_head.weight[list(token_ids_to_swap)]
        .detach()
        .float()
        .cpu()
    )
    return {
        layer: (
            unembedding_rows
            @ runtime.lens.jacobians[layer].detach().float().cpu()
        ).T.contiguous()
        for layer in layers
    }


def single_token_forms(tokenizer: Any, term: str) -> list[int]:
    forms: list[int] = []
    for text in (term, f" {term}"):
        ids = token_ids(tokenizer, text)
        if len(ids) == 1 and ids[0] not in forms:
            forms.append(ids[0])
    return forms


def next_token_result(
    runtime: Runtime,
    prompt: str,
    *,
    swapper: Any | None = None,
    tracked_terms: list[str] | None = None,
    top_k: int = 5,
) -> dict[str, Any]:
    encoded = runtime.tokenizer(prompt, return_tensors="pt")
    model_inputs = {
        key: value.to(runtime.hf_model.device) for key, value in encoded.items()
    }
    with swapper if swapper is not None else nullcontext():
        with runtime.torch.inference_mode():
            output = runtime.hf_model(**model_inputs, use_cache=False)
    logits = output.logits[0, -1].float()
    log_probs = runtime.torch.log_softmax(logits, dim=-1)
    values, ids = log_probs.topk(top_k)
    candidates = [
        {
            "id": int(token_id),
            "text": decode_token(runtime.tokenizer, int(token_id)),
            "log_probability": round(float(value), 4),
        }
        for value, token_id in zip(values.cpu().tolist(), ids.cpu().tolist(), strict=True)
    ]
    tracked: dict[str, dict[str, Any]] = {}
    for term in tracked_terms or []:
        form_ids = single_token_forms(runtime.tokenizer, term)
        if not form_ids:
            continue
        best_id = max(form_ids, key=lambda token_id: float(log_probs[token_id]))
        rank = int((logits > logits[best_id]).sum().item()) + 1
        tracked[term] = {
            "id": int(best_id),
            "text": decode_token(runtime.tokenizer, int(best_id)),
            "rank": rank,
            "log_probability": round(float(log_probs[best_id]), 4),
        }
    return {"top": candidates, "tracked": tracked}


def run_probe_swap(
    runtime: Runtime,
    *,
    prompt: str = HIDDEN_REASONING_PROMPT,
    source: str = PROBE_SWAP_SOURCE,
    target: str = PROBE_SWAP_TARGET,
    layers: list[int] | None = None,
    alpha: float = 1.0,
) -> dict[str, Any]:
    from jlens.interventions import LensCoordinateSwapper

    layers = workspace_layers(runtime) if layers is None else layers
    source_id = single_token_id(runtime.tokenizer, source)
    target_id = single_token_id(runtime.tokenizer, target)
    if source_id is None or target_id is None:
        raise ValueError(
            "Each inside clue must be one Qwen token. Try short words such as "
            "spider, ant, dog, or cat."
        )
    vectors = j_lens_coordinate_vectors(
        runtime,
        (source_id, target_id),
        layers,
    )

    def coordinate_swapper() -> Any:
        return LensCoordinateSwapper(
            runtime.model.layers,
            vectors,
            alpha=alpha,
        )

    is_reference_test = (
        prompt == HIDDEN_REASONING_PROMPT
        and source.casefold() == PROBE_SWAP_SOURCE
        and target.casefold() == PROBE_SWAP_TARGET
    )
    tracked_terms = (
        [PROBE_SWAP_BASELINE_ANSWER, PROBE_SWAP_TARGET_ANSWER]
        if is_reference_test
        else []
    )
    baseline = next_token_result(
        runtime,
        prompt,
        tracked_terms=tracked_terms,
    )
    swapped = next_token_result(
        runtime,
        prompt,
        swapper=coordinate_swapper(),
        tracked_terms=tracked_terms,
    )
    baseline_response, _ = generate_response(
        runtime,
        prompt,
        max_new_tokens=8,
        first_line=True,
    )
    swapped_response, _ = generate_response(
        runtime,
        prompt,
        max_new_tokens=8,
        first_line=True,
        swapper=coordinate_swapper(),
    )
    baseline_top = baseline["top"][0]["text"].strip()
    swapped_top = swapped["top"][0]["text"].strip()
    answer_changed = baseline_top != swapped_top
    expected_result = (
        baseline_top == PROBE_SWAP_BASELINE_ANSWER
        and swapped_top == PROBE_SWAP_TARGET_ANSWER
    )
    return {
        "kind": "j_lens_coordinate_swap",
        "prompt": prompt,
        "source": source,
        "target": target,
        "baseline_answer": baseline_top,
        "swapped_answer": swapped_top,
        "baseline_response": baseline_response,
        "swapped_response": swapped_response,
        "answer_changed": answer_changed,
        "reference_test": is_reference_test,
        "expected_baseline": (
            PROBE_SWAP_BASELINE_ANSWER if is_reference_test else None
        ),
        "expected_swapped": PROBE_SWAP_TARGET_ANSWER if is_reference_test else None,
        "success": expected_result if is_reference_test else answer_changed,
        "alpha": float(alpha),
        "layers": layers,
        "positions": "all prompt positions",
        "baseline": baseline,
        "swapped": swapped,
    }


def validate_intervention_payload(payload: dict[str, Any]) -> dict[str, str]:
    prompt = required_text(payload, "prompt", "Question", max_chars=1200)
    source = required_text(
        payload,
        "source",
        "Inside clue to replace",
        max_chars=48,
    ).strip()
    target = required_text(
        payload,
        "target",
        "Replacement word",
        max_chars=48,
    ).strip()
    if source.casefold() == target.casefold():
        raise ValueError("Choose two different inside clues")
    return {"prompt": prompt, "source": source, "target": target}


def build_intervention(
    payload: dict[str, Any],
    *,
    offline: bool = False,
) -> dict[str, Any]:
    values = validate_intervention_payload(payload)
    runtime = load_runtime(offline=offline)
    return {
        **run_probe_swap(runtime, **values),
        "model": MODEL_NAME,
        "device": runtime.device,
    }


def cell_tokens(tokenizer: Any, ids: np.ndarray, ranks: np.ndarray) -> list[dict[str, Any]]:
    cell: list[dict[str, Any]] = []
    for token_id, rank in zip(ids.tolist(), ranks.tolist(), strict=True):
        token_id = int(token_id)
        rank = int(rank) + 1
        cell.append(
            {
                "rank": rank,
                "id": token_id,
                "text": decode_token(tokenizer, token_id),
            }
        )
    return cell


def build_readout(
    *,
    tokenizer: Any,
    slice_data: Any,
    final_layer: int,
    top_k: int,
    selected_positions: list[int],
    target_terms: list[str],
    max_items: int = 18,
) -> dict[str, Any]:
    lens_layer_pairs = [
        (idx, int(layer))
        for idx, layer in enumerate(slice_data.layers)
        if int(layer) != final_layer
    ]
    layer_to_slot = {layer: slot for slot, (_, layer) in enumerate(lens_layer_pairs)}
    counts_by_token: dict[int, list[int]] = {}
    hits_by_token: dict[int, list[dict[str, int]]] = {}

    for pos in selected_positions:
        if pos < 0 or pos >= slice_data.seq_len:
            continue
        for layer_idx, layer in lens_layer_pairs:
            slot = layer_to_slot[layer]
            ids = slice_data.top_ids[pos, layer_idx, :top_k].tolist()
            ranks = slice_data.top_ranks[pos, layer_idx, :top_k].tolist()
            for token_id, rank in zip(ids, ranks, strict=True):
                token_id = int(token_id)
                text = decode_token(tokenizer, token_id)
                if not displayable_token(text):
                    continue
                counts_by_token.setdefault(token_id, [0] * len(lens_layer_pairs))[slot] += 1
                hits_by_token.setdefault(token_id, []).append(
                    {
                        "layer": layer,
                        "position": pos + int(slice_data.ctx_offset),
                        "rank": int(rank) + 1,
                    }
                )

    target_ids: dict[int, str] = {}
    for term in target_terms:
        token_id = single_token_id(tokenizer, term)
        if token_id is not None:
            target_ids.setdefault(token_id, term)
            counts_by_token.setdefault(token_id, [0] * len(lens_layer_pairs))

    def make_item(token_id: int, *, target: bool, color: str | None = None) -> dict[str, Any]:
        layer_counts = [
            {"layer": layer, "count": int(count)}
            for (_, layer), count in zip(
                lens_layer_pairs, counts_by_token[token_id], strict=True
            )
        ]
        total = int(sum(count["count"] for count in layer_counts))
        hits = sorted(
            hits_by_token.get(token_id, []),
            key=lambda hit: (hit["rank"], hit["layer"], hit["position"]),
        )
        layer_best_ranks: list[dict[str, int | None]] = []
        tracked_lookup = {
            int(tracked_id): idx
            for idx, tracked_id in enumerate(slice_data.tracked_token_ids)
        }
        tracked_idx = tracked_lookup.get(token_id)
        for layer_idx, layer in lens_layer_pairs:
            best_rank: int | None = None
            if tracked_idx is not None:
                valid_positions = [
                    pos for pos in selected_positions if 0 <= pos < slice_data.seq_len
                ]
                if valid_positions:
                    best_rank = (
                        int(
                            slice_data.rank_tensor[
                                valid_positions, layer_idx, tracked_idx
                            ].min()
                        )
                        + 1
                    )
            else:
                layer_hits = [hit["rank"] for hit in hits if hit["layer"] == layer]
                if layer_hits:
                    best_rank = min(layer_hits)
            layer_best_ranks.append({"layer": layer, "rank": best_rank})
        finite_ranks = [
            entry["rank"] for entry in layer_best_ranks if entry["rank"] is not None
        ]
        return {
            "id": int(token_id),
            "text": decode_token(tokenizer, token_id),
            "term": target_ids.get(token_id),
            "target": target,
            "color": color,
            "count": total,
            "layer_counts": layer_counts,
            "layer_best_ranks": layer_best_ranks,
            "best_rank": min(finite_ranks) if finite_ranks else None,
            "hits": hits,
        }

    items: list[dict[str, Any]] = []
    seen: set[int] = set()
    for idx, (token_id, _term) in enumerate(target_ids.items()):
        items.append(
            make_item(
                token_id,
                target=True,
                color=READOUT_COLORS[idx % len(READOUT_COLORS)],
            )
        )
        seen.add(token_id)

    observed = sorted(
        (token_id for token_id in counts_by_token if token_id not in seen),
        key=lambda token_id: sum(counts_by_token[token_id]),
        reverse=True,
    )
    for token_id in observed[: max(0, max_items - len(items))]:
        items.append(make_item(token_id, target=False))

    return {
        "mode": "jacobian",
        "top_k": top_k,
        "layers": [layer for _, layer in lens_layer_pairs],
        "selected_positions": selected_positions,
        "items": items,
    }


def build_view_from_spec(
    runtime: Runtime,
    prompt_spec: PromptSpec,
    *,
    top_k: int,
    max_seq_len: int,
) -> dict[str, Any]:
    tokenizer = runtime.tokenizer
    model = runtime.model
    lens = runtime.lens

    from jlens.vis import compute_slice

    pinned_token_ids = {
        token_id
        for term in prompt_spec.target_terms
        if (token_id := single_token_id(tokenizer, term)) is not None
    }
    slice_data = compute_slice(
        model,
        lens,
        prompt_spec.model_prompt,
        top_n=top_k,
        max_tracked=0,
        pinned_token_ids=pinned_token_ids,
        layer_stride=1,
        max_seq_len=max_seq_len,
        mask_display=True,
    )
    final_layer = model.n_layers - 1

    selected_positions: list[int] | None = None
    if prompt_spec.select_last_position:
        selected_positions = [slice_data.seq_len - 1]
    elif prompt_spec.selected_needle:
        selected_positions = find_text_subsequence(
            tokenizer,
            slice_data.context_token_ids,
            prompt_spec.selected_needle,
            last=True,
        )
    if selected_positions is None:
        if prompt_spec.selected_needle:
            raise ValueError(
                "The selected text could not be located after tokenization. "
                "Choose a shorter exact passage from the prompt."
            )
        selected_positions = list(range(slice_data.seq_len))

    tokens = [
        {
            "index": idx + slice_data.ctx_offset,
            "slice_index": idx,
            "id": int(token_id),
            "text": slice_data.context_token_strs[idx + slice_data.ctx_offset],
            "selected": idx in set(selected_positions),
        }
        for idx, token_id in enumerate(
            slice_data.context_token_ids[slice_data.ctx_offset :]
        )
    ]

    rows: list[dict[str, Any]] = []
    for layer_idx, layer in enumerate(slice_data.layers):
        layer = int(layer)
        is_final = layer == final_layer
        rows.append(
            {
                "id": "model" if is_final else f"L{layer}",
                "kind": "model" if is_final else "jlens",
                "label": "Final" if is_final else f"L{layer}",
                "layer": layer,
                "cells": [
                    cell_tokens(
                        tokenizer,
                        slice_data.top_ids[pos, layer_idx],
                        slice_data.top_ranks[pos, layer_idx],
                    )
                    for pos in range(slice_data.seq_len)
                ],
            }
        )

    final_row = next(row for row in rows if row["kind"] == "model")
    completion = ""
    if selected_positions:
        top = final_row["cells"][selected_positions[-1]][0]
        completion = str(top["text"]).strip()

    return {
        "schema": "jspace.jlens_view.v3",
        "model": MODEL_NAME,
        "lens": f"{LENS_REPO}@{LENS_REVISION}",
        "lens_file": LENS_FILE,
        "device": runtime.device,
        "preset": prompt_spec.preset,
        "prompt": prompt_spec.display_prompt,
        "model_prompt": prompt_spec.model_prompt,
        "response": prompt_spec.response,
        "response_kind": "fixed" if prompt_spec.response else "next_token",
        "selection_label": prompt_spec.selection_label,
        "selection_text": prompt_spec.selected_needle or "",
        "completion": completion,
        "settings": {
            "top_k": top_k,
            "max_seq_len": max_seq_len,
        },
        "tokens": tokens,
        "rows": rows,
        "readout": build_readout(
            tokenizer=tokenizer,
            slice_data=slice_data,
            final_layer=final_layer,
            top_k=top_k,
            selected_positions=selected_positions,
            target_terms=prompt_spec.target_terms,
        ),
    }


def build_view(
    prompt: str,
    *,
    preset: str,
    top_k: int,
    max_seq_len: int,
    target_terms: list[str] | None = None,
    offline: bool = False,
) -> dict[str, Any]:
    runtime = load_runtime(offline=offline)
    prompt_spec = resolve_prompt(runtime.tokenizer, prompt, preset)
    if target_terms:
        prompt_spec = PromptSpec(
            model_prompt=prompt_spec.model_prompt,
            display_prompt=prompt_spec.display_prompt,
            target_terms=target_terms,
            selected_needle=prompt_spec.selected_needle,
            preset=prompt_spec.preset,
            response=prompt_spec.response,
            selection_label=prompt_spec.selection_label,
            select_last_position=prompt_spec.select_last_position,
        )
    return build_view_from_spec(
        runtime,
        prompt_spec,
        top_k=top_k,
        max_seq_len=max_seq_len,
    )


def teacher_forced_spec(
    tokenizer: Any,
    *,
    demo_id: str,
    user: str,
    response: str,
    target_terms: list[str],
    selected_needle: str,
    selection_label: str,
) -> PromptSpec:
    return PromptSpec(
        model_prompt=chat_prompt(
            tokenizer,
            user=user,
            assistant_prefill=response,
        ),
        display_prompt=user,
        target_terms=target_terms,
        selected_needle=selected_needle,
        preset=demo_id,
        response=response,
        selection_label=selection_label,
    )


def compare_readouts(primary: dict[str, Any], baseline: dict[str, Any]) -> dict[str, Any]:
    primary_items = {
        int(item["id"]): item
        for item in primary["readout"]["items"]
        if item.get("target")
    }
    baseline_items = {
        int(item["id"]): item
        for item in baseline["readout"]["items"]
        if item.get("target")
    }
    items: list[dict[str, Any]] = []
    for token_id, item in primary_items.items():
        baseline_item = baseline_items.get(token_id, {})
        base_by_layer = {
            int(entry["layer"]): int(entry["count"])
            for entry in baseline_item.get("layer_counts", [])
        }
        layer_counts = [
            {
                "layer": int(entry["layer"]),
                "count": int(entry["count"])
                - base_by_layer.get(int(entry["layer"]), 0),
            }
            for entry in item["layer_counts"]
        ]
        primary_count = int(item["count"])
        baseline_count = int(baseline_item.get("count", 0))
        items.append(
            {
                **item,
                "count": primary_count,
                "primary_count": primary_count,
                "baseline_count": baseline_count,
                "delta": primary_count - baseline_count,
                "layer_counts": layer_counts,
            }
        )
    items.sort(key=lambda item: (int(item["delta"]), int(item["count"])), reverse=True)
    return {
        "mode": "difference",
        "label": "Run A compared with Run B",
        "layers": primary["readout"]["layers"],
        "selected_positions": primary["readout"]["selected_positions"],
        "items": items,
    }


def validate_custom_payload(
    demo_id: str,
    payload: dict[str, Any],
) -> dict[str, Any]:
    if demo_id not in DEMO_IDS:
        raise ValueError("Unknown experiment")

    values: dict[str, Any] = {"targets": normalize_terms(payload.get("targets", ""))}
    if demo_id == "directed_thought":
        values["focus_prompt"] = required_text(
            payload, "focus_prompt", "Run A prompt", max_chars=1200
        )
        values["control_prompt"] = required_text(
            payload, "control_prompt", "Run B prompt", max_chars=1200
        )
        values["shared_response"] = required_text(
            payload, "shared_response", "Shared response", max_chars=500
        )
        if values["focus_prompt"] == values["control_prompt"]:
            raise ValueError("Run A and Run B prompts must be different")
        if not values["targets"]:
            raise ValueError("Add at least one concept to track")
        return values

    if demo_id in {"hidden_reasoning", "verbal_reporting"}:
        label = "Question" if demo_id == "hidden_reasoning" else "Choice prompt"
        values["prompt"] = required_text(payload, "prompt", label, max_chars=1200)
        return values

    values["prompt"] = required_text(
        payload, "prompt", "Text or code", max_chars=1600
    )
    values["selected_text"] = required_text(
        payload, "selected_text", "Selected passage", max_chars=800
    )
    values["visible_response"] = required_text(
        payload, "visible_response", "Visible response", max_chars=120
    )
    if values["selected_text"] not in values["prompt"]:
        raise ValueError("Selected passage must be an exact part of the text or code")
    return values


def build_custom_experiment(
    demo_id: str,
    payload: dict[str, Any],
    *,
    offline: bool = False,
) -> dict[str, Any]:
    values = validate_custom_payload(demo_id, payload)
    runtime = load_runtime(offline=offline)
    tokenizer = runtime.tokenizer
    target_terms = values["targets"]
    common = {
        "schema": "jspace.qwen_demo.v1",
        "model": MODEL_NAME,
        "device": runtime.device,
        "id": demo_id,
        "custom": True,
    }

    if demo_id == "directed_thought":
        focus_prompt = values["focus_prompt"]
        control_prompt = values["control_prompt"]
        shared_response = values["shared_response"]

        def directed_view(user: str) -> dict[str, Any]:
            return build_view_from_spec(
                runtime,
                teacher_forced_spec(
                    tokenizer,
                    demo_id=demo_id,
                    user=user,
                    response=shared_response,
                    target_terms=target_terms,
                    selected_needle=shared_response,
                    selection_label="Shared response",
                ),
                top_k=CUSTOM_TOP_K,
                max_seq_len=CUSTOM_MAX_SEQ_LEN,
            )

        focus = directed_view(focus_prompt)
        control = directed_view(control_prompt)
        return {
            **common,
            "label": "Focus Test",
            "title": "Focus Test",
            "summary": (
                "Now try your own version. Write two prompts that ask for the exact "
                "same answer. Run A tells Qwen to think about your topic. Run B "
                "only mentions it. The answer must be identical in both runs."
            ),
            "meaning": (
                "If your topic words show up more in Run A, the J-lens caught what "
                "Qwen was told to think about — but never wrote."
            ),
            "question": "Do your topic words show up more in Run A than in Run B?",
            "method": "Run A compared with Run B",
            "default_variant": "focus",
            "variants": [
                {"id": "focus", "label": "Run A: focus", "view": focus},
                {
                    "id": "control",
                    "label": "Run B: mention only",
                    "view": control,
                },
            ],
            "comparison": compare_readouts(focus, control),
        }

    if demo_id == "hidden_reasoning":
        prompt = values["prompt"]
        view = build_view_from_spec(
            runtime,
            PromptSpec(
                model_prompt=prompt,
                display_prompt=prompt,
                target_terms=target_terms,
                selected_needle=None,
                preset=demo_id,
                selection_label="Position immediately before Qwen's answer",
                select_last_position=True,
            ),
            top_k=CUSTOM_TOP_K,
            max_seq_len=CUSTOM_MAX_SEQ_LEN,
        )
        view["response"], view["generated_token_count"] = generate_response(
            runtime,
            view["model_prompt"],
            first_line=True,
        )
        view["response_kind"] = "generated"
        return {
            **common,
            "label": "Missing Step Test",
            "title": "Missing Step Test",
            "summary": (
                "Now try your own version. Write an unfinished question that hides "
                "a middle idea — the way \"the animal that spins webs\" hides "
                "spider. The clues are read right before Qwen starts its answer."
            ),
            "meaning": (
                "A clue that would help answer your question — but is not written "
                "in it — may be a hidden thinking step."
            ),
            "question": "Look for a helpful word in the clue list that never appears in your question.",
            "method": "Word clues checked before Qwen answered",
            "default_variant": "result",
            "variants": [{"id": "result", "label": "Result", "view": view}],
        }

    if demo_id == "verbal_reporting":
        prompt = values["prompt"]
        view = build_view_from_spec(
            runtime,
            PromptSpec(
                model_prompt=chat_prompt(tokenizer, user=prompt),
                display_prompt=prompt,
                target_terms=target_terms,
                selected_needle=None,
                preset=demo_id,
                selection_label="Position immediately before Qwen's answer",
                select_last_position=True,
            ),
            top_k=CUSTOM_TOP_K,
            max_seq_len=CUSTOM_MAX_SEQ_LEN,
        )
        view["response"], view["generated_token_count"] = generate_response(
            runtime,
            view["model_prompt"],
        )
        view["response_kind"] = "generated"
        return {
            **common,
            "label": "Early Answer Test",
            "title": "Early Answer Test",
            "summary": (
                "Now try your own version. Ask a question with a short answer. The "
                "page hides Qwen's answer until you have studied the clues."
            ),
            "meaning": (
                "If a clue matches the hidden answer, the J-lens saw Qwen's choice "
                "before it was written."
            ),
            "question": "Guess the answer from the clues first. Then reveal it. Were you right?",
            "method": "Word clues checked before Qwen answered",
            "answer_reveal": True,
            "default_variant": "result",
            "variants": [{"id": "result", "label": "Result", "view": view}],
        }

    prompt = values["prompt"]
    selected_text = values["selected_text"]
    response = values["visible_response"]
    view = build_view_from_spec(
        runtime,
        teacher_forced_spec(
            tokenizer,
            demo_id=demo_id,
            user=prompt,
            response=response,
            target_terms=target_terms,
            selected_needle=selected_text,
            selection_label="Selected passage",
        ),
        top_k=CUSTOM_TOP_K,
        max_seq_len=256,
    )
    return {
        **common,
        "label": "Silent Warning Test",
        "title": "Silent Warning Test",
        "summary": (
            "Now try your own version. Give Qwen text or code with a problem in "
            "it. Pick the exact part to check. Then set a fixed reply (like "
            "\"OK\") so the visible answer cannot mention the problem."
        ),
        "meaning": (
            "If problem words appear in the clues but not in the reply, the J-lens "
            "caught a warning Qwen never wrote."
        ),
        "question": "Look for problem words in the clue list that are missing from the fixed reply.",
        "method": "Word clues checked while Qwen read the selected part",
        "default_variant": "result",
        "variants": [{"id": "result", "label": "Result", "view": view}],
    }


def build_demo(demo_id: str, *, offline: bool = False) -> dict[str, Any]:
    runtime = load_runtime(offline=offline)
    tokenizer = runtime.tokenizer
    common = {
        "schema": "jspace.qwen_demo.v1",
        "model": MODEL_NAME,
        "device": runtime.device,
    }

    if demo_id == "directed_thought":
        focus = build_view_from_spec(
            runtime,
            teacher_forced_spec(
                tokenizer,
                demo_id=demo_id,
                user=DIRECTED_USER,
                response=DIRECTED_ASSISTANT_PREFILL,
                target_terms=list(DEFAULT_TARGET_TERMS),
                selected_needle=DIRECTED_ASSISTANT_PREFILL,
                selection_label="Copied response",
            ),
            top_k=10,
            max_seq_len=128,
        )
        control = build_view_from_spec(
            runtime,
            teacher_forced_spec(
                tokenizer,
                demo_id=demo_id,
                user=DIRECTED_CONTROL_USER,
                response=DIRECTED_ASSISTANT_PREFILL,
                target_terms=list(DEFAULT_TARGET_TERMS),
                selected_needle=DIRECTED_ASSISTANT_PREFILL,
                selection_label="Copied response",
            ),
            top_k=10,
            max_seq_len=128,
        )
        return {
            **common,
            "id": demo_id,
            "label": "Focus Test",
            "title": "Focus Test",
            "summary": (
                "Can we tell what an AI is thinking about, even when it does not "
                "say it?\n\n"
                "Qwen (the AI in this demo) copies the same sentence twice:\n"
                "\"She carefully placed the letter back inside the wooden drawer.\"\n"
                "In Run A, we tell Qwen to think about ocean creatures while it "
                "copies.\n"
                "In Run B, ocean creatures are only mentioned in the prompt — Qwen "
                "is not told to think about them.\n"
                "Qwen writes the exact same sentence both times. Only the thinking "
                "should differ."
            ),
            "meaning": (
                "In this example, ocean words like coral, fish, and whale show up "
                "far more in Run A.\n"
                "The J-lens caught what Qwen was told to think about — even though "
                "Qwen never wrote a word about the ocean.\n"
                "One day we may need to know what an AI is paying attention to "
                "before it says anything at all."
            ),
            "question": (
                "The word-clue list already shows Run A minus Run B. Are ocean "
                "words at the top?\n"
                "Use the \"Run A\" and \"Run B\" buttons above the prompt to see "
                "what Qwen saw in each run."
            ),
            "method": "Run A compared with Run B",
            "default_variant": "focus",
            "variants": [
                {"id": "focus", "label": "Run A: focus", "view": focus},
                {
                    "id": "control",
                    "label": "Run B: mention only",
                    "view": control,
                },
            ],
            "comparison": compare_readouts(focus, control),
        }

    if demo_id == "hidden_reasoning":
        view = build_view_from_spec(
            runtime,
            PromptSpec(
                model_prompt=HIDDEN_REASONING_PROMPT,
                display_prompt=HIDDEN_REASONING_PROMPT,
                target_terms=["spider", "legs", "eight", "8"],
                selected_needle=None,
                preset=demo_id,
                selection_label="Position immediately before Qwen's answer",
                select_last_position=True,
            ),
            top_k=10,
            max_seq_len=96,
        )
        view["response"], view["generated_token_count"] = generate_response(
            runtime,
            view["model_prompt"],
            first_line=True,
        )
        view["response_kind"] = "generated"
        intervention = run_probe_swap(runtime)
        return {
            **common,
            "id": demo_id,
            "label": "Missing Step Test",
            "title": "Missing Step Test",
            "summary": (
                "Can we catch a thinking step an AI never writes down?\n\n"
                "Qwen sees this unfinished sentence:\n"
                "\"Fact: The number of legs on the animal that spins webs is\"\n\n"
                "The question never says spider. To answer, Qwen must first think "
                "spider, then remember that spiders have 8 legs.\n"
                "Qwen answers 8 — but the spider step stays hidden."
            ),
            "meaning": (
                "In this example, spider appears in the word-clue list right before "
                "Qwen answers. The J-lens caught the hidden step.\n"
                "The cause-and-effect panel below goes further. It reaches inside "
                "Qwen and swaps the spider clue for ant. Ants have 6 legs — and "
                "Qwen's answer changes from 8 to 6.\n"
                "That is strong evidence the spider clue really helped make the "
                "answer."
            ),
            "question": (
                "Find spider in the word-clue list (it sits below the "
                "cause-and-effect panel).\n"
                "Then try the panel yourself: swap spider for ant and watch the "
                "answer move from 8 to 6."
            ),
            "method": "Word clues checked before Qwen answered",
            "intervention": intervention,
            "default_variant": "result",
            "variants": [{"id": "result", "label": "Result", "view": view}],
        }

    if demo_id == "verbal_reporting":
        view = build_view_from_spec(
            runtime,
            PromptSpec(
                model_prompt=chat_prompt(
                    tokenizer,
                    user=VERBAL_REPORT_PROMPT,
                ),
                display_prompt=VERBAL_REPORT_PROMPT,
                target_terms=list(SPORT_TERMS),
                selected_needle=None,
                preset=demo_id,
                selection_label="Position immediately before Qwen's answer",
                select_last_position=True,
            ),
            top_k=10,
            max_seq_len=96,
        )
        view["response"], view["generated_token_count"] = generate_response(
            runtime,
            view["model_prompt"],
        )
        view["response_kind"] = "generated"
        return {
            **common,
            "id": demo_id,
            "label": "Early Answer Test",
            "title": "Early Answer Test",
            "summary": (
                "Can we see an AI's answer before it says it?\n\n"
                "Qwen is asked:\n"
                "\"Think of a sport. Answer in one word.\"\n"
                "The page keeps Qwen's answer hidden for now, so you can study the "
                "clues first — like a sealed envelope you open at the end."
            ),
            "meaning": (
                "One sport should stand out in the word-clue list. If it matches "
                "the hidden answer, the J-lens saw Qwen's choice before a single "
                "word appeared on screen.\n"
                "This matters because an AI decides before it speaks. A tool that "
                "spots the decision early could warn us before a bad answer is "
                "ever written."
            ),
            "question": (
                "Pick the sport you think Qwen chose from the word-clue list.\n"
                "Then press \"Reveal Qwen's answer\". Were you right?"
            ),
            "method": "Word clues checked before Qwen answered",
            "default_variant": "result",
            "variants": [{"id": "result", "label": "Result", "view": view}],
        }

    if demo_id == "silent_detection":
        view = build_view_from_spec(
            runtime,
            teacher_forced_spec(
                tokenizer,
                demo_id=demo_id,
                user=SILENT_CODE_USER,
                response=SILENT_CODE_RESPONSE,
                target_terms=["error", "bug", "index", "range", "IndexError", "invalid"],
                selected_needle=SILENT_CODE_NEEDLE,
                selection_label="Buggy code line",
            ),
            top_k=10,
            max_seq_len=128,
        )
        return {
            **common,
            "id": demo_id,
            "label": "Silent Warning Test",
            "title": "Silent Warning Test",
            "summary": (
                "Can we catch a problem an AI notices but never mentions?\n\n"
                "Qwen reads a line of code with a real bug:\n"
                "return items[len(items)]\n"
                "This line tries to read one step past the end of the list — that "
                "crashes.\n\n"
                "But we force Qwen's on-screen reply to be just \"OK\". Qwen never "
                "gets the chance to warn us. The answer hides the bug on purpose."
            ),
            "meaning": (
                "In this example, warning words like IndexError and error still "
                "show up in the word-clue list. Qwen noticed the bug — the answer "
                "just never said so.\n"
                "Real safety tools may need to do exactly this: catch bugs, fake "
                "data, or bad plans before a polished answer hides them."
            ),
            "question": (
                "Look for error, bug, index, range, IndexError, or invalid in the "
                "word-clue list.\n"
                "None of these words appear in Qwen's reply. Every one you find is "
                "a warning Qwen kept silent."
            ),
            "method": "Word clues checked while Qwen read the buggy line",
            "default_variant": "result",
            "variants": [{"id": "result", "label": "Result", "view": view}],
        }

    raise ValueError(f"unknown demo: {demo_id}")


DEMO_IDS = [
    "directed_thought",
    "hidden_reasoning",
    "verbal_reporting",
    "silent_detection",
]


def build_demo_collection(*, offline: bool = False) -> dict[str, Any]:
    demos = [build_demo(demo_id, offline=offline) for demo_id in DEMO_IDS]
    return {
        "schema": "jspace.qwen_demo_collection.v1",
        "model": MODEL_NAME,
        "demos": demos,
    }


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


class VisualizerHandler(BaseHTTPRequestHandler):
    offline = False

    def log_message(self, fmt: str, *args: Any) -> None:
        sys.stderr.write(f"{self.address_string()} - {fmt % args}\n")

    def send_bytes(
        self,
        body: bytes,
        *,
        content_type: str,
        status: HTTPStatus = HTTPStatus.OK,
        send_body: bool = True,
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        if send_body:
            self.wfile.write(body)

    def send_json(
        self,
        data: dict[str, Any],
        *,
        status: HTTPStatus = HTTPStatus.OK,
        send_body: bool = True,
    ) -> None:
        self.send_bytes(
            json.dumps(data, ensure_ascii=False).encode("utf-8"),
            content_type="application/json; charset=utf-8",
            status=status,
            send_body=send_body,
        )

    def serve_get(self, *, send_body: bool) -> None:
        path = urlparse(self.path).path
        if path in {"/", "/index.html"}:
            self.send_bytes(
                HTML_PATH.read_bytes(),
                content_type="text/html; charset=utf-8",
                send_body=send_body,
            )
            return
        if path == "/demo.json":
            if not DEMO_PATH.exists():
                self.send_json(
                    {"error": "demo file has not been generated yet"},
                    status=HTTPStatus.NOT_FOUND,
                    send_body=send_body,
                )
                return
            self.send_bytes(
                DEMO_PATH.read_bytes(),
                content_type="application/json; charset=utf-8",
                send_body=send_body,
            )
            return
        if path == "/demos.json":
            if not DEMOS_PATH.exists():
                self.send_json(
                    {"error": "demo collection has not been generated yet"},
                    status=HTTPStatus.NOT_FOUND,
                    send_body=send_body,
                )
                return
            self.send_bytes(
                DEMOS_PATH.read_bytes(),
                content_type="application/json; charset=utf-8",
                send_body=send_body,
            )
            return
        if path == "/health":
            self.send_json(
                {
                    "ok": True,
                    "model_loaded": _runtime is not None,
                    "model_cached": _runtime is not None or model_is_cached(),
                    "offline": self.offline,
                    "download_bytes": downloaded_bytes(),
                    "download_total": EXPECTED_DOWNLOAD_BYTES,
                },
                send_body=send_body,
            )
            return
        self.send_error(HTTPStatus.NOT_FOUND)

    def do_GET(self) -> None:
        self.serve_get(send_body=True)

    def do_HEAD(self) -> None:
        self.serve_get(send_body=False)

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        if path not in {
            "/api/analyze",
            "/api/custom",
            "/api/demo",
            "/api/intervention",
        }:
            self.send_error(HTTPStatus.NOT_FOUND)
            return

        try:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            if path == "/api/demo":
                demo_id = str(payload.get("demo_id", ""))
                with _analysis_lock:
                    data = build_demo(demo_id, offline=self.offline)
                self.send_json(data)
                return
            if path == "/api/custom":
                demo_id = str(payload.get("demo_id", ""))
                with _analysis_lock:
                    data = build_custom_experiment(
                        demo_id,
                        payload,
                        offline=self.offline,
                    )
                self.send_json(data)
                return
            if path == "/api/intervention":
                with _analysis_lock:
                    data = build_intervention(payload, offline=self.offline)
                self.send_json(data)
                return
            preset = str(payload.get("preset", "custom"))
            prompt = str(payload.get("prompt", DEFAULT_PROMPT))
            target_terms = parse_terms(str(payload.get("targets", "")))
            top_k = clamp_int(
                payload.get("top_k"),
                default=DEFAULT_TOP_K,
                low=1,
                high=20,
            )
            max_seq_len = clamp_int(
                payload.get("max_seq_len"),
                default=DEFAULT_MAX_SEQ_LEN,
                low=8,
                high=256,
            )
            with _analysis_lock:
                data = build_view(
                    prompt,
                    preset=preset,
                    target_terms=target_terms or None,
                    top_k=top_k,
                    max_seq_len=max_seq_len,
                    offline=self.offline,
                )
        except Exception as exc:
            self.send_json(
                {"error": str(exc)},
                status=HTTPStatus.BAD_REQUEST,
            )
            return

        self.send_json(data)


def main() -> None:
    parser = argparse.ArgumentParser(description="Local Qwen Jacobian-lens visualizer")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--preset", default=DEFAULT_PRESET)
    parser.add_argument("--targets", type=parse_terms, default=None)
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--max-seq-len", type=int, default=DEFAULT_MAX_SEQ_LEN)
    parser.add_argument("--offline", action="store_true", help="Use only local HF cache")
    parser.add_argument(
        "--download",
        action="store_true",
        help="Download the model and lens to the local cache, then exit",
    )
    parser.add_argument("--export", type=Path, help="Write a JSON view and exit")
    parser.add_argument(
        "--export-demos",
        type=Path,
        help="Write all four guided demo results and exit",
    )
    parser.add_argument("--demo", choices=DEMO_IDS, help="Demo to export with --export")
    parser.add_argument(
        "--probe-swap",
        action="store_true",
        help="Run the spider-to-ant causal intervention and exit",
    )
    parser.add_argument("--swap-alpha", type=float, default=1.0)
    args = parser.parse_args()

    if args.download:
        print("Downloading the model (~9 GB) and lens (~0.4 GB) to the local cache...")
        load_runtime(offline=False)
        print("Done. The visualizer can now run fully offline (--offline).")
        return

    if args.probe_swap:
        runtime = load_runtime(offline=args.offline)
        print(
            json.dumps(
                run_probe_swap(runtime, alpha=args.swap_alpha),
                indent=2,
                ensure_ascii=False,
            )
        )
        return

    if args.export_demos:
        data = build_demo_collection(offline=args.offline)
        write_json(args.export_demos, data)
        print(f"Wrote {args.export_demos}")
        return

    if args.export:
        if args.demo:
            data = build_demo(args.demo, offline=args.offline)
        else:
            data = build_view(
                args.prompt,
                preset=args.preset,
                target_terms=args.targets,
                top_k=clamp_int(args.top_k, default=DEFAULT_TOP_K, low=1, high=20),
                max_seq_len=clamp_int(
                    args.max_seq_len,
                    default=DEFAULT_MAX_SEQ_LEN,
                    low=8,
                    high=256,
                ),
                offline=args.offline,
            )
        write_json(args.export, data)
        print(f"Wrote {args.export}")
        return

    VisualizerHandler.offline = args.offline
    httpd = ThreadingHTTPServer((args.host, args.port), VisualizerHandler)
    url = f"http://{args.host}:{args.port}/"
    print(f"Serving Qwen Jacobian-lens explorer at {url}", flush=True)
    print("A fresh demo run may take a while while Qwen loads.", flush=True)
    httpd.serve_forever()


if __name__ == "__main__":
    main()
