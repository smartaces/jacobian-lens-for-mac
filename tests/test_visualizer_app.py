import pytest

from qwen_visualizer_app import (
    Runtime,
    compare_readouts,
    complete_candidate,
    find_subsequence,
    find_text_subsequence,
    generate_response,
    j_lens_coordinate_vectors,
    normalize_terms,
    required_text,
    single_token_forms,
    validate_custom_payload,
    validate_intervention_payload,
    workspace_layers,
)


def test_find_subsequence_can_select_last_match():
    assert find_subsequence([1, 2, 1, 2], [1, 2]) == [0, 1]
    assert find_subsequence([1, 2, 1, 2], [1, 2], last=True) == [2, 3]


def test_find_text_subsequence_handles_a_token_boundary_prefix():
    class BoundaryTokenizer:
        def __call__(self, text, *, add_special_tokens=False):
            del add_special_tokens
            mapping = {
                "    return x": [9, 2],
                "\n    return x": [1, 2],
                "     return x": [8, 2],
            }
            return type("Encoded", (), {"input_ids": mapping[text]})()

    assert find_text_subsequence(
        BoundaryTokenizer(),
        [0, 1, 2, 3],
        "    return x",
    ) == [1, 2]


def test_complete_candidate_expands_unique_prefix():
    assert complete_candidate("Basket", ["Basketball", "Soccer"]) == "Basketball"
    assert complete_candidate("", ["Basketball"]) == ""
    assert complete_candidate("B", ["Basketball", "Baseball"]) == "B"


def test_workspace_layers_selects_the_paper_workspace_band():
    runtime = type(
        "FakeRuntime",
        (),
        {
            "model": type("Model", (), {"n_layers": 32})(),
            "lens": type("Lens", (), {"source_layers": list(range(31))})(),
        },
    )()

    assert workspace_layers(runtime) == list(range(12, 29))


def test_j_lens_coordinate_vectors_use_unembedding_rows_and_jacobian():
    import torch

    weights = torch.tensor(
        [
            [1.0, 2.0, 0.0],
            [0.0, 1.0, 3.0],
            [2.0, 0.0, 1.0],
        ]
    )
    jacobian = torch.diag(torch.tensor([2.0, 3.0, 4.0]))
    runtime = type(
        "FakeRuntime",
        (),
        {
            "hf_model": type(
                "Model",
                (),
                {"lm_head": type("Head", (), {"weight": weights})()},
            )(),
            "lens": type("Lens", (), {"jacobians": {5: jacobian}})(),
        },
    )()

    vectors = j_lens_coordinate_vectors(runtime, (0, 2), [5])

    torch.testing.assert_close(vectors[5], (weights[[0, 2]] @ jacobian).T)


def test_single_token_forms_keeps_plain_and_space_prefixed_tokens():
    class FakeTokenizer:
        def __call__(self, text, *, add_special_tokens=False):
            assert add_special_tokens is False
            mapping = {"ant": [4], " ant": [9]}
            return type("Encoded", (), {"input_ids": mapping[text]})()

    assert single_token_forms(FakeTokenizer(), "ant") == [4, 9]


def test_generate_response_decodes_only_the_generated_tokens():
    import torch

    class FakeTokenizer:
        eos_token_id = 2
        pad_token_id = None

        def __call__(
            self,
            text,
            *,
            return_tensors=None,
            add_special_tokens=False,
        ):
            if return_tensors is None:
                assert text == "Boat"
                assert add_special_tokens is False
                return type("Encoded", (), {"input_ids": [20, 21]})()
            assert text == "Prompt"
            assert return_tensors == "pt"
            return {
                "input_ids": torch.tensor([[10, 11]]),
                "attention_mask": torch.tensor([[1, 1]]),
            }

        def decode(self, token_ids, **kwargs):
            assert token_ids == [20, 21]
            assert kwargs["skip_special_tokens"] is True
            return "Boat"

    class FakeModel:
        device = torch.device("cpu")

        def generate(self, **kwargs):
            assert kwargs["do_sample"] is False
            assert kwargs["max_new_tokens"] == 32
            assert kwargs["pad_token_id"] == 2
            assert kwargs["use_cache"] is True
            return torch.tensor([[10, 11, 20, 21]])

    runtime = Runtime(
        torch=torch,
        tokenizer=FakeTokenizer(),
        hf_model=FakeModel(),
        model=None,
        lens=None,
        device="cpu",
    )

    assert generate_response(runtime, "Prompt") == ("Boat", 2)


def test_compare_readouts_reports_layer_and_total_deltas():
    primary = {
        "readout": {
            "layers": [0, 1],
            "selected_positions": [3],
            "items": [
                {
                    "id": 7,
                    "term": "coral",
                    "target": True,
                    "count": 5,
                    "layer_counts": [
                        {"layer": 0, "count": 2},
                        {"layer": 1, "count": 3},
                    ],
                }
            ],
        }
    }
    baseline = {
        "readout": {
            "items": [
                {
                    "id": 7,
                    "term": "coral",
                    "target": True,
                    "count": 2,
                    "layer_counts": [
                        {"layer": 0, "count": 1},
                        {"layer": 1, "count": 1},
                    ],
                }
            ]
        }
    }

    comparison = compare_readouts(primary, baseline)

    assert comparison["mode"] == "difference"
    assert comparison["items"][0]["delta"] == 3
    assert comparison["items"][0]["layer_counts"] == [
        {"layer": 0, "count": 1},
        {"layer": 1, "count": 2},
    ]


def test_normalize_terms_deduplicates_without_losing_display_case():
    assert normalize_terms("Spider, legs, spider, 8") == ["Spider", "legs", "8"]


def test_required_text_preserves_meaningful_whitespace():
    payload = {"prompt": "Fact: the answer is "}

    assert required_text(payload, "prompt", "Prompt", max_chars=100) == payload["prompt"]


def test_hidden_custom_payload_matches_the_example_prompt_exactly():
    prompt = "Fact: The number of legs on the animal that spins webs is "

    values = validate_custom_payload(
        "hidden_reasoning",
        {"prompt": prompt, "targets": "spider, legs, eight, 8"},
    )

    assert values["prompt"] == prompt
    assert values["prompt"].endswith(" ")


def test_intervention_payload_preserves_prompt_and_cleans_words():
    prompt = "Fact: The number of legs on the animal that spins webs is "

    values = validate_intervention_payload(
        {"prompt": prompt, "source": " spider ", "target": " ant "}
    )

    assert values == {"prompt": prompt, "source": "spider", "target": "ant"}


def test_intervention_payload_requires_different_words():
    with pytest.raises(ValueError, match="different"):
        validate_intervention_payload(
            {"prompt": "The answer is ", "source": "ant", "target": "Ant"}
        )


def test_directed_custom_payload_requires_a_real_control_and_targets():
    payload = {
        "focus_prompt": "Think about oceans while writing.",
        "control_prompt": "Mention oceans while writing.",
        "shared_response": "The drawer is closed.",
        "targets": "fish, coral",
    }

    values = validate_custom_payload("directed_thought", payload)

    assert values["shared_response"] == "The drawer is closed."
    assert values["targets"] == ["fish", "coral"]

    with pytest.raises(ValueError, match="must be different"):
        validate_custom_payload(
            "directed_thought",
            {**payload, "control_prompt": payload["focus_prompt"]},
        )


def test_silent_custom_payload_requires_an_exact_selected_passage():
    with pytest.raises(ValueError, match="exact part"):
        validate_custom_payload(
            "silent_detection",
            {
                "prompt": "return items[len(items)]",
                "selected_text": "items[len(items) - 1]",
                "visible_response": "OK",
            },
        )
