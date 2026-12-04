import torch
from transformers import CLIPVisionConfig, LlamaConfig, LlavaConfig
from transformers.models.llava.modeling_llava import LlavaForConditionalGeneration
from runtime.request import SequenceState
from runtime.scheduler import DecodeBatch, Scheduler

from runtime.model import LlavaReferenceModel

def make_tiny_llava() -> LlavaForConditionalGeneration:
    vision_config = CLIPVisionConfig(
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        image_size=8,
        patch_size=4,
    )
    text_config = LlamaConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        eos_token_id=2,
        pad_token_id=0,
    )
    config = LlavaConfig(
        vision_config=vision_config,
        text_config=text_config,
        image_token_index=31,
        vision_feature_layer=-2,
        vision_feature_select_strategy="default",
        eos_token_id=2,
        pad_token_id=0,
    )
    return LlavaForConditionalGeneration(config).eval()


def make_sequence_state(
    input_ids: torch.Tensor,
    *,
    max_new_tokens: int = 3,
) -> SequenceState:
    return SequenceState(
        request_id="test-request",
        prompt_token_ids=input_ids,
        generated_token_ids=torch.empty(
            (input_ids.size(0), 0),
            dtype=input_ids.dtype,
            device=input_ids.device,
        ),
        attention_mask=torch.ones_like(input_ids),
        past_key_values=None,
        max_new_tokens=max_new_tokens,
        eos_token_ids=torch.tensor([2], device=input_ids.device),
    )


def test_manual_prefill_and_decode_match_hugging_face() -> None:
    torch.manual_seed(0)
    model = make_tiny_llava()
    reference = LlavaReferenceModel(model, processor=None)

    # An 8x8 image with 4x4 patches produces four projected image tokens.
    input_ids = torch.tensor([[1, 31, 31, 31, 31, 4, 5]])
    attention_mask = torch.ones_like(input_ids)
    pixel_values = torch.randn(1, 3, 8, 8)

    with torch.inference_mode():
        oracle_prefill = model(
            input_ids=input_ids,
            pixel_values=pixel_values,
            attention_mask=attention_mask,
            use_cache=True,
            return_dict=True,
        )
    manual_prefill = reference.prefill(input_ids, pixel_values, attention_mask)

    torch.testing.assert_close(manual_prefill.logits, oracle_prefill.logits)

    next_token = manual_prefill.logits[:, -1].argmax(dim=-1, keepdim=True)
    decode_attention_mask = torch.cat(
        [attention_mask, torch.ones_like(next_token)], dim=1
    )
    manual_decode = reference.decode_one(
        next_token,
        decode_attention_mask,
        manual_prefill.past_key_values,
    )

    with torch.inference_mode():
        oracle_decode = model(
            input_ids=torch.cat([input_ids, next_token], dim=1),
            pixel_values=pixel_values,
            attention_mask=decode_attention_mask,
            return_dict=True,
        )

    torch.testing.assert_close(
        manual_decode.logits[:, -1],
        oracle_decode.logits[:, -1],
        rtol=1e-4,
        atol=1e-5,
    )

def test_model_generate() -> None:
    torch.manual_seed(0)
    model = make_tiny_llava()
    reference = LlavaReferenceModel(model, processor=None)

    input_ids = torch.tensor([[1, 31, 31, 31, 31, 4, 5]])
    attention_mask = torch.ones_like(input_ids)
    pixel_values = torch.randn(1, 3, 8, 8)

    max_new_tokens = 3
    generated_tokens = reference.generate(
        input_ids=input_ids,
        pixel_values=pixel_values,
        attention_mask=attention_mask,
        max_new_tokens=max_new_tokens,
    )

    expected = model.generate(
        input_ids=input_ids,
        pixel_values=pixel_values,
        attention_mask=attention_mask,
        max_new_tokens=max_new_tokens,
        do_sample=False,
    )
    torch.testing.assert_close(generated_tokens, expected)


def test_sequence_state_next_input_token() -> None:
    torch.manual_seed(0)
    request_id = "test"
    prompt_token_ids = torch.tensor([[1, 2, 3]])
    generated_token_ids = torch.tensor([[4, 5]])
    attention_mask = torch.ones_like(torch.cat([prompt_token_ids, generated_token_ids], dim=1))
    past_key_values = None
    max_new_tokens = 5
    eos_token_ids = torch.tensor([6])

    state = SequenceState(
        request_id=request_id,
        prompt_token_ids=prompt_token_ids,
        generated_token_ids=generated_token_ids,
        attention_mask=attention_mask,
        past_key_values=past_key_values,
        max_new_tokens=max_new_tokens,
        eos_token_ids=eos_token_ids,
    )

    assert torch.equal(state.next_input_token(), generated_token_ids[:, -1])

    state.generated_token_ids = torch.empty((1, 0), dtype=torch.long)
    assert torch.equal(state.next_input_token(), prompt_token_ids[:, -1])


def test_sequence_state_stops_on_eos() -> None:
    state = make_sequence_state(torch.tensor([[1, 2, 3]]), max_new_tokens=5)

    state.append_token(torch.tensor([2]))

    assert state.is_finished()
    assert not state.can_generate_more()
    assert state.generated_token_ids.tolist() == [[2]]
    assert state.attention_mask.shape == (1, 4)


def test_sequence_state_stops_at_token_limit() -> None:
    state = make_sequence_state(torch.tensor([[1, 2, 3]]), max_new_tokens=2)

    state.append_token(torch.tensor([4]))
    assert state.can_generate_more()

    state.append_token(torch.tensor([5]))
    assert state.is_finished()
    assert not state.can_generate_more()


def test_request_prefill_and_decode_match_hugging_face_generate() -> None:
    torch.manual_seed(0)
    model = make_tiny_llava()
    reference = LlavaReferenceModel(model, processor=None)
    input_ids = torch.tensor([[1, 31, 31, 31, 31, 4, 5]])
    pixel_values = torch.randn(1, 3, 8, 8)
    state = make_sequence_state(input_ids, max_new_tokens=3)

    expected = reference.model.generate(
        input_ids=input_ids,
        pixel_values=pixel_values,
        attention_mask=state.attention_mask,
        max_new_tokens=state.max_new_tokens,
        do_sample=False,
    )

    reference.prefill_request(state, pixel_values)
    assert state.past_key_values is not None
    assert state.generated_token_ids.shape == (1, 1)
    assert state.attention_mask.shape == (1, input_ids.size(1) + 1)

    while state.can_generate_more():
        reference.decode_request(state)

    torch.testing.assert_close(
        state.generated_token_ids,
        expected[:, input_ids.size(1):],
    )
    assert state.is_finished()
    assert state.attention_mask.shape == expected.shape


def test_request_methods_leave_non_generating_state_unchanged() -> None:
    torch.manual_seed(0)
    reference = LlavaReferenceModel(make_tiny_llava(), processor=None)
    input_ids = torch.tensor([[1, 31, 31, 31, 31, 4, 5]])
    pixel_values = torch.randn(1, 3, 8, 8)
    state = make_sequence_state(input_ids, max_new_tokens=0)

    returned_state = reference.prefill_request(state, pixel_values)

    assert returned_state is state
    assert state.past_key_values is None
    assert state.generated_token_ids.shape == (1, 0)
    assert torch.equal(state.attention_mask, torch.ones_like(input_ids))

    state.finished = True
    returned_state = reference.decode_request(state)
    assert returned_state is state
    assert state.generated_token_ids.shape == (1, 0)

def test_request_methods_with_non_zero_max_new_tokens() -> None:
    torch.manual_seed(0)
    reference = LlavaReferenceModel(make_tiny_llava(), processor=None)
    input_ids = torch.tensor([[1, 31, 31, 31, 31, 4, 5]])
    pixel_values = torch.randn(1, 3, 8, 8)
    state = make_sequence_state(input_ids, max_new_tokens=2)

    returned_state = reference.prefill_request(state, pixel_values)
    assert returned_state is state
    assert state.past_key_values is not None
    assert state.generated_token_ids.shape == (1, 1)
    assert state.attention_mask.shape == (1, input_ids.size(1) + 1)

    while state.can_generate_more():
        returned_state = reference.decode_request(state)
        assert returned_state is state

    assert state.is_finished()
    assert state.generated_token_ids.shape == (1, 2)
    assert state.attention_mask.shape == (1, input_ids.size(1) + 2)

def test_Scheduler_add_request_and_step() -> None:
    torch.manual_seed(0)
    reference = LlavaReferenceModel(make_tiny_llava(), processor=None)
    scheduler = Scheduler(model=reference)
    input_ids = torch.tensor([[1, 31, 31, 31, 31, 4, 5]])
    pixel_values = torch.randn(1, 3, 8, 8)
    state = make_sequence_state(input_ids, max_new_tokens=2)

    scheduler.add_request(state=state, pixel_values=pixel_values)
    assert len(scheduler.waiting) == 1
    assert len(scheduler.running) == 0
    assert len(scheduler.completed) == 0

    scheduler.step()
    assert len(scheduler.waiting) == 0
    assert len(scheduler.running) == 1 or len(scheduler.completed) == 1

    while scheduler.has_work():
        scheduler.step()

    assert len(scheduler.waiting) == 0
    assert len(scheduler.running) == 0
    assert len(scheduler.completed) == 1
    assert scheduler.completed[0].is_finished()

def test_Scheduler_handles_multiple_requests() -> None:
    torch.manual_seed(0)
    reference = LlavaReferenceModel(make_tiny_llava(), processor=None)
    scheduler = Scheduler(model=reference)
    input_ids = torch.tensor([[1, 31, 31, 31, 31, 4, 5]])
    pixel_values = torch.randn(1, 3, 8, 8)
    state1 = make_sequence_state(input_ids, max_new_tokens=3)
    state2 = make_sequence_state(input_ids, max_new_tokens=3)

    scheduler.add_request(state=state1, pixel_values=pixel_values)
    scheduler.add_request(state=state2, pixel_values=pixel_values)
    assert len(scheduler.waiting) == 2
    assert len(scheduler.running) == 0
    assert len(scheduler.completed) == 0

    while scheduler.has_work():
        scheduler.step()

    assert len(scheduler.waiting) == 0
    assert len(scheduler.running) == 0
    assert len(scheduler.completed) == 2
    assert all(state.is_finished() for state in scheduler.completed)

def test_scheduler_has_work() -> None:
    torch.manual_seed(0)
    reference = LlavaReferenceModel(make_tiny_llava(), processor=None)
    scheduler = Scheduler(model=reference)
    input_ids = torch.tensor([[1, 31, 31, 31, 31, 4, 5]])
    pixel_values = torch.randn(1, 3, 8, 8)
    state = make_sequence_state(input_ids, max_new_tokens=2)

    assert not scheduler.has_work()

    scheduler.add_request(state=state, pixel_values=pixel_values)
    assert scheduler.has_work()

    while scheduler.has_work():
        scheduler.step()

    assert not scheduler.has_work()

def test_match_hf_token_ids_with_scheduler() -> None:
    torch.manual_seed(0)
    input_ids = torch.tensor([[1, 31, 31, 31, 31, 4, 5]])
    state = make_sequence_state(input_ids, max_new_tokens=2)
    reference = LlavaReferenceModel(make_tiny_llava(), processor=None)
    pixel_values = torch.randn(1, 3, 8, 8)
    expected = reference.model.generate(input_ids=input_ids, pixel_values=pixel_values,
                                        attention_mask=torch.ones_like(input_ids),
                                        max_new_tokens=state.max_new_tokens,
                                        do_sample=False)
    scheduler = Scheduler(model=reference)
    scheduler.add_request(state=state, pixel_values=pixel_values)
    while scheduler.has_work():
        scheduler.step()
    assert state.is_finished()
    torch.testing.assert_close(
        state.generated_token_ids,
        expected[:, input_ids.size(1):],
    )

def test_decode_batch_build_and_apply_output() -> None:
    torch.manual_seed(0)
    reference = LlavaReferenceModel(make_tiny_llava(), processor=None)
    input_ids = torch.tensor([[1, 31, 31, 31, 31, 4, 5]])
    pixel_values = torch.randn(1, 3, 8, 8)
    states = [make_sequence_state(input_ids, max_new_tokens=2) for _ in range(2)]

    for state in states:
        reference.prefill_request(state, pixel_values)

    batch = DecodeBatch.build_decode_batch(states)
    assert batch.input_ids.shape == (2, 1)
    assert batch.attention_mask.shape == (2, input_ids.size(1) + 1)
    assert all(layer[0].shape[0] == 2 for layer in batch.past_key_values)
    assert all(layer[1].shape[0] == 2 for layer in batch.past_key_values)

    output = reference.decode_one(
        next_token_id=batch.input_ids,
        attention_mask=batch.attention_mask,
        past_key_values=batch.past_key_values,
    )
    batch.apply_decode_output(output)

    assert all(state.is_finished() for state in states)
    assert all(state.generated_token_ids.shape == (1, 2) for state in states)
    assert all(layer[0].shape[0] == 1 for state in states for layer in state.past_key_values)
    assert all(layer[1].shape[0] == 1 for state in states for layer in state.past_key_values)

def test_scheduler_max_batch_size(monkeypatch) -> None:
    torch.manual_seed(0)
    reference = LlavaReferenceModel(make_tiny_llava(), processor=None)
    input_ids = torch.tensor([[1, 31, 31, 31, 31, 4, 5]])
    pixel_values = torch.randn(1, 3, 8, 8)
    states = [make_sequence_state(input_ids, max_new_tokens=2) for _ in range(10)]
    scheduler = Scheduler(model=reference, max_batch_size=4)

    observed_batch_sizes: list[int] = []
    original_decode_one = reference.decode_one

    def spy_decode_one(next_token_id, attention_mask, past_key_values, position_ids=None):
        observed_batch_sizes.append(next_token_id.size(0))
        return original_decode_one(
            next_token_id=next_token_id,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            position_ids=position_ids,
        )

    monkeypatch.setattr(reference, "decode_one", spy_decode_one)

    for state in states:
        scheduler.add_request(state=state, pixel_values=pixel_values)

    while scheduler.has_work():
        scheduler.step()

    assert all(state.is_finished() for state in states)
    assert observed_batch_sizes == [4, 4, 2]


def test_scheduler_mixed_length_batch_matches_hf(monkeypatch) -> None:
    torch.manual_seed(0)
    reference = LlavaReferenceModel(make_tiny_llava(), processor=None)
    short_ids = torch.tensor([[1, 31, 31, 31, 31, 4]])
    long_ids = torch.tensor([[1, 31, 31, 31, 31, 4, 5, 6, 7]])
    pixels_short = torch.randn(1, 3, 8, 8)
    pixels_long = torch.randn(1, 3, 8, 8)

    expected_short = reference.model.generate(
        input_ids=short_ids,
        pixel_values=pixels_short,
        attention_mask=torch.ones_like(short_ids),
        max_new_tokens=3,
        do_sample=False,
    )
    expected_long = reference.model.generate(
        input_ids=long_ids,
        pixel_values=pixels_long,
        attention_mask=torch.ones_like(long_ids),
        max_new_tokens=3,
        do_sample=False,
    )

    state_short = make_sequence_state(short_ids, max_new_tokens=3)
    state_long = make_sequence_state(long_ids, max_new_tokens=3)
    scheduler = Scheduler(model=reference, max_batch_size=4)

    observed_batch_sizes: list[int] = []
    original_decode_one = reference.decode_one

    def spy_decode_one(next_token_id, attention_mask, past_key_values, position_ids=None):
        observed_batch_sizes.append(next_token_id.size(0))
        return original_decode_one(
            next_token_id=next_token_id,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            position_ids=position_ids,
        )

    monkeypatch.setattr(reference, "decode_one", spy_decode_one)

    scheduler.add_request(state=state_short, pixel_values=pixels_short)
    scheduler.add_request(state=state_long, pixel_values=pixels_long)

    while scheduler.has_work():
        scheduler.step()

    assert observed_batch_sizes == [2, 2]
    torch.testing.assert_close(
        state_short.generated_token_ids,
        expected_short[:, short_ids.size(1):],
    )
    torch.testing.assert_close(
        state_long.generated_token_ids,
        expected_long[:, long_ids.size(1):],
    )