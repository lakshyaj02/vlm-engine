from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any

import torch
from transformers.modeling_outputs import CausalLMOutputWithPast

from runtime.model import LlavaReferenceModel
from runtime.request import SequenceState
import torch.nn.functional as F

@dataclass
class PendingRequest:
    state: SequenceState
    pixel_values: torch.Tensor


@dataclass
class Scheduler:
    model: LlavaReferenceModel
    waiting: deque[PendingRequest] = field(default_factory=deque)
    running: deque[SequenceState] = field(default_factory=deque)
    completed: deque[SequenceState] = field(default_factory=deque)
    max_batch_size: int = 8

    def __post_init__(self) -> None:
        if self.max_batch_size <= 0:
            raise ValueError("max_batch_size must be positive")

    def add_request(
        self,
        state: SequenceState,
        pixel_values: torch.Tensor,
    ) -> None:
        if state.is_finished():
            self.completed.append(state)
        else:
            self.waiting.append(PendingRequest(state=state, pixel_values=pixel_values))

    def step(self) -> None:
        new_states: list[SequenceState] = []
        if len(self.waiting):
            for _ in range(min(len(self.waiting), self.max_batch_size)):
                pending_request = self.waiting.popleft()
                state = pending_request.state
                self.model.prefill_request(state=state, pixel_values=pending_request.pixel_values)
                if state.is_finished():
                    self.completed.append(state)
                else:
                    new_states.append(state)

        running_states = list(self.running)
        for i in range(0, len(running_states), self.max_batch_size):
            batch_states = running_states[i : i + self.max_batch_size]
            batch = DecodeBatch.build_decode_batch(batch_states)
            output = self.model.decode_one(
                next_token_id=batch.input_ids,
                attention_mask=batch.attention_mask,
                past_key_values=batch.past_key_values,
                position_ids=batch.position_ids,
            )
            batch.apply_decode_output(output)

        for state in list(self.running):
            if state.is_finished():
                self.running.remove(state)
                self.completed.append(state)

        self.running.extend(new_states)

    def has_work(self) -> bool:
        return bool(self.waiting or self.running)

@dataclass
class DecodeBatch:
    states: list[SequenceState]
    input_ids: torch.Tensor       # [batch, 1]
    attention_mask: torch.Tensor  # [batch, sequence_length]
    past_key_values: Any
    position_ids: torch.Tensor    # [batch, 1]
    pad_lens: list[int]

    @classmethod
    def build_decode_batch(cls, states: list[SequenceState]) -> DecodeBatch:
        if not states:
            raise ValueError("No states provided")
        # Check every state can generate
        for state in states:
            if not state.can_generate_more():
                raise ValueError(f"State {state} cannot generate")

        seq_lengths = [state.attention_mask.size(1) for state in states]
        max_seq_len = max(seq_lengths)
        pad_lens = [max_seq_len - seq_len for seq_len in seq_lengths]

        input_ids = torch.cat(
            [state.next_input_token().unsqueeze(-1) for state in states],
            dim=0,
        )
        attention_mask = torch.cat(
            [
                F.pad(state.attention_mask, (pad_len, 0), value=0)
                if pad_len > 0
                else state.attention_mask
                for state, pad_len in zip(states, pad_lens)
            ],
            dim=0,
        )
        position_ids = torch.tensor(
            [[seq_len - 1] for seq_len in seq_lengths],
            device=input_ids.device,
            dtype=torch.long,
        )

        cache_type = type(states[0].past_key_values)
        past_key_values = cache_type.from_legacy_cache(tuple(
            tuple(
                torch.cat(
                    [
                        F.pad(
                            state.past_key_values[layer][cache_index],
                            (0, 0, pad_len, 0),
                            value=0,
                        )
                        if pad_len > 0
                        else state.past_key_values[layer][cache_index]
                        for state, pad_len in zip(states, pad_lens)
                    ],
                    dim=0,
                )
                for cache_index in range(len(states[0].past_key_values[layer]))
            )
            for layer in range(len(states[0].past_key_values))
        ))

        return DecodeBatch(
            states=states,
            input_ids=input_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            position_ids=position_ids,
            pad_lens=pad_lens,
        )

    def apply_decode_output(
        self,
        output: CausalLMOutputWithPast,
    ) -> None:
        next_tokens = output.logits[:, -1, :]  # [batch, vocab_size]
        next_tokens = next_tokens.argmax(dim=-1)  # [batch]
        cache_type = type(output.past_key_values)
        for index, (state, pad_len) in enumerate(zip(self.states, self.pad_lens)):
            state.past_key_values = cache_type.from_legacy_cache(tuple(
                tuple(
                    cache_tensor[index : index + 1, :, pad_len:, :]
                    for cache_tensor in output.past_key_values[layer]
                )
                for layer in range(len(output.past_key_values))
            ))
            state.append_token(next_tokens[index : index + 1])
