# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Per-layer key/value cache for generating a target block by block.

An autoregressive checkpoint generates its target in blocks of a few latent frames. Each block
attends to the text, the input images, the finished blocks and itself, never to later blocks, so the
keys and values of everything before a block can be computed once and reused:

- the prefix pass runs the text and the input images and caches their keys and values;
- each denoising pass carries one noisy block and attends to the cache and to itself;
- after a block is finished, one history pass over its clean estimate caches its keys and
  values for the blocks after it.

The cache keeps at most ``window_blocks`` blocks, the one being generated included; the first
``sink_blocks`` finished blocks are never evicted. Every pass reaches the attention layers
through Cosmos's ``MemoryState`` interface; ``install_kv_cache_attention`` routes each attention
layer of a network to the cache-aware dispatch.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from cosmos_framework.data.generator.sequence_packing.runtime import (
    from_mode_splits,
    get_all_seq,
    get_causal_seq,
    get_full_only_seq,
    SequencePack,
)
from cosmos_framework.model.attention import attention
from cosmos_framework.model.attention.masks import CausalType
from cosmos_framework.model.generator.mot import attention as mot_attention
from cosmos_framework.model.generator.mot.attention import SplitInfo
from cosmos_framework.model.generator.mot.unified_mot import PackedAttentionMoT
from cosmos_framework.model.generator.utils.memory import (
    KVToStore,
    MemoryState,
    MemoryValue,
)
from torch import nn

PREFIX_PASS = "prefix"
DENOISE_PASS = "denoise"
HISTORY_PASS = "history"

# Keys and values of one layer, [N, H_kv, D] each.
_KeyValue = tuple[torch.Tensor, torch.Tensor]


def validate_kv_window(window_blocks: int | None, sink_blocks: int) -> None:
    """``window_blocks`` counts the block being generated; None never evicts."""
    if window_blocks is not None and (
        type(window_blocks) is not int or window_blocks < 1
    ):
        raise ValueError(
            f"the K/V window must be a positive block count, got {window_blocks!r}"
        )
    if type(sink_blocks) is not int or sink_blocks < 0:
        raise ValueError(
            f"sink blocks must be a non-negative count, got {sink_blocks!r}"
        )
    if window_blocks is not None and sink_blocks >= window_blocks:
        raise ValueError(
            f"{sink_blocks} sink blocks leave no room in a {window_blocks}-block window "
            "for the block being generated"
        )


@dataclass
class KvMemoryValue(MemoryValue):
    """One layer's cached keys and values as one pass reads them."""

    kind: str
    # The text, then the input images, as the generation pathway attends to them.
    context: _KeyValue | None = None
    # Retained finished blocks in temporal order.
    history: tuple[_KeyValue, ...] = ()

    @property
    def supports_context_parallel_attention(self) -> bool:
        return False


class BlockKvCache:
    """Per-layer keys and values of one generation and one prompt; never reuse it."""

    def __init__(
        self, *, block_frames: int, window_blocks: int | None, sink_blocks: int
    ) -> None:
        validate_kv_window(window_blocks, sink_blocks)
        self.block_frames = block_frames
        self.window_blocks = window_blocks
        self.sink_blocks = sink_blocks
        # Temporal mRoPE position of target frame 0 for this prompt, set by the prefix pass.
        self.temporal_origin: int | None = None
        self._context: list[_KeyValue] = []
        # Per retained block, per layer.
        self._blocks: list[list[_KeyValue]] = []
        self._evicted_frames = 0

    @property
    def covered_frames(self) -> int:
        """Exclusive end of the target frames ever cached, evicted ones included."""
        return self._evicted_frames + len(self._blocks) * self.block_frames

    def evict_to_window(self) -> None:
        """Make room for the next block, keeping the first ``sink_blocks`` blocks."""
        if self.window_blocks is None:
            return
        while len(self._blocks) > self.window_blocks - 1:
            del self._blocks[self.sink_blocks]
            self._evicted_frames += self.block_frames

    def prefix_pass(self) -> KvPass:
        if self._context:
            raise RuntimeError("the text and input images are cached once per generation")
        return KvPass(self, PREFIX_PASS, start_frame=0)

    def denoise_pass(self, start_frame: int) -> KvPass:
        return KvPass(self, DENOISE_PASS, self._next_block(start_frame))

    def history_pass(self, start_frame: int) -> KvPass:
        return KvPass(self, HISTORY_PASS, self._next_block(start_frame))

    def memory_value(self, kind: str, layer: int) -> KvMemoryValue:
        if kind == PREFIX_PASS:
            return KvMemoryValue(kind)
        return KvMemoryValue(
            kind,
            context=self._context[layer],
            history=tuple(block[layer] for block in self._blocks),
        )

    def store(self, kind: str, layers: list[_KeyValue]) -> None:
        if kind == PREFIX_PASS:
            self._context = layers
        else:
            self._blocks.append(layers)

    def _next_block(self, start_frame: int) -> int:
        if not self._context:
            raise RuntimeError("the prefix pass caches the text and input images first")
        if start_frame != self.covered_frames:
            raise ValueError(
                f"a block pass at latent frame {start_frame} does not follow the cached "
                f"frames [0, {self.covered_frames})"
            )
        return start_frame


class KvPass(MemoryState):
    """One network forward through a cache; ``commit`` stores what it computed."""

    def __init__(self, cache: BlockKvCache, kind: str, start_frame: int) -> None:
        self.cache = cache
        self.kind = kind
        self.start_frame = start_frame
        self._layers = 0
        self._staged: dict[int, _KeyValue] = {}
        self._committed = False

    def init(self, hidden_states: SequencePack, device: torch.device) -> None:
        del hidden_states, device

    def read_for_layer(self, layer_idx: int) -> KvMemoryValue:
        self._layers += 1
        return self.cache.memory_value(self.kind, layer_idx)

    def write_for_layer(self, layer_idx: int, kv_to_store: KVToStore) -> None:
        gen_k, gen_v, und_k, und_v = (x.squeeze(0) for x in kv_to_store)
        if self.kind == PREFIX_PASS:
            self._staged[layer_idx] = (
                torch.cat([und_k, gen_k]),
                torch.cat([und_v, gen_v]),
            )
        elif self.kind == HISTORY_PASS:
            self._staged[layer_idx] = (gen_k, gen_v)

    def is_gen_only(self) -> bool:
        return self.kind != PREFIX_PASS

    def requires_natten_metadata(self) -> bool:
        return False

    def commit(self) -> None:
        if not self._layers:
            raise RuntimeError("the cache pass has not run")
        if self._committed:
            raise RuntimeError("a cache pass commits once")
        self._committed = True
        if self.kind == DENOISE_PASS:
            return
        if sorted(self._staged) != list(range(self._layers)):
            raise RuntimeError(
                f"a {self.kind} pass stored layers {sorted(self._staged)} of {self._layers}"
            )
        self.cache.store(self.kind, [self._staged[i] for i in range(self._layers)])


def _single_sample_generation_split(split_info: SplitInfo) -> tuple[int, int]:
    """``(text tokens, generation tokens)`` of a pass over one packed sample."""
    modes = split_info.attn_modes
    if modes.count("full") != 1 or modes[-1] != "full":
        raise ValueError(f"a cache pass needs one trailing generation split, got {modes}")
    if len(split_info.sample_lens) != 1:
        raise ValueError(
            f"a cache pass needs one packed sample, got {len(split_info.sample_lens)}"
        )
    return sum(split_info.split_lens[:-1]), split_info.split_lens[-1]


def _prefix_attention(
    packed_query_states: SequencePack,
    packed_key_states: SequencePack,
    packed_value_states: SequencePack,
    split_info: SplitInfo,
    packed_key_states_normalized: SequencePack | None,
) -> SequencePack:
    """The text attends causally to itself; the input images to the text and to each other."""
    text, photos = _single_sample_generation_split(split_info)
    if packed_query_states["sample_offsets"].shape[0] != 2:
        raise ValueError("the prefix pass needs exactly one packed sample")
    causal_q, causal_q_offsets = get_causal_seq(packed_query_states)
    causal_k, causal_k_offsets = get_causal_seq(packed_key_states)
    causal_v, _ = get_causal_seq(packed_value_states)
    causal_varlen_kwargs = (
        {}
        if not torch.is_grad_enabled()
        else dict(
            cumulative_seqlen_Q=causal_q_offsets,
            cumulative_seqlen_KV=causal_k_offsets,
            max_seqlen_Q=packed_query_states["max_causal_len"],
            max_seqlen_KV=packed_query_states["max_causal_len"],
        )
    )
    causal_out = attention(
        causal_q.unsqueeze(0),  # [1,N_text,H,D]
        causal_k.unsqueeze(0),
        causal_v.unsqueeze(0),
        is_causal=True,
        causal_type=(
            CausalType.DontCare
            if causal_q_offsets is causal_k_offsets
            else CausalType.TopLeft
        ),
        **causal_varlen_kwargs,
    )
    causal_out = causal_out.squeeze(0).flatten(-2, -1)  # [N_text,H*D]
    queries, _ = get_full_only_seq(packed_query_states)  # [N_full,H,D]
    # The generation pathway attends to the normalized text keys.
    keys = get_all_seq(
        packed_key_states_normalized
        if packed_key_states_normalized is not None
        else packed_key_states
    )  # [N_all,H_kv,D]
    values = get_all_seq(packed_value_states)
    output = attention(
        queries[:photos].unsqueeze(0),
        keys[: text + photos].unsqueeze(0),
        values[: text + photos].unsqueeze(0),
    ).squeeze(0)  # [N_photos,H,D]
    # Rows past the input images are sequence-pack padding.
    padding = queries.shape[0] - output.shape[0]
    if padding:
        output = torch.cat((output, output.new_zeros(padding, *output.shape[1:])))
    return from_mode_splits(causal_out, output.flatten(-2, -1), packed_query_states)


def _concat_kv(context, history, current):
    """Materialize the original context/history/current order."""
    return torch.cat([context, *history, current]).unsqueeze(0)


def _cached_block_attention(
    packed_query_states: SequencePack,
    packed_key_states: SequencePack,
    packed_value_states: SequencePack,
    split_info: SplitInfo,
    memory_value: KvMemoryValue,
) -> SequencePack:
    """The pass's one block attends to the text, input images, history and itself, in that order."""
    assert memory_value.context is not None
    _, block = _single_sample_generation_split(split_info)
    shapes = split_info.vision_token_shapes
    if shapes:
        frames, height, width = shapes[-1]
        if frames * height * width != block:
            raise ValueError(
                f"a cache pass carries exactly one generated block, got {block} generation "
                f"tokens for a block of {tuple(shapes[-1])}"
            )
    queries, _ = get_full_only_seq(packed_query_states)  # [N_full,H,D]
    keys, _ = get_full_only_seq(packed_key_states)  # [N_full,H_kv,D]
    values, _ = get_full_only_seq(packed_value_states)
    history_keys = [k for k, _ in memory_value.history]
    history_values = [v for _, v in memory_value.history]
    output = attention(
        queries[:block].unsqueeze(0),
        _concat_kv(memory_value.context[0], history_keys, keys[:block]),
        _concat_kv(memory_value.context[1], history_values, values[:block]),
    ).squeeze(0)  # [N_block,H,D]
    # Rows past the block are sequence-pack padding.
    padding = queries.shape[0] - block
    if padding:
        output = torch.cat((output, output.new_zeros(padding, *output.shape[1:])))
    text_queries, _ = get_causal_seq(packed_query_states)  # [0,H,D]
    return from_mode_splits(
        text_queries.flatten(-2, -1), output.flatten(-2, -1), packed_query_states
    )


def kv_cache_dispatch_attention(
    packed_query_states: SequencePack,
    packed_key_states: SequencePack,
    packed_value_states: SequencePack,
    attention_mask: SplitInfo,
    natten_metadata: dict | None = None,
    memory_value: MemoryValue | None = None,
    packed_key_states_normalized: SequencePack | None = None,
) -> tuple[SequencePack, KVToStore | None]:
    """Cosmos's attention dispatch, with cache passes reading the cache."""
    if not isinstance(memory_value, KvMemoryValue):
        return mot_attention.dispatch_attention(
            packed_query_states,
            packed_key_states,
            packed_value_states,
            attention_mask,
            natten_metadata=natten_metadata,
            memory_value=memory_value,
            packed_key_states_normalized=packed_key_states_normalized,
        )
    if memory_value.kind == PREFIX_PASS:
        output = _prefix_attention(
            packed_query_states,
            packed_key_states,
            packed_value_states,
            attention_mask,
            packed_key_states_normalized,
        )
    else:
        # The text is cached, so the pass's keys are the block's generation keys only.
        output = _cached_block_attention(
            packed_query_states,
            packed_key_states,
            packed_value_states,
            attention_mask,
            memory_value,
        )
    # Cosmos's attention layer hands the pass's keys and values to write_for_layer.
    return output, None


def install_kv_cache_attention(network: nn.Module) -> None:
    """Route every attention layer of ``network`` through the cache-aware dispatch."""
    for module in network.modules():
        if isinstance(module, PackedAttentionMoT):
            module.dispatch_attention_fn = kv_cache_dispatch_attention
