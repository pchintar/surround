# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Few-step autoregressive generation from input images and a rendered point cloud.

The autoregressive checkpoints are distilled from a bidirectional one by self-forcing distribution
matching (DMD). They generate the target in blocks of ``block_causal_frames`` latent frames, each
attending to the text, the input images, the finished blocks and itself. Every block starts from fresh
noise and takes the checkpoint's ``STUDENT_STEPS`` steps: each step predicts the clean block,
and every step but the last noises that prediction again to the next level. The finished block
then becomes history as clean frames without timestep conditioning. Keys and values of the text,
input images and history come from a cache (``kv_cache``), so each pass carries only its block, and a
clip of any length takes memory bounded by the cache window. Sampling uses no guidance.
"""

from __future__ import annotations

import math
import os
from collections.abc import Callable
from dataclasses import replace
from functools import partial
from typing import Any

import torch
from cosmos_framework.data.generator.sequence_packing import (
    PackedSequence,
    SequencePlan,
)
from cosmos_framework.model.generator.mot.cosmos3_vfm_network import (
    Cosmos3VFMNetworkConfig,
)
from cosmos_framework.model.generator.omni_mot_model import OmniMoTModel
from cosmos_framework.model.generator.utils.data_and_condition import (
    GenerationDataClean,
)
from torch import nn
from surround.worldgauge.noise import couple_noise
from surround.point_cloud_conditioning.kv_cache import (
    BlockKvCache,
    install_kv_cache_attention,
    KvPass,
    validate_kv_window,
)
from surround.point_cloud_conditioning.model import (
    PointCloudCosmos3VFMNetwork,
    PointCloudOmniMoTModel,
)

# Denoising steps per block the checkpoints were distilled to.
STUDENT_STEPS = 4


def student_sigmas(num_steps: int, shift: float) -> list[float]:
    """Noise levels of the few-step schedule: unshifted levels 1 - k/N, then the flow shift."""
    levels = torch.tensor(
        [1 - k / num_steps for k in range(num_steps)], dtype=torch.float64
    )
    return (shift * levels / (1 + (shift - 1) * levels)).tolist()


class PointCloudAutoregressiveModel(PointCloudOmniMoTModel):
    """Generate a clip block by block from input images and a point-cloud render of its camera path."""

    def __init__(
        self,
        config: Any,
        *,
        block_causal_frames: int,
        kv_cache_window_blocks: int = 3,
        kv_cache_sink_blocks: int = 1,
        **kwargs: Any,
    ) -> None:
        if type(block_causal_frames) is not int or block_causal_frames < 1:
            raise ValueError(
                f"block_causal_frames must be a positive integer, got {block_causal_frames!r}"
            )
        if kwargs.get("target_rope_start") is None:
            raise ValueError("autoregressive generation needs a fixed target_rope_start")
        # Latent frames per generated block.
        self._block_causal_frames = block_causal_frames
        # Blocks each cached pass attends to, its own included; -1 never evicts.
        window = None if kv_cache_window_blocks == -1 else kv_cache_window_blocks
        validate_kv_window(window, kv_cache_sink_blocks)
        self._kv_cache_window_blocks = window
        self._kv_cache_sink_blocks = kv_cache_sink_blocks
        super().__init__(config, **kwargs)

    def build_network(
        self,
        *,
        language_model: nn.Module,
        network_config: Cosmos3VFMNetworkConfig,
    ) -> PointCloudCosmos3VFMNetwork:
        network = super().build_network(
            language_model=language_model, network_config=network_config
        )
        install_kv_cache_attention(network)
        return network

    @property
    def _flow_shift(self) -> float:
        return float(self.rectified_flow_video.noise_scheduler.config.shift)

    @property
    def _num_train_timesteps(self) -> int:
        return int(self.rectified_flow_video.noise_scheduler.config.num_train_timesteps)

    # ------------------------ sampling ------------------------

    def generate_samples_from_batch(
        self,
        data_batch: dict[str, Any],
        *args: Any,
        guidance: float = 1.0,
        seed: list[int] | int = 1,
        num_steps: int = STUDENT_STEPS,
        shift: float | None = None,
        **kwargs: Any,
    ) -> dict[str, list[torch.Tensor]]:
        """Generate the target block by block, every block taking all the student's steps."""
        del args, kwargs
        if guidance != 1.0:
            raise ValueError(
                f"autoregressive checkpoints sample without guidance, got guidance={guidance}"
            )
        if num_steps != STUDENT_STEPS:
            raise ValueError(
                f"autoregressive checkpoints sample with their {STUDENT_STEPS} trained steps, "
                f"got num_steps={num_steps}"
            )
        if shift is not None and not math.isclose(shift, self._flow_shift):
            raise ValueError(
                f"the student's steps use its trained shift {self._flow_shift}, got shift={shift}"
            )
        parallel = self.parallel_dims
        if parallel is not None and (parallel.cp_enabled or parallel.cfgp_enabled):
            raise ValueError(
                "autoregressive sampling runs without context or CFG parallelism"
            )
        if not isinstance(seed, list) or len(seed) != 1:
            raise ValueError(
                f"autoregressive sampling takes one seed per call, got {seed}"
            )
        profile = os.environ.get("SURROUND_WORLDSIGHT") == "1"
        if profile:
            from surround.worldsight.probe import stage
        else:
            from contextlib import nullcontext

        accel_mode = os.environ.get("SURROUND_ACCEL_MODE")
        if accel_mode:
            from surround.worldsight.accel_probe import prepare as accel_prepare, rollout as accel_rollout

            plans, clean, text_tokens = accel_prepare(self, data_batch, seed, accel_mode)
        else:
            with (stage("prepare", True) if profile else nullcontext()):
                plans, clean, text_tokens, *_ = self._prepare_inference_data(data_batch, seed)
        if clean.batch_size != 1 or len(plans) != 1:
            raise ValueError("autoregressive sampling generates one sample per call")
        # Cache passes pack items one at a time; replaced spatial positions would also switch
        # Cosmos to float positions, so they are not supported.
        if clean.spatial_positions_vision is not None:
            raise ValueError("autoregressive generation keeps Cosmos's spatial positions")
        assert clean.x0_tokens_vision is not None
        shape = clean.x0_tokens_vision[-1].shape  # [1,C,T,H,W]
        if shape[2] % self._block_causal_frames != 0:
            raise ValueError(
                f"the target has {shape[2]} latent frames, not a multiple of the "
                f"{self._block_causal_frames}-frame block: num_frames must be "
                f"{4 * self._block_causal_frames}k - 3"
            )
        generator = torch.Generator(device=self.tensor_kwargs_fp32["device"])
        generator.manual_seed(seed[0])
        if accel_mode:
            with torch.no_grad():
                latents = accel_rollout(self, accel_mode, text_tokens=text_tokens,
                                        plan=plans[0], clean=clean, generator=generator)
        else:
            with torch.no_grad(), (stage("rollout", True) if profile else nullcontext()):
                latents = self._rollout(
                    text_tokens=text_tokens, plan=plans[0], clean=clean, generator=generator
                )
        return {"vision": [latents.reshape(shape)]}

    def _rollout(
        self,
        *,
        text_tokens: list[list[int]],
        plan: SequencePlan,
        clean: GenerationDataClean,
        generator: torch.Generator,
    ) -> torch.Tensor:  # [1,C,T,H,W], fp32
        assert clean.x0_tokens_vision is not None
        shape = clean.x0_tokens_vision[-1].shape
        block = self._block_causal_frames
        cache = BlockKvCache(
            block_frames=block,
            window_blocks=self._kv_cache_window_blocks,
            sink_blocks=self._kv_cache_sink_blocks,
        )
        self._prefill_kv_cache(cache, text_tokens=text_tokens, plan=plan, clean=clean)
        history: list[torch.Tensor] = []
        for start in range(0, shape[2], block):
            latents = torch.randn(
                (*shape[:2], block, *shape[3:]),
                generator=generator,
                **self.tensor_kwargs_fp32,
            )
            latents = couple_noise(latents)
            cache.evict_to_window()
            velocity = partial(
                self._cached_velocity, cache=cache, plan=plan, clean=clean, start=start
            )
            estimate = self._denoise_block(latents, generator=generator, velocity=velocity)
            history.append(estimate)
            if start + block < shape[2]:
                # The finished block becomes clean history for the blocks after it.
                self._block_velocity(
                    cache.history_pass(start),
                    plan=plan,
                    clean=clean,
                    block=estimate,
                    sigma=0.0,
                    clean_block=True,
                )
        return torch.cat(history, dim=2)

    def _denoise_block(
        self,
        latents: torch.Tensor,
        *,
        generator: torch.Generator,
        velocity: Callable[[torch.Tensor, float], torch.Tensor],
    ) -> torch.Tensor:
        """The few-step schedule: predict the clean block, then noise it to the next level."""
        sigmas = student_sigmas(STUDENT_STEPS, self._flow_shift)
        for step, sigma in enumerate(sigmas):
            estimate = latents - sigma * velocity(latents, sigma).float()
            if step + 1 < len(sigmas):
                noise = torch.randn(
                    estimate.shape,
                    generator=generator,
                    dtype=estimate.dtype,
                    device=estimate.device,
                )
                noise = couple_noise(noise)
                latents = (1 - sigmas[step + 1]) * estimate + sigmas[step + 1] * noise
        return estimate

    def _cached_velocity(
        self,
        latents: torch.Tensor,
        sigma: float,
        *,
        cache: BlockKvCache,
        plan: SequencePlan,
        clean: GenerationDataClean,
        start: int,
    ) -> torch.Tensor:
        return self._block_velocity(
            cache.denoise_pass(start), plan=plan, clean=clean, block=latents, sigma=sigma
        )

    # ------------------------ K/V cache passes ------------------------

    def _prefill_kv_cache(
        self,
        cache: BlockKvCache,
        *,
        text_tokens: list[list[int]],
        plan: SequencePlan,
        clean: GenerationDataClean,
    ) -> None:
        """Cache the text and input images, and place target frame 0 where a full pass puts it."""
        assert clean.x0_tokens_vision is not None
        assert self._target_rope_start is not None
        photos = list(clean.x0_tokens_vision[:-1])
        if not photos:
            raise ValueError("autoregressive generation needs at least one input image")
        features = clean.vision_patch_features
        positions = clean.temporal_positions_vision
        context = replace(
            clean,
            x0_tokens_vision=photos,
            vision_patch_features=None if features is None else list(features[:-1]),
            temporal_positions_vision=(
                None if positions is None else list(positions[:-1])
            ),
            num_vision_items_per_sample=[len(photos)],
        )
        last_photo = photos[-1].shape[2]
        # Cosmos's own packer: the input images keep their places and nothing takes the target's.
        packed = OmniMoTModel._pack_input_sequence(
            self,
            [replace(plan, condition_frame_indexes_vision=list(range(last_photo)))],
            text_tokens,
            context,
            torch.zeros((1, 1), dtype=torch.float32),
            include_end_of_generation_token=self._derive_include_end_of_generation_token(),
        )
        assert packed.vision is not None
        first_photo_token = int(packed.vision.sequence_indexes[0])
        photos_start = int(packed.position_ids[0, first_photo_token])
        # The target starts target_rope_start temporal positions after the first input image.
        cache.temporal_origin = photos_start + self._target_rope_start
        self._run_kv_pass(packed, context, cache.prefix_pass())

    def _block_velocity(
        self,
        kv_pass: KvPass,
        *,
        plan: SequencePlan,
        clean: GenerationDataClean,
        block: torch.Tensor,  # [1,C,T_block,H,W]
        sigma: float,
        clean_block: bool = False,
    ) -> torch.Tensor:  # [1,C,T_block,H,W]
        """Velocity of one target block at its absolute position, attending to the cache.

        A clean block is condition frames without timestep conditioning; otherwise every frame
        is at ``sigma``.
        """
        origin = kv_pass.cache.temporal_origin
        assert origin is not None
        frames = block.shape[2]
        start = kv_pass.start_frame
        features = clean.vision_patch_features
        positions = clean.temporal_positions_vision
        gen = replace(
            clean,
            x0_tokens_vision=[block],
            vision_patch_features=(
                None if features is None else [features[-1][start : start + frames]]
            ),
            temporal_positions_vision=(
                None if positions is None else [positions[-1][start : start + frames]]
            ),
            num_vision_items_per_sample=[1],
        )
        condition = list(range(frames)) if clean_block else []
        packed = OmniMoTModel._pack_input_sequence(
            self,
            [replace(plan, condition_frame_indexes_vision=condition)],
            [[]],
            gen,
            torch.full((1, 1), sigma * self._num_train_timesteps, dtype=torch.float32),
            include_end_of_generation_token=self._derive_include_end_of_generation_token(),
            skip_text_tokens=True,
            initial_mrope_temporal_offset=origin + start,
        )
        return self._run_kv_pass(packed, gen, kv_pass).reshape(block.shape)

    def _run_kv_pass(
        self, packed: PackedSequence, gen: GenerationDataClean, kv_pass: KvPass
    ) -> torch.Tensor:
        assert packed.vision is not None and gen.x0_tokens_vision is not None
        packed.vision.tokens = [
            x.to(**self.tensor_kwargs) for x in gen.x0_tokens_vision
        ]
        packed.to_cuda()
        out = self.denoise(net=self.net, data_batch_packed=packed, memory=kv_pass)
        kv_pass.commit()
        return out["preds_vision"][-1]

