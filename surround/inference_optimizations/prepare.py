"""Prepare only the inputs consumed by the vision-only AR sampler."""

import torch


def encode_context_and_placeholder(model, raw, num_items, condition_indexes):
    if (
        torch.is_grad_enabled()
        or num_items != [len(raw)]
        or len(raw) < 2
        or condition_indexes != [[]]
    ):
        raise ValueError("Optimized preparation requires one fully generated AR target with input photos")
    target = raw[-1]
    tok = model.tokenizer_vision_gen
    if target.ndim != 5 or target.shape[0] != 1 or target.shape[1] != 3:
        raise ValueError("Unexpected target shape")
    _, _, t, h, w = target.shape
    s = tok.spatial_compression_factor
    if h % s or w % s or (t - 1) % tok.temporal_compression_factor:
        raise ValueError("Target must match VAE lattice")
    context = [model.encode(state).contiguous().float() for state in raw[:-1]]
    # AR sampling and render feature validation need the target latent shape,
    # not its initial values.
    placeholder = target.new_zeros(
        (1, tok.latent_ch, tok.get_latent_num_frames(t), h // s, w // s),
        dtype=torch.float32,
    )
    return [*context, placeholder]


def prepare_ar(model, data_batch, seed):
    from cosmos_framework.data.generator.sequence_packing import build_sequence_plans_from_data_batch

    plans = build_sequence_plans_from_data_batch(
        data_batch=data_batch,
        input_video_key=model.input_video_key,
        input_image_key=model.input_image_key,
    )
    conditions = [p.condition_frame_indexes_vision for p in plans]
    if (
        len(plans) != 1
        or len(seed) != 1
        or conditions != [[]]
        or model.config.action_gen
        or model.config.sound_gen
    ):
        raise ValueError("Optimized preparation only supports one fully generated vision-only AR sample")
    clean = model.get_data_and_condition(data_batch, vision_condition_indexes=conditions)
    text, _ = model._get_inference_text_tokens(data_batch, False)
    return plans, clean, text
