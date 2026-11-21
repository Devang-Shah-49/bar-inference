#!/usr/bin/env python3
"""Load the pinned Faynt checkpoint and check action and cache behavior."""

from contextlib import contextmanager
import math
import sys

import torch
from transformers import AutoModel

from faynt_fixture import group_id, inputs, lane_groups, verified_file

MODEL_ID = "frisson-labs/Faynt-10M-Expert"
MODEL_REV = "2314a8c675503f8325653b6dc407b8d4ef6d62c4"
MODEL_FILES = {
    "config.json": "90803e638eed0615487caead9c10c47547b6176f86d48b6faec2e2899c25d5ea",
    "configuration_faynt.py": "4c8c7132a216d08ab6ecead6a9bdca54c81207e6081186a1ff5cac8f25da6631",
    "controller_codec.py": "4a51a6eb2bd1da48a1a7c852194d914ab6e5072b7d353096f351e89b24252286",
    "faynt_native.py": "92038859a67f7db5853eb43b75c4cb0900cd0d8c0fb5a75b7b77641ad748e77d",
    "modeling_faynt.py": "c1bb3134c740c602a85a1200333763f0c920c9bf89a252dd494cb639e08ec297",
    "tensor_batch.py": "07c39e9e5d5152b9d8d73aa74edf77c690db53f45b6ec03c6d4e64c80f4814ed",
    "model.safetensors": "f56d7055cdcc9e2a4187f2ed9475d89fc51ec2c61ccbb7ae98f68ed9361d27b0",
}
CAPACITY = 256
SEED = 2026
ATOL, RTOL = 5e-4, 1e-4
LIFECYCLE_STEPS = 3 * CAPACITY + 17
MODES = ("full_recompute", "cached_native", "cached_gather")


def load_model(assets, model_override, device):
    model_dir = model_override or assets / MODEL_REV
    for filename, sha256 in MODEL_FILES.items():
        url = None if model_override else f"https://huggingface.co/{MODEL_ID}/resolve/{MODEL_REV}/{filename}"
        verified_file(model_dir / filename, sha256, url)
    model = AutoModel.from_pretrained(
        str(model_dir.resolve()), trust_remote_code=True, local_files_only=True,
        use_safetensors=True,
    ).eval().to(device)
    policy = model.policy
    parameters = sum(parameter.numel() for parameter in model.parameters())
    if policy.config.context_length != CAPACITY or parameters != 10_163_629:
        raise ValueError("Unexpected Faynt checkpoint shape")
    if not (next(model.parameters()).dtype == policy.config.torch_compute_dtype
            == policy.config.torch_cache_dtype == torch.float32):
        raise ValueError("Expected FP32 weights, compute, and cache")
    return model


@torch.inference_mode()
def synthetic_smoke(model, device):
    smoke = model.sample(
        **model.example_inputs(batch_size=2, sequence_length=8),
        temperature=1.0,
        generator=torch.Generator(device=device).manual_seed(SEED),
    )
    shapes = {
        "buttons": list(smoke.logits["buttons"].shape),
        "main_stick": list(smoke.logits["main_stick"].shape),
        "packed_controller": list(smoke.controller.as_packed_tensor().shape),
    }
    assert shapes == {"buttons": [2, 8, 728], "main_stick": [2, 8, 85], "packed_controller": [2, 8, 13]}
    return shapes


@torch.inference_mode()
def native_examples(model, trace, device):
    reset_one = torch.ones(1, dtype=torch.bool, device=device)
    keep_one = torch.zeros_like(reset_one)
    cache = model.init_cache(batch_size=1)
    generator = torch.Generator(device=device).manual_seed(SEED)
    examples = []
    for index in range(16):
        game = trace.frame(index)
        output = model.step(
            **inputs(game), cache=cache, reset_mask=reset_one if index == 0 else keep_one,
            temperature=1.0, generator=generator,
        )
        packed = output.controller.as_packed_tensor()
        assert output.cache is cache
        assert packed.shape == (1, 13) and bool(torch.isfinite(packed).all())
        if index in (0, 1, 7, 15):
            examples.append({
                "input_frame": index,
                "predicts_frame": index + 1,
                "input_action_from_replay": model.codec.coerce_controller(game["p0"]["controller"]).as_packed_tensor()[0].tolist(),
                "predicted_buttons_label": int(output.labels.buttons[0]),
                "predicted_stick_label": int(output.labels.main_stick[0]),
                "predicted_packed_controller": packed[0].tolist(),
            })
    return examples


def full_latest(model, game):
    """Recompute the whole backbone, then run the released greedy head once."""
    policy = model.policy
    previous = model.codec.encode(game["p0"]["controller"])
    encoded = policy.encoder(game, previous)
    hidden, _ = policy.backbone(encoded, use_cache=False)
    latest_previous = type(previous)(previous.buttons[:, -1], previous.main_stick[:, -1])
    head = policy.controller_head(hidden[:, -1], latest_previous)
    return model._output(head, None)

def cached_latest(model, game, cache, reset_mask):
    return model.step(**inputs(game), cache=cache, reset_mask=reset_mask, sample=False)


def batched_gather(cache, layer_index, lengths, next_write):
    offsets = torch.arange(cache.capacity, device=cache.keys.device)
    valid = offsets[None, :] < lengths[:, None]
    indices = (next_write[:, None] - lengths[:, None] + offsets[None, :]) % cache.capacity
    gather_index = indices[:, :, None, None].expand(cache.keys[layer_index].shape)
    keys = torch.gather(cache.keys[layer_index], 1, gather_index)
    values = torch.gather(cache.values[layer_index], 1, gather_index)
    mask = valid[:, :, None, None]
    return torch.where(mask, keys, 0.0), torch.where(mask, values, 0.0), valid


@contextmanager
def cache_implementation(model, variant):
    """Temporarily replace only chronological gathering in the pinned model module."""
    module = sys.modules[model.policy.backbone.__class__.__module__]
    original = module._chronological_cache_layer
    assert original is not batched_gather
    if variant == "cached_gather":
        module._chronological_cache_layer = batched_gather
    try:
        yield
    finally:
        module._chronological_cache_layer = original


def decision(model, variant, game, cache, reset):
    if variant == "full_recompute":
        return full_latest(model, game)
    return cached_latest(model, game, cache, reset)


def logit_check(left, right):
    error = float((left.float() - right.float()).abs().max())
    if not math.isfinite(error):
        return None, False
    return error, torch.allclose(left, right, atol=ATOL, rtol=RTOL)


def compare(reference, candidate, ref_index=slice(None), candidate_index=slice(None)):
    buttons_match = torch.equal(reference.labels.buttons[ref_index], candidate.labels.buttons[candidate_index])
    stick_match = torch.equal(reference.labels.main_stick[ref_index], candidate.labels.main_stick[candidate_index])
    buttons_error, buttons_close = logit_check(
        reference.logits["buttons"][ref_index], candidate.logits["buttons"][candidate_index],
    )
    stick_error, stick_close = (None, False)
    if buttons_match:
        stick_error, stick_close = logit_check(
            reference.logits["main_stick"][ref_index], candidate.logits["main_stick"][candidate_index],
        )
    packed_match = torch.equal(
        reference.controller.as_packed_tensor()[ref_index],
        candidate.controller.as_packed_tensor()[candidate_index],
    )
    return {
        "buttons_match": buttons_match, "stick_match": stick_match,
        "packed_match": packed_match, "buttons_max_abs": buttons_error,
        "stick_max_abs": stick_error,
        "pass": buttons_match and stick_match and packed_match and buttons_close and stick_close,
    }


@torch.inference_mode()
def check_comparison(model, clips, batch, device):
    rows = []
    for ids in lane_groups("expanded", batch):
        history = clips.select(ids)
        native_cache = model.init_cache(batch_size=batch)
        changed_cache = model.init_cache(batch_size=batch)
        reset = torch.zeros(batch, dtype=torch.bool, device=device)
        for length in range(1, CAPACITY + 1):
            game = history.frame(length - 1)
            reset.fill_(length == 1)
            full = full_latest(model, history.prefix(0, length))
            native = model.step(**inputs(game), cache=native_cache, reset_mask=reset, sample=False)
            with cache_implementation(model, "cached_gather"):
                changed = model.step(**inputs(game), cache=changed_cache, reset_mask=reset, sample=False)
            identity = {"batch_size": batch, "group": group_id(ids), "context_frames": length}
            rows.append({"check": "full_vs_native", **identity, **compare(full, native)})
            rows.append({"check": "native_vs_gather", **identity, **compare(native, changed)})
            if length in (1, 8, 32, 128, CAPACITY):
                stock = model(**inputs(history.prefix(0, length)))
                rows.append({"check": "stock_vs_full", **identity,
                             **compare(stock, full, ref_index=(slice(None), -1))})
    return rows


@torch.inference_mode()
def check_cache_lifecycle(model, trace, device):
    reset_one = torch.ones(1, dtype=torch.bool, device=device)
    keep_one = torch.zeros_like(reset_one)
    ring = model.init_cache(batch_size=1)
    observations = []
    checkpoints = (1, CAPACITY - 1, CAPACITY, CAPACITY + 1, 2 * CAPACITY, 2 * CAPACITY + 1)
    wraps = (CAPACITY + 1, 2 * CAPACITY + 1)
    for count in range(1, 2 * CAPACITY + 2):
        before = ring.chronological(0) if count in wraps else None
        cached_latest(model, trace.frame(count - 1), ring, reset_one if count == 1 else keep_one)
        if count not in checkpoints:
            continue
        length, write, position = (int(value[0]) for value in (ring.valid_length, ring.write_position, ring.next_position))
        assert (length, write, position) == (min(count, CAPACITY), count % CAPACITY, count), f"Bad cache metadata at step {count}"
        if before is not None:
            keys, values, valid = ring.chronological(0)
            assert bool(valid.all()) and bool(before[2].all())
            assert torch.equal(keys[:, :-1], before[0][:, 1:]), f"Key order changed at step {count}"
            assert torch.equal(values[:, :-1], before[1][:, 1:]), f"Value order changed at step {count}"
            assert torch.equal(keys[:, -1], ring.keys[0, :, 0])
            assert torch.equal(values[:, -1], ring.values[0, :, 0])
            assert not torch.equal(keys[:, -1], before[0][:, 0]), f"Expected a new key at step {count}"
        observations.append({
            "step": count, "valid_length": length, "next_write_slot": write,
            "next_position": position, "layer0_eviction_checked": before is not None,
        })

    joint = model.init_cache(batch_size=2)
    continuing = model.init_cache(batch_size=1)
    both_keep = torch.zeros(2, dtype=torch.bool, device=device)
    split_reset = torch.tensor([True, False], device=device)
    for index in range(8):
        cached_latest(model, trace.pair_frames(index, CAPACITY + index), joint, both_keep)
        cached_latest(model, trace.frame(CAPACITY + index), continuing, keep_one)

    new_index, continuing_index = 2 * CAPACITY, CAPACITY + 8
    actual = cached_latest(model, trace.pair_frames(new_index, continuing_index), joint, split_reset)
    fresh = cached_latest(model, trace.frame(new_index), model.init_cache(batch_size=1), reset_one)
    ongoing = cached_latest(model, trace.frame(continuing_index), continuing, keep_one)
    metadata = {
        "valid_length": joint.valid_length.tolist(),
        "write_position": joint.write_position.tolist(),
        "next_position": joint.next_position.tolist(),
    }
    assert all(counts == [1, 9] for counts in metadata.values()), metadata
    fresh_check = compare(fresh, actual, ref_index=0, candidate_index=0)
    ongoing_check = compare(ongoing, actual, ref_index=0, candidate_index=1)
    assert fresh_check["pass"] and ongoing_check["pass"], (fresh_check, ongoing_check)
    return {
        "ring_checkpoints": observations, "cache_storage": ring.storage_report(),
        "mixed_reset": {"metadata": metadata, "fresh_slot": fresh_check, "continuing_slot": ongoing_check},
    }


@torch.inference_mode()
def check_continuous(model, clips, batch, device):
    history = clips.select(lane_groups("expanded", batch)[0])
    native_cache = model.init_cache(batch_size=batch)
    changed_cache = model.init_cache(batch_size=batch)
    reset_times = [2 * CAPACITY + 11 + 2 * lane for lane in range(batch)]
    rows = []
    for step in range(LIFECYCLE_STEPS):
        reset = torch.tensor([step == 0 or step == when for when in reset_times], device=device)
        game = history.frame(step)
        native = model.step(**inputs(game), cache=native_cache, reset_mask=reset, sample=False)
        with cache_implementation(model, "cached_gather"):
            changed = model.step(**inputs(game), cache=changed_cache, reset_mask=reset, sample=False)
        result = compare(native, changed)
        if step in (0, 254, 255, 256, 511, 512, LIFECYCLE_STEPS - 1) or step in reset_times:
            age = [step - when + 1 if step >= when else step + 1 for when in reset_times]
            for cache in (native_cache, changed_cache):
                assert cache.valid_length.tolist() == [min(a, CAPACITY) for a in age]
                assert cache.write_position.tolist() == [a % CAPACITY for a in age]
                assert cache.next_position.tolist() == age
            for field in ("keys", "values", "valid_length", "write_position", "next_position"):
                assert torch.equal(getattr(native_cache, field), getattr(changed_cache, field)), field
        rows.append({"batch_size": batch, "step": step + 1,
                     "reset_lanes": ",".join(str(i) for i, when in enumerate(reset_times)
                                             if step == 0 or step == when), **result})
    return rows


@torch.inference_mode()
def check_independent_reset(model, clips, variant, device):
    history, ongoing = clips.select((0, 1)), clips.select((1,))
    cache = model.init_cache(batch_size=2)
    reference_cache = model.init_cache(batch_size=1)
    keep_two = torch.zeros(2, dtype=torch.bool, device=device)
    keep_one = torch.zeros(1, dtype=torch.bool, device=device)
    with cache_implementation(model, variant):
        for index in range(8):
            decision(model, variant, history.frame(index), cache, keep_two)
            decision(model, variant, ongoing.frame(index), reference_cache, keep_one)
        actual = decision(model, variant, history.frame(8), cache, torch.tensor([True, False], device=device))
        fresh = decision(model, variant, clips.select((0,)).frame(8), model.init_cache(batch_size=1), keep_one)
        continued = decision(model, variant, ongoing.frame(8), reference_cache, keep_one)
        fresh_check = compare(fresh, actual, ref_index=0, candidate_index=0)
        ongoing_check = compare(continued, actual, ref_index=0, candidate_index=1)
        assert cache.valid_length.tolist() == [1, 9]
    return {"variant": variant, "fresh": fresh_check, "continuing": ongoing_check,
            "pass": fresh_check["pass"] and ongoing_check["pass"]}


@torch.inference_mode()
def check_gather_storage(model, device):
    module = sys.modules[model.policy.backbone.__class__.__module__]
    original_gather = module._chronological_cache_layer
    generator = torch.Generator(device=device).manual_seed(SEED)
    cache = model.init_cache(batch_size=8)
    cache.keys.normal_(generator=generator)
    cache.values.normal_(generator=generator)
    lengths = torch.tensor([0, 1, 8, 32, 128, 255, 256, 256], device=device)
    writes = torch.tensor([0, 1, 8, 32, 128, 255, 0, 17], device=device)
    for layer in range(cache.n_layers):
        reference = original_gather(cache, layer, lengths, writes)
        candidate = batched_gather(cache, layer, lengths, writes)
        assert all(torch.equal(a, b) for a, b in zip(reference, candidate)), f"Gather mismatch at layer {layer}"
    return {"layers": cache.n_layers, "lane_lengths": lengths.tolist(), "exact_storage_match": True}
