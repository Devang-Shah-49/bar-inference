"""Load the trained H=1 reference and instrument its native decision path."""

import importlib
import json
import sys
import time

import numpy as np
import torch

from bar_fixture import STAGES


def fence(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def receive_order(payload):
    """Timestamp an in-process recording receiver; no engine call is made."""
    return time.perf_counter_ns(), len(payload)


class Reference:
    """Use the checkpoint's own specs, encoder, decoder and native predict_orders."""

    def __init__(self, model_dir, checkpoint):
        sys.path.insert(0, str(model_dir.resolve()))
        self.training = importlib.import_module("bar_policy.training")
        self.features = importlib.import_module("bar_policy.features")
        self.decoder_module = importlib.import_module("bar_policy.action_decoder")
        self.collate = importlib.import_module("bar_policy.state_encoder").collate
        if not self.training.__file__.startswith(str(model_dir.resolve()) + "/"):
            raise RuntimeError("A different bar_policy package is already imported.")
        enc, dec, self.fspec, self.aspec, self.meta = self.training.load_checkpoint(checkpoint, "cpu")
        self.weights = {"encoder": enc.state_dict(), "decoder": dec.state_dict()}
        self.parameters = {"encoder": enc.num_parameters(), "decoder": dec.num_parameters()}
        assert self.parameters == {"encoder": 32720, "decoder": 203733}
        assert len(self.aspec.types) == 36 and len(self.aspec.grid) == 864

    def policy(self, trace, device):
        enc, dec = self.training.build_model(
            self.fspec, self.aspec, self.meta["encoder_kwargs"], self.meta["decoder_kwargs"],
        )
        enc.load_state_dict(self.weights["encoder"])
        dec.load_state_dict(self.weights["decoder"])
        return Policy(self, trace, enc.eval().to(device), dec.eval().to(device), device)


class Policy:
    """Measure the same seven fenced stages and greedy output rule as the notebook."""

    def __init__(self, reference, trace, encoder, decoder, device):
        self.reference, self.trace = reference, trace
        self.encoder, self.decoder, self.device = encoder, decoder, device
        self.events = [torch.cuda.Event(enable_timing=True) for _ in range(4)] if device.type == "cuda" else None

    def native_orders(self, row):
        ref = self.reference
        return ref.training.predict_orders(self.encoder, self.decoder, ref.fspec, ref.aspec,
                                           [row], map_name=self.trace.map_name)

    @torch.inference_mode()
    def decide(self, frame):
        ref, trace, device, events = self.reference, self.trace, self.device, self.events
        enc, dec = self.encoder, self.decoder
        t0 = time.perf_counter_ns()
        row = trace.history_rows(frame, 1)[-1]
        th = time.perf_counter_ns()
        encoded = ref.fspec.encode(row, map_name=trace.map_name)
        host = ref.collate([encoded])
        t1 = time.perf_counter_ns()
        batch = {key: value.to(device) for key, value in host.items()}
        fence(device)
        t2 = time.perf_counter_ns()
        active = bool((encoded.relation == ref.features.RELATION_OWN).any())
        if events:
            events[0].record()
        assert all(tensor.device == device for tensor in batch.values())
        assert next(enc.parameters()).device == next(dec.parameters()).device == device
        hidden = enc(batch) if active else None
        if events:
            events[1].record()
        fence(device)
        t3 = time.perf_counter_ns()
        if events:
            events[2].record()
        own, targets = ref.decoder_module.candidate_masks(batch)
        predicted = dec.decode(hidden, own, targets, sample=False) if active else None
        if events:
            events[3].record()
        fence(device)
        t4 = time.perf_counter_ns()
        orders = [ref.aspec.decode(encoded, predicted[0])] if active else [None]
        t5 = time.perf_counter_ns()
        recorded = json.dumps({"orders": orders}, allow_nan=False)
        t6, recorded_bytes = receive_order(recorded.encode())
        times = [t0, th, t1, t2, t3, t4, t5, t6]
        result = {key: (end - start) / 1e6 for key, start, end in zip(STAGES, times, times[1:])}
        result.update({
            "processing_ns": t0, "input_ready_ns": t2,
            "gpu_finished_ns": t4 if events else None, "model_finished_ns": t4,
            "order_ready_ns": t5, "executor_received_ns": t6, "service_ms": (t6 - t0) / 1e6,
            "encoder_event_ms": events[0].elapsed_time(events[1]) if events else None,
            "decoder_event_ms": events[2].elapsed_time(events[3]) if events else None,
            "orders": orders, "serialized_bytes": recorded_bytes, "units_total": encoded.n_units_total,
            "unit_slots": batch["unit_mask"].shape[1], "recipients": len(orders[0]["unit_ids"]) if active else 0,
            "model_device": str(next(enc.parameters()).device), "batch_device": str(batch["unit_mask"].device),
            "hidden_device": str(hidden["state_token"].device) if active else None,
        })
        assert np.isclose(sum(result[key] for key in STAGES), result["service_ms"], atol=1e-8)
        return result


def check_reference(policy, measured):
    rows = []
    for phase, frames in policy.trace.endpoints.items():
        for frame in (frames[0], frames[measured // 2], frames[measured - 1]):
            result = policy.decide(frame)
            assert result["orders"] == policy.native_orders(policy.trace.states[str(frame)]), (phase, frame)
            rows.append({
                "device": str(policy.device), "phase": phase, "frame": frame, "reference_match": True,
                **{key: result[key] for key in ("model_device", "batch_device", "hidden_device",
                                               "encoder_event_ms", "decoder_event_ms")},
            })
    return rows
