"""Instrument the native snapshot and temporal decision paths."""

import json
import threading
import time
from collections import Counter
import psutil
import torch
from bar_policy import action_decoder as D, history as Hs, history_model as HM
from bar_policy.state_encoder import collate
from bar_policy import training as T

STAGES = (
    "history_lookup_ms",
    "feedback_ms",
    "preprocess_ms",
    "h2d_ms",
    "encoder_ms",
    "temporal_ms",
    "decoder_ms",
    "order_conversion_ms",
    "recording_ms",
)


def fence(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


class DecisionRunner:
    """Instrument native eager inference without changing the model or its cache update."""

    def __init__(self, study, config, clip, device):
        self.study = study
        self.config, self.clip, self.device = (config, clip, device)
        self.policy, self.encoder, self.decoder, self.fspec, self.aspec = (
            self.study.load_models(config, device)
        )
        self.stream = (
            HM.HistoryStream(self.policy, self.fspec, self.aspec, clip.map_name)
            if self.policy
            else None
        )

        self.previous = None
        self.skip_reasons = Counter()
        self.feedback_recipients_dropped = 0
        self.events = (
            {
                name: (
                    torch.cuda.Event(enable_timing=True),
                    torch.cuda.Event(enable_timing=True),
                )
                for name in (
                    ("feedback", "encoder", "temporal", "decoder")
                    if self.stream
                    else ("encoder", "decoder")
                )
            }
            if device.type == "cuda"
            else {}
        )

    def event_start(self, name):
        if name in self.events:
            self.events[name][0].record()

    def event_end(self, name):
        if name in self.events:
            self.events[name][1].record()

    def feedback(self, frame):
        commands = self.clip.preceding(self.previous, frame)
        accepted = 0
        self.feedback_recipients_dropped = 0
        for command in commands:
            targets, reason = self.aspec.encode(self.stream.cur[0], command)
            if targets is None:
                self.skip_reasons[reason] += 1
            else:
                self.feedback_recipients_dropped += targets["recipients_dropped"]
                self.stream.commit(targets)
                accepted += 1
        return (len(commands), accepted)

    @torch.inference_mode()
    def decide(self, frame, decode=True, order_count=1):
        times = [time.perf_counter_ns()]
        row = self.clip.states[str(frame)]
        previous = self.previous
        requested = len(self.clip.preceding(previous, frame))
        times.append(time.perf_counter_ns())

        committed = 0
        self.event_start("feedback")
        if self.stream is not None and previous is not None:
            requested, committed = self.feedback(frame)
        self.event_end("feedback")
        if self.stream:
            fence(self.device)
        times.append(time.perf_counter_ns())

        encoded = self.fspec.encode(row, map_name=self.clip.map_name)
        host = collate([encoded])
        times.append(time.perf_counter_ns())

        batch = {key: value.to(self.device) for (key, value) in host.items()}
        fence(self.device)
        times.append(time.perf_counter_ns())

        self.event_start("encoder")
        hidden = self.encoder(batch)
        own, targets = D.candidate_masks(batch)
        self.event_end("encoder")
        fence(self.device)
        times.append(time.perf_counter_ns())

        self.event_start("temporal")
        if self.stream is not None:
            self.stream.cur = (encoded, hidden, own, targets)
            self.stream.step += 1
            self.stream._push(
                hidden["state_token"] + self.policy.history.kind.weight[Hs.OBS]
            )
            decoder_input = {
                "state_token": self.stream.last,
                "unit_repr": hidden["unit_repr"],
            }
        else:
            decoder_input = hidden
        self.event_end("temporal")
        if self.stream:
            fence(self.device)
        times.append(time.perf_counter_ns())

        self.previous = frame
        if not decode:
            return

        self.event_start("decoder")
        predicted_fields = []
        for order_index in range(order_count):
            if order_index and self.stream:
                self.stream.commit(predicted_fields[-1])
                decoder_input = {
                    "state_token": self.stream.last,
                    "unit_repr": hidden["unit_repr"],
                }
            predicted_fields.append(
                self.decoder.decode(decoder_input, own, targets, sample=False)[0]
            )
        self.event_end("decoder")
        fence(self.device)
        times.append(time.perf_counter_ns())

        orders = [self.aspec.decode(encoded, fields) for fields in predicted_fields]
        order = orders[0]
        times.append(time.perf_counter_ns())

        payload = json.dumps({"orders": orders}, allow_nan=False).encode()
        received = time.perf_counter_ns()
        times.append(received)

        result = {
            stage: (end - start) / 1000000.0
            for (stage, start, end) in zip(STAGES, times, times[1:])
        }
        result.update(
            {
                "processing_ns": times[0],
                "input_ready_ns": times[4],
                "encoder_finished_ns": times[5],
                "gpu_finished_ns": times[7] if self.device.type == "cuda" else None,
                "model_finished_ns": times[7],
                "order_ready_ns": times[8],
                "executor_received_ns": received,
                "service_ms": (received - times[0]) / 1000000.0,
                "source_frame": frame,
                "history_observations": (
                    min(self.config["history"], self.stream.step + 1)
                    if self.stream
                    else 1
                ),
                "cache_tokens": self.stream.cache_size() if self.stream else 0,
                "persistent_kv_mib": (
                    sum(
                        (
                            k.numel() * k.element_size() + v.numel() * v.element_size()
                            for (k, v, _) in self.stream.cache
                        )
                    )
                    / 2**20
                    if self.stream
                    else 0.0
                ),
                "requested_feedback_orders": requested,
                "committed_feedback_orders": committed,
                "skipped_feedback_orders": requested - committed if self.stream else 0,
                "feedback_recipients_dropped": (
                    self.feedback_recipients_dropped if self.stream else 0
                ),
                "units_total": encoded.n_units_total,
                "units_retained": len(encoded.unit_ids),
                "recipients": sum((len(order["unit_ids"]) for order in orders)),
                "command_name": order["command_name"],
                "output_orders": len(orders),
                "serialized_bytes": len(payload),
                "orders": orders,
            }
        )

        for name, (start, end) in self.events.items():
            result[name + "_event_ms"] = start.elapsed_time(end)
        return result

    @torch.inference_mode()
    def native(self, frame, order_count=1):
        """Unmodified public inference methods, on the same recorded feedback policy."""
        row = self.clip.states[str(frame)]
        if self.stream is None:
            self.previous = frame
            return T.predict_orders(
                self.encoder,
                self.decoder,
                self.fspec,
                self.aspec,
                [row],
                map_name=self.clip.map_name,
            )

        if self.previous is not None:
            self.feedback(frame)
        self.stream.observe(row)
        self.previous = frame

        orders = []
        for index in range(order_count):
            fields, order = self.stream.predict(sample=False)
            orders.append(order)
            if index + 1 < order_count:
                self.stream.commit(fields)
        return orders


class HostMemory:

    def __init__(self):
        self.process = psutil.Process()
        self.peak = self.process.memory_info().rss
        self.stopped = threading.Event()

    def sample(self):
        while not self.stopped.wait(0.01):
            self.peak = max(self.peak, self.process.memory_info().rss)

    def start(self):
        self.thread = threading.Thread(target=self.sample, daemon=True)
        self.thread.start()

    def stop(self):
        self.peak = max(self.peak, self.process.memory_info().rss)
        self.stopped.set()
        self.thread.join()
