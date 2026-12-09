"""Tensor action decoding, timestep slicing and decoder execution modes."""

import bisect
import time
import types

import torch
import torch.nn.functional as F


PRESETS = ("default", "reduce-overhead", "max-autotune", "max-autotune-no-cudagraphs")


class TensorDecoder(torch.nn.Module):
    def __init__(self, decoder):
        super().__init__()
        self.decoder = decoder

    def forward(self, state, units, own, valid):
        d = self.decoder
        count = own.shape[1]
        type_logits = d.type_head(state)
        kind = type_logits.argmax(-1)
        c1 = d.after_type(state, kind)
        logits = d.recipient_set_logits(c1, units, own)
        top = F.one_hot(logits.argmax(-1), count).bool() & own
        picked = (logits > 0) & own
        picked = torch.where(picked.any(1, keepdim=True), picked, top)
        c2 = d.after_recipients(c1, units, picked)

        indices = torch.arange(count, device=units.device).expand_as(own)
        sequence = torch.where(picked, indices, count).sort(-1).values
        sequence = torch.where(sequence < count, sequence, -1)
        formation = d.formation[kind]
        arguments = d.arg_logits(c2, units, valid)
        location_logits = d.location_logits(c2, units, sequence, formation)
        locations = location_logits.argmax(-1)
        scalar = torch.stack(
            [
                kind,
                arguments["target"].argmax(-1),
                arguments["facing"].argmax(-1),
                arguments["radius"].argmax(-1),
                formation.long(),
            ],
            dim=1,
        )
        options = (arguments["options"] > 0).long()
        packed = torch.cat([scalar, options, sequence, locations], dim=1)
        heads = (
            type_logits,
            logits,
            arguments["target"],
            arguments["facing"],
            arguments["radius"],
            arguments["options"],
            location_logits,
        )
        return packed, heads


def unpack(rows, options, count):
    outputs = []
    for row in rows:
        sequence = row[5 + options : 5 + options + count]
        recipients = [index for index in sequence if index >= 0]
        cells = row[5 + options + count :]
        outputs.append(
            {
                "type": row[0],
                "target": row[1],
                "facing": row[2],
                "radius": row[3],
                "recipients": recipients,
                "options": row[5 : 5 + options],
                "location": cells[: len(recipients)] if row[4] else cells[:1],
            }
        )
    return outputs


class DecoderExecution:
    def __init__(self, decoder, mode):
        self.native = decoder.decode
        self.module = TensorDecoder(decoder).eval()
        self.mode = mode
        self.options = decoder.option_head[-1].out_features
        self.records = []
        self.graphs = {}
        self.calls = 0
        self.fallbacks = 0
        self.padded_slots = 0
        self.actual_slots = 0
        self.compiled = None
        self.shape_calls = {}
        self.last_slots = 0
        self.verify = None

    @torch.inference_mode()
    def decode(self, enc_out, own, valid_target, forced_type=None, sample=False):
        self.calls += 1
        if sample or forced_type is not None or self.module.decoder.recipients != "set":
            self.fallbacks += 1
            return self.native(enc_out, own, valid_target, forced_type, sample)

        state = enc_out["state_token"]
        units = enc_out["unit_repr"]
        original = (state, units, own, valid_target)
        actual = units.shape[1]
        bucket = 1 << (actual - 1).bit_length()
        if self.mode == "fixed_eager":
            bucket = max(128, actual)
        if self.mode in (
            "fixed_eager",
            "padded_eager",
            "compile_decoder",
            "cuda_graph_decoder",
            *PRESETS,
        ):
            units = F.pad(units, (0, 0, 0, bucket - actual))
            own = F.pad(own, (0, bucket - actual))
            valid_target = F.pad(valid_target, (0, bucket - actual))
        self.last_slots = units.shape[1]
        self.shape_calls[units.shape[1]] = self.shape_calls.get(units.shape[1], 0) + 1
        self.actual_slots += actual
        self.padded_slots += units.shape[1]
        inputs = (state, units, own, valid_target)

        if self.mode == "compile_decoder" or self.mode in PRESETS:
            started = time.perf_counter()
            if self.compiled is None:
                settings = (
                    {"options": {"triton.cudagraphs": False}}
                    if self.mode == "compile_decoder"
                    else {"mode": self.mode}
                )
                self.compiled = torch.compile(
                    self.module, fullgraph=True, dynamic=False, **settings
                )
            first = units.shape[1] not in self.graphs
            output = self.compiled(*inputs)
            if first:
                if units.is_cuda:
                    torch.cuda.synchronize(units.device)
                self.graphs[units.shape[1]] = True
                self.records.append(
                    {
                        "bucket": units.shape[1],
                        "startup_ms": (time.perf_counter() - started) * 1000,
                    }
                )
        elif self.mode == "cuda_graph_decoder":
            key = units.shape[1]
            if key not in self.graphs:
                started = time.perf_counter()
                buffers = tuple(value.clone() for value in inputs)
                warmup = torch.cuda.Stream(device=units.device)
                warmup.wait_stream(torch.cuda.current_stream(units.device))
                with torch.cuda.stream(warmup):
                    for _ in range(3):
                        self.module(*buffers)
                torch.cuda.current_stream(units.device).wait_stream(warmup)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    result = self.module(*buffers)
                torch.cuda.synchronize(units.device)
                self.graphs[key] = (graph, buffers, result)
                self.records.append(
                    {
                        "bucket": key,
                        "startup_ms": (time.perf_counter() - started) * 1000,
                    }
                )
            graph, buffers, output = self.graphs[key]
            for buffer, value in zip(buffers, inputs):
                buffer.copy_(value)
            graph.replay()
        else:
            output = self.module(*inputs)
        if self.verify is not None:
            reference = self.module(*original)[1]
            self.verify(reference, output[1], actual)
        return unpack(output[0].cpu().tolist(), self.options, units.shape[1])

    def stats(self):
        return {
            "decoder_calls": self.calls,
            "decoder_fallbacks": self.fallbacks,
            "actual_unit_slots": self.actual_slots,
            "executed_unit_slots": self.padded_slots,
            "shape_startups": self.records,
            "shape_calls": self.shape_calls,
        }


def sliced_push(self, x):
    """Evict by CPU timestep indices instead of CUDA boolean indexing."""
    start = bisect.bisect_right(self.token_steps, self.step - self.p.history.window)
    self.token_steps = self.token_steps[start:] + [self.step]
    x = x.view(1, 1, -1)
    pos = torch.tensor([[self.pos]], device=self.device)
    steps_new = torch.tensor([self.step], device=self.device)

    for index, block in enumerate(self.p.history.blocks):
        q, k, v = block.attn.qkv(block.n1(x), pos)
        previous = self.cache[index]
        if previous is not None:
            ck, cv, cs = previous
            k = torch.cat([ck[:, :, start:], k], 2)
            v = torch.cat([cv[:, :, start:], v], 2)
            steps = torch.cat([cs[start:], steps_new])
        else:
            steps = steps_new
        self.cache[index] = (k, v, steps)
        mask = torch.ones(1, 1, k.shape[2], dtype=torch.bool, device=self.device)
        x = x + block.attn.attend(q, k, v, mask)
        x = x + block.mlp(block.n2(x))
    self.last = self.p.history.norm(x)[:, 0]
    self.pos += 1


def install(policy, mode, stream=None):
    execution = getattr(policy, "_c04_execution", None)
    if execution is None and mode not in (
        "native_eager",
        "cache_slice",
        "packed_transfer",
    ):
        decoder_mode = "decoder_tensor" if mode == "combined_eager" else mode
        execution = DecoderExecution(policy.decoder, decoder_mode)
        policy.decoder.decode = execution.decode
        policy._c04_execution = execution

    if stream is not None and mode in (
        "cache_slice",
        "combined_eager",
        "fixed_eager",
        "padded_eager",
        "compile_decoder",
        "cuda_graph_decoder",
        *PRESETS,
    ):
        stream.token_steps = []
        stream._push = types.MethodType(sliced_push, stream)
        reset = stream.reset

        def reset_cache():
            reset()
            stream.token_steps = []

        stream.reset = reset_cache
    if stream is not None and mode == "packed_transfer":
        stream.observe = types.MethodType(packed_observe, stream)
        stream.commit = types.MethodType(packed_commit, stream)
    return execution


def packed_to_device(batch, device):
    result = {}
    groups = {}
    for name, value in batch.items():
        groups.setdefault(value.dtype, []).append((name, value))
    for entries in groups.values():
        packed = torch.cat([value.reshape(-1) for _, value in entries]).to(device)
        offset = 0
        for name, value in entries:
            result[name] = packed[offset : offset + value.numel()].view(value.shape)
            offset += value.numel()
    return result


@torch.no_grad()
def packed_observe(self, row):
    from bar_policy.state_encoder import collate
    from bar_policy import action_decoder as D, history as Hs

    encoded = self.fspec.encode(row, map_name=self.map_name)
    batch = packed_to_device(collate([encoded]), self.device)
    hidden = self.p.encoder(batch)
    own, valid = D.candidate_masks(batch)
    self.cur = (encoded, hidden, own, valid)
    self.step += 1
    self._push(hidden["state_token"] + self.p.history.kind.weight[Hs.OBS])
    return encoded


@torch.no_grad()
def packed_commit(self, targets):
    from bar_policy import action_decoder as D, history as Hs

    _, hidden, _, _ = self.cur
    batch = D.collate_targets(
        [targets], hidden["unit_repr"].shape[1], self.p.max_recipients
    )
    batch = packed_to_device(batch, self.device)
    vector = self.p.history.cmd(batch, hidden["unit_repr"])
    self._push(vector + self.p.history.kind.weight[Hs.CMD])


def vllm_runner(study, clip, device):
    from pathlib import Path
    import sys
    from bar_reference import DecisionRunner

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "c02"))
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "c03"))
    import parity_reference as R
    import vllm_backend

    vllm_backend.register(R.BACKENDS)

    class Runner(DecisionRunner):
        def __init__(self):
            super().__init__(study, study.config, clip, device)
            self.stream = R.BACKENDS["vllm_stream"](
                self.policy, self.fspec, self.aspec, clip.map_name
            )

        @torch.inference_mode()
        def native(self, frame, order_count=1):
            if self.previous is not None:
                self.feedback(frame)
            self.stream.observe(clip.states[str(frame)])
            self.previous = frame
            orders = []
            for index in range(order_count):
                state = self.stream.state()
                fields = self.decoder.decode(
                    {"state_token": state["h"], "unit_repr": state["unit_repr"]},
                    state["own"],
                    state["vt"],
                    sample=False,
                )[0]
                orders.append(self.aspec.decode(state["enc"], fields))
                if index + 1 < order_count:
                    self.stream.commit(fields)
            return orders

    return Runner()
