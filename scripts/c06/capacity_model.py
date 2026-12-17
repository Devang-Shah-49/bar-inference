"""Per-game decision engines: B04 streams one game at a time, or many games in one batched call.

A request carries one or more steps. Each step is an observation plus the recorded orders issued
since the previous one. Those orders are encoded on the previous snapshot and committed before the
observation, as in C01/C02. The last step is decoded into `orders` orders (0 = history only). Extra
orders in one request are conditioned on the earlier ones and then removed again, so a game's
history holds only observations and executed orders. Its content does not depend on what the
server answered, which keeps every reply comparable with an isolated run of the same game.
"""

import json
import time

import torch
import torch.nn.functional as Fn
from torch.nn.utils.rnn import pad_sequence

from bar_policy import action_decoder as D, history as Hs
from bar_policy.state_encoder import collate


def fence(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def now_ns():
    return time.perf_counter_ns()


class Prepared:
    """Host work for one request: encoded observations and feedback targets, step by step."""

    def __init__(self, engine, game, request):
        self.game = game
        self.request = request
        self.orders = request["orders"]
        self.cold = request.get("cold", False)
        previous = None if self.cold else game.enc
        self.steps = []
        for step in request["steps"]:
            enc = engine.fspec.encode(step["row"], map_name=game.map_name)
            targets = []
            if previous is not None:
                for command in step["feedback"]:
                    encoded, _ = engine.aspec.encode(previous, command)
                    if encoded is not None:
                        targets.append(encoded)
            self.steps.append((enc, targets))
            previous = enc


class Engine:
    """Shared setup and the per-request result row."""

    def __init__(self, policy, fspec, aspec, device):
        self.policy, self.fspec, self.aspec, self.device = policy, fspec, aspec, device
        self.window = policy.history.window
        self.games = {}

    def run(self, requests):
        """Run requests for distinct games. Returns (results, timing of the whole call)."""
        start = now_ns()
        prepared = [Prepared(self, self.games[r["game"]], r) for r in requests]
        host_done = now_ns()
        fields = self.execute(prepared)
        fence(self.device)
        model_done = now_ns()
        results = []
        for item, chosen in zip(prepared, fields):
            enc = item.steps[-1][0]
            orders = [self.aspec.decode(enc, f) for f in chosen]
            results.append(
                {
                    "orders": json.loads(json.dumps(orders, allow_nan=False)),
                    "tokens_computed": item.computed,
                    "tokens_cached": item.cached,
                }
            )
        end = now_ns()
        timing = {
            "prep_ms": (host_done - start) / 1e6,
            "model_ms": (model_done - host_done) / 1e6,
            "decode_ms": (end - model_done) / 1e6,
        }
        return results, timing


class NativeGame:
    def __init__(self, stream, map_name):
        self.stream, self.map_name = stream, map_name
        self.enc = None


class NativeGames(Engine):
    """One B04 HistoryStream per game, run one game after another.

    mode is a C04 execution mode: native_eager (B04 unchanged) or cuda_graph_decoder (C04's
    recommended candidate: sliced KV eviction, tensor greedy decoding, bucketed decoder graphs).
    """

    def __init__(self, policy, fspec, aspec, device, mode="native_eager"):
        super().__init__(policy, fspec, aspec, device)
        self.mode = mode
        if mode != "native_eager":
            from bar_runtime import install

            install(policy, mode)

    def add_game(self, name, map_name):
        from bar_policy import history_model as HM

        stream = HM.HistoryStream(self.policy, self.fspec, self.aspec, map_name)
        if self.mode != "native_eager":
            from bar_runtime import install

            install(self.policy, self.mode, stream)
        self.games[name] = NativeGame(stream, map_name)

    def reset(self, name):
        game = self.games[name]
        game.stream.reset()
        game.enc = None

    @torch.inference_mode()
    def execute(self, prepared):
        out = []
        for item in prepared:
            game = self.games[item.request["game"]]
            s = game.stream
            if item.cold:
                self.reset(item.request["game"])
            before = s.cache_size()
            pushed = 0
            for enc, targets in item.steps:
                for target in targets:
                    s.commit(target)
                    pushed += 1
                batch = {k: v.to(self.device) for k, v in collate([enc]).items()}
                hidden = self.policy.encoder(batch)
                own, valid = D.candidate_masks(batch)
                s.cur = (enc, hidden, own, valid)
                s.step += 1
                s._push(hidden["state_token"] + self.policy.history.kind.weight[Hs.OBS])
                pushed += 1
                game.enc = enc
            item.computed = pushed
            item.cached = max(0, s.cache_size() - pushed) if not item.cold else 0
            del before
            out.append(self.decode(s, item.orders))
        return out

    def decode(self, s, count):
        if count == 0:
            return []
        saved = (list(s.cache), s.pos, s.last, getattr(s, "token_steps", None))
        _, hidden, own, valid = s.cur
        chosen = []
        for index in range(count):
            if index:
                s.commit(chosen[-1])
            chosen.append(
                self.policy.decoder.decode(
                    {"state_token": s.last, "unit_repr": hidden["unit_repr"]},
                    own,
                    valid,
                    sample=False,
                )[0]
            )
        s.cache, s.pos, s.last = list(saved[0]), saved[1], saved[2]
        if saved[3] is not None:
            s.token_steps = saved[3]
        return chosen


class BatchedGame:
    def __init__(self, slot, map_name):
        self.slot, self.map_name = slot, map_name
        self.reset()

    def reset(self):
        self.length, self.pos, self.step = 0, 0, -1
        self.enc = None
        self.units = self.own = self.valid = None


class BatchedGames(Engine):
    """Many games' B04 histories in one batched call.

    Every game owns a row of a preallocated key/value buffer. A new token is written at the game's
    next free position and attends to its game's earlier tokens that are still inside the window,
    the same keys B04's stream keeps after eviction. Evicted positions are masked rather than
    copied away, and a game's row is compacted when it fills up. Observations go through the
    encoder together, and the decoder runs once for the whole batch, padded to the largest unit
    count with padding masked.
    """

    def __init__(self, policy, fspec, aspec, device, max_games, capacity=256):
        super().__init__(policy, fspec, aspec, device)
        attention = policy.history.blocks[0].attn
        self.layers = len(policy.history.blocks)
        self.shape = (max_games, attention.kv, capacity, attention.hd)
        self.keys = [torch.zeros(self.shape, device=device) for _ in range(self.layers)]
        self.values = [
            torch.zeros(self.shape, device=device) for _ in range(self.layers)
        ]
        self.steps = torch.zeros(max_games, capacity, dtype=torch.long, device=device)
        self.last = torch.zeros(
            max_games, policy.history.norm.weight.shape[0], device=device
        )
        self.max_recipients = policy.max_recipients

    def add_game(self, name, map_name):
        self.games[name] = BatchedGame(len(self.games), map_name)

    def reset(self, name):
        self.games[name].reset()

    def kv_mib(self):
        total = sum(t.numel() * t.element_size() for t in self.keys + self.values)
        return (total + self.steps.numel() * 8) / 2**20

    def live(self, game):
        row = self.steps[game.slot, : game.length]
        return int((row > game.step - self.window).sum())

    def compact(self, game):
        keep = (
            (self.steps[game.slot, : game.length] > game.step - self.window)
            .nonzero()
            .flatten()
        )
        if len(keep) + 1 > self.shape[2]:
            self.grow()
        for buffer in self.keys + self.values:
            buffer[game.slot, :, : len(keep)] = buffer[game.slot, :, keep]
        self.steps[game.slot, : len(keep)] = self.steps[game.slot, keep]
        game.length = len(keep)

    def grow(self):
        capacity = self.shape[2] * 2
        pad = (0, 0, 0, capacity - self.shape[2])
        self.keys = [Fn.pad(t, pad) for t in self.keys]
        self.values = [Fn.pad(t, pad) for t in self.values]
        self.steps = Fn.pad(self.steps, (0, capacity - self.shape[2]))
        self.shape = (self.shape[0], self.shape[1], capacity, self.shape[3])

    def push(self, games, xs):
        """New tokens for each game, xs[i] [n_i,d], all in that game's current timestep.

        A game's tokens go through in one causal pass: each sees the game's kept history and the
        new tokens before it, the same keys B04's stream would use pushing them one by one.
        """
        counts = [len(x) for x in xs]
        for game, count in zip(games, counts):
            if game.length + count > self.shape[2]:
                self.compact(game)
            while game.length + count > self.shape[2]:
                self.grow()
        device = self.device
        width_new = max(counts)
        slots = torch.tensor([g.slot for g in games], device=device)
        lengths = torch.tensor([g.length for g in games], device=device)
        steps = torch.tensor([g.step for g in games], device=device)
        number = torch.tensor(counts, device=device)
        new = torch.arange(width_new, device=device)
        real = new[None] < number[:, None]  # [B,T]
        row, column = real.nonzero(as_tuple=True)
        where = lengths[row] + column
        self.steps[slots[row], where] = steps[row]
        positions = (
            torch.tensor([g.pos for g in games], device=device)[:, None] + new[None]
        )

        width = max(g.length + c for g, c in zip(games, counts))
        span = torch.arange(width, device=device)
        kept = (span[None] < lengths[:, None]) & (
            self.steps[slots, :width] > (steps - self.window)[:, None]
        )
        offset = (
            span[None, None] - lengths[:, None, None]
        )  # key index among the new tokens
        mask = kept[:, None] | ((offset >= 0) & (offset <= new[None, :, None]))
        mask = mask & real[:, :, None] | (~real[:, :, None] & (span == 0)[None, None])

        h = pad_sequence(xs, batch_first=True)
        for index, block in enumerate(self.policy.history.blocks):
            q, k, v = block.attn.qkv(block.n1(h), positions)
            self.keys[index][slots[row], :, where] = k[row, :, column]
            self.values[index][slots[row], :, where] = v[row, :, column]
            h = h + block.attn.attend(
                q,
                self.keys[index][slots, :, :width],
                self.values[index][slots, :, :width],
                mask,
            )
            h = h + block.mlp(block.n2(h))
        self.last[slots] = self.policy.history.norm(
            h[torch.arange(len(games), device=device), number - 1]
        )
        for game, count in zip(games, counts):
            game.length += count
            game.pos += count

    def commit(self, games, targets):
        """targets[i] is a list of orders for games[i], committed in order."""
        units = pad_sequence(
            [g.units for g, t in zip(games, targets) for _ in t], batch_first=True
        )
        flat = [order for t in targets for order in t]
        y = D.collate_targets(flat, units.shape[1], self.max_recipients)
        y = {k: v.to(self.device) for k, v in y.items()}
        vectors = (
            self.policy.history.cmd(y, units) + self.policy.history.kind.weight[Hs.CMD]
        )
        self.push(games, list(vectors.split([len(t) for t in targets])))

    def observe(self, games, encoded):
        batch = {k: v.to(self.device) for k, v in collate(encoded).items()}
        hidden = self.policy.encoder(batch)
        own, valid = D.candidate_masks(batch)
        for index, (game, enc) in enumerate(zip(games, encoded)):
            count = max(1, len(enc.unit_ids))
            game.enc = enc
            game.units = hidden["unit_repr"][index, :count]
            game.own = own[index, :count]
            game.valid = valid[index, :count]
            game.step += 1
        vectors = hidden["state_token"] + self.policy.history.kind.weight[Hs.OBS]
        self.push(games, list(vectors[:, None]))

    @torch.inference_mode()
    def execute(self, prepared):
        games = [self.games[item.request["game"]] for item in prepared]
        for game, item in zip(games, prepared):
            if item.cold:
                game.reset()
            item.computed = 0
        for index in range(max(len(item.steps) for item in prepared)):
            active = [
                (g, item.steps[index])
                for g, item in zip(games, prepared)
                if index < len(item.steps)
            ]
            feedback = [(g, targets) for g, (_, targets) in active if targets]
            if feedback:
                self.commit([g for g, _ in feedback], [t for _, t in feedback])
            self.observe([g for g, _ in active], [enc for _, (enc, _) in active])
        for game, item in zip(games, prepared):
            item.computed = sum(len(t) + 1 for _, t in item.steps)
            item.cached = 0 if item.cold else max(0, self.live(game) - item.computed)
        return self.decode(games, [item.orders for item in prepared])

    def decode(self, games, counts):
        chosen = [[] for _ in games]
        # Make room for the tentative orders first: compacting during the loop would move kept
        # tokens and break the rollback below.
        for game, count in zip(games, counts):
            if game.length + count > self.shape[2]:
                self.compact(game)
            while game.length + count > self.shape[2]:
                self.grow()
        saved = [(g.length, g.pos) for g in games]
        last = self.last.clone()
        for index in range(max(counts)):
            active = [i for i, count in enumerate(counts) if index < count]
            group = [games[i] for i in active]
            if index:
                self.commit(group, [[chosen[i][-1]] for i in active])
            slots = torch.tensor([g.slot for g in group], device=self.device)
            fields = self.policy.decoder.decode(
                {
                    "state_token": self.last[slots],
                    "unit_repr": pad_sequence(
                        [g.units for g in group], batch_first=True
                    ),
                },
                pad_sequence([g.own for g in group], batch_first=True),
                pad_sequence([g.valid for g in group], batch_first=True),
                sample=False,
            )
            for i, value in zip(active, fields):
                chosen[i].append(value)
        for game, (length, pos) in zip(games, saved):
            game.length, game.pos = length, pos
        self.last.copy_(last)
        return chosen


def make_engine(arm, policy, fspec, aspec, device, max_games):
    if arm["engine"] == "batched":
        return BatchedGames(policy, fspec, aspec, device, max_games)
    if arm["engine"] == "vllm":
        from capacity_vllm import VllmGames

        return VllmGames(policy, fspec, aspec, device)
    return NativeGames(policy, fspec, aspec, device, arm["engine"])


@torch.inference_mode()
def batching_check(load, games, primes, ticks, device):
    """Every game in one batch per tick versus each game alone with B04's stream.

    Returns one row per decision: the largest difference in the history output and in the
    type-head logits it produces, and whether the orders are equal.
    """
    alone = NativeGames(*load(), device)
    together = BatchedGames(*load(), device, len(games))
    for engine in (alone, together):
        for name, map_name in games:
            engine.add_game(name, map_name)
        for request in primes:
            engine.run([request])
    head = alone.policy.decoder.type_head
    rows = []
    for requests in ticks:
        single = [alone.run([r])[0][0] for r in requests]
        h_alone = torch.cat([alone.games[r["game"]].stream.last for r in requests])
        batched, _ = together.run(requests)
        slots = torch.tensor(
            [together.games[r["game"]].slot for r in requests], device=device
        )
        h_together = together.last[slots]
        hidden = (h_alone - h_together).abs().amax(-1).tolist()
        logits = (head(h_alone) - head(h_together)).abs().amax(-1).tolist()
        for r, a, b, dh, dl in zip(requests, single, batched, hidden, logits):
            rows.append(
                {
                    "game": r["game"],
                    "tick": r["tick"],
                    "batch_size": len(requests),
                    "history_output_max_diff": dh,
                    "type_logit_max_diff": dl,
                    "orders_equal": a["orders"] == b["orders"],
                }
            )
    return rows
