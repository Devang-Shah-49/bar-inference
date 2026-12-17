"""vLLM arm: C03's vllm_stream backend, one game at a time.

The history Transformer runs in vLLM 0.34 with automatic prefix caching, one cache_salt per game.
C03 found that its timestep-window mask cannot tell requests apart, so a scheduler step must not mix
games; requests go to the shared engine one after another. Host-side work (encoder, order embedding,
decoder) is C03's unchanged. Needs the C03 environment (vLLM 0.34, PyTorch 2.14), not the native one.
"""

import torch

from bar_policy import action_decoder as D, history as Hs
from bar_policy.state_encoder import collate
from capacity_model import Engine


class VllmGame:
    def __init__(self, stream, map_name):
        self.stream, self.map_name = stream, map_name
        self.enc = None


class VllmGames(Engine):
    def __init__(self, policy, fspec, aspec, device):
        super().__init__(policy, fspec, aspec, device)
        import parity_reference
        import vllm_backend

        self.module = vllm_backend
        _, self.Stream = vllm_backend.make_backend_class(parity_reference)

    def add_game(self, name, map_name):
        self.games[name] = VllmGame(
            self.Stream(self.policy, self.fspec, self.aspec, map_name), map_name
        )

    def reset(self, name):
        game = self.games[name]
        game.stream.reset()
        game.enc = None

    def kv_mib(self):
        return self.module.KV_CACHE_BYTES / 2**20

    @torch.inference_mode()
    def execute(self, prepared):
        out = []
        for item in prepared:
            game = self.games[item.request["game"]]
            s = game.stream
            if item.cold:
                self.reset(item.request["game"])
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
            out.append(self.decode(s, item.orders))
            # vLLM reports the prefix it found in its cache for the last request of this game.
            last = s.engine.last or {}
            item.cached = int(last.get("cached_tokens", 0))
        return out

    def decode(self, s, count):
        if count == 0:
            return []
        kept = len(s.tokens)
        chosen = []
        for index in range(count):
            if index:
                s.commit(chosen[-1])
            state = s.state()
            chosen.append(
                self.policy.decoder.decode(
                    {"state_token": state["h"], "unit_repr": state["unit_repr"]},
                    state["own"],
                    state["vt"],
                    sample=False,
                )[0]
            )
        del s.tokens[kept:], s.steps[kept:]
        s.cached = None
        s.engine.loaded = (
            None  # the engine's step table still holds the tentative orders
        )
        return chosen
