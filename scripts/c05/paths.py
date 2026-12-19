"""Computation paths compared in the C05 study.

full   - masked full pass (training computation)
recomp - exact-window recompute (exactly H timesteps at every layer)
stream - incremental KV cache (HistoryStream semantics)
"""

from __future__ import annotations

import torch

from bar_policy import history as Hs
from bar_policy import history_model as HM
from c05.tokens import make_controlled_tokens


def full_pass(policy: HM.HistoryPolicy, x, pos, step, window):
    """Masked full pass (training computation). Reaches up to layers x H back."""
    b, t, _ = x.shape
    valid = torch.ones((b, t), dtype=torch.bool, device=x.device)
    step = step.to(x.device)
    mask = Hs.history_mask(step, valid, window)
    return policy.history(x, pos.to(x.device), mask)[0]


def recompute_one(policy: HM.HistoryPolicy, x, pos, step, p, window):
    """Exact-window recompute for token p: last `window` timesteps from scratch."""
    s = int((step[0] <= step[0, p] - window).sum())  # first token inside window
    n = p + 1 - s
    causal = torch.tril(torch.ones(n, n, dtype=torch.bool, device=x.device))[None]
    return policy.history(
        x[:, s : p + 1], pos[:, s : p + 1].to(x.device), causal
    )[0, -1]


def exact_window_recompute(policy: HM.HistoryPolicy, x, pos, step, window):
    """Full exact-window recompute over all tokens."""
    return torch.stack(
        [recompute_one(policy, x, pos, step, p, window) for p in range(x.shape[1])]
    )

class ManualStream:
    """Incremental KV cache with HistoryStream semantics (one token per push)."""

    def __init__(self, policy: HM.HistoryPolicy, window: int):
        self.policy = policy
        self.window = window
        self.reset()

    def reset(self):
        self.cache = [None] * len(self.policy.history.blocks)
        self.pos = 0

    def push(self, x_tok, cur_step):
        """x_tok: [d]. Returns the history output [d] for this token."""
        d = x_tok.shape[-1]
        x_p = x_tok.view(1, 1, d)
        pos_p = torch.tensor([[self.pos]], device=x_tok.device)
        steps_new = torch.tensor([cur_step], device=x_tok.device)
        for li, blk in enumerate(self.policy.history.blocks):
            q, k, v = blk.attn.qkv(blk.n1(x_p), pos_p)
            if self.cache[li] is not None:
                ck, cv, cs = self.cache[li]
                keep = cs > cur_step - self.window  # evict older timesteps
                k = torch.cat([ck[:, :, keep], k], 2)
                v = torch.cat([cv[:, :, keep], v], 2)
                steps = torch.cat([cs[keep], steps_new])
            else:
                steps = steps_new
            self.cache[li] = (k, v, steps)
            mask = torch.ones(1, 1, k.shape[2], dtype=torch.bool, device=x_tok.device)
            x_p = x_p + blk.attn.attend(q, k, v, mask)
            x_p = x_p + blk.mlp(blk.n2(x_p))
        self.pos += 1
        return self.policy.history.norm(x_p)[0, 0]

    def cache_bytes(self) -> int:
        total = 0
        for c in self.cache:
            if c is not None:
                k, v, _ = c
                total += (k.numel() + v.numel()) * k.element_size()
        return total

    def cache_tokens(self) -> int:
        return 0 if self.cache[0] is None else int(self.cache[0][0].shape[2])


class RingBufferStream:
    """Faynt-style circular KV storage with HistoryStream's timestep visibility.

    Each layer stores only projected K/V tensors. Tokens remain visible when their
    timestep is newer than ``current_step - window``; OBS and CMD tokens from the
    same timestep therefore share the window. Storage grows geometrically only
    when a timestep contains more tokens than the current capacity permits.
    """

    def __init__(self, policy: HM.HistoryPolicy, window: int):
        self.policy, self.window = policy, window
        self.reset()

    def reset(self):
        self.keys = [None] * len(self.policy.history.blocks)
        self.values = [None] * len(self.policy.history.blocks)
        self.capacity = max(1, self.window)
        self.start = self.length = self.pos = self.max_length = 0
        self.step_slots = [None] * self.capacity
        device = next(self.policy.parameters()).device
        self.valid_slots = torch.zeros(self.capacity, dtype=torch.bool, device=device)

    def _grow(self):
        old_capacity = self.capacity
        new_capacity = max(old_capacity * 2, self.length + 1)
        order = [(self.start + i) % old_capacity for i in range(self.length)]
        for li, (keys, values) in enumerate(zip(self.keys, self.values)):
            if keys is None:
                continue
            indices = torch.tensor(order, device=keys.device, dtype=torch.long)
            new_keys = keys.new_zeros((*keys.shape[:2], new_capacity, keys.shape[3]))
            new_values = values.new_zeros((*values.shape[:2], new_capacity, values.shape[3]))
            if self.length:
                new_keys[:, :, :self.length] = keys.index_select(2, indices)
                new_values[:, :, :self.length] = values.index_select(2, indices)
            self.keys[li], self.values[li] = new_keys, new_values
        old_steps = self.step_slots
        self.step_slots = [old_steps[i] for i in order] + [None] * (new_capacity - self.length)
        self.valid_slots = torch.cat(
            (torch.ones(self.length, dtype=torch.bool, device=self.valid_slots.device),
             torch.zeros(new_capacity - self.length, dtype=torch.bool,
                         device=self.valid_slots.device))
        )
        self.capacity, self.start = new_capacity, 0

    def push(self, x_tok, cur_step):
        d = x_tok.shape[-1]
        x = x_tok.view(1, 1, d)
        pos = torch.tensor([[self.pos]], device=x_tok.device)
        while self.length and self.step_slots[self.start] <= cur_step - self.window:
            self.valid_slots[self.start] = False
            self.start = (self.start + 1) % self.capacity
            self.length -= 1
        if self.length == self.capacity:
            self._grow()
        slot = (self.start + self.length) % self.capacity
        self.step_slots[slot] = cur_step

        for li, block in enumerate(self.policy.history.blocks):
            q, key, value = block.attn.qkv(block.n1(x), pos)
            if self.keys[li] is None:
                shape = (*key.shape[:2], self.capacity, key.shape[3])
                self.keys[li] = key.new_zeros(shape)
                self.values[li] = value.new_zeros(shape)
            self.keys[li][:, :, slot : slot + 1] = key
            self.values[li][:, :, slot : slot + 1] = value
            self.valid_slots[slot] = True
            mask = self.valid_slots.to(key.device)[None, None, :]
            x = x + block.attn.attend(q, self.keys[li], self.values[li], mask)
            x = x + block.mlp(block.n2(x))
        self.length += 1
        self.max_length = max(self.max_length, self.length)
        self.pos += 1
        return self.policy.history.norm(x)[0, 0]

    def cache_bytes(self) -> int:
        return sum(t.numel() * t.element_size()
                   for t in (*self.keys, *self.values) if t is not None)


def run_faynt_ring_comparison(policy, fspec, aspec, H, n_steps, seed=0):
    """Compare circular K/V storage to B04 streaming on identical tokens."""
    x, _, step, _ = make_controlled_tokens(
        policy, fspec, aspec, n_steps, seed
    )
    reference = run_stream(policy, x, step, H)
    ring = RingBufferStream(policy, H)
    actual = torch.stack(
        [ring.push(x[0, i], int(step[0, i])) for i in range(x.shape[1])]
    )
    return {
        "cached": (
            "per-layer projected keys and values (K/V); token inputs and hidden "
            "states are not retained"
        ),
        "visible_history": (
            "all tokens in the most recent H timesteps, including every OBS/CMD "
            "token in those timesteps"
        ),
        "semantics": (
            "same layerwise incremental computation as HistoryStream; circular "
            "storage changes allocation and ordering only"
        ),
        "tokens_compared": int(x.shape[1]),
        "max_abs_vs_b04_stream": float((reference - actual).abs().max()),
        "exact_match": bool(torch.equal(reference, actual)),
        "max_active_tokens": ring.max_length,
        "ring_capacity_tokens": ring.capacity,
        "ring_storage_bytes": ring.cache_bytes(),
    }


def run_stream(policy: HM.HistoryPolicy, x, step, window):
    """Push every token through ManualStream; stack outputs."""
    st = ManualStream(policy, window)
    return torch.stack([st.push(x[0, p], int(step[0, p])) for p in range(x.shape[1])])
