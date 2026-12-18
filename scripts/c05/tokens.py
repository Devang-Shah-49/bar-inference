"""Controlled stream generation through B04's actual encoder and embedding modules."""

from __future__ import annotations

import json
import random
from pathlib import Path

import torch

from bar_policy import history as Hs
from bar_policy import history_model as HM

ROOT = Path(__file__).resolve().parents[2]

_CONTROLLED_EXAMPLES = None


def make_controlled_tokens(policy, fspec, aspec, n_steps, seed=0, max_cmds=2,
                           return_context=False):
    """Build OBS/CMD tokens through B04's actual encoder and embedding modules.

    Returns (x [1,T,d], pos [1,T], step [1,T], kinds [T]) and optionally a
    context dict for the B02 decoder (unit_repr, own, valid_target, y).
    """
    global _CONTROLLED_EXAMPLES
    if _CONTROLLED_EXAMPLES is None:
        _CONTROLLED_EXAMPLES = []
        with (ROOT / "examples" / "state_command_pairs.jsonl").open(
            encoding="utf-8"
        ) as f:
            for line in f:
                pair = json.loads(line)
                enc = fspec.encode(pair)
                target, _ = aspec.encode(enc, pair["action"])
                if target is not None and enc.n_own_total:
                    _CONTROLLED_EXAMPLES.append((pair, enc, target))
    examples = _CONTROLLED_EXAMPLES
    if not examples:
        raise RuntimeError("No encodable state/action examples found for controlled tokens")

    rng = random.Random(seed)
    chosen = [rng.choice(examples) for _ in range(n_steps)]
    obs = [enc for _, enc, _ in chosen]
    device = next(policy.parameters()).device
    ob = {k: v.to(device) for k, v in HM.collate(obs).items()}
    encoded = policy.encoder(ob)
    obs_tokens = encoded["state_token"] + policy.history.kind.weight[Hs.OBS]

    steps, kinds, token_vecs = [], [], []
    token_targets, token_units = [], []
    for t, (pair, _, target) in enumerate(chosen):
        n_cmd = rng.randint(0, max_cmds)
        steps.append(t)
        kinds.append("OBS")
        token_vecs.append(obs_tokens[t])
        token_targets.append(target)
        token_units.append(encoded["unit_repr"][t])
        for _ in range(n_cmd):
            steps.append(t)
            kinds.append("CMD")
            token_targets.append(target)
            token_units.append(encoded["unit_repr"][t])
    if any(kind == "CMD" for kind in kinds):
        k = encoded["unit_repr"].shape[1]
        cmd_idx = [i for i, kind in enumerate(kinds) if kind == "CMD"]
        cmd_y = HM.D.collate_targets(
            [token_targets[i] for i in cmd_idx], k, policy.max_recipients
        )
        cmd_y = {key: value.to(device) for key, value in cmd_y.items()}
        cmd_units = torch.stack([token_units[i] for i in cmd_idx])
        cmd_vecs = (
            policy.history.cmd(cmd_y, cmd_units) + policy.history.kind.weight[Hs.CMD]
        )
        ci = 0
        for i, kind in enumerate(kinds):
            if kind == "CMD":
                token_vecs.insert(i, cmd_vecs[ci])
                ci += 1
    x = torch.stack(token_vecs)[None]
    pos = torch.arange(x.shape[1], dtype=torch.long)[None]
    result = (x, pos, torch.tensor(steps, dtype=torch.long)[None], kinds)
    if not return_context:
        return result
    k = encoded["unit_repr"].shape[1]
    ob_own, ob_valid_target = HM.D.candidate_masks(ob)
    obs_for_token = torch.tensor([s for s in steps], dtype=torch.long, device=device)
    units = torch.stack(token_units)
    y = HM.D.collate_targets(token_targets, k, policy.max_recipients)
    y = {key: value.to(device) for key, value in y.items()}
    ctx = {
        "unit_repr": units,
        "own": ob_own[obs_for_token],
        "valid_target": ob_valid_target[obs_for_token],
        "y": y,
    }
    return (*result, ctx)
