"""State encoder for B01.

Each unit goes through the same small MLP on its own, so a unit's vector doesn't change
when other units show up or disappear. The state token pools those vectors with a masked
mean + max (order doesn't matter) and adds the economy features, the map, and how many
units the cap dropped. state_token feeds the history model later; unit_repr + unit_ids are for the
recipient/target heads.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from bar_policy import features as F

PER_UNIT_KEYS = ("unit_ids", "def_ids", "relation", "queue_cmd", "unit_values", "unit_observed", "unit_hidden")


def collate(encoded: list[F.EncodedObservation]) -> dict[str, torch.Tensor]:
    """Stack observations into a batch, padding every sample to the biggest K.

    Padding slots get unit_ids = -1 and unit_mask = False. K is at least 1 so an
    all-empty batch still has a valid shape.
    """
    b = len(encoded)
    k = max([1] + [len(e.unit_ids) for e in encoded])
    f = len(F.UNIT_FEATURES)
    out = {
        "unit_ids": torch.full((b, k), -1, dtype=torch.long),
        "def_ids": torch.full((b, k), F.PAD, dtype=torch.long),
        "relation": torch.full((b, k), F.RELATION_PAD, dtype=torch.long),
        "queue_cmd": torch.full((b, k), F.PAD, dtype=torch.long),
        "unit_values": torch.zeros((b, k, f)),
        "unit_observed": torch.zeros((b, k, f), dtype=torch.bool),
        "unit_hidden": torch.zeros((b, k, f), dtype=torch.bool),
        "unit_mask": torch.zeros((b, k), dtype=torch.bool),
    }
    for i, e in enumerate(encoded):
        n = len(e.unit_ids)
        for key in PER_UNIT_KEYS:
            out[key][i, :n] = torch.from_numpy(np.asarray(getattr(e, key)))
        out["unit_mask"][i, :n] = True
    out["resource_values"] = torch.from_numpy(np.stack([e.resource_values for e in encoded]))
    out["resource_observed"] = torch.from_numpy(np.stack([e.resource_observed for e in encoded]))
    out["map_id"] = torch.tensor([e.map_id for e in encoded], dtype=torch.long)
    out["unit_counts"] = torch.tensor(
        [[e.n_units_total, e.n_omitted_own, e.n_omitted_other] for e in encoded], dtype=torch.float32
    )
    return out


class StateEncoder(nn.Module):
    """Per-unit MLP + pooled state token."""

    def __init__(self, n_def: int, n_queue_cmd: int, n_map: int = 3, d_model: int = 128,
                 d_def: int = 32, d_cmd: int = 16, d_rel: int = 8, d_map: int = 8):
        super().__init__()
        f_unit, f_res = len(F.UNIT_FEATURES), len(F.RESOURCE_FEATURES)
        self.def_embed = nn.Embedding(n_def, d_def, padding_idx=F.PAD)
        self.queue_embed = nn.Embedding(n_queue_cmd, d_cmd, padding_idx=F.PAD)
        self.relation_embed = nn.Embedding(F.N_RELATIONS, d_rel, padding_idx=F.RELATION_PAD)
        # map only goes into the state token, unit vectors stay map independent
        self.map_embed = nn.Embedding(n_map, d_map, padding_idx=F.PAD)
        # 3 * f_unit because each continuous feature comes in as (value, observed, hidden)
        self.unit_mlp = nn.Sequential(
            nn.Linear(d_def + d_cmd + d_rel + 3 * f_unit, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )
        self.resource_mlp = nn.Sequential(nn.Linear(2 * f_res, d_model), nn.GELU())
        # input = mean pool + max pool + resources + 3 unit counts + map
        self.state_mlp = nn.Sequential(
            nn.Linear(3 * d_model + 3 + d_map, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )

    @classmethod
    def from_spec(cls, spec: F.FeatureSpec, **kwargs) -> "StateEncoder":
        """Build an encoder sized to a fitted FeatureSpec's vocabularies."""
        return cls(len(spec.def_vocab), len(spec.queue_vocab), len(spec.map_vocab), **kwargs)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """batch comes from collate(). Returns unit_repr [B,K,d], unit_mask, unit_ids, state_token [B,d]."""
        mask = batch["unit_mask"]
        observed = batch["unit_observed"].float()
        # zero out unobserved values, the observed flag tells the model it was missing
        cont = torch.cat([batch["unit_values"] * observed, observed, batch["unit_hidden"].float()], dim=-1)
        x = torch.cat(
            [
                self.def_embed(batch["def_ids"]),
                self.queue_embed(batch["queue_cmd"]),
                self.relation_embed(batch["relation"]),
                cont,
            ],
            dim=-1,
        )
        m = mask.unsqueeze(-1).to(x.dtype)
        unit_repr = self.unit_mlp(x) * m  # padding slots end up as zeros

        # masked mean / max over units
        count = m.sum(1)
        mean = unit_repr.sum(1) / count.clamp(min=1.0)
        neg = torch.finfo(unit_repr.dtype).min
        maxed = unit_repr.masked_fill(~mask.unsqueeze(-1), neg).amax(1)
        maxed = torch.where(count > 0, maxed, torch.zeros_like(maxed))  # no units -> zeros, not -inf

        r_obs = batch["resource_observed"].float()
        resources = self.resource_mlp(torch.cat([batch["resource_values"] * r_obs, r_obs], dim=-1))
        counts = torch.log1p(batch["unit_counts"])
        map_vec = self.map_embed(batch["map_id"])
        state_token = self.state_mlp(torch.cat([mean, maxed, resources, counts, map_vec], dim=-1))
        return {"unit_repr": unit_repr, "unit_mask": mask, "unit_ids": batch["unit_ids"], "state_token": state_token}
