"""Load the frozen policy and apply isolated inference precision changes."""

from contextlib import nullcontext
from pathlib import Path
import sys
import types

import torch


def helper_dir():
    root = Path(__file__).resolve().parents[1]
    return root if (root / "c04").exists() else root.parent


MODES = (
    "fp32",
    "fp32_safe",
    "fp16_safe",
    "int8_weight",
    "int8_weight_history",
    "int8_dynamic",
    "int8_dynamic_history",
    "int8_weight_fp16",
)


def configure():
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch.manual_seed(2026)


def context(mode):
    return torch.autocast("cuda", dtype=torch.float16) if "fp16" in mode else nullcontext()


def masked(logits, allowed):
    value = max(-1e9, torch.finfo(logits.dtype).min)
    return logits.masked_fill(~allowed, value)


def safe_recipients(self, c1, units, own):
    x = torch.cat([units, c1.unsqueeze(1).expand_as(units)], -1)
    return masked(self.recip_score(x).squeeze(-1), own)


def safe_arguments(self, c2, units, valid_target):
    query = self.tgt_query(c2)
    logits = (self.tgt_key(units) @ query.unsqueeze(-1)).squeeze(-1) / query.shape[-1] ** 0.5
    return {
        "target": masked(logits, valid_target),
        "facing": self.facing_head(c2),
        "radius": self.radius_head(c2),
        "options": self.option_head(c2),
    }


def load(inputs, history, mode, device):
    sys.path.insert(0, str(Path(inputs).resolve()))
    from bar_policy import history_model as HM

    policy, fspec, aspec, meta = HM.load_checkpoint(
        Path(inputs) / f"temporal_h{history}.pt", device
    )
    if mode == "fp32_safe" or "fp16" in mode:
        policy.decoder.recipient_set_logits = types.MethodType(safe_recipients, policy.decoder)
        policy.decoder.arg_logits = types.MethodType(safe_arguments, policy.decoder)
    if mode.startswith("int8"):
        from torchao.quantization import (
            quantize_,
            Int8WeightOnlyConfig,
            Int8DynamicActivationInt8WeightConfig,
        )

        config = (
            Int8DynamicActivationInt8WeightConfig(version=2, set_inductor_config=False)
            if "dynamic" in mode
            else Int8WeightOnlyConfig(version=2, set_inductor_config=False)
        )

        def select(module, name):
            return isinstance(module, torch.nn.Linear) and (
                not mode.endswith("_history") or name.startswith("history.blocks.")
            )

        quantize_(policy, config, filter_fn=select)
    return policy, fspec, aspec, meta


def describe(policy):
    rows = []
    for name, module in policy.named_modules():
        if isinstance(module, torch.nn.Linear):
            rows.append(
                {
                    "module": name,
                    "weight_class": type(module.weight).__name__,
                    "shape": list(module.weight.shape),
                    "parameters": module.weight.numel(),
                }
            )
    return rows
