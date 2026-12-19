"""Convert the B04 history backbone into a Llama checkpoint that vLLM loads natively.

B04 HistoryModel block          Llama (Transformers / vLLM) name
  blocks.i.n1.weight            model.layers.i.input_layernorm.weight
  blocks.i.attn.wq/wk/wv/wo     model.layers.i.self_attn.{q,k,v,o}_proj.weight
  blocks.i.n2.weight            model.layers.i.post_attention_layernorm.weight
  blocks.i.mlp.w1/w3/w2         model.layers.i.mlp.{gate,up,down}_proj.weight
  norm.weight                   model.norm.weight

Both compute RMSNorm as x * rsqrt(mean(x^2) + eps) * w, use rotate-half RoPE with base 10000
on absolute token positions, softmax(q k^T / sqrt(head_dim)) with query head h reading
key/value head h // (n_heads / n_kv), and SwiGLU w2(silu(w1 x) * w3 x).

The B04 parts that stay on the host are the encoder, CommandEmbed (history.cmd) and the
token-kind embedding (history.kind): together they produce the input vectors, which are sent
to vLLM as prompt embeddings. vLLM never uses `embed_tokens` here, so it is written as zeros.
`lm_head` is the identity (vocab = hidden size), so the raw next-token logits that vLLM returns
with logprobs_mode="raw_logits" are exactly the final hidden state h.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch

ROPE_BASE = 10000.0  # bar_policy.history_model.rope default; not stored in the checkpoint
MAX_POSITIONS = 4096

LAYER_MAP = {
    "n1.weight": "input_layernorm.weight",
    "attn.wq.weight": "self_attn.q_proj.weight",
    "attn.wk.weight": "self_attn.k_proj.weight",
    "attn.wv.weight": "self_attn.v_proj.weight",
    "attn.wo.weight": "self_attn.o_proj.weight",
    "n2.weight": "post_attention_layernorm.weight",
    "mlp.w1.weight": "mlp.gate_proj.weight",
    "mlp.w3.weight": "mlp.up_proj.weight",
    "mlp.w2.weight": "mlp.down_proj.weight",
}
HOST_SIDE_PREFIXES = ("cmd.", "kind.")


def llama_config(history, max_positions=MAX_POSITIONS):
    """Llama config.json for a B04 HistoryModel (same fields Transformers 5 writes)."""
    block = history.blocks[0]
    d = history.norm.weight.shape[0]
    eps = {history.norm.eps, *(b.n1.eps for b in history.blocks), *(b.n2.eps for b in history.blocks)}
    if len(eps) != 1:
        raise ValueError(f"RMSNorm eps differs between layers: {eps}")
    return {
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "vocab_size": d,
        "hidden_size": d,
        "intermediate_size": block.mlp.w1.out_features,
        "num_hidden_layers": len(history.blocks),
        "num_attention_heads": block.attn.h,
        "num_key_value_heads": block.attn.kv,
        "head_dim": block.attn.hd,
        "hidden_act": "silu",
        "rms_norm_eps": eps.pop(),
        "rope_parameters": {"rope_theta": ROPE_BASE, "rope_type": "default"},
        "max_position_embeddings": max_positions,
        "attention_bias": False,
        "attention_dropout": 0.0,
        "mlp_bias": False,
        "tie_word_embeddings": False,
        "bos_token_id": None,
        "eos_token_id": None,
        "pad_token_id": None,
        "dtype": "float32",
        "use_cache": True,
    }


def llama_state_dict(history):
    """Llama tensors from a B04 HistoryModel. Every backbone tensor must be used exactly once."""
    source = {k: v.detach().to("cpu", torch.float32).contiguous() for k, v in history.state_dict().items()}
    out, used = {}, set()
    for i in range(len(history.blocks)):
        for b04_name, llama_name in LAYER_MAP.items():
            key = f"blocks.{i}.{b04_name}"
            out[f"model.layers.{i}.{llama_name}"] = source[key]
            used.add(key)
    out["model.norm.weight"] = source["norm.weight"]
    used.add("norm.weight")
    unused = [k for k in source if k not in used and not k.startswith(HOST_SIDE_PREFIXES)]
    if unused:
        raise ValueError(f"B04 backbone tensors without a Llama destination: {unused}")
    d = history.norm.weight.shape[0]
    out["model.embed_tokens.weight"] = torch.zeros(d, d)
    out["lm_head.weight"] = torch.eye(d)
    return out


def write_llama(history, model_dir, max_positions=MAX_POSITIONS):
    """Write config.json, generation_config.json and model.safetensors. Returns the config."""
    from safetensors.torch import save_file

    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    config = llama_config(history, max_positions)
    (model_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    (model_dir / "generation_config.json").write_text(json.dumps({"use_cache": True}) + "\n")
    save_file(llama_state_dict(history), str(model_dir / "model.safetensors"))
    return config
