"""C03 step 1: can the installed vLLM run a B04-shaped backbone faithfully on this GPU?

The B04 history backbone (pre-RMSNorm, RoPE rotate-half with base 10000, GQA, SwiGLU, final
RMSNorm) has the same structure as a Llama decoder. This script builds tiny random Llama models
with B04's shape (d=64, 2 layers, 4 query / 2 key-value heads, head_dim 16, SwiGLU 172) and
asks vLLM for the last-token hidden state, which is what C02's backend interface needs as `h`.

Probes (each vLLM run is a separate process so one crash cannot poison the next):

  env      versions, GPU, compute capability
  inspect  attention backends, prompt-embeds / logprobs-mode options, FlexAttention mask hooks
  flex     PyTorch FlexAttention with B04's timestep-window mask, fp32, head_dim 16, vs SDPA
  vllm     one LLM per (model variant, attention backend): load, startup time, hidden-state
           parity against Transformers on prompt embeddings, the backend actually selected,
           and optionally prefix caching / CUDA graphs

How `h` is read: the Llama lm_head is the identity (vocab size = hidden size), so the raw
next-token logits *are* the final hidden state. With `logprobs_mode="raw_logits"` and
`logprobs=vocab`, vLLM returns all of them. Without that option the script compares
log-softmax values instead (shift-invariant, still a parity check).

Run on a Linux CUDA machine (Colab/Kaggle T4) with vLLM installed:

    python scripts/c03/probe_env.py --output-dir tmp/c03-env

Results: results.json (everything), summary.md (tables), logs/ (one log per subprocess).
The tolerance (1e-4 absolute) is C02's logit tolerance from scripts/c02/tolerances.json.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import signal
import subprocess
import sys
import time
import traceback
from pathlib import Path

TOLERANCE = 1e-4
SEED = 0

# B04 HistoryModel: d=64, layers=2, n_heads=4, n_kv=2, hidden=172 -> head_dim 16.
SHAPES = {
    "b04": {"hidden": 64, "layers": 2, "heads": 4, "kv_heads": 2, "intermediate": 172},
    # Control: same layout with head_dim 64, to separate "head_dim 16 unsupported" from others.
    "hd64": {"hidden": 256, "layers": 2, "heads": 4, "kv_heads": 2, "intermediate": 688},
}
# variant -> (shape, vLLM dtype)
VARIANTS = {
    "b04_fp32": ("b04", "float32"),
    "hd64_fp32": ("hd64", "float32"),
    "b04_fp16": ("b04", "float16"),
}
# Names as used by VLLM_ATTENTION_BACKEND; "default" lets vLLM choose.
BACKENDS = ["default", "FLEX_ATTENTION", "TRITON_ATTN", "TORCH_SDPA", "XFORMERS", "FLASH_ATTN"]
# Prompt lengths. All are prefixes of one sequence, so one causal reference pass covers them.
LENGTHS = [1, 7, 64, 200]
PREFIX_BASE = 200  # prefix-cache probe: send PREFIX_BASE tokens, then PREFIX_BASE + 1
SEQ_LEN = PREFIX_BASE + 1
MAX_MODEL_LEN = 512
WINDOW = 8  # B04 window (timesteps) for the FlexAttention mask probe


# --------------------------------------------------------------------------- helpers


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, default=str))


def error_info(exc):
    text = traceback.format_exc()
    return {"error": f"{type(exc).__name__}: {exc}"[:2000], "traceback_tail": text[-3000:]}


def set_deterministic(torch):
    torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


# --------------------------------------------------------------------------- workers


def worker_env(args):
    out = {"python": sys.version.split()[0], "platform": platform.platform()}
    for name in ("torch", "vllm", "transformers", "triton", "xformers", "flashinfer"):
        try:
            module = __import__(name)
            out[name] = getattr(module, "__version__", "unknown")
        except Exception as exc:  # noqa: BLE001
            out[name] = f"not importable: {type(exc).__name__}"
    try:
        import torch

        out["cuda_available"] = torch.cuda.is_available()
        out["torch_cuda"] = torch.version.cuda
        if torch.cuda.is_available():
            out["gpus"] = [
                {
                    "name": torch.cuda.get_device_name(i),
                    "capability": ".".join(map(str, torch.cuda.get_device_capability(i))),
                    "memory_gib": round(torch.cuda.get_device_properties(i).total_memory / 2**30, 2),
                }
                for i in range(torch.cuda.device_count())
            ]
            out["bf16_supported"] = torch.cuda.is_bf16_supported()
    except Exception as exc:  # noqa: BLE001
        out["torch_error"] = error_info(exc)
    try:
        smi = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=30,
        )
        out["nvidia_smi"] = smi.stdout.strip() or smi.stderr.strip()
    except Exception as exc:  # noqa: BLE001
        out["nvidia_smi"] = f"unavailable: {type(exc).__name__}"
    return out


def worker_inspect(args):
    """Read what the installed vLLM offers, without starting an engine."""
    out = {}
    import dataclasses

    import vllm

    root = Path(vllm.__file__).parent
    out["vllm_path"] = str(root)

    # Attention backend names known to this release.
    names = None
    for module_name, attr in (
        ("vllm.attention.backends.registry", "AttentionBackendEnum"),
        ("vllm.attention.backends.registry", "_Backend"),
        ("vllm.platforms.interface", "_Backend"),
        ("vllm.platforms.interface", "AttentionBackendEnum"),
    ):
        try:
            module = __import__(module_name, fromlist=[attr])
            names = [m.name for m in getattr(module, attr)]
            out["backend_enum"] = f"{module_name}.{attr}"
            break
        except Exception:  # noqa: BLE001
            continue
    out["backend_names"] = names

    # Engine options that C03 depends on.
    try:
        from vllm.engine.arg_utils import EngineArgs

        fields = {f.name for f in dataclasses.fields(EngineArgs)}
        out["engine_args"] = {
            key: key in fields
            for key in (
                "enable_prompt_embeds", "logprobs_mode", "skip_tokenizer_init", "max_logprobs",
                "enable_prefix_caching", "attention_backend", "attention_config",
                "override_pooler_config", "pooler_config", "runner", "task",
            )
        }
    except Exception as exc:  # noqa: BLE001
        out["engine_args_error"] = error_info(exc)

    try:
        from vllm import ModelRegistry

        out["model_registry_register_model"] = hasattr(ModelRegistry, "register_model")
    except Exception as exc:  # noqa: BLE001
        out["model_registry_error"] = error_info(exc)

    # FlexAttention backend: does it build its mask from a mask_mod we could replace?
    flex = []
    pattern = re.compile(r"mask_mod|block_mask|sliding_window|def \w*mask\w*\(")
    for path in sorted(root.rglob("*flex_attention*.py")):
        lines = path.read_text(errors="replace").splitlines()
        hits = [f"{i + 1}: {line.strip()}" for i, line in enumerate(lines) if pattern.search(line)]
        flex.append({"file": str(path.relative_to(root)), "matching_lines": hits[:60],
                     "total_matches": len(hits)})
    out["flex_attention_files"] = flex
    return out


def worker_flex(args):
    """FlexAttention with B04's mask: key j visible to query i iff j <= i and step_i - step_j < H."""
    import torch
    import torch.nn.functional as F

    set_deterministic(torch)
    out = {}
    if not torch.cuda.is_available():
        return {"skipped": "no CUDA"}
    device = torch.device("cuda:0")
    try:
        from torch.nn.attention.flex_attention import create_block_mask, flex_attention
    except Exception as exc:  # noqa: BLE001
        return {"import": error_info(exc)}

    # 1-4 tokens per timestep (one OBS plus up to three CMDs), like a B04 episode.
    generator = torch.Generator().manual_seed(SEED)
    per_step = torch.randint(1, 5, (256,), generator=generator)
    step = torch.repeat_interleave(torch.arange(len(per_step)), per_step)[:256].to(device)
    t = len(step)
    out["tokens"], out["timesteps"], out["window"] = t, int(step[-1]) + 1, WINDOW

    q = torch.randn(1, 4, t, 16, device=device)
    k = torch.randn(1, 2, t, 16, device=device)
    v = torch.randn(1, 2, t, 16, device=device)

    idx = torch.arange(t, device=device)
    dense = (idx[None, :] <= idx[:, None]) & (step[:, None] - step[None, :] < WINDOW)
    ref = F.scaled_dot_product_attention(
        q, k.repeat_interleave(2, 1), v.repeat_interleave(2, 1), attn_mask=dense[None, None]
    )

    def mask_mod(b, h, q_idx, kv_idx):
        return (kv_idx <= q_idx) & (step[q_idx] - step[kv_idx] < WINDOW)

    try:
        block_mask = create_block_mask(mask_mod, 1, None, t, t, device=device)
    except Exception as exc:  # noqa: BLE001
        return {**out, "create_block_mask": error_info(exc)}

    for label, fn in (("eager", flex_attention), ("compiled", None)):
        try:
            if fn is None:
                fn = torch.compile(flex_attention)
            got = fn(q, k, v, block_mask=block_mask, enable_gqa=True)
            torch.cuda.synchronize()
            diff = float((got - ref).abs().max())
            out[label] = {"max_abs_diff": diff, "passed": diff <= TOLERANCE}
        except Exception as exc:  # noqa: BLE001
            out[label] = error_info(exc)
    return out


def build_llama(torch, shape_name, model_dir):
    """Tiny random Llama with B04's shape, identity lm_head, saved with safetensors."""
    from transformers import LlamaConfig, LlamaForCausalLM

    s = SHAPES[shape_name]
    d = s["hidden"]
    config = LlamaConfig(
        vocab_size=d, hidden_size=d, intermediate_size=s["intermediate"],
        num_hidden_layers=s["layers"], num_attention_heads=s["heads"],
        num_key_value_heads=s["kv_heads"], head_dim=d // s["heads"],
        max_position_embeddings=MAX_MODEL_LEN, rms_norm_eps=1e-6, rope_theta=10000.0,
        hidden_act="silu", attention_bias=False, mlp_bias=False, tie_word_embeddings=False,
        bos_token_id=None, eos_token_id=None, pad_token_id=None,
    )
    torch.manual_seed(SEED)
    model = LlamaForCausalLM(config).float()
    with torch.no_grad():
        # Default init (std 0.02) makes every hidden state nearly identical; use fan-in scaling
        # so that attention patterns and parity differences are meaningful.
        for name, param in model.named_parameters():
            if "norm" in name:
                param.copy_(1.0 + 0.1 * torch.randn_like(param))
            elif param.dim() == 2:
                param.normal_(0.0, param.shape[1] ** -0.5)
        model.lm_head.weight.copy_(torch.eye(d))
    model.save_pretrained(model_dir, safe_serialization=True)
    return model, config


def worker_prepare(args):
    """Model, prompt embeddings and Transformers reference hidden states for one shape."""
    import torch

    set_deterministic(torch)
    model_dir = Path(args.model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    model, config = build_llama(torch, args.shape, model_dir)
    d = config.hidden_size

    generator = torch.Generator().manual_seed(SEED + 1)
    embeds = torch.randn(SEQ_LEN, d, generator=generator)

    out = {
        "shape": SHAPES[args.shape], "head_dim": d // config.num_attention_heads,
        "rope_theta": getattr(config, "rope_theta", None),
        "rope_parameters": getattr(config, "rope_parameters", None),
        "attn_implementation": getattr(config, "_attn_implementation", None),
        "parameters": sum(p.numel() for p in model.parameters()),
    }
    refs = {}
    with torch.no_grad():
        gold = model.double().model(inputs_embeds=embeds.double()[None]).last_hidden_state[0]
        model.float()
        refs["cpu_fp64"] = gold.float()
        refs["cpu_fp32"] = model.model(inputs_embeds=embeds[None]).last_hidden_state[0]
        if torch.cuda.is_available():
            model.cuda()
            refs["cuda_fp32"] = model.model(inputs_embeds=embeds.cuda()[None]).last_hidden_state[0].cpu()
    for key, value in refs.items():
        if key != "cpu_fp64":
            out[f"{key}_vs_cpu_fp64_max_abs"] = float((value - refs["cpu_fp64"]).abs().max())
    reference = refs.get("cuda_fp32", refs["cpu_fp32"])
    out["reference"] = "cuda_fp32" if "cuda_fp32" in refs else "cpu_fp32"
    torch.save({"embeds": embeds, "reference": reference, "gold": refs["cpu_fp64"]},
               model_dir / "probe_inputs.pt")
    return out


def worker_vllm(args):
    """Start one LLM and compare its last-token hidden states with the Transformers reference."""
    if args.backend != "default":
        os.environ["VLLM_ATTENTION_BACKEND"] = args.backend
    import torch

    set_deterministic(torch)
    from vllm import LLM, SamplingParams

    dtype = VARIANTS[args.variant][1]
    data = torch.load(Path(args.model_dir) / "probe_inputs.pt")
    embeds, reference = data["embeds"], data["reference"]
    vocab = embeds.shape[1]
    torch_dtype = getattr(torch, dtype)

    kwargs = dict(
        model=args.model_dir, dtype=dtype, seed=SEED, enforce_eager=not args.cudagraph,
        enable_prompt_embeds=True, skip_tokenizer_init=True, max_model_len=MAX_MODEL_LEN,
        max_logprobs=vocab, gpu_memory_utilization=args.gpu_memory_utilization,
        enable_prefix_caching=args.prefix_cache, disable_log_stats=not args.prefix_cache,
    )
    out = {"variant": args.variant, "dtype": dtype, "requested_backend": args.backend,
           "cudagraph": args.cudagraph, "prefix_cache": args.prefix_cache}
    if args.backend != "default":
        # vLLM 0.34 ignores VLLM_ATTENTION_BACKEND ("Unknown vLLM environment variable");
        # the engine argument is what selects the backend there.
        import dataclasses

        from vllm.engine.arg_utils import EngineArgs

        if "attention_backend" in {f.name for f in dataclasses.fields(EngineArgs)}:
            kwargs["attention_backend"] = args.backend
            out["backend_selected_via"] = "attention_backend engine argument"
        else:
            out["backend_selected_via"] = "VLLM_ATTENTION_BACKEND environment variable"
    start = time.perf_counter()
    try:
        llm = LLM(**kwargs, logprobs_mode="raw_logits")
        out["logprobs_mode"] = "raw_logits"
    except TypeError as exc:
        if "logprobs_mode" not in str(exc):
            raise
        llm = LLM(**kwargs)
        out["logprobs_mode"] = "default (log-softmax compared)"
    out["startup_s"] = round(time.perf_counter() - start, 2)

    raw = out["logprobs_mode"] == "raw_logits"
    params = SamplingParams(max_tokens=1, temperature=0.0, logprobs=vocab, detokenize=False)

    def hidden_of(result):
        logprobs = result.outputs[0].logprobs
        if not logprobs:
            raise RuntimeError("no logprobs returned")
        entry = logprobs[0]
        missing = [i for i in range(vocab) if i not in entry]
        if missing:
            raise RuntimeError(f"{len(missing)} token ids missing from logprobs")
        return torch.tensor([entry[i].logprob for i in range(vocab)], dtype=torch.float32)

    def expected(length):
        h = reference[length - 1]
        return h if raw else torch.log_softmax(h.double(), -1).float()

    def run(lengths):
        prompts = [{"prompt_embeds": embeds[:n].to(torch_dtype)} for n in lengths]
        t0 = time.perf_counter()
        results = llm.generate(prompts, params, use_tqdm=False)
        elapsed = time.perf_counter() - t0
        rows = []
        for n, result in zip(lengths, results):
            diff = float((hidden_of(result) - expected(n)).abs().max())
            rows.append({"length": n, "max_abs_diff": diff, "passed": diff <= TOLERANCE})
        return rows, elapsed

    if args.prefix_cache:
        rows = []
        for n in (PREFIX_BASE, PREFIX_BASE + 1):
            r, elapsed = run([n])
            r[0]["request_s"] = round(elapsed, 4)
            rows += r
        out["parity"] = rows
        try:
            metrics = llm.get_metrics()
            out["prefix_cache_metrics"] = {
                m.name: getattr(m, "value", None) for m in metrics if "prefix_cache" in m.name
            }
        except Exception as exc:  # noqa: BLE001
            out["prefix_cache_metrics"] = error_info(exc)
    else:
        out["parity"], _ = run(LENGTHS)
        # Same prompts again, one at a time: batching must not change the answer.
        single = [run([n])[0][0] for n in LENGTHS]
        out["parity_unbatched"] = single
    out["max_abs_diff"] = max(r["max_abs_diff"] for r in out["parity"])
    out["passed"] = all(r["passed"] for r in out["parity"] + out.get("parity_unbatched", []))
    return out


WORKERS = {"env": worker_env, "inspect": worker_inspect, "flex": worker_flex,
           "prepare": worker_prepare, "vllm": worker_vllm}


def worker_main(args):
    try:
        result = {"status": "ok", **WORKERS[args.worker](args)}
    except Exception as exc:  # noqa: BLE001
        result = {"status": "failed", **error_info(exc)}
    write_json(args.result, result)


# --------------------------------------------------------------------------- orchestrator

BACKEND_LINE = re.compile(r"(attention backend|using \w+ backend|backend.*selected|flex|fallback)", re.I)


def spawn(run_dir, name, worker_args, timeout):
    logs = run_dir / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    result_path = logs / f"{name}.json"
    log_path = logs / f"{name}.log"
    command = [sys.executable, os.path.abspath(__file__), "--worker", *worker_args,
               "--result", str(result_path)]
    print(f"[probe] {name}", flush=True)
    start = time.perf_counter()
    with open(log_path, "w") as log:
        # Own process group, so a timeout also stops vLLM's engine processes and frees the GPU.
        proc = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            code = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
            code = "timeout"
        try:  # leftover engine processes after a normal exit
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
    elapsed = round(time.perf_counter() - start, 1)
    if result_path.exists():
        result = json.loads(result_path.read_text())
    else:
        result = {"status": "crashed", "exit_code": code}
    result["wall_s"] = elapsed
    text = log_path.read_text(errors="replace")
    result["log_backend_lines"] = [line.strip()[:300] for line in text.splitlines()
                                   if BACKEND_LINE.search(line)][:8]
    if result["status"] != "ok":
        result["log_tail"] = text[-2500:]
    print(f"[probe] {name}: {result['status']} ({elapsed}s)", flush=True)
    return result


def summarize(results):
    lines = ["# C03 vLLM environment probe", ""]
    env = results.get("env", {})
    gpus = env.get("gpus") or [{}]
    lines += [
        "| Item | Value |", "|---|---|",
        f"| GPU | {gpus[0].get('name')} (cc {gpus[0].get('capability')}) |",
        f"| vLLM / torch / transformers | {env.get('vllm')} / {env.get('torch')} / {env.get('transformers')} |",
        f"| Python / platform | {env.get('python')} / {env.get('platform')} |",
        f"| Tolerance | {TOLERANCE} absolute on the last hidden state |", "",
    ]
    ins = results.get("inspect", {})
    if ins:
        lines += ["## Installed vLLM options", "",
                  f"- Backend names ({ins.get('backend_enum')}): {ins.get('backend_names')}",
                  f"- Engine args present: {ins.get('engine_args')}",
                  f"- ModelRegistry.register_model: {ins.get('model_registry_register_model')}"]
        for f in ins.get("flex_attention_files", []):
            lines.append(f"- `{f['file']}`: {f['total_matches']} mask-related lines")
        lines.append("")
    flex = results.get("flex", {})
    lines += ["## FlexAttention, B04 timestep-window mask (PyTorch only)", ""]
    for key in ("eager", "compiled"):
        value = flex.get(key, flex.get("skipped", flex.get("error", "not run")))
        lines.append(f"- {key}: {value.get('max_abs_diff', value.get('error')) if isinstance(value, dict) else value}"
                     + (f" (passed={value.get('passed')})" if isinstance(value, dict) and "passed" in value else ""))
    lines += ["", "## vLLM runs", "",
              "| Run | Status | Backend in log | Startup s | Max diff | Passed | Error |",
              "|---|---|---|---:|---:|---|---|"]
    for name, r in results.get("vllm", {}).items():
        backend_log = "; ".join(r.get("log_backend_lines", [])[:2]).replace("|", "/")[:160]
        error = (r.get("error") or "").replace("|", "/").replace("\n", " ")[:160]
        diff = r.get("max_abs_diff")
        lines.append(f"| {name} | {r.get('status')} | {backend_log} | {r.get('startup_s', '')} | "
                     f"{'' if diff is None else f'{diff:.2e}'} | {r.get('passed', '')} | {error} |")
    lines += ["", "Logs and full results: `logs/`, `results.json`."]
    return "\n".join(lines) + "\n"


def orchestrate(args):
    run_dir = Path(args.output_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    results = {"config": {"backends": args.backends, "variants": args.variants, "lengths": LENGTHS,
                          "tolerance": TOLERANCE, "seed": SEED}}

    def save():
        write_json(run_dir / "results.json", results)
        (run_dir / "summary.md").write_text(summarize(results))

    results["env"] = spawn(run_dir, "env", ["env"], 120)
    save()
    if not results["env"].get("cuda_available"):
        print("[probe] No CUDA GPU: vLLM probes need Linux + NVIDIA GPU. Stopping after env.")
        return
    results["inspect"] = spawn(run_dir, "inspect", ["inspect"], 300)
    results["flex"] = spawn(run_dir, "flex", ["flex"], 900)
    save()

    shapes = sorted({VARIANTS[v][0] for v in args.variants})
    model_dirs = {s: run_dir / "models" / s for s in shapes}
    results["prepare"] = {s: spawn(run_dir, f"prepare_{s}",
                                   ["prepare", "--shape", s, "--model-dir", str(model_dirs[s])], 600)
                          for s in shapes}
    save()

    def vllm_run(name, variant, backend, *extra):
        shape = VARIANTS[variant][0]
        if results["prepare"][shape].get("status") != "ok":
            return {"status": "skipped", "error": f"prepare_{shape} failed"}
        return spawn(run_dir, name, ["vllm", "--variant", variant, "--backend", backend,
                                     "--model-dir", str(model_dirs[shape]),
                                     "--gpu-memory-utilization", str(args.gpu_memory_utilization),
                                     *extra], args.timeout)

    runs = results["vllm"] = {}
    # Main question: every backend on the B04 shape in FP32.
    for backend in args.backends:
        runs[f"b04_fp32/{backend}"] = vllm_run(f"vllm_b04_fp32_{backend}", "b04_fp32", backend)
        save()
    # Controls with vLLM's default backend: head_dim 64 and FP16.
    for variant in args.variants:
        if variant != "b04_fp32":
            runs[f"{variant}/default"] = vllm_run(f"vllm_{variant}_default", variant, "default")
            save()
    # Follow-ups on the first FP32 backend that passed.
    passing = [b for b in args.backends if runs[f"b04_fp32/{b}"].get("passed")]
    if passing:
        b = passing[0]
        runs[f"b04_fp32/{b}+prefix_cache"] = vllm_run(f"vllm_b04_fp32_{b}_prefix", "b04_fp32", b,
                                                      "--prefix-cache")
        save()
        if not args.skip_cudagraph:
            runs[f"b04_fp32/{b}+cudagraph"] = vllm_run(f"vllm_b04_fp32_{b}_cudagraph", "b04_fp32", b,
                                                       "--cudagraph")
            save()
    save()
    print((run_dir / "summary.md").read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", type=Path, default=Path("tmp/c03-env"))
    parser.add_argument("--backends", nargs="+", default=BACKENDS)
    parser.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=list(VARIANTS))
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.4)
    parser.add_argument("--timeout", type=int, default=900, help="Seconds per vLLM subprocess")
    parser.add_argument("--skip-cudagraph", action="store_true")
    # Internal: run one probe in this process.
    parser.add_argument("--worker", choices=list(WORKERS), help=argparse.SUPPRESS)
    parser.add_argument("--result", help=argparse.SUPPRESS)
    parser.add_argument("--shape", choices=list(SHAPES), help=argparse.SUPPRESS)
    parser.add_argument("--variant", choices=list(VARIANTS), help=argparse.SUPPRESS)
    parser.add_argument("--backend", help=argparse.SUPPRESS)
    parser.add_argument("--model-dir", help=argparse.SUPPRESS)
    parser.add_argument("--prefix-cache", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--cudagraph", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        worker_main(args)
    else:
        if "b04_fp32" not in args.variants:
            args.variants = ["b04_fp32", *args.variants]
        orchestrate(args)


if __name__ == "__main__":
    main()
