"""C03 steps 2-3: run the B04 history backbone in vLLM as a Llama model and compare hidden states.

For every C02 configuration and case, the C02 fixture events (snapshots and recorded orders)
are replayed through C02's reference path to obtain the backbone inputs: one vector per token
(OBS = encoder state token, CMD = CommandEmbed, plus the token-kind embedding), its position
and its timestep. Each episode segment (a game reset starts a new one) is then run four ways:

  h_causal  B04 HistoryModel with the timestep window disabled (plain causal mask)
  h_window  B04 HistoryModel with the configuration's window H (what C02 serves)
  h_hf      Transformers Llama loaded from the converted weights (conversion check)
  h_vllm    vLLM Llama, one request per prefix, read from the last token

Step 2 (default) uses vLLM's plain causal mask, so it expects h_vllm == h_causal everywhere,
and h_vllm == h_window only for tokens in the first H timesteps (nothing evicted yet).

Step 3 (--window-mask) installs B04's timestep-window mask in vLLM's FlexAttention backend
(vllm_window.py) and expects h_vllm == h_window everywhere.

Run in the vLLM runtime, with C01 inputs and the C02 fixtures built from them:

    python scripts/c03/backbone_parity.py --inputs tmp/c01-inputs \
        --fixtures tmp/c02-check/fixtures --output-dir tmp/c03-backbone
    python scripts/c03/backbone_parity.py --inputs tmp/c01-inputs \
        --fixtures tmp/c02-check/fixtures --window-mask --output-dir tmp/c03-window

Each vLLM engine runs in its own subprocess; the main process never initializes CUDA.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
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

HERE = Path(__file__).resolve().parent
C02 = HERE.parent / "c02"
TOLERANCE = 1e-4  # C02 logit tolerance (scripts/c02/tolerances.json)
NO_WINDOW = 10**9


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, default=str) + "\n")


# --------------------------------------------------------------------------- vLLM worker


def worker(args):
    """One engine for one converted configuration: h at the last token of every prefix.

    Each segment is sent as one generate() call holding all of its prefixes, so a scheduler
    step only ever holds prefixes of one episode (required by the window mask's single table).
    """
    if args.window:
        os.environ["VLLM_ALLOW_INSECURE_SERIALIZATION"] = "1"  # apply_model sends callables
    import torch
    from vllm import LLM, SamplingParams

    data = torch.load(args.data)
    d = data["hidden_size"]
    result = {"status": "ok"}
    start = time.perf_counter()
    llm = LLM(
        model=args.model_dir, dtype="float32", seed=0, enforce_eager=True,
        enable_prompt_embeds=True, skip_tokenizer_init=True, max_model_len=args.max_model_len,
        max_logprobs=d, logprobs_mode="raw_logits",
        gpu_memory_utilization=args.gpu_memory_utilization,
        enable_prefix_caching=not args.no_prefix_cache, disable_log_stats=False,
    )
    result["startup_s"] = round(time.perf_counter() - start, 2)
    if args.window:
        import vllm_window

        result["window_mask"] = vllm_window.install(llm, args.window, args.max_model_len)

    params = SamplingParams(max_tokens=1, temperature=0.0, logprobs=d, detokenize=False)
    hidden = [torch.full_like(segment["x"], float("nan")) for segment in data["segments"]]
    generate_s, requests = 0.0, 0
    for s, segment in enumerate(data["segments"]):
        x = segment["x"]
        if args.window:
            vllm_window.set_episode(llm, segment["step"].tolist())
        # Salt per segment: with the window mask a token's KV depends on its episode's table.
        prompts = [{"prompt_embeds": x[: t + 1].contiguous(), "cache_salt": f"segment-{s}"}
                   for t in range(len(x))]
        start = time.perf_counter()
        outputs = llm.generate(prompts, params, use_tqdm=False)
        generate_s += time.perf_counter() - start
        requests += len(prompts)
        for t, output in enumerate(outputs):
            entry = output.outputs[0].logprobs[0]
            hidden[s][t] = torch.tensor([entry[i].logprob for i in range(d)], dtype=torch.float32)
    result["generate_s"] = round(generate_s, 3)
    result["requests"] = requests
    try:
        result["prefix_cache_metrics"] = {
            m.name: getattr(m, "value", None) for m in llm.get_metrics()
            if m.name in ("vllm:prefix_cache_hits", "vllm:prefix_cache_queries")
        }
    except Exception as exc:  # noqa: BLE001
        result["prefix_cache_metrics"] = f"{type(exc).__name__}: {exc}"
    torch.save({"hidden": hidden, **result}, args.result)


def spawn(log_path, command, timeout):
    """Run a worker in its own process group so a timeout also stops vLLM's engine processes."""
    with open(log_path, "w") as log:
        proc = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            code = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
            code = "timeout"
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
    return code


# --------------------------------------------------------------------------- reference side


def setup_imports(inputs):
    sys.path[:0] = [str(inputs), str(C02), str(HERE)]


def backbone_inputs(backend):
    """Backbone inputs and B04 outputs for everything a C02 ReferenceBackend has received.

    Same computation as ReferenceBackend.state(), stopped before the decoder.
    """
    import torch
    from bar_policy import action_decoder as D, history as Hs
    from bar_policy.state_encoder import collate

    p = backend.policy
    episode = Hs.Episode(0, backend.obs, backend.items, backend.kind, backend.ref, backend.step,
                         backend.pred_pos)
    tok, obs, items = Hs.collate_episodes([episode])
    batch = collate(obs)
    hidden = p.encoder(batch)
    if items:
        y = D.collate_targets([t for _, t, _ in items], batch["unit_mask"].shape[1], p.max_recipients)
        commands = p.history.cmd(y, hidden["unit_repr"][tok["cmd_obs"]])
    else:
        commands = hidden["state_token"].new_zeros(0, hidden["state_token"].shape[-1])
    x = p.embed(tok, hidden["state_token"], commands)
    pos, step, valid = tok["pos"], tok["step"], tok["valid"]
    if not bool(valid.all()):
        raise RuntimeError("single-episode collate produced padding")
    if not torch.equal(pos[0], torch.arange(pos.shape[1])):
        raise RuntimeError("B04 positions are not 0..T-1; a vLLM request cannot reproduce them")
    h_causal = p.history(x, pos, Hs.history_mask(step, valid, NO_WINDOW))
    h_window = p.history(x, pos, Hs.history_mask(step, valid, p.history.window))
    return {
        "x": x[0].contiguous(), "pos": pos[0], "step": step[0], "kind": tok["kind"][0],
        "h_causal": h_causal[0], "h_window": h_window[0],
    }


def build_segments(configs, inputs, fixtures, cases):
    """Per configuration: policy, segments (with B04 outputs) and versions."""
    import torch
    import parity_fixtures as PF
    import parity_reference as R
    from bar_policy import history_model as HM
    from parity_study import CONFIGS, RecordedClip

    manifest = json.loads((fixtures / "manifest.json").read_text())
    traces = {name: RecordedClip(inputs / name) for name in ("trace_data01.json", "trace_pinewood.json")}
    prepared = {}
    for config in configs:
        file, window, _ = CONFIGS[config]
        expected = manifest["configs"][config]["checkpoint"]["sha256"]
        actual = sha256(inputs / file)
        if actual != expected:
            raise RuntimeError(f"{file}: sha256 {actual[:12]} differs from the fixtures' {expected[:12]}. "
                               "Use the c01-inputs the fixtures were built from.")
        policy, fspec, aspec, _ = HM.load_checkpoint(inputs / file, "cpu")
        policy.history.window = window
        segments = []
        with torch.no_grad():
            for case in cases:
                entry = manifest["cases"][case]["fixtures"][config]
                fixture = torch.load(fixtures / entry["file"], weights_only=False)
                clip = traces[fixture["trace"]]
                backend = R.ReferenceBackend(policy, fspec, aspec, clip.map_name)
                index = 0

                def close():
                    if backend.kind:
                        segments.append({"case": case, "segment": index, **backbone_inputs(backend)})

                for event in fixture["events"]:
                    if event["t"] == "reset":
                        close()
                        index += 1
                    PF.apply(backend, clip, event)
                close()
        prepared[config] = {"policy": policy, "window": window, "file": file, "sha256": actual,
                            "segments": segments}
    return prepared


def hf_check(model_dir, segments):
    """Converted weights in Transformers vs B04 with the window off (no vLLM involved)."""
    import torch
    from transformers import LlamaModel

    model = LlamaModel.from_pretrained(model_dir, dtype=torch.float32, attn_implementation="eager").eval()
    worst = 0.0
    with torch.no_grad():
        for segment in segments:
            out = model(inputs_embeds=segment["x"][None], position_ids=segment["pos"][None]).last_hidden_state[0]
            worst = max(worst, float((out - segment["h_causal"]).abs().max()))
    return worst


# --------------------------------------------------------------------------- report


def compare(config, prepared, hidden, rows, summary, target):
    window = prepared["window"]
    for segment, h in zip(prepared["segments"], hidden):
        vs_causal = (h - segment["h_causal"]).abs().amax(-1)
        vs_window = (h - segment["h_window"]).abs().amax(-1)
        effect = (segment["h_window"] - segment["h_causal"]).abs().amax(-1)
        early = segment["step"] < window
        for t in range(len(h)):
            rows.append({
                "config": config, "case": segment["case"], "segment": segment["segment"], "token": t,
                "kind": "OBS" if int(segment["kind"][t]) == 0 else "CMD", "timestep": int(segment["step"][t]),
                "evicted_history": not bool(early[t]), "vllm_vs_causal": float(vs_causal[t]),
                "vllm_vs_window": float(vs_window[t]), "window_effect": float(effect[t]),
            })
        late = ~early
        summary.append({
            "config": config, "window": window, "case": segment["case"], "segment": segment["segment"],
            "tokens": len(h), "timesteps": int(segment["step"][-1]) + 1,
            "tokens_after_first_eviction": int(late.sum()),
            "max_vllm_vs_causal": float(vs_causal.max()),
            "max_vllm_vs_window_before_eviction": float(vs_window[early].max()) if early.any() else None,
            "max_vllm_vs_window_after_eviction": float(vs_window[late].max()) if late.any() else None,
            "max_window_effect": float(effect.max()),
            "max_vllm_vs_window": float(vs_window.max()),
            "nan_outputs": int(h.isnan().any(-1).sum()),
            "target": target,
            "passed": bool((vs_window if target == "window" else vs_causal).max() <= TOLERANCE)
            and not bool(h.isnan().any()),
        })


def markdown(results, summary):
    env = results["environment"]
    title = ("C03 step 3: B04 backbone in vLLM with the timestep-window mask" if results["window_mask"]
             else "C03 step 2: B04 backbone in vLLM (window disabled)")
    target = "window" if results["window_mask"] else "causal"
    lines = [f"# {title}", "",
             f"vLLM {env.get('vllm')}, torch {env.get('torch')}, transformers {env.get('transformers')}, "
             f"Python {env.get('python')}. Tolerance {TOLERANCE}. Pass criterion: vLLM vs `{target}`.", "",
             "| Config | Startup s | Requests | Generate s | Prefix-cache hits / queries | HF conversion max diff |",
             "|---|---:|---:|---:|---|---:|"]
    for config, r in results["configs"].items():
        metrics = r.get("prefix_cache_metrics") or {}
        hits = (f"{metrics.get('vllm:prefix_cache_hits')} / {metrics.get('vllm:prefix_cache_queries')}"
                if isinstance(metrics, dict) else metrics)
        hf = r.get("hf_max_diff")
        lines.append(f"| {config} | {r.get('startup_s', '')} | {r.get('requests', '')} | {r.get('generate_s', '')} | "
                     f"{hits} | {hf if not isinstance(hf, float) else f'{hf:.2e}'} |")
        if r.get("status") != "ok":
            lines.append(f"|  | **{r.get('status')}**: {str(r.get('error', ''))[:200]} | | | | |")
    fmt = lambda v: "" if v is None else f"{v:.2e}"  # noqa: E731
    lines += ["", "| Config | Case | Seg | Tokens | Evicted tokens | vLLM vs causal | vLLM vs window, before / after eviction | Window effect | Passed |",
              "|---|---|---:|---:|---:|---:|---|---:|---|"]
    for s in summary:
        lines.append(f"| {s['config']} | {s['case']} | {s['segment']} | {s['tokens']} | {s['tokens_after_first_eviction']} | "
                     f"{fmt(s['max_vllm_vs_causal'])} | {fmt(s['max_vllm_vs_window_before_eviction'])} / "
                     f"{fmt(s['max_vllm_vs_window_after_eviction'])} | {fmt(s['max_window_effect'])} | {s['passed']} |")
    lines += ["", f"All passed: **{results['passed']}**"]
    return "\n".join(lines) + "\n"


def environment():
    out = {"python": platform.python_version(), "platform": platform.platform()}
    for name in ("torch", "vllm", "transformers"):
        try:
            out[name] = __import__(name).__version__
        except Exception as exc:  # noqa: BLE001
            out[name] = f"not importable: {type(exc).__name__}"
    return out


def main_run(args):
    import torch

    torch.set_grad_enabled(False)
    torch.set_float32_matmul_precision("highest")
    torch.set_num_threads(args.cpu_threads)
    setup_imports(args.inputs)
    import b04_llama
    from parity_study import CASES, CONFIGS

    configs = args.configs or list(CONFIGS)
    cases = args.cases or list(CASES)
    run_dir = args.output_dir
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "logs").mkdir()
    results = {"environment": environment(), "inputs": str(args.inputs), "fixtures": str(args.fixtures),
               "tolerance": TOLERANCE, "prefix_caching": not args.no_prefix_cache,
               "window_mask": args.window_mask, "configs": {}}
    rows, summary = [], []

    print("[c03] replaying C02 fixtures through the reference path", flush=True)
    prepared = build_segments(configs, args.inputs, args.fixtures, cases)

    for config in configs:
        p = prepared[config]
        r = results["configs"][config] = {"checkpoint": p["file"], "checkpoint_sha256": p["sha256"],
                                          "window": p["window"], "segments": len(p["segments"])}
        model_dir = run_dir / "models" / config
        longest = max(len(s["x"]) for s in p["segments"])
        r["llama_config"] = b04_llama.write_llama(p["policy"].history, model_dir)
        r["longest_segment_tokens"] = longest
        if not args.skip_hf:
            try:
                r["hf_max_diff"] = hf_check(model_dir, p["segments"])
            except Exception as exc:  # noqa: BLE001
                r["hf_max_diff"] = f"failed: {type(exc).__name__}: {exc}"[:300]
        print(f"[c03] {config}: converted, HF check {r.get('hf_max_diff')}", flush=True)

        data_path = run_dir / "models" / f"{config}_inputs.pt"
        torch.save({"hidden_size": p["segments"][0]["x"].shape[1],
                    "segments": [{"x": s["x"], "step": s["step"]} for s in p["segments"]]}, data_path)
        result_path = run_dir / "models" / f"{config}_vllm.pt"
        command = [sys.executable, str(Path(__file__).resolve()), "--worker",
                   "--model-dir", str(model_dir), "--data", str(data_path), "--result", str(result_path),
                   "--max-model-len", str(longest + 16),
                   "--gpu-memory-utilization", str(args.gpu_memory_utilization)]
        if args.no_prefix_cache:
            command.append("--no-prefix-cache")
        if args.window_mask:
            command += ["--window", str(p["window"])]
        log_path = run_dir / "logs" / f"vllm_{config}.log.txt"
        print(f"[c03] {config}: vLLM ({sum(len(s['x']) for s in p['segments'])} requests)", flush=True)
        code = spawn(log_path, command, args.timeout)
        log = log_path.read_text(errors="replace")
        r["backend_log"] = [line.strip()[:300] for line in log.splitlines()
                            if re.search(r"attention backend", line, re.I)][:3]
        if code != 0 or not result_path.exists():
            r.update(status="failed", exit_code=code, error=log[-2500:])
            print(f"[c03] {config}: vLLM failed ({code}); see {log_path}", flush=True)
            continue
        out = torch.load(result_path)
        r.update({k: out[k] for k in ("status", "startup_s", "generate_s", "requests", "prefix_cache_metrics",
                                      "window_mask") if k in out})
        compare(config, p, out["hidden"], rows, summary, "window" if args.window_mask else "causal")
        mine = [s for s in summary if s["config"] == config]
        print(f"[c03] {config}: max vLLM vs causal {max(s['max_vllm_vs_causal'] for s in mine):.2e}, "
              f"vs window {max(s['max_vllm_vs_window'] for s in mine):.2e}", flush=True)

    results["summary"] = summary
    results["passed"] = (bool(summary) and all(s["passed"] for s in summary)
                         and all(r.get("status") == "ok" for r in results["configs"].values()))
    write_json(run_dir / "results.json", results)
    if rows:
        with open(run_dir / "per_token.csv", "w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    (run_dir / "summary.md").write_text(markdown(results, summary))
    print((run_dir / "summary.md").read_text(), flush=True)
    raise SystemExit(0 if results["passed"] else 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--inputs", type=Path, help="Extracted c01-inputs directory")
    parser.add_argument("--fixtures", type=Path, help="C02 fixtures built from the same c01-inputs")
    parser.add_argument("--output-dir", type=Path, default=Path("tmp/c03-backbone"))
    parser.add_argument("--configs", nargs="+", help="Default: all C02 configurations")
    parser.add_argument("--cases", nargs="+", help="Default: all C02 cases")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.4)
    parser.add_argument("--timeout", type=int, default=1800, help="Seconds per vLLM subprocess")
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--no-prefix-cache", action="store_true")
    parser.add_argument("--skip-hf", action="store_true", help="Skip the Transformers conversion check")
    parser.add_argument("--window-mask", action="store_true",
                        help="Step 3: install B04's timestep-window mask and compare against B04 with its window")
    # Internal: vLLM worker.
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--model-dir", help=argparse.SUPPRESS)
    parser.add_argument("--data", help=argparse.SUPPRESS)
    parser.add_argument("--result", help=argparse.SUPPRESS)
    parser.add_argument("--max-model-len", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--window", type=int, default=0, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        try:
            worker(args)
        except Exception:  # noqa: BLE001
            traceback.print_exc()
            raise SystemExit(1)
        return
    if not (args.inputs and args.fixtures):
        parser.error("--inputs and --fixtures are required")
    args.inputs, args.fixtures = args.inputs.resolve(), args.fixtures.resolve()
    main_run(args)


if __name__ == "__main__":
    main()
