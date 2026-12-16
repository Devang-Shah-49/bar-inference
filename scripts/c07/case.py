"""Execute one C07 quality, feedback, timing or profile case."""

import argparse
import json
from pathlib import Path
import sys
import traceback
from helpers.precision import MODES, helper_dir

parser = argparse.ArgumentParser()
parser.add_argument("task", choices=["quality", "feedback", "timing", "profile"])
parser.add_argument("--inputs", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--mode", choices=MODES, default="fp32")
parser.add_argument("--history", type=int, choices=(1, 8), default=8)
parser.add_argument("--device", default="cuda:0")
parser.add_argument("--reference", type=Path)
parser.add_argument("--trace", default="trace_data01.json")
parser.add_argument("--phase", default="early")
parser.add_argument("--repeat", type=int, default=1)
parser.add_argument("--warmup", type=int, default=20)
parser.add_argument("--measured", type=int, default=100)
parser.add_argument("--backend", choices=["eager", "graph"], default="eager")
parser.add_argument("--paced", action="store_true")
args = parser.parse_args()
helpers = helper_dir()
sys.path[:0] = [str(args.inputs), str(helpers / "c04"), str(helpers / "c01")]
args.output.mkdir(parents=True, exist_ok=True)


def save(name, value):
    (args.output / name).write_text(json.dumps(value, indent=2) + "\n")


try:
    import torch
    from types import SimpleNamespace
    from helpers.precision import configure, load, context, describe

    configure()
    if args.task == "quality":
        from helpers.quality import evaluate

        evaluate(
            args.inputs,
            args.history,
            args.mode,
            args.device,
            args.output,
            args.reference,
            args.backend == "graph",
        )
        policy, fspec, aspec, meta = load(args.inputs, args.history, args.mode, args.device)
        torch.save(policy.state_dict(), args.output / "weight_state.pt")
        save("modules.json", describe(policy))
        save(
            "model.json",
            {
                "parameters": sum(p.numel() for p in policy.parameters()),
                "history": policy.history.window,
                "unit_cap": fspec.unit_cap,
                "mode": args.mode,
                "weight_state_bytes": (args.output / "weight_state.pt").stat().st_size,
            },
        )
    elif args.task == "feedback":
        from helpers.quality import feedback

        feedback(
            args.inputs, args.history, args.mode, args.device, args.output, args.backend == "graph"
        )
    else:
        from bench_bar import Benchmark
        from bar_study import RecordedClip
        from bar_native import measure_repeat, profile_case

        class PrecisionStudy(Benchmark):
            def load_models(self, config, device):
                policy, fspec, aspec, _ = load(args.inputs, args.history, args.mode, str(device))
                return policy, policy.encoder, policy.decoder, fspec, aspec

        study = PrecisionStudy(
            SimpleNamespace(
                inputs=args.inputs,
                output_dir=args.output,
                warmup=args.warmup,
                measured=args.measured,
                paced=args.paced,
                reference=args.reference,
            )
        )
        study.config = {
            "model": f"trained_h{args.history}",
            "history": args.history,
            "architecture": "temporal",
        }
        study.mode = "cuda_graph_decoder" if args.backend == "graph" else "native_eager"
        clip = RecordedClip(study, args.inputs / args.trace)
        with context(args.mode), torch.inference_mode():
            if args.task == "timing":
                measure_repeat(
                    study, clip, args.phase, torch.device(args.device), args.repeat, args.output
                )
                if json.loads((args.output / "status.json").read_text())["status"] != "completed":
                    raise ValueError(
                        "Graph decoded orders differ from the same-precision eager path."
                    )
            else:
                profile_case(
                    study, clip, args.phase, torch.device(args.device), "burst", args.output
                )
    save(
        "completion.json",
        {"status": "completed", "task": args.task, "mode": args.mode, "history": args.history},
    )
except Exception:
    (args.output / "failure.txt").write_text(traceback.format_exc())
    save(
        "completion.json",
        {"status": "failed", "task": args.task, "mode": args.mode, "history": args.history},
    )
    raise
