"""Execute one recorded BAR timing case; run_study.py coordinates cases."""

import argparse
import json
from pathlib import Path
import sys
import traceback

import torch
from bar_runtime import PRESETS

BASE_MODES = (
    "native_eager", "cache_slice", "packed_transfer", "decoder_tensor",
    "combined_eager", "fixed_eager", "padded_eager", "compile_decoder",
    "cuda_graph_decoder",
)
MODES = BASE_MODES + PRESETS
CONFIGS = {
    "trained_h8": ("temporal_h8.pt", 8),
    "trained_h1": ("temporal_h1.pt", 1),
    **{f"random_h{h}": ("random_temporal.pt", h) for h in (1, 8, 32, 128)},
}


class Benchmark:
    def __init__(self, args):
        self.source_dir = args.inputs.resolve()
        self.run_dir = args.output_dir.resolve()
        self.warmup = args.warmup
        self.measured = args.measured
        self.paced = args.paced
        self.reference = args.reference
        self.run_dir.mkdir(parents=True, exist_ok=True)
        sys.path.insert(0, str(self.source_dir))

        torch.set_num_threads(1)
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    def load_models(self, config, device):
        from bar_policy import history_model as HM

        file, history = CONFIGS[config["model"]]
        policy, fspec, aspec, _ = HM.load_checkpoint(
            self.source_dir / file, str(device)
        )
        policy.history.window = history
        return policy, policy.encoder, policy.decoder, fspec, aspec


def measure_case(args):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "c01"))
    study = Benchmark(args)
    from bar_study import RecordedClip
    from bar_native import measure_repeat, profile_case

    config = args.config
    study.config = {
        "model": config, "history": CONFIGS[config][1], "architecture": "temporal"
    }
    study.mode = args.mode
    clip = RecordedClip(study, study.source_dir / args.trace)
    device = torch.device(args.device)
    phase = args.phase

    try:
        measure_repeat(study, clip, phase, device, args.repeat, study.run_dir)
        status = json.loads((study.run_dir / "status.json").read_text())
        if status["status"] != "completed":
            raise SystemExit("Output comparison failed; inspect output_parity.json.")

        if args.profile:
            for kind in ("quiet", "burst"):
                output = study.run_dir / kind
                output.mkdir(exist_ok=True)
                profile_case(study, clip, phase, device, kind, output)
    except Exception:
        (study.run_dir / "failure.txt").write_text(traceback.format_exc())
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--config", choices=CONFIGS, default="trained_h8")
    parser.add_argument("--mode", choices=MODES + ("vllm_stream",), default="native_eager")
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cuda:0")
    parser.add_argument("--phase", choices=("early", "middle", "late"), default="early")
    parser.add_argument("--trace", default="trace_data01.json")
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--measured", type=int, default=100)
    parser.add_argument("--paced", action="store_true")
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--reference", type=Path)
    measure_case(parser.parse_args())


if __name__ == "__main__":
    main()
