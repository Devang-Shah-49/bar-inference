"""Run C02 checks, isolated timing cases and paced BAR comparisons."""

import argparse
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import traceback

from bench_bar import BASE_MODES, CONFIGS, MODES
from bar_runtime import PRESETS
from bar_results import collect, select_candidate


class Study:
    def __init__(self, args):
        self.args = args
        self.root = args.output_dir.resolve()
        self.scripts = Path(__file__).resolve().parent
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / "logs").mkdir(exist_ok=True)
        self.records = []
        previous = self.root / "stages.json"
        if previous.exists():
            self.records = json.loads(previous.read_text())

        settings = {key: str(value) if isinstance(value, Path) else value
                    for key, value in vars(args).items()}
        path = self.root / "settings.json"
        if path.exists() and json.loads(path.read_text()) != settings:
            raise SystemExit("Use a new output directory for different settings.")
        path.write_text(json.dumps(settings, indent=2) + "\n")

    def environment(self, label, execution="eager"):
        env = os.environ.copy()
        env.pop("PYTHONPATH", None)
        env.pop("PYTHONHOME", None)
        cache = self.root / "cache" / label
        env.update({
            "PYTHONNOUSERSITE": "1", "PYTHONUNBUFFERED": "1", "MPLBACKEND": "Agg",
            "CUDA_VISIBLE_DEVICES": "0", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
            "NVIDIA_TF32_OVERRIDE": "0", "TORCHINDUCTOR_COMPILE_THREADS": "2",
            "TORCHINDUCTOR_CACHE_DIR": str(cache / "inductor"),
            "TRITON_CACHE_DIR": str(cache / "triton"),
            "TORCH_LOGS": "recompiles,graph_breaks",
            "C03_VLLM_EXECUTION": execution, "C03_VLLM_INPROC": "1",
            "C03_VLLM_MAX_MODEL_LEN": "8192", "C03_VLLM_PREWARM_TOKENS": "1024",
        })
        return env

    def archive(self):
        target = self.root.with_suffix(".partial.zip")
        import zipfile

        with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as archive:
            for path in sorted(self.root.rglob("*")):
                if path.is_file() and "cache" not in path.relative_to(self.root).parts:
                    archive.write(path, path.relative_to(self.root))
        target.replace(self.root.with_suffix(".zip"))

    def run(self, command, name, env, timeout=1800):
        if any(row["stage"] == name and row["returncode"] == 0 for row in self.records):
            return True
        print("Running:", name, flush=True)
        started = time.monotonic()
        with (self.root / "logs" / f"{name}.log").open("w") as log:
            process = subprocess.Popen(
                list(map(str, command)), env=env, stdout=log,
                stderr=subprocess.STDOUT, start_new_session=True,
            )
            try:
                code = process.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
                code = 124
        self.records = [row for row in self.records if row["stage"] != name]
        self.records.append({"stage": name, "returncode": code,
                             "seconds": time.monotonic() - started})
        (self.root / "stages.json").write_text(json.dumps(self.records, indent=2) + "\n")
        print("Saved:" if code == 0 else "Failed:", name, flush=True)
        return code == 0

    def parity(self, python, config, label, mode, execution="eager"):
        command = [
            python, self.scripts / "check_bar.py", "--inputs", self.args.inputs.resolve(),
            "--output-dir", self.root / "parity" / f"{label}_{config}",
            "--configs", config, "--modes", mode, "--devices", self.args.device,
        ]
        passed = self.run(command, f"parity_{config}_{label}", self.environment(label, execution))
        self.archive()
        return passed

    def measure(self, python, config, label, mode, reference=None, paced=False,
                execution="eager", profile=False):
        directory = self.root / ("paced" if paced else "timing") / config / label
        for trace in ("trace_data01.json", "trace_pinewood.json"):
            for phase in self.args.phases:
                for repeat in range(1, self.args.repeats + 1):
                    case = f"{Path(trace).stem}_{phase}_r{repeat}"
                    command = [
                        python, self.scripts / "bench_bar.py",
                        "--inputs", self.args.inputs.resolve(), "--output-dir", directory / case,
                        "--config", config, "--mode", mode, "--device", self.args.device,
                        "--phase", phase, "--trace", trace, "--repeat", repeat,
                        "--warmup", self.args.warmup, "--measured", self.args.measured,
                    ]
                    if reference is not None:
                        command.extend(["--reference", reference / case])
                    if paced:
                        command.append("--paced")
                    if profile and repeat == 1 and phase == "late":
                        command.append("--profile")
                    name = f"{'paced' if paced else 'timing'}_{config}_{label}_{case}"
                    passed = self.run(command, name, self.environment(label, execution), 900)
                    self.archive()
                    if not passed:
                        return None
        return directory


def torch_study(study):
    args = study.args
    primary = args.configs[0]
    modes = args.modes or (BASE_MODES if args.study == "baseline" else (
        "native_eager", "padded_eager", "compile_decoder", "cuda_graph_decoder", *PRESETS
    ))
    measured = {}
    for mode in modes:
        if mode == "cuda_graph_decoder" and args.device == "cpu":
            continue
        if not study.parity(sys.executable, primary, mode, mode):
            if mode == "native_eager":
                return
            continue
        directory = study.measure(sys.executable, primary, mode, mode,
                                  measured.get("native_eager"), profile=args.profile)
        if directory:
            measured[mode] = directory
        elif mode == "native_eager":
            return

    eligible = PRESETS if args.study == "presets" else tuple(m for m in measured if m != "native_eager")
    candidate = select_candidate(study.root / "timing" / primary, eligible)
    (study.root / "selected_candidate.json").write_text(
        json.dumps({"mode": candidate, "selection": "steady_mean"}, indent=2) + "\n"
    )
    if candidate is None:
        return
    for config in args.configs[1:]:
        if args.study == "baseline":
            reference = None
            for mode in modes:
                if mode == "cuda_graph_decoder" and args.device == "cpu":
                    continue
                if not study.parity(sys.executable, config, mode, mode):
                    if mode == "native_eager":
                        break
                    continue
                directory = study.measure(sys.executable, config, mode, mode, reference)
                if mode == "native_eager":
                    reference = directory
                    if reference is None:
                        break
        elif study.parity(sys.executable, config, candidate, candidate):
            baseline = study.measure(sys.executable, config, "native_eager", "native_eager")
            if baseline:
                study.measure(sys.executable, config, candidate, candidate, baseline)
    if args.paced:
        for config in args.configs:
            if config not in ("trained_h8", "trained_h1"):
                continue
            baseline = study.measure(sys.executable, config, "native_eager", "native_eager", paced=True)
            if baseline:
                study.measure(sys.executable, config, candidate, candidate, baseline, paced=True)


def memory_study(study):
    config = study.args.configs[0]
    modes = ("native_eager", "cache_slice", "packed_transfer", "decoder_tensor",
             "combined_eager", "fixed_eager")
    reference = None
    for mode in modes:
        directory = study.measure(sys.executable, config, mode, mode, reference)
        if directory is None:
            return
        if mode == "native_eager":
            reference = directory


def vllm_study(study, python):
    config = study.args.configs[0]
    baseline = study.measure(python, config, "vllm_reference", "native_eager")
    if baseline is None:
        return
    for execution in ("eager", "NONE", "PIECEWISE"):
        label = "vllm_" + execution
        if study.parity(python, config, label, "vllm_stream", execution):
            study.measure(python, config, label, "vllm_stream", baseline,
                          execution=execution, profile=study.args.profile)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--study", choices=("baseline", "presets", "vllm", "memory"), default="presets")
    parser.add_argument("--configs", nargs="+", choices=CONFIGS, default=list(CONFIGS))
    parser.add_argument("--modes", nargs="+", choices=MODES)
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cuda:0")
    parser.add_argument("--phases", nargs="+", default=["early", "middle", "late"])
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--measured", type=int, default=100)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--paced", action="store_true")
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--vllm-python", type=Path)
    args = parser.parse_args()
    study = Study(args)
    shutil.copytree(study.scripts, study.root / "source/c04", dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns("__pycache__"))
    runtime = (
        "import json,platform,torch; "
        "print(json.dumps({'python':platform.python_version(), 'torch':torch.__version__, "
        "'cuda':torch.version.cuda, 'gpu':torch.cuda.get_device_name(0) "
        "if torch.cuda.is_available() else None, 'cpu':platform.processor()}))"
    )
    study.run([sys.executable, "-c", runtime], "environment", study.environment("native_eager"))
    if args.vllm_python:
        study.run([args.vllm_python.resolve(), "-c", runtime], "vllm_environment",
                  study.environment("vllm_reference"))
    try:
        if args.study == "memory":
            memory_study(study)
        elif args.study == "vllm":
            vllm_study(study, sys.executable)
        else:
            torch_study(study)
            if args.vllm_python:
                vllm_study(study, args.vllm_python.resolve())
    except Exception:
        (study.root / "failure.txt").write_text(traceback.format_exc())
        raise
    finally:
        failed = sum(row["returncode"] != 0 for row in study.records)
        (study.root / "completion.json").write_text(
            json.dumps({"stages": len(study.records), "failed": failed,
                        "errors": [path.name for path in study.root.glob("*failure.txt")]}, indent=2) + "\n"
        )
        collect(study.root)
        study.archive()
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
