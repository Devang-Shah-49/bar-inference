"""Compare matched eager and optimized graph execution across every executable precision."""

import argparse
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time
import zipfile

import pandas as pd
import torch

from helpers.precision import MODES, configure, helper_dir
from helpers.metrics import collect, feedback_summary
from helpers.plots import plot_results

TRACES = ("trace_data01.json", "trace_pinewood.json")
PHASES = ("early", "middle", "late")


def save(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


class Study:
    def __init__(self, args):
        self.args = args
        self.root = Path(__file__).resolve().parent
        self.output = args.output.resolve()
        self.output.mkdir(parents=True, exist_ok=True)
        self.start = time.monotonic()
        self.stages = []
        self.last_archive = 0.0
        self.env = os.environ.copy()
        for key in ("PYTHONPATH", "PYTHONHOME"):
            self.env.pop(key, None)
        self.env.update(MPLBACKEND="Agg", PYTHONUNBUFFERED="1")

    def archive(self, force=False):
        if not force and time.monotonic() - self.last_archive < 120:
            return
        target = self.output.with_suffix(".zip")
        temporary = target.with_name(target.stem + "-partial.zip")
        with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
            for path in sorted(self.output.rglob("*")):
                if path.is_file():
                    archive.write(path, path.relative_to(self.output))
        temporary.replace(target)
        self.last_archive = time.monotonic()

    def run(self, name, command, timeout=1200):
        output = self.output / name
        marker = output / "stage.json"
        if marker.exists():
            stage = json.loads(marker.read_text())
            self.stages.append(stage)
            return stage["returncode"] == 0
        if time.monotonic() - self.start > self.args.hours * 3600:
            raise TimeoutError("Study time budget reached; completed cases are saved.")
        output.mkdir(parents=True, exist_ok=True)
        started = time.monotonic()
        with (output / "run.log").open("w") as log:
            try:
                result = subprocess.run(
                    list(map(str, command)),
                    env=self.env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    timeout=timeout,
                )
                code = result.returncode
            except subprocess.TimeoutExpired:
                code = 124
        stage = {"case": name, "returncode": code, "seconds": time.monotonic() - started}
        save(marker, stage)
        self.stages.append(stage)
        save(self.output / "stages.json", self.stages)
        self.archive()
        print(name, "PASS" if code == 0 else "FAILED", round(stage["seconds"], 1), "s", flush=True)
        if code:
            print((output / "run.log").read_text()[-1200:], flush=True)
        return code == 0

    def case(self, task, name, history, mode, *extra):
        return self.run(
            name,
            [
                sys.executable,
                self.root / "case.py",
                task,
                "--inputs",
                self.args.inputs.resolve(),
                "--output",
                self.output / name,
                "--history",
                history,
                "--mode",
                mode,
                "--device",
                self.args.device,
                *extra,
            ],
        )


def evaluate_precision(study, history, mode, reference):
    """Run one precision through validation, feedback and profiling."""
    output = study.output
    extra = [] if mode == "fp32" else ["--reference", reference]
    native = study.case("quality", f"quality/{mode}/h{history}", history, mode, *extra)
    native_loop = (
        study.case("feedback", f"feedback/{mode}/h{history}", history, mode)
        if native
        else False
    )
    if mode == "fp32" and not (native and native_loop):
        raise RuntimeError("The eager FP32 reference failed.")
    if mode == "fp32_safe":
        if not native:
            raise RuntimeError("The FP32 mask control failed.")
        errors = pd.read_csv(output / f"quality/{mode}/h{history}/head_errors.csv")
        summary = json.loads(
            (output / f"quality/{mode}/h{history}/summary.json").read_text()
        )
        if summary["order_agreement"] != 1 or errors.max_abs.max() > 1e-6:
            raise RuntimeError("The FP32 mask control changed outputs.")
        return None
    # Graph quality is compared directly with FP32, including the composed action decisions.
    graph = study.case(
        "quality",
        f"graph_quality/{mode}/h{history}",
        history,
        mode,
        "--backend",
        "graph",
        "--reference",
        reference,
    )
    graph_loop = (
        study.case(
            "feedback",
            f"graph_feedback/{mode}/h{history}",
            history,
            mode,
            "--backend",
            "graph",
        )
        if graph
        else False
    )
    if mode == "fp32":
        if not (graph and graph_loop):
            raise RuntimeError("The graph FP32 reference failed.")
        stats = json.loads(
            (output / f"graph_quality/{mode}/h{history}/summary.json").read_text()
        )
        native_actions = json.loads(
            (output / f"feedback/{mode}/h{history}/orders.json").read_text()
        )
        graph_actions = json.loads(
            (output / f"graph_feedback/{mode}/h{history}/orders.json").read_text()
        )
        if stats["order_agreement"] != 1 or native_actions != graph_actions:
            raise RuntimeError("FP32 graph changed validation or feedback actions.")
    available = {"eager": native, "graph": graph}
    for backend, enabled in available.items():
        if enabled:
            prefix = "profiles" if backend == "eager" else "graph_profiles"
            study.case(
                "profile",
                f"{prefix}/{mode}/h{history}",
                history,
                mode,
                "--backend",
                backend,
                "--phase",
                "late",
                "--measured",
                30,
            )
    return available


def evaluate_precisions(study, history):
    """Establish FP32 first, then evaluate the remaining precisions."""
    reference = study.output / f"quality/fp32/h{history}/heads.pt"
    available = {}
    for mode in MODES:
        result = evaluate_precision(study, history, mode, reference)
        if result is not None:
            available[mode] = result
    return available


def measure_history(study, history, available, paired):
    """Time matched eager/graph workloads with alternating execution order."""
    args, output = study.args, study.output
    active_modes = [mode for mode in MODES if mode != "fp32_safe"]
    # Alternate backend order per workload/repeat; each case is a fresh process.
    for repeat in range(1, args.repeats + 1):
        workloads = [(trace, phase) for trace in TRACES for phase in PHASES]
        if repeat % 2 == 0:
            workloads.reverse()
        modes = active_modes if repeat % 2 else active_modes[::-1]
        for index, (trace, phase) in enumerate(workloads):
            for mode in modes:
                key = f"h{history}_{Path(trace).stem}_{phase}_r{repeat}"
                backends = ("eager", "graph") if (repeat + index) % 2 else ("graph", "eager")
                passed = {}
                for backend in backends:
                    if not available[mode][backend]:
                        continue
                    prefix = "timing" if backend == "eager" else "graph"
                    passed[backend] = study.case(
                        "timing",
                        f"{prefix}/{mode}/{key}",
                        history,
                        mode,
                        "--backend",
                        backend,
                        "--trace",
                        trace,
                        "--phase",
                        phase,
                        "--repeat",
                        repeat,
                        "--warmup",
                        args.warmup,
                        "--measured",
                        args.measured,
                    )
                    if not passed[backend]:
                        available[mode][backend] = False
                        if mode == "fp32":
                            raise RuntimeError("A paired FP32 timing case failed.")
                if all(passed.get(backend, False) for backend in ("eager", "graph")):
                    import gzip

                    orders = []
                    for prefix in ("timing", "graph"):
                        with gzip.open(
                            output / f"{prefix}/{mode}/{key}/orders.jsonl.gz", "rt"
                        ) as source:
                            orders.append(
                                {row["frame"]: row["orders"] for row in map(json.loads, source)}
                            )
                    if orders[0].keys() != orders[1].keys():
                        raise ValueError("Paired timing frames differ.")
                    differences = [
                        frame for frame in orders[0] if orders[0][frame] != orders[1][frame]
                    ]
                    paired.append(
                        {
                            "history": history,
                            "precision": mode,
                            "trace": trace,
                            "phase": phase,
                            "repeat": repeat,
                            "compared": len(orders[0]),
                            "changed_frames": differences,
                        }
                    )
                    save(output / "paired_output_checks.json", paired)
                    if mode == "fp32" and differences:
                        raise RuntimeError("FP32 graph/eager actions differ.")


def assess_precisions(study, history, available, decisions):
    """Apply the fixed action-quality criteria before serving selection."""
    output = study.output
    active_modes = [mode for mode in MODES if mode != "fp32_safe"]
    for mode in active_modes:
        native_path = output / f"quality/{mode}/h{history}/summary.json"
        graph_path = output / f"graph_quality/{mode}/h{history}/summary.json"
        if not graph_path.exists():
            decisions[f"h{history}/{mode}"] = {
                "eligible": False,
                "eager_completed": available[mode]["eager"],
                "graph_completed": False,
            }
            continue
        quality = json.loads(graph_path.read_text())
        baseline = json.loads(
            (output / f"graph_quality/fp32/h{history}/summary.json").read_text()
        )
        loops = feedback_summary(output, history, mode, "graph_feedback")
        eligible = (
            quality["order_agreement"] >= 0.95
            and quality["mean_nll"] - baseline["mean_nll"] <= 0.2
            and quality["reject_rate"] <= baseline["reject_rate"]
            and quality["invalid_targets"] == 0
            and loops["greedy_agreement"] >= 0.95
            and loops["sampled_agreement"] >= 0.90
            and available[mode]["graph"]
        )
        decisions[f"h{history}/{mode}"] = {
            "eligible": bool(eligible),
            "eager_completed": available[mode]["eager"],
            "graph_completed": available[mode]["graph"],
        }


def measure_matrix(study):
    """Run quality and paired timing for both trained history lengths."""
    decisions, paired = {}, []
    for history in (1, 8):
        available = evaluate_precisions(study, history)
        measure_history(study, history, available, paired)
        assess_precisions(study, history, available, decisions)
        save(study.output / "screening.json", decisions)
    return decisions


def select_modes(study, decisions):
    args, output = study.args, study.output
    collect(output, args.inputs)
    timing = pd.read_csv(output / "latency_summary.csv")
    recipes = {}
    graph_choices = {}
    expected = args.measured * args.repeats * len(TRACES) * len(PHASES)
    for history in (1, 8):
        rows = timing[(timing.experiment == "graph") & (timing.history == history)]
        reference = rows[rows.precision == "fp32"].iloc[0]
        eligible = rows[
            (rows.calls == expected)
            & rows.precision.map(
                lambda mode: decisions.get(f"h{history}/{mode}", {}).get("eligible", False)
            )
        ]
        best = eligible.sort_values("mean_ms").iloc[0] if len(eligible) else reference
        selected = str(best.precision) if best.mean_ms < 0.98 * reference.mean_ms else "fp32"
        recipes[str(history)] = selected
        graph_choices[str(history)] = selected
    save(output / "graph_choices.json", graph_choices)
    return recipes


def validate_serving(study, recipes):
    args, output = study.args, study.output
    for history in (1, 8):
        selected = recipes[str(history)]
        for mode in sorted(set(["fp32", selected])):
            for repeat in range(1, args.repeats + 1):
                study.case(
                    "timing",
                    f"paced/{mode}/h{history}_r{repeat}",
                    history,
                    mode,
                    "--backend",
                    "graph",
                    "--phase",
                    "late",
                    "--measured",
                    100,
                    "--warmup",
                    20,
                    "--paced",
                    "--repeat",
                    repeat,
                )
    save(
        output / "operating_points.json",
        {
            "reference": {"1": "fp32", "8": "fp32"},
            "candidate": recipes,
            "backend": "graph",
            "minimum_mean_latency_gain": 0.02,
        },
    )
    for recipe, modes in [("reference", {"1": "fp32", "8": "fp32"}), ("candidate", recipes)]:
        if recipe == "candidate" and set(modes.values()) == {"fp32"}:
            continue
        for repeat in range(1, args.repeats + 1):
            for schedule in ("synchronized", "staggered"):
                name = f"load/{recipe}/{schedule}_r{repeat}"
                study.run(
                    name,
                    [
                        sys.executable,
                        study.root / "load.py",
                        "--inputs",
                        args.inputs,
                        "--output",
                        output / name,
                        "--precision-h1",
                        modes["1"],
                        "--precision-h8",
                        modes["8"],
                        "--mode",
                        "cuda_graph_decoder",
                        "--games",
                        1,
                        8,
                        "--rounds",
                        40,
                        "--schedule",
                        schedule,
                        "--device",
                        args.device,
                    ],
                )


def save_run_setup(study):
    """Save the settings, runtime versions and source used for the run."""
    args, output = study.args, study.output
    save(
        output / "plan.json",
        {
            "histories": [1, 8],
            "modes": MODES,
            "traces": TRACES,
            "phases": PHASES,
            "repeats": args.repeats,
            "measured": args.measured,
            "warmup": args.warmup,
            "cpu_threads": 1,
            "deadline_ms": 100,
            "cadence_ms": 500,
            "paired_backends": ["eager", "graph"],
            "minimum_order_agreement": 0.95,
            "maximum_nll_increase": 0.2,
            "minimum_mean_latency_gain": 0.02,
            "minimum_greedy_feedback_agreement": 0.95,
            "minimum_sampled_feedback_agreement": 0.90,
        },
    )
    save(
        output / "environment.json",
        {
            "python": sys.version,
            "platform": platform.platform(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "tf32": torch.backends.cuda.matmul.allow_tf32,
            "fp16_reduced_precision_reduction": torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction,
        },
    )
    for name, command in [
        ("packages.txt", [sys.executable, "-m", "pip", "freeze"]),
        ("gpu.txt", ["nvidia-smi"]),
    ]:
        with (output / name).open("w") as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
    shutil.copytree(
        study.root,
        output / "source/c07",
        dirs_exist_ok=True,
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    helpers = helper_dir()
    for sub in ("c01", "c02", "c04"):
        if not (output / "source/c07" / sub).exists():
            shutil.copytree(
                helpers / sub,
                output / "source/c07" / sub,
                dirs_exist_ok=True,
                ignore=shutil.ignore_patterns("__pycache__"),
            )
    shutil.copytree(args.inputs / "bar_policy", output / "source/bar_policy", dirs_exist_ok=True)


def finalize_selection(study, recipes):
    """Accept the operating point after its paced load checks."""
    output = study.output
    operating = json.loads((output / "operating_points.json").read_text())
    load_table = pd.read_csv(output / "load_summary.csv")
    load_passed = all(
        stage["returncode"] == 0 for stage in study.stages if stage["case"].startswith("load/")
    )
    reference_load = load_table[load_table.recipe == "reference"].set_index(
        ["schedule", "games"]
    )
    candidate_load = load_table[load_table.recipe == "candidate"].set_index(
        ["schedule", "games"]
    )
    if len(candidate_load):
        load_passed = load_passed and all(
            row.deadline_misses <= reference_load.loc[key].deadline_misses
            and row.reference_order_agreement >= 0.95
            for key, row in candidate_load.iterrows()
        )
    operating["recommended"] = recipes if load_passed else {"1": "fp32", "8": "fp32"}
    operating["load_check_passed"] = bool(load_passed)
    save(output / "operating_points.json", operating)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--measured", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--hours", type=float, default=9)
    args = parser.parse_args()
    configure()
    study = Study(args)
    output = study.output
    save_run_setup(study)
    status = "completed"
    decisions = {}
    try:
        decisions = measure_matrix(study)
        recipes = select_modes(study, decisions)
        validate_serving(study, recipes)
        collect(output, args.inputs)
        finalize_selection(study, recipes)
        plot_results(output)
    except Exception:
        import traceback

        (output / "failure.txt").write_text(traceback.format_exc())
        status = "incomplete"
        print(traceback.format_exc(), flush=True)
    finally:
        try:
            collect(output, args.inputs)
            plot_results(output)
        except Exception:
            import traceback

            (output / "summary_failure.txt").write_text(traceback.format_exc())
            status = "incomplete"
        save(
            output / "completion.json",
            {
                "status": status,
                "stages": len(study.stages),
                "failed_stages": sum(s["returncode"] != 0 for s in study.stages),
                "seconds": time.monotonic() - study.start,
                "paired_action_changes": (
                    sum(
                        len(row["changed_frames"])
                        for row in json.loads((output / "paired_output_checks.json").read_text())
                    )
                    if (output / "paired_output_checks.json").exists()
                    else 0
                ),
            },
        )
        study.archive(force=True)
        print("Saved:", output.with_suffix(".zip"), flush=True)
    return 0 if status == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
