"""Run the shared C02 fixtures against each C04 execution mode."""

import argparse
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

from bench_bar import CONFIGS, MODES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--devices", nargs="+", default=["cuda:0"])
    parser.add_argument("--configs", nargs="+", choices=CONFIGS, default=list(CONFIGS))
    parser.add_argument(
        "--modes", nargs="+", choices=MODES + ("vllm_stream",), default=list(MODES)
    )
    parser.add_argument("--cases", nargs="+", default=None)
    args = parser.parse_args()
    sys.path.insert(0, str(args.inputs.resolve()))
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "c02"))
    import parity_study as S
    import parity_reference as R
    import parity_fixtures as fixtures
    from parity_checks import run_parity, compare_head
    from parity_service import run_service_checks
    from bar_runtime import install

    S.CONFIGS.update(
        {
            name: (file, history, "random" if name.startswith("random") else "trained")
            for name, (file, history) in CONFIGS.items()
        }
    )
    original_cases = S.CASES.copy()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results = []

    for config in args.configs:
        S.CASES.clear()
        S.CASES.update(original_cases)
        if CONFIGS[config][1] == 128:
            S.CASES["long_eviction"] = ("trace_data01.json", [(240, 270), (240, 2)])
        if args.cases:
            selected = {name: S.CASES[name] for name in args.cases}
            S.CASES.clear()
            S.CASES.update(selected)
        reference_dir = args.output_dir / f"{config}_reference"
        fixture_dir = reference_dir / "fixtures"
        if not (fixture_dir / "manifest.json").exists():
            if reference_dir.exists():
                reference_dir.rename(
                    reference_dir.with_name(
                        reference_dir.name + f"_interrupted_{time.time_ns()}"
                    )
                )
            settings = SimpleNamespace(
                inputs=args.inputs,
                output_dir=reference_dir,
                fixtures=None,
                backend="stream",
                devices=["cpu"],
                cpu_threads=1,
                controls=False,
            )
            reference = S.Study(settings)
            S.prepare(reference)
            reference.configs = [config]
            fixtures.build_fixtures(reference)

        for mode in args.modes:
            for device in args.devices:
                if mode == "cuda_graph_decoder" and device == "cpu":
                    continue
                output = args.output_dir / f"{config}_{mode}_{device.replace(':', '_')}"
                completion = output / "completion.json"
                if completion.exists():
                    results.append(json.loads(completion.read_text()))
                    continue

                if output.exists():
                    output.rename(
                        output.with_name(output.name + f"_interrupted_{time.time_ns()}")
                    )

                numerical = []
                executions = []

                def verify(reference, got, units):
                    for field, expected, actual in zip(R.HEADS, reference, got):
                        if field in ("recipients", "target", "location"):
                            actual = actual[:, :units]
                        numerical.append(
                            {
                                "head": field,
                                **compare_head(study, expected[0], actual[0], field),
                            }
                        )

                class Backend(R.StreamBackend):
                    def __init__(self, policy, fspec, aspec, map_name):
                        super().__init__(policy, fspec, aspec, map_name)
                        self.execution = install(policy, mode, self.stream)
                        if self.execution is not None:
                            self.execution.verify = verify
                            if self.execution not in executions:
                                executions.append(self.execution)

                if mode == "vllm_stream":
                    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "c03"))
                    import vllm_backend

                    vllm_backend.register(R.BACKENDS)
                else:
                    R.BACKENDS[mode] = Backend
                settings = SimpleNamespace(
                    inputs=args.inputs,
                    output_dir=output,
                    fixtures=fixture_dir,
                    backend=mode,
                    devices=[device],
                    cpu_threads=1,
                    controls=False,
                )
                study = S.Study(settings)
                S.prepare(study)
                study.configs = [config]
                run_parity(study)
                if config == "trained_h8":
                    run_service_checks(study)
                else:
                    study.service_rows = []
                study.save_json(
                    "decoder_startup.json",
                    [execution.stats() for execution in executions],
                )
                numerical_passed = all(
                    row["mask_ok"]
                    and row["within_tol"]
                    and row["kl"] <= study.tolerances["kl_max"]
                    and (row["top1_agree"] or row["top1_tie"])
                    for row in numerical
                )
                if numerical:
                    import pandas as pd

                    pd.DataFrame(numerical).groupby("head").agg(
                        comparisons=("head", "size"),
                        max_abs=("max_abs", "max"),
                        max_kl=("kl", "max"),
                        within_tol=("within_tol", "all"),
                    ).to_csv(output / "decoder_numerics.csv")
                result = {
                    "config": config,
                    "mode": mode,
                    "device": device,
                    "passed": numerical_passed
                    and all(row["passed"] for row in study.parity_summary)
                    and all(row["passed"] for row in study.service_rows),
                    "decisions": len(study.parity_rows),
                    "decoder_head_comparisons": len(numerical),
                    "service_checks": len(study.service_rows),
                }
                study.save_json("completion.json", result)
                results.append(result)
                (args.output_dir / "completion.json").write_text(
                    json.dumps(results, indent=2) + "\n"
                )
                print(result, flush=True)
    (args.output_dir / "completion.json").write_text(
        json.dumps(results, indent=2) + "\n"
    )
    if not all(row["passed"] for row in results):
        raise SystemExit("Parity failed; inspect parity_summary.csv before timing.")


if __name__ == "__main__":
    main()
