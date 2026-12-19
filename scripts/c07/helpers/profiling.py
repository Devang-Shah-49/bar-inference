"""Summarize profiler operators, kernel shapes and first-use setup costs."""

import json
import pandas as pd


def summarize_profiles(output):
    from collections import Counter
    import gzip

    counts = []
    paths = []
    for folder, backend in (("profiles", "eager"), ("graph_profiles", "graph")):
        for path in sorted((output / folder).glob("*/h*/operators.csv")):
            table = pd.read_csv(path)
            values = dict(zip(table.operator, table.calls))
            status = json.loads((path.parent / "status.json").read_text())
            settings = {
                "backend": backend,
                "precision": path.parent.parent.name,
                "history": int(path.parent.name[1:]),
                "frames": len(status["profile_frames"]),
            }
            counts.append(
                {
                    **settings,
                    **{
                        key: int(values.get(key, 0))
                        for key in (
                            "aten::item",
                            "cudaStreamSynchronize",
                            "cudaLaunchKernel",
                            "cudaGraphLaunch",
                            "aten::_to_copy",
                            "aten::mm",
                            "aten::_int_mm",
                        )
                    },
                }
            )
            if settings["history"] == 8:
                with gzip.open(path.parent / "trace.json.gz", "rt") as stream:
                    trace = json.load(stream)
                shapes = Counter(
                    (
                        event["name"],
                        str(event.get("args", {}).get("Input type")),
                        str(event.get("args", {}).get("Input Dims")),
                    )
                    for event in trace["traceEvents"]
                    if event.get("name") in ("aten::mm", "aten::_int_mm")
                )
                paths.extend(
                    {
                        **settings,
                        "operator": op,
                        "input_types": dtype,
                        "input_shapes": shape,
                        "calls": count,
                    }
                    for (op, dtype, shape), count in shapes.items()
                )
    pd.DataFrame(counts).to_csv(output / "profile_counts.csv", index=False)
    pd.DataFrame(paths).to_csv(output / "kernel_paths.csv", index=False)


def summarize_startup(output):
    startup = []
    for folder in ("timing", "graph", "paced"):
        for path in sorted((output / folder).glob("*/*/memory.json")):
            row = json.loads(path.read_text())
            common = {
                "experiment": folder,
                "precision": path.parent.parent.name,
                **{
                    key: row[key]
                    for key in ("history", "map", "phase", "repeat", "model_load_ms", "prefill_ms")
                },
            }
            startup.append(
                {
                    **common,
                    "bucket_setups": len(row.get("shape_startups", [])),
                    "bucket_setup_ms": sum(
                        item["startup_ms"] for item in row.get("shape_startups", [])
                    ),
                }
            )
    pd.DataFrame(startup).to_csv(output / "startup.csv", index=False)
    read_stages = output / "stages.json"
    if read_stages.exists():
        pd.DataFrame(json.loads(read_stages.read_text())).to_csv(output / "stages.csv", index=False)
