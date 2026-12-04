"""Reference endpoint for Team D: match ID and decision ID to an ordered command batch with timestamps."""

import argparse
import json
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--inputs", type=Path, required=True, help="Extracted c01-inputs directory"
    )
    parser.add_argument(
        "--config",
        choices=["trained_h8", "trained_h1", "random_h8"],
        default="trained_h8",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument(
        "--once",
        nargs=2,
        metavar=("MATCH", "DECISION"),
        help="Print one answer and exit",
    )
    args = parser.parse_args()

    import sys
    import torch

    sys.path.insert(0, str(args.inputs.resolve()))
    torch.set_num_threads(4)
    from parity_study import RecordedClip, CONFIGS, Study
    import parity_reference as R
    from parity_service import replay_decision

    study = Study.__new__(Study)
    study.source_dir = args.inputs.resolve()
    policy, fspec, aspec = study.load_models(args.config, torch.device("cpu"))
    versions = study.versions(args.config)
    clips = {
        clip.replay: clip
        for clip in (
            RecordedClip(p) for p in sorted(study.source_dir.glob("trace_*.json"))
        )
    }
    make = partial(R.ReferenceBackend, policy, fspec, aspec, None)

    def answer(match, decision, orders=1):
        if match not in clips:
            return 404, {"error": f"unknown match {match}", "matches": sorted(clips)}
        try:
            body = replay_decision(make, clips[match], int(decision), int(orders))
        except (KeyError, ValueError) as error:
            return 400, {"error": str(error)}
        body.update(
            path="reference_full_pass",
            history=CONFIGS[args.config][1],
            versions=versions,
        )
        return 200, body

    if args.once:
        print(json.dumps(answer(*args.once)[1], indent=1))
        return

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            url = urlparse(self.path)
            query = {k: v[0] for k, v in parse_qs(url.query).items()}
            if url.path == "/matches":
                code, body = 200, {m: len(c.states) for m, c in clips.items()}
            elif url.path == "/decision" and "match" in query and "decision" in query:
                code, body = answer(
                    query["match"], query["decision"], query.get("orders", 1)
                )
            else:
                code, body = 400, {
                    "error": "use /decision?match=<id>&decision=<n>[&orders=<k>] or /matches"
                }
            data = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    print(f"Serving on http://{args.host}:{args.port}", flush=True)
    ThreadingHTTPServer((args.host, args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
