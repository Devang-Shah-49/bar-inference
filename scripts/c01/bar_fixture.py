"""Read recorded BAR observations and select causal history windows."""

import bisect
import json

HISTORIES = (1, 8, 32, 128)
FRAME_STEP = 15
STAGES = ("history_ms", "preprocess_ms", "h2d_ms", "encoder_ms", "decoder_ms",
          "order_conversion_ms", "recording_ms")


class Trace:
    """Select recorded observations and strictly preceding requested commands."""

    def __init__(self, path):
        self.data = json.loads(path.read_text())
        self.states = self.data["states"]
        self.requests = self.data["requests"]
        self.request_frames = [row["frame"] for row in self.requests]
        self.endpoints = self.data["endpoints"]
        self.map_name = self.data["map_name"]
        assert self.request_frames == sorted(self.request_frames)

    def history_rows(self, frame, length):
        rows = [self.states[str(frame - j * FRAME_STEP)] for j in reversed(range(length))]
        assert all(int(row["frame"]) <= frame and row["viewTeam"] == 0 for row in rows)
        return rows

    def preceding_requests(self, first_frame, frame):
        lo = bisect.bisect_left(self.request_frames, first_frame)
        hi = bisect.bisect_left(self.request_frames, frame)
        return self.requests[lo:hi]

    def workload(self, reference, measured):
        rows = []
        for phase, frames in self.endpoints.items():
            for frame in frames[:measured]:
                encoded = reference.fspec.encode(self.states[str(frame)], map_name=self.map_name)
                rows.append({
                    "phase": phase, "frame": frame, "source_seconds": frame / 30,
                    "units_total": encoded.n_units_total, "units_retained": len(encoded.unit_ids),
                    "own_retained": int((encoded.relation == reference.features.RELATION_OWN).sum()),
                    "recorded_requests_previous_tick": len(self.preceding_requests(frame - FRAME_STEP, frame)),
                })
        return rows
