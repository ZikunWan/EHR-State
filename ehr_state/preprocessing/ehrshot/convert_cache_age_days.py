"""Convert birth-origin EHRSHOT hours to age days for longitudinal checkpoints."""

from __future__ import annotations

import argparse
import json
from bisect import bisect_right
from pathlib import Path

import numpy as np
import torch

from ehr_state.datasets.sharded_timeline import file_digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source, output = args.source.resolve(), args.output.resolve()
    if source == output:
        raise ValueError("Output must differ from source")
    if (output.parent / "complete.json").exists():
        raise FileExistsError("Completed age-days cache already exists")
    payload = torch.load(source, map_location="cpu", weights_only=False)
    if payload["metadata"].get("time_unit") != "hours" or payload["metadata"].get("dataset") != "ehrshot":
        raise ValueError("Expected an EHRSHOT hours cache")
    rng = np.random.default_rng(42)
    cutoff_checks = []
    for split in ("train", "validation", "test"):
        columns = payload[split]["columns"]
        for i in rng.integers(len(columns["sequence_index"]), size=min(200, len(columns["sequence_index"]))):
            seq_index = int(columns["sequence_index"][i])
            seq = payload["sequences"][seq_index]
            start_ns = int(np.datetime64(seq["start_time"], "ns").astype(np.int64))
            cutoff_ns = int(columns["cutoff_time_ns"][i])
            cutoff_hours = (cutoff_ns - start_ns) / 3_600_000_000_000
            cutoff_checks.append((seq_index, cutoff_ns, bisect_right(seq["times"], cutoff_hours)))
    for sequence in payload["sequences"]:
        hours = np.asarray(sequence["times"], dtype=np.float64)
        if not len(hours) or hours[0] != 0 or np.any(np.diff(hours) < 0):
            raise ValueError("EHRSHOT sequence must begin at birth and be time sorted")
        sequence["_cutoff_times_hours"] = hours.tolist()
        sequence["times"] = (hours / 24.0).tolist()
    payload["metadata"] = dict(payload["metadata"], time_unit="days", time_origin="birth_event")
    for seq_index, cutoff_ns, old in cutoff_checks:
        seq = payload["sequences"][seq_index]
        start_ns = int(np.datetime64(seq["start_time"], "ns").astype(np.int64))
        cutoff_hours = (cutoff_ns - start_ns) / 3_600_000_000_000
        if old != bisect_right(seq["_cutoff_times_hours"], cutoff_hours):
            raise ValueError("EHRSHOT cutoff changed on hours-to-days conversion")
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, output)
    (output.parent / "complete.json").write_text(json.dumps({
        "format": "ehrshot_age_days.v1",
        "source": str(source),
        "source_sha256": file_digest(source),
        "cache_sha256": file_digest(output),
        "sequences": len(payload["sequences"]),
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
