"""Convert birth-origin EHRSHOT hours to age days for longitudinal checkpoints."""

from __future__ import annotations

import argparse
import json
import os
import shutil
from bisect import bisect_right
from contextlib import ExitStack

import numpy as np
import torch

from ehr_state.config import DATA_CONFIGS, load_paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DATA_CONFIGS["ehrshot"])
    parser.add_argument("--source")
    parser.add_argument("--output", help="Override the final age-days task_samples.pt path.")
    args = parser.parse_args()
    paths = load_paths(args.config, "ehrshot")
    source = os.path.realpath(args.source or os.path.join(paths["hours_cache"], "task_samples.pt"))
    output = os.path.realpath(args.output or os.path.join(paths["downstream"], "task_samples.pt"))
    if source == output:
        raise ValueError("Output must differ from source")
    source_dir, output_dir = os.path.dirname(source), os.path.dirname(output)
    marker = os.path.join(output_dir, "complete.json")
    embeddings = ("component_embeddings.pt", "semantic_embeddings.pt")
    copies = (
        [(os.path.join(source_dir, name), os.path.join(output_dir, name)) for name in embeddings]
        if source_dir != output_dir
        else []
    )
    for target in (output, marker, *(target for _, target in copies)):
        if os.path.exists(target):
            raise FileExistsError(target)
    payload = torch.load(source, map_location="cpu", weights_only=False)
    if (
        payload["metadata"].get("time_unit") != "hours"
        or payload["metadata"].get("dataset") != "ehrshot"
    ):
        raise ValueError("Expected an EHRSHOT hours cache")
    rng = np.random.default_rng(42)
    cutoff_checks = []
    for split in ("train", "validation", "test"):
        columns = payload[split]["columns"]
        for i in rng.integers(
            len(columns["sequence_index"]), size=min(200, len(columns["sequence_index"]))
        ):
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
    os.makedirs(output_dir, exist_ok=True)
    with ExitStack() as rollback:
        for src, target in copies:
            with open(src, "rb") as reader, open(target, "xb") as writer:
                rollback.callback(os.unlink, target)
                shutil.copyfileobj(reader, writer)
        with open(output, "xb") as handle:
            rollback.callback(os.unlink, output)
            torch.save(payload, handle)
        source_stat, cache_stat = os.stat(source), os.stat(output)
        with open(marker, "x", encoding="utf-8") as handle:
            rollback.callback(os.unlink, marker)
            json.dump(
                {
                    "format": "ehrshot_age_days.v1",
                    "source": os.path.relpath(source, output_dir),
                    "source_signature": [source_stat.st_size, source_stat.st_mtime_ns],
                    "cache_signature": [cache_stat.st_size, cache_stat.st_mtime_ns],
                    "sequences": len(payload["sequences"]),
                },
                handle,
                indent=2,
            )
            handle.write("\n")
        rollback.pop_all()


if __name__ == "__main__":
    main()
