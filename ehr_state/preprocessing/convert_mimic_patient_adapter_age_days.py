"""Retag a MIMIC patient adapter and task cache for anchor-age day input."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch

from ehr_state.datasets.sharded_timeline import file_digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-adapter", type=Path, required=True)
    parser.add_argument("--output-adapter", type=Path, required=True)
    parser.add_argument("--source-tasks", type=Path, required=True)
    parser.add_argument("--output-tasks", type=Path, required=True)
    args = parser.parse_args()
    source, output = args.source_adapter.resolve(), args.output_adapter.resolve()
    if source.parent != output.parent or source == output:
        raise ValueError("Age-days adapter must be a new sibling of source adapter")
    if (output / "complete.json").exists() or args.output_tasks.exists():
        raise FileExistsError("Age-days output already exists")
    output.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source / "sequence_index.csv", output / "sequence_index.csv")
    adapter = torch.load(source / "adapter.pt", map_location="cpu", weights_only=False)
    if adapter["metadata"].get("time_unit") != "hours":
        raise ValueError("Expected an hours adapter")
    adapter["metadata"] = dict(adapter["metadata"], time_unit="days", time_origin="mimic_anchor_age")
    torch.save(adapter, output / "adapter.pt")
    task_cache = torch.load(args.source_tasks, map_location="cpu", weights_only=False)
    if task_cache["metadata"].get("time_unit") != "hours":
        raise ValueError("Expected hours task cache")
    task_cache["metadata"] = dict(task_cache["metadata"], time_unit="days", time_origin="mimic_anchor_age")
    args.output_tasks.parent.mkdir(parents=True, exist_ok=True)
    torch.save(task_cache, args.output_tasks)
    (output / "complete.json").write_text(json.dumps({
        "format": "ehr_state.sharded_ntp.v1",
        "time_unit": "days",
        "time_origin": "mimic_anchor_age",
        "source": str(source),
        "sha256": {name: file_digest(output / name) for name in ("adapter.pt", "sequence_index.csv")},
        "tasks_sha256": file_digest(args.output_tasks),
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
