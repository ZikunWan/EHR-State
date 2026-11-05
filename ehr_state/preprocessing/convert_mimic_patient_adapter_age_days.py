"""Retag a MIMIC patient adapter and task cache for anchor-age day input."""

from __future__ import annotations

import argparse
import json
import os
import shutil

import torch

from ehr_state.utils import file_signature, write_text


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-adapter", required=True)
    parser.add_argument("--output-adapter", required=True)
    parser.add_argument("--source-tasks", required=True)
    parser.add_argument("--output-tasks", required=True)
    args = parser.parse_args()
    source, output = os.path.realpath(args.source_adapter), os.path.realpath(args.output_adapter)
    if (os.path.dirname(source) or ".") != (os.path.dirname(output) or ".") or source == output:
        raise ValueError("Age-days adapter must be a new sibling of source adapter")
    if os.path.exists(os.path.join(output, "complete.json")) or os.path.exists(args.output_tasks):
        raise FileExistsError("Age-days output already exists")
    os.makedirs(output, exist_ok=True)
    shutil.copyfile(os.path.join(source, "sequence_index.csv"), os.path.join(output, "sequence_index.csv"))
    adapter = torch.load(os.path.join(source, "adapter.pt"), map_location="cpu", weights_only=False)
    if adapter["metadata"].get("time_unit") != "hours":
        raise ValueError("Expected an hours adapter")
    adapter["metadata"] = dict(adapter["metadata"], time_unit="days", time_origin="mimic_anchor_age")
    torch.save(adapter, os.path.join(output, "adapter.pt"))
    task_cache = torch.load(args.source_tasks, map_location="cpu", weights_only=False)
    if task_cache["metadata"].get("time_unit") != "hours":
        raise ValueError("Expected hours task cache")
    task_cache["metadata"] = dict(task_cache["metadata"], time_unit="days", time_origin="mimic_anchor_age")
    os.makedirs((os.path.dirname(args.output_tasks) or "."), exist_ok=True)
    torch.save(task_cache, args.output_tasks)
    write_text(os.path.join(output, "complete.json"), json.dumps({
        "format": "ehr_state.sharded_ntp.v1",
        "time_unit": "days",
        "time_origin": "mimic_anchor_age",
        "source": str(source),
        "signature": {name: file_signature(os.path.join(output, name)) for name in ("adapter.pt", "sequence_index.csv")},
        "tasks_signature": file_signature(args.output_tasks),
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
