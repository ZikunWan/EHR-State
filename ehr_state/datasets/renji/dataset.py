"""Read the unified Renji cache through the shared encoded dataset."""

import csv
import os
from collections.abc import Mapping

import torch

from ehr_state.config import DATA_CONFIGS, load_paths
from ehr_state.datasets.mimic_iv.dataset import EncodedTaskDataset
from ehr_state.datasets.renji.task_info import RECORD_TARGETS, TASK_PROTOCOL

SPLITS = {"train": "train", "validation": "val", "test": "test"}


def read_split_membership(folder: str) -> dict[str, str]:
    """Read the fixed patient_id CSVs, keeping the cache's validation split name."""
    membership = {}
    for split, filename in SPLITS.items():
        path = os.path.join(folder, f"{filename}.csv")
        with open(path, encoding="utf-8-sig", newline="") as handle:
            rows = csv.DictReader(handle)
            if "patient_id" not in (rows.fieldnames or ()):
                raise ValueError(f"Missing patient_id column in {path}")
            for row in rows:
                patient_id = row["patient_id"]
                if not patient_id or patient_id in membership:
                    raise ValueError(
                        f"Empty or duplicate patient_id in the fixed Renji splits: {path}"
                    )
                membership[patient_id] = split
    return membership


class RenjiDataset(EncodedTaskDataset):
    """Expose the 19 prediction tasks with their stored exclusive history boundaries."""

    @classmethod
    def from_cache(
        cls,
        cache: Mapping | str | os.PathLike[str] | None = None,
        *,
        split: str,
        paths: str = DATA_CONFIGS["renji"],
        **kwargs,
    ) -> "RenjiDataset":
        if cache is None:
            directory = load_paths(paths, "renji")["downstream"]
            cache = os.path.join(directory, "task_samples.pt")
        if isinstance(cache, (str, os.PathLike)):
            cache = torch.load(cache, map_location="cpu", weights_only=False)
        metadata = cache["metadata"]
        actual_tasks = tuple(task["name"] for task in metadata["task_specs"])
        if actual_tasks != tuple(RECORD_TARGETS) or metadata["task_protocol"] != TASK_PROTOCOL:
            raise ValueError("Expected the unified Renji 19-task cache")
        if metadata["time_unit"] != "days":
            raise ValueError("Renji history times must be measured in age days")
        return cls(cache, split=split, **kwargs)
