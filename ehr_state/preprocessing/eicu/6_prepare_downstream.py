from __future__ import annotations

import argparse
import os
from collections import defaultdict

import numpy as np
import pandas as pd
import torch

from ehr_state.datasets.eicu.task_info import TASK_INFO
from ehr_state.models.objectives import TASK_CLASSIFICATION
from ehr_state.utils import glob_paths

SPLITS = {"train": "train", "val": "validation", "test": "test"}


def _sequence_map(index_path: str) -> dict[str, tuple[int, int]]:
    frame = pd.read_csv(
        index_path,
        dtype={"dataset": str, "split": str, "stay_id": str},
        keep_default_na=False,
        low_memory=False,
    )
    return {
        str(row["stay_id"]): (index, int(row["row_count"]))
        for index, row in frame.loc[frame["dataset"].eq("eicu")].iterrows()
    }


def _classification_spec(path: str) -> dict:
    stem = os.path.splitext(os.path.basename(path))[0]
    count = int(pd.read_csv(path, usecols=["label"])["label"].max()) + 1
    keys = [f"eicu_{stem}:{index}" for index in range(count)]
    return {
        "name": stem,
        "type": "classification",
        "prototype_keys": keys,
        "binary": count == 2,
    }


def _append(columns, name: str, values, dtype) -> None:
    columns[name].append(np.asarray(values, dtype=dtype))


def _payload(columns, task_specs: list[dict]) -> dict:
    return {
        "columns": {name: np.concatenate(parts) for name, parts in columns.items()},
        "task_types": [TASK_CLASSIFICATION] * len(task_specs),
        "task_output_counts": [len(spec["prototype_keys"]) for spec in task_specs],
    }


def _add_file(columns, path: str, task_id: int, sequence_map) -> None:
    for chunk in pd.read_csv(path, usecols=["icustay_id", "obs_hours", "label"], chunksize=250_000):
        entries = [sequence_map.get(str(int(stay))) for stay in chunk["icustay_id"]]
        sequence_indices = np.asarray([entry[0] if entry else -1 for entry in entries])
        sample_lengths = np.asarray([entry[1] if entry else 0 for entry in entries])
        valid = sequence_indices >= 0
        _append(columns, "sequence_index", sequence_indices[valid], np.int32)
        _append(columns, "sample_length", sample_lengths[valid], np.int32)
        _append(columns, "cutoff_time_ns", np.full(valid.sum(), -1), np.int64)
        _append(
            columns,
            "cutoff_hours",
            chunk["obs_hours"].to_numpy(dtype=np.float32)[valid],
            np.float32,
        )
        _append(columns, "task_id", np.full(valid.sum(), task_id), np.int16)
        _append(columns, "label", chunk["label"].to_numpy(dtype=np.float32)[valid], np.float32)
        _append(columns, "event_observed", np.zeros(valid.sum()), np.float32)
        _append(columns, "multilabel_mask", np.zeros(valid.sum()), np.uint32)


def build(root: str) -> str:
    class_root = os.path.join(root, "input/tasks/classification/eicu")
    task_files = {
        split: [
            path for path in sorted(glob_paths(os.path.join(class_root, split), "*.csv")) if os.path.splitext(os.path.basename(path))[0] in TASK_INFO
        ]
        for split in SPLITS
    }
    task_specs = [_classification_spec(path) for path in task_files["train"]]
    task_ids = {spec["name"]: index for index, spec in enumerate(task_specs)}

    adapter_path = os.path.join(root, "input/cache/timeline_mimic_iv_eicu/v5_diagnoses/legacy_eicu/adapter.pt")
    if not os.path.exists(adapter_path):
        adapter_path = (
            os.path.join(root, "input/cache/timeline_mimic_iv_eicu/v2/ntp_adapter_supplemented/adapter.pt")
        )
    index_path = os.path.join((os.path.dirname(adapter_path) or "."), "sequence_index.csv")
    adapter = torch.load(adapter_path, map_location="cpu", weights_only=False)
    metadata = dict(adapter["metadata"])
    metadata.update(
        task_specs=task_specs,
        candidate_vocab={},
        benchmark="genhpf",
        global_sequence_index=True,
    )
    payload = {"metadata": metadata}
    sequence_map = _sequence_map(index_path)

    for source_split, target_split in SPLITS.items():
        columns = defaultdict(list)
        for path in task_files[source_split]:
            _add_file(columns, path, task_ids[os.path.splitext(os.path.basename(path))[0]], sequence_map)
        payload[target_split] = _payload(columns, task_specs)

    output = os.path.join(root, "input/cache/genhpf/downstream.pt")
    os.makedirs((os.path.dirname(output) or "."), exist_ok=True)
    torch.save(payload, output)
    return output


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=os.path.normpath(os.path.join(os.path.realpath(__file__), '../../../../..')))
    args = parser.parse_args()
    print(build(os.path.realpath(args.root)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
