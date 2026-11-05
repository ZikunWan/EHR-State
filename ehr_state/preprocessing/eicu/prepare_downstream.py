from __future__ import annotations

import argparse
import ast
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ehr_state.models.objectives import TASK_CLASSIFICATION, TASK_MULTILABEL, TASK_TTE


SPLITS = {"train": "train", "val": "validation", "test": "test"}


def _sequence_map(index_path: Path) -> dict[str, tuple[int, int]]:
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


def _classification_spec(path: Path) -> dict:
    stem = path.stem
    if stem == "diagnosis":
        count = 17
        task_type = "multilabel"
    else:
        count = int(pd.read_csv(path, usecols=["label"])["label"].max()) + 1
        task_type = "classification"
    keys = [f"eicu_{stem}:{index}" for index in range(count)]
    return {
        "name": stem,
        "type": task_type,
        "prototype_keys": keys,
        "binary": task_type == "classification" and count == 2,
    }


def _tte_spec(path: Path) -> dict:
    bins = max(
        1,
        int(math.ceil(float(pd.read_csv(path, usecols=["horizon_days"])["horizon_days"].max()))),
    )
    return {
        "name": path.stem,
        "type": "tte",
        "prototype_keys": [f"eicu_{path.stem}:event"],
        "num_bins": bins,
    }


def _append(columns, name: str, values, dtype) -> None:
    columns[name].append(np.asarray(values, dtype=dtype))


def _payload(columns, task_specs: list[dict]) -> dict:
    task_types = {
        "classification": TASK_CLASSIFICATION,
        "multilabel": TASK_MULTILABEL,
        "tte": TASK_TTE,
    }
    return {
        "columns": {name: np.concatenate(parts) for name, parts in columns.items()},
        "task_types": [task_types[spec["type"]] for spec in task_specs],
        "task_output_counts": [
            int(spec.get("num_bins", len(spec["prototype_keys"]))) for spec in task_specs
        ],
    }


def _add_file(columns, path: Path, task_id: int, task_type: str, sequence_map) -> None:
    usecols = ["icustay_id", "obs_hours"]
    usecols += ["time_to_event", "event_observed"] if task_type == "tte" else ["label"]
    for chunk in pd.read_csv(path, usecols=usecols, chunksize=250_000):
        entries = [sequence_map.get(str(int(stay))) for stay in chunk["icustay_id"]]
        sequence_indices = np.asarray([entry[0] if entry else -1 for entry in entries])
        sample_lengths = np.asarray([entry[1] if entry else 0 for entry in entries])
        valid = sequence_indices >= 0
        labels = (
            chunk["time_to_event"].to_numpy(dtype=np.float32)
            if task_type == "tte"
            else np.zeros(len(chunk), dtype=np.float32)
            if task_type == "multilabel"
            else chunk["label"].to_numpy(dtype=np.float32)
        )
        observed = (
            chunk["event_observed"].to_numpy(dtype=np.float32)
            if task_type == "tte"
            else np.zeros(len(chunk), dtype=np.float32)
        )
        masks = (
            np.asarray(
                [sum(1 << int(value) for value in ast.literal_eval(raw)) for raw in chunk["label"]],
                dtype=np.uint32,
            )
            if task_type == "multilabel"
            else np.zeros(len(chunk), dtype=np.uint32)
        )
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
        _append(columns, "label", labels[valid], np.float32)
        _append(columns, "event_observed", observed[valid], np.float32)
        _append(columns, "multilabel_mask", masks[valid], np.uint32)


def build(root: Path) -> Path:
    class_root = root / "input/tasks/classification/eicu"
    tte_root = root / "input/tasks/time_to_event/eicu"
    task_specs = [
        _classification_spec(path) for path in sorted((class_root / "train").glob("*.csv"))
    ]
    task_specs += [_tte_spec(path) for path in sorted((tte_root / "train").glob("*.csv"))]
    task_ids = {spec["name"]: index for index, spec in enumerate(task_specs)}

    adapter_path = root / "input/cache/timeline_mimic_iv_eicu/v5_diagnoses/legacy_eicu/adapter.pt"
    if not adapter_path.exists():
        adapter_path = root / "input/cache/timeline_mimic_iv_eicu/v2/ntp_adapter_supplemented/adapter.pt"
    index_path = adapter_path.parent / "sequence_index.csv"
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
        for path in sorted((class_root / source_split).glob("*.csv")):
            task_id = task_ids[path.stem]
            _add_file(columns, path, task_id, task_specs[task_id]["type"], sequence_map)
        for path in sorted((tte_root / source_split).glob("*.csv")):
            _add_file(columns, path, task_ids[path.stem], "tte", sequence_map)
        payload[target_split] = _payload(columns, task_specs)

    output = root / "input/cache/genhpf/downstream.pt"
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, output)
    return output


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[4])
    args = parser.parse_args()
    print(build(args.root.resolve()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
