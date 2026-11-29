"""Prepare the seven eICU classification tasks against the joint adapter."""

from __future__ import annotations

import argparse
import logging
import os
from collections import defaultdict

import numpy as np
import pandas as pd
import torch

from ehr_state.config import DATA_CONFIGS, load_paths
from ehr_state.datasets.eicu.dataset import hospital_stay_positions
from ehr_state.datasets.eicu.task_info import TASK_INFO

SPLITS = {"train": "train", "val": "validation", "test": "test"}
TASK_CLASSIFICATION = 0
logger = logging.getLogger(__name__)


def _classification_spec(name: str, work: str) -> dict:
    count = TASK_INFO[name].get("num_classes", 2)
    values = list(range(count))
    labels = ["no", "yes"]
    if count > 2:
        path = os.path.join(work, f"{name}_classes.tsv")
        classes = pd.read_csv(
            path, sep="\t", header=None, names=["id", "name"], keep_default_na=False
        )
        if classes["id"].tolist() != values:
            raise ValueError(f"Expected {count} consecutive class IDs in {path}")
        labels = classes["name"].tolist()
    return {
        "name": name,
        "type": "classification",
        "label_values": values,
        "label_names": labels,
        "prototype_keys": [f"eicu_{name}:{index}" for index in values],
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


def _add_file(
    columns: dict,
    path: str,
    task_id: int,
    positions: dict[str, tuple[int, float, int]],
) -> None:
    for chunk in pd.read_csv(
        path,
        usecols=["icustay_id", "obs_hours", "label"],
        dtype={"icustay_id": str},
        chunksize=250_000,
    ):
        missing = ~chunk["icustay_id"].isin(positions)
        if missing.any():
            logger.info(
                "%s: excluded %d samples without a sequence in this split",
                os.path.basename(path),
                int(missing.sum()),
            )
            chunk = chunk.loc[~missing]
        entries = np.asarray([positions[stay] for stay in chunk["icustay_id"]], dtype=np.float64)
        if not len(entries):
            continue
        hours = chunk["obs_hours"].to_numpy(dtype=np.float32)
        _append(columns, "sequence_index", entries[:, 0], np.int32)
        _append(columns, "sample_length", entries[:, 2], np.int32)
        _append(columns, "cutoff_time_ns", np.full(len(entries), -1), np.int64)
        _append(columns, "cutoff_hours", hours, np.float32)
        _append(columns, "cutoff_age", entries[:, 1] + hours / 24, np.float64)
        _append(columns, "task_id", np.full(len(entries), task_id), np.int16)
        _append(columns, "label", chunk["label"], np.float32)
        _append(columns, "event_observed", np.zeros(len(entries)), np.float32)
        _append(columns, "multilabel_mask", np.zeros(len(entries)), np.uint32)


def build(paths: dict[str, str], *, overwrite: bool = False) -> str:
    """Write the seven task samples with the stay-relative prediction cutoff."""
    output = os.path.join(paths["downstream"], "task_samples.pt")
    if os.path.exists(output) and not overwrite:
        raise FileExistsError(output)

    adapter_dir = paths["ntp_adapter"]
    index = pd.read_csv(
        os.path.join(adapter_dir, "sequence_index.csv"), dtype=str, keep_default_na=False
    )
    segments = pd.read_csv(
        os.path.join(adapter_dir, "segments.csv"), dtype=str, keep_default_na=False
    )
    adapter = torch.load(
        os.path.join(adapter_dir, "adapter.pt"), map_location="cpu", weights_only=False
    )
    if adapter["metadata"].get("time_unit") != "days":
        raise ValueError("Expected an eICU joint adapter with age in days")
    task_names = sorted(TASK_INFO)
    specs = [_classification_spec(name, paths["work"]) for name in task_names]
    payload = {
        "metadata": dict(
            adapter["metadata"],
            task_specs=specs,
            candidate_vocab={},
            benchmark="genhpf",
            global_sequence_index=True,
            sequence_cache="v5_diagnoses",
        )
    }
    for source, target in SPLITS.items():
        columns = defaultdict(list)
        positions = hospital_stay_positions(index, segments, split=source)
        for task_id, name in enumerate(task_names):
            _add_file(
                columns, os.path.join(paths["tasks"], source, name + ".csv"), task_id, positions
            )
        payload[target] = _payload(columns, specs)

    os.makedirs(paths["downstream"], exist_ok=True)
    temporary = output + ".tmp"
    torch.save(payload, temporary)
    os.replace(temporary, output)
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DATA_CONFIGS["eicu"])
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    print(build(load_paths(args.config, "eicu"), overwrite=args.overwrite))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
