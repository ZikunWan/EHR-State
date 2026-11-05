from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from ehr_state.datasets.eicu.task_info import TASK_INFO as EICU_TASK_INFO
from ehr_state.datasets.mimic_iv.dataset import ParquetSequenceStore
from ehr_state.datasets.mimic_iv.task_info import TASK_INFO as MIMIC_TASK_INFO
from ehr_state.models.objectives import TASK_CLASSIFICATION
from ehr_state.training.pretraining.value_ranking import ContinuousRankingDataset
from ehr_state.utils import glob_paths, write_text


def _humanize(name: str) -> str:
    return name.replace("_", " ").replace("Tranfer", "Transfer")


def _sequence_maps(index_path: str, mimic_index_path: str):
    frame = pd.read_csv(
        index_path,
        dtype={"subject_id": str, "encounter_id": str, "stay_id": str, "split": str},
        keep_default_na=False,
    )
    frame = frame.loc[frame["split"].eq("train")].reset_index(drop=True)
    eicu = {
        row.stay_id: (index, int(row.row_count))
        for index, row in frame.loc[frame["dataset"].eq("eicu")].iterrows()
    }
    mimic_frame = pd.read_csv(mimic_index_path, dtype={"subject_id": str})
    mimic = {row.subject_id: (index, int(row.row_count)) for index, row in mimic_frame.iterrows()}
    return mimic, eicu


def _classification_specs(mimic_files: list[str], eicu_files: list[str]):
    specs, texts, definitions = [], {}, []
    for path in sorted(mimic_files):
        name = os.path.splitext(os.path.basename(path))[0]
        keys = [f"{name}:0", f"{name}:1"]
        text = _humanize(name)
        texts.update({keys[0]: f"No {text}", keys[1]: f"Yes {text}"})
        definitions.append((path, "mimic", len(specs)))
        specs.append({"name": name, "type": "classification", "prototype_keys": keys})
    for path in sorted(eicu_files):
        name = f"eicu_{os.path.splitext(os.path.basename(path))[0]}"
        values = pd.read_csv(path, usecols=["label"])["label"]
        count = int(values.max()) + 1
        labels = [f"class {index}" for index in range(count)]
        if os.path.splitext(os.path.basename(path))[0] in {"mortality", "long_term_mortality", "readmission"}:
            labels = [f"No {_humanize(os.path.splitext(os.path.basename(path))[0])}", f"Yes {_humanize(os.path.splitext(os.path.basename(path))[0])}"]
        keys = [f"{name}:{index}" for index in range(count)]
        texts.update(
            {key: f"{_humanize(name)}: {label}" for key, label in zip(keys, labels, strict=True)}
        )
        definitions.append((path, "eicu", len(specs)))
        specs.append({"name": name, "type": "classification", "prototype_keys": keys})
    return specs, texts, definitions


def _append_column(columns: dict[str, list[np.ndarray]], name: str, values, dtype) -> None:
    columns[name].append(np.asarray(values, dtype=dtype))


def _cutoff_lengths(
    sequence_dir: str,
    task_files: list[str],
    sequence_map: dict[str, tuple[int, int]],
) -> dict[int, dict[int, int]]:
    requested: dict[int, set[int]] = defaultdict(set)
    for path in task_files:
        for chunk in pd.read_csv(
            path,
            usecols=["subject_id", "prediction_time"],
            dtype={"subject_id": str},
            chunksize=250_000,
        ):
            cutoffs = (
                pd.to_datetime(chunk["prediction_time"])
                .to_numpy(dtype="datetime64[ns]")
                .astype(np.int64)
            )
            for subject, cutoff in zip(chunk["subject_id"], cutoffs, strict=True):
                entry = sequence_map.get(subject)
                if entry is None:
                    raise ValueError(f"{path}: MIMIC task patient is absent from patient cache")
                requested[entry[0]].add(int(cutoff))

    sequences = ParquetSequenceStore(sequence_dir, split=None, cached_shards=2)
    lengths: dict[int, dict[int, int]] = {}
    for sequence_index in tqdm(
        sorted(requested), desc="MIMIC prediction-time lengths", unit="patient"
    ):
        sequence = sequences[sequence_index]
        start_ns = int(np.datetime64(sequence["start_time"], "ns").astype(np.int64))
        cutoffs = np.asarray(sorted(requested[sequence_index]), dtype=np.int64)
        cutoff_hours = (cutoffs - start_ns) / 3_600_000_000_000
        counts = np.searchsorted(sequence["times"], cutoff_hours, side="right")
        lengths[sequence_index] = dict(zip(cutoffs.tolist(), counts.tolist(), strict=True))
    return lengths


def _build_mts(
    sequence_dir: str,
    mimic_sequence_dir: str,
    tasks_dir: str,
    output: str,
    prototype_texts: str,
    mimic_cutoff_lengths: dict[int, dict[int, int]] | None = None,
) -> None:
    mimic_class = [
        path
        for path in glob_paths(os.path.join(tasks_dir, "classification/mimic_iv/train"), "*.csv")
        if os.path.splitext(os.path.basename(path))[0] in MIMIC_TASK_INFO
    ]
    eicu_class = [
        path
        for path in glob_paths(os.path.join(tasks_dir, "classification/eicu/train"), "*.csv")
        if os.path.splitext(os.path.basename(path))[0] in EICU_TASK_INFO
    ]
    specs, texts, definitions = _classification_specs(mimic_class, eicu_class)
    mimic_map, eicu_map = _sequence_maps(
        os.path.join(sequence_dir, "sequence_index.csv"),
        os.path.join(mimic_sequence_dir, "sequence_index.csv"),
    )
    if mimic_cutoff_lengths is None:
        mimic_cutoff_lengths = _cutoff_lengths(mimic_sequence_dir, mimic_class, mimic_map)
    columns: dict[str, list[np.ndarray]] = defaultdict(list)

    for path, dataset, task_id in definitions:
        if dataset == "mimic":
            usecols = ["subject_id", "prediction_time", "label"]
            iterator = pd.read_csv(
                path, usecols=usecols, dtype={"subject_id": str}, chunksize=250_000
            )
        else:
            usecols = ["icustay_id", "obs_hours", "label"]
            iterator = pd.read_csv(path, usecols=usecols, chunksize=250_000)
        for chunk in iterator:
            if dataset == "mimic":
                entries = [mimic_map.get(subject) for subject in chunk["subject_id"]]
                if any(entry is None for entry in entries):
                    raise ValueError(f"{path}: MIMIC task patient is absent from patient cache")
                sequence_indices = np.asarray(
                    [entry[0] for entry in entries if entry is not None], dtype=np.int32
                )
                cutoff_ns = (
                    pd.to_datetime(chunk["prediction_time"])
                    .to_numpy(dtype="datetime64[ns]")
                    .astype(np.int64)
                )
                sample_lengths = [
                    mimic_cutoff_lengths[entry[0]][int(cutoff)]
                    for entry, cutoff in zip(entries, cutoff_ns, strict=True)
                    if entry is not None
                ]
                cutoff_hours = np.full(len(chunk), -1, dtype=np.float32)
                valid = np.ones(len(chunk), dtype=bool)
                sequence_sources = np.ones(len(chunk), dtype=np.int8)
            else:
                entries = [eicu_map.get(str(int(stay))) for stay in chunk["icustay_id"]]
                sequence_indices = np.asarray(
                    [entry[0] if entry else -1 for entry in entries], dtype=np.int32
                )
                cutoff_ns = np.full(len(chunk), -1, dtype=np.int64)
                cutoff_hours = chunk["obs_hours"].to_numpy(dtype=np.float32)
                valid = sequence_indices >= 0
                sample_lengths = [entry[1] if entry else 0 for entry in entries]
                sequence_sources = np.zeros(len(chunk), dtype=np.int8)
            valid &= (cutoff_ns >= 0) | (cutoff_hours >= 0)
            if not valid.any():
                continue
            labels = chunk["label"]
            if dataset == "mimic":
                labels = labels.str.lower().map({"no": 0.0, "yes": 1.0})
            _append_column(columns, "sequence_index", sequence_indices[valid], np.int32)
            _append_column(columns, "sequence_source", sequence_sources[valid], np.int8)
            _append_column(columns, "sample_length", np.asarray(sample_lengths)[valid], np.int32)
            _append_column(columns, "cutoff_time_ns", cutoff_ns[valid], np.int64)
            _append_column(columns, "cutoff_hours", cutoff_hours[valid], np.float32)
            _append_column(columns, "task_id", np.full(valid.sum(), task_id), np.int16)
            _append_column(columns, "label", labels.to_numpy()[valid], np.float32)
            _append_column(columns, "event_observed", np.zeros(valid.sum()), np.float32)
            _append_column(columns, "multilabel_mask", np.zeros(valid.sum()), np.uint32)

    payload = {
        "metadata": {
            "task_specs": specs,
            "candidate_vocab": {},
        },
        "train": {
            "columns": {name: np.concatenate(parts) for name, parts in columns.items()},
            "task_types": [TASK_CLASSIFICATION] * len(specs),
            "task_output_counts": [len(spec["prototype_keys"]) for spec in specs],
        },
    }
    os.makedirs((os.path.dirname(output) or "."), exist_ok=True)
    torch.save(payload, output)
    write_text(prototype_texts, json.dumps(texts, indent=2, sort_keys=True) + "\n")


def _unit_registry():
    import pint

    registry = pint.UnitRegistry(autoconvert_offset_to_baseunit=True)
    registry.define("cell = []")
    # Equivalents remain distinct from moles; no universal valence is assumed.
    registry.define("chemical_equivalent = [chemical_equivalent] = Eq")
    registry.define("hpf = [high_power_field] = HPF")
    return registry


def _parse_unit(registry, raw: str):
    text = str(raw).strip().replace("µ", "u").replace("μ", "u").replace("°", "deg")
    text = text.replace("mcg", "ug").replace("mm Hg", "mmHg")
    text = text.replace("MEQ", "mEq").replace("meq", "mEq").replace("MMOL", "mmol")
    text = text.replace("mm3", "mm**3")
    if text.startswith("/"):
        text = "1" + text
    replacements = {
        "#": "cell",
        "K/": "kilocell/",
        "k/": "kilocell/",
        "m/": "megacell/",
        "M/": "megacell/",
        "10^3/": "kilocell/",
        "10^6/": "megacell/",
        "10^9/": "gigacell/",
        "10^12/": "teracell/",
    }
    for source, target in replacements.items():
        if text.startswith(source):
            text = target + text[len(source) :]
            break
    return registry.parse_units(text)


def _build_value_unit(sequence_dir: str, output: str, *, loinc_root: str) -> None:
    from ehr_state.preprocessing.pretraining.value_unit_families import build_cache

    build_cache(sequence_dir, output, loinc_root)


def _build_ranking(sequence_dir: str, output: str) -> None:
    sequences = ParquetSequenceStore(sequence_dir, split="train", cached_shards=8)
    dataset = ContinuousRankingDataset(sequences, 16_384, seed=42)
    groups = []
    for query in dataset.queries:
        bins = []
        for bin_id in range(dataset.ranking_bins):
            members = []
            for sequence_index in dataset.members[query][bin_id]:
                observations = dataset.observations[query][sequence_index]
                members.append(observations[len(observations) // 2])
                members[-1] = (sequence_index, members[-1][0], members[-1][2])
            bins.append(members)
        groups.append(bins)
    os.makedirs((os.path.dirname(output) or "."), exist_ok=True)
    torch.save({"groups": groups, "groups_per_query": 8}, output)


def parse_args():
    parser = argparse.ArgumentParser(description="Build all non-NTP pretraining caches")
    parser.add_argument("--sequence-dir", required=True)
    parser.add_argument("--mimic-sequence-dir", required=True)
    parser.add_argument("--tasks-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--loinc-root", required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    _build_mts(
        args.sequence_dir,
        args.mimic_sequence_dir,
        args.tasks_dir,
        os.path.join(args.output_dir, "mts.pt"),
        os.path.join(args.output_dir, "prototype_texts.json"),
    )
    _build_value_unit(
        args.sequence_dir, os.path.join(args.output_dir, "value_unit.pt"), loinc_root=args.loinc_root
    )
    _build_ranking(args.sequence_dir, os.path.join(args.output_dir, "value_ranking.pt"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
