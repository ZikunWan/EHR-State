from __future__ import annotations

import argparse
import ast
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from tqdm import tqdm

from ehr_state.datasets.sharded_timeline import ShardedTimelineSequences
from ehr_state.training.value_ranking import ContinuousRankingDataset


CCS_LABELS = [
    "infectious and parasitic diseases",
    "neoplasms",
    "endocrine nutritional and metabolic diseases",
    "diseases of blood and blood-forming organs",
    "mental illness",
    "diseases of the nervous system",
    "diseases of the circulatory system",
    "diseases of the respiratory system",
    "diseases of the digestive system",
    "diseases of the genitourinary system",
    "complications of pregnancy childbirth and puerperium",
    "diseases of the skin and subcutaneous tissue",
    "diseases of the musculoskeletal system and connective tissue",
    "congenital anomalies",
    "injury and poisoning",
    "symptoms signs and ill-defined conditions",
    "residual diagnosis category",
]


def _humanize(name: str) -> str:
    return name.replace("_", " ").replace("Tranfer", "Transfer")


def _sequence_maps(index_path: Path, mimic_index_path: Path):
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
    mimic = {
        row.subject_id: (index, int(row.row_count))
        for index, row in mimic_frame.iterrows()
    }
    return mimic, eicu


def _classification_specs(mimic_files: list[Path], eicu_files: list[Path]):
    specs, texts, definitions = [], {}, []
    for path in sorted(mimic_files):
        name = path.stem
        keys = [f"{name}:0", f"{name}:1"]
        text = _humanize(name)
        texts.update({keys[0]: f"No {text}", keys[1]: f"Yes {text}"})
        definitions.append((path, "mimic", len(specs), "classification", 2))
        specs.append({"name": name, "type": "classification", "prototype_keys": keys})
    for path in sorted(eicu_files):
        name = f"eicu_{path.stem}"
        if path.stem == "diagnosis":
            count, task_type = len(CCS_LABELS), "multilabel"
            labels = CCS_LABELS
        else:
            values = pd.read_csv(path, usecols=["label"])["label"]
            count, task_type = int(values.max()) + 1, "classification"
            labels = [f"class {index}" for index in range(count)]
            if path.stem in {"mortality", "long_term_mortality", "readmission"}:
                labels = [f"No {_humanize(path.stem)}", f"Yes {_humanize(path.stem)}"]
        keys = [f"{name}:{index}" for index in range(count)]
        texts.update({key: f"{_humanize(name)}: {label}" for key, label in zip(keys, labels)})
        definitions.append((path, "eicu", len(specs), task_type, count))
        specs.append({"name": name, "type": task_type, "prototype_keys": keys})
    return specs, texts, definitions


def _tte_specs(files: list[tuple[Path, str]], offset: int):
    specs, texts, definitions = [], {}, []
    for path, dataset in sorted(files, key=lambda pair: (pair[1], pair[0].name)):
        prefix = "mimic" if dataset == "mimic" else "eicu"
        name = f"{prefix}_{path.stem}"
        horizon = pd.read_csv(path, usecols=["horizon_days"])["horizon_days"].max()
        bins = max(1, int(math.ceil(float(horizon))))
        key = f"{name}:event"
        specs.append(
            {"name": name, "type": "tte", "prototype_keys": [key], "num_bins": bins}
        )
        texts[key] = f"Time to {_humanize(path.stem).removeprefix('Time to ')}"
        definitions.append((path, dataset, offset + len(specs) - 1, "tte", bins))
    return specs, texts, definitions


def _append_column(columns: dict[str, list[np.ndarray]], name: str, values, dtype) -> None:
    columns[name].append(np.asarray(values, dtype=dtype))


def _cutoff_lengths(
    sequence_dir: Path,
    task_files: list[Path],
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
            cutoffs = pd.to_datetime(chunk["prediction_time"]).astype("int64").to_numpy()
            for subject, cutoff in zip(chunk["subject_id"], cutoffs, strict=True):
                entry = sequence_map.get(subject)
                if entry is None:
                    raise ValueError(f"{path}: MIMIC task patient is absent from patient cache")
                requested[entry[0]].add(int(cutoff))

    sequences = ShardedTimelineSequences(sequence_dir, split=None, cached_shards=2)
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
    sequence_dir: Path,
    mimic_sequence_dir: Path,
    tasks_dir: Path,
    output: Path,
    prototype_texts: Path,
    mimic_cutoff_lengths: dict[int, dict[int, int]] | None = None,
) -> None:
    mimic_class = sorted((tasks_dir / "classification/mimic_iv/train").glob("*.csv"))
    eicu_class = sorted((tasks_dir / "classification/eicu/train").glob("*.csv"))
    mimic_tte = sorted((tasks_dir / "time_to_event/mimic_iv/indices/train").glob("*.csv"))
    eicu_tte = sorted((tasks_dir / "time_to_event/eicu/train").glob("*.csv"))
    specs, texts, definitions = _classification_specs(mimic_class, eicu_class)
    tte_specs, tte_texts, tte_definitions = _tte_specs(
        [(path, "mimic") for path in mimic_tte] + [(path, "eicu") for path in eicu_tte],
        len(specs),
    )
    specs.extend(tte_specs)
    texts.update(tte_texts)
    definitions.extend(tte_definitions)
    mimic_map, eicu_map = _sequence_maps(
        sequence_dir / "sequence_index.csv",
        mimic_sequence_dir / "sequence_index.csv",
    )
    if mimic_cutoff_lengths is None:
        mimic_cutoff_lengths = _cutoff_lengths(
            mimic_sequence_dir, mimic_class + mimic_tte, mimic_map
        )
    columns: dict[str, list[np.ndarray]] = defaultdict(list)

    for path, dataset, task_id, task_type, _ in definitions:
        if dataset == "mimic":
            usecols = ["subject_id", "prediction_time"]
            usecols += ["label"] if task_type != "tte" else ["time_to_event", "event_observed"]
            iterator = pd.read_csv(path, usecols=usecols, dtype={"subject_id": str}, chunksize=250_000)
        else:
            usecols = ["icustay_id", "obs_hours"]
            usecols += ["label"] if task_type != "tte" else ["time_to_event", "event_observed"]
            iterator = pd.read_csv(path, usecols=usecols, chunksize=250_000)
        for chunk in iterator:
            if dataset == "mimic":
                entries = [mimic_map.get(subject) for subject in chunk["subject_id"]]
                if any(entry is None for entry in entries):
                    raise ValueError(f"{path}: MIMIC task patient is absent from patient cache")
                sequence_indices = np.asarray(
                    [entry[0] for entry in entries if entry is not None], dtype=np.int32
                )
                cutoff_ns = pd.to_datetime(chunk["prediction_time"]).astype("int64").to_numpy()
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
            labels = (
                chunk["time_to_event"].to_numpy(dtype=np.float32)
                if task_type == "tte"
                else np.zeros(len(chunk), dtype=np.float32)
                if task_type == "multilabel"
                else chunk["label"].str.lower().map({"no": 0.0, "yes": 1.0}).to_numpy()
                if dataset == "mimic"
                else chunk["label"].to_numpy(dtype=np.float32)
            )
            masks = np.zeros(len(chunk), dtype=np.uint32)
            if task_type == "multilabel":
                masks = np.asarray(
                    [sum(1 << int(value) for value in ast.literal_eval(raw)) for raw in chunk["label"]],
                    dtype=np.uint32,
                )
            observed = (
                chunk["event_observed"].to_numpy(dtype=np.float32)
                if task_type == "tte"
                else np.zeros(len(chunk), dtype=np.float32)
            )
            _append_column(columns, "sequence_index", sequence_indices[valid], np.int32)
            _append_column(columns, "sequence_source", sequence_sources[valid], np.int8)
            _append_column(columns, "sample_length", np.asarray(sample_lengths)[valid], np.int32)
            _append_column(columns, "cutoff_time_ns", cutoff_ns[valid], np.int64)
            _append_column(columns, "cutoff_hours", cutoff_hours[valid], np.float32)
            _append_column(columns, "task_id", np.full(valid.sum(), task_id), np.int16)
            _append_column(columns, "label", labels[valid], np.float32)
            _append_column(columns, "event_observed", observed[valid], np.float32)
            _append_column(columns, "multilabel_mask", masks[valid], np.uint32)

    task_types = {"classification": 0, "multilabel": 1, "tte": 2}
    payload = {
        "metadata": {"task_specs": specs, "candidate_vocab": {}},
        "train": {
            "columns": {name: np.concatenate(parts) for name, parts in columns.items()},
            "task_types": [task_types[spec["type"]] for spec in specs],
            "task_output_counts": [
                int(spec.get("num_bins", len(spec["prototype_keys"]))) for spec in specs
            ],
        },
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, output)
    prototype_texts.write_text(json.dumps(texts, indent=2, sort_keys=True) + "\n")


def _unit_registry():
    import pint

    registry = pint.UnitRegistry(autoconvert_offset_to_baseunit=True)
    registry.define("cell = []")
    return registry


def _parse_unit(registry, raw: str):
    text = str(raw).strip().replace("µ", "u").replace("°", "deg")
    replacements = {
        "#": "cell",
        "K/": "1000 cell/",
        "k/": "1000 cell/",
        "m/": "1000000 cell/",
        "10^3/": "1000 cell/",
        "10^6/": "1000000 cell/",
    }
    for source, target in replacements.items():
        if text.startswith(source):
            text = target + text[len(source) :]
            break
    return registry.parse_units(text)


def _build_value_unit(sequence_dir: Path, output: Path) -> None:
    registry = _unit_registry()
    bins = json.loads((sequence_dir.parent / "layer2/numeric_bins.json").read_text())
    adapter = torch.load(sequence_dir / "adapter.pt", map_location="cpu", weights_only=False)
    vocabulary = adapter["metadata"]["component_vocab"]
    grouped: dict[tuple[str, str], list[tuple[dict, float, float]]] = defaultdict(list)
    for row in bins:
        if row["code"] not in vocabulary or row["unit"] not in vocabulary:
            continue
        try:
            unit = _parse_unit(registry, row["unit"])
            zero = float((0 * unit).to_base_units().magnitude)
            one = float((1 * unit).to_base_units().magnitude)
            dimension = str((1 * unit).to_base_units().units)
        except Exception:
            continue
        grouped[(row["code"], dimension)].append((row, one - zero, zero))
    records, family_id, quantity_id = [], 0, 0
    for (code, _), units in sorted(grouped.items()):
        unique_units = {row["unit"] for row, _, _ in units}
        if len(unique_units) < 2:
            continue
        references = sorted(
            value
            for value in {
                round(scale * float(value) + offset, 8)
                for row, scale, offset in units
                for value in row["edges"]
                if math.isfinite(float(value)) and scale * float(value) + offset > 0
            }
            if value > 0
        )
        if len(references) < 4:
            continue
        by_unit = {row["unit"]: (scale, offset) for row, scale, offset in units}
        for reference in references[:100_000]:
            for unit, (scale, offset) in by_unit.items():
                records.append(
                    {
                        "family_id": family_id,
                        "quantity_id": quantity_id,
                        "item_id": int(vocabulary[code]),
                        "unit_id": int(vocabulary[unit]),
                        "raw_value": (reference - offset) / scale,
                        "reference_value": reference,
                    }
                )
            quantity_id += 1
        family_id += 1
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"train": records}, output)


def _build_ranking(sequence_dir: Path, output: Path) -> None:
    sequences = ShardedTimelineSequences(sequence_dir, split="train", cached_shards=8)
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
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"groups": groups, "groups_per_query": 8}, output)


def parse_args():
    parser = argparse.ArgumentParser(description="Build all non-NTP pretraining caches")
    parser.add_argument("--sequence-dir", type=Path, required=True)
    parser.add_argument("--mimic-sequence-dir", type=Path, required=True)
    parser.add_argument("--tasks-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    _build_mts(
        args.sequence_dir,
        args.mimic_sequence_dir,
        args.tasks_dir,
        args.output_dir / "mts.pt",
        args.output_dir / "prototype_texts.json",
    )
    _build_value_unit(args.sequence_dir, args.output_dir / "value_unit.pt")
    _build_ranking(args.sequence_dir, args.output_dir / "value_ranking.pt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
