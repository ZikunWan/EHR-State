import ast
import json
import math
import multiprocessing as mp
import os
import random
import time
import warnings
from collections import defaultdict
from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd
from torch.utils.data import Dataset
from tqdm import tqdm

from ehr_state.config import DATA_CONFIGS, load_paths
from ehr_state.datasets.eicu.task_info import get_task_info
from ehr_state.datasets.mimic_iv.dataset import EncodedTaskDataset, ParquetSequenceStore
from ehr_state.utils.measurement_cache import get_or_build_measurement_table, stable_cache_key

warnings.filterwarnings("ignore")


_TABLE_LENGTH_WORKER_DATASET = None
_MEASUREMENT_CACHE_VERSION = 6


def _eicu_table_length_cache_key_from_sample(sample_info, patient_dir, obs_size):
    timeline_stat = os.stat(os.path.join(patient_dir, f"{sample_info['icustay_id']}.parquet"))
    return (
        f"v{_MEASUREMENT_CACHE_VERSION}|"
        f"{sample_info.get('icustay_id', '')}|"
        f"{sample_info.get('task_name', '')}|"
        f"{sample_info.get('obs_hours', '')}"
        f"|{sample_info.get('context_begin', '')}|{sample_info.get('context_end', '')}"
        f"|{obs_size}|{timeline_stat.st_mtime_ns}|{timeline_stat.st_size}"
    )


def _init_eicu_table_length_worker(processed_dir, obs_size):
    global _TABLE_LENGTH_WORKER_DATASET
    worker_dataset = EICUDataset.__new__(EICUDataset)
    worker_dataset.processed_dir = processed_dir
    worker_dataset.patient_dir = os.path.join(processed_dir, "patients")
    worker_dataset.obs_size = int(obs_size)
    _TABLE_LENGTH_WORKER_DATASET = worker_dataset


def _compute_eicu_table_length_worker(payload):
    idx, sample_info = payload
    dataset = _TABLE_LENGTH_WORKER_DATASET
    table_length = int(len(dataset.structed_EHR_input_process(sample_info)))
    cache_key = _eicu_table_length_cache_key_from_sample(
        sample_info, dataset.patient_dir, dataset.obs_size
    )
    return idx, cache_key, table_length


def read_eicu_sequence(store: ParquetSequenceStore, row: pd.Series) -> dict:
    """Read an eICU hospital sequence or a legacy single-stay history."""
    if row["dataset"] != "eicu":
        raise ValueError("Expected an eICU sequence")
    if store.segments is not None:
        return store.read_segments(row)

    sample, offsets = store.read_contiguous(row)
    if store.metadata.get("time_origin") == "per_dataset_demographic_age":
        if store.age_days_by_stay is None:
            anchors = pd.read_csv(
                os.path.join(store.directory, "age_anchors.csv"), dtype={"stay_id": str}
            )
            store.age_days_by_stay = dict(zip(anchors["stay_id"], anchors["age_days"], strict=True))
        age_days = store.age_days_by_stay[row["stay_id"]]
        sample["time_origin_days"] = age_days + offsets[0] / 1440.0
        sample["_cutoff_times_hours"] = sample["times"]
        sample["times"] = age_days + offsets / 1440.0
    return sample


def hospital_stay_positions(
    index: pd.DataFrame,
    segments: pd.DataFrame,
    *,
    split: str,
) -> dict[str, tuple[int, float, int]]:
    """Map an ICU stay to its joint sequence row, start age and event count."""
    rows = index.loc[index["split"].eq(split) & index["dataset"].eq("eicu")]
    parents = dict(zip(rows["sequence_id"], rows.index, strict=True))
    return {
        row.source_sequence_id.rsplit(":", 1)[-1]: (
            int(parents[row.sequence_id]),
            float(row.base_days),
            int(row.row_count),
        )
        for row in segments.itertuples(index=False)
        if row.source_sequence_id.startswith("eicu:stay:") and row.sequence_id in parents
    }


class EICUDataset(Dataset):
    @staticmethod
    def from_cache(
        cache: Mapping | str | os.PathLike[str] | None = None,
        *,
        split: str,
        sequences: Sequence | str | os.PathLike[str] | None = None,
        max_events: int | None = None,
        component_mapping: np.ndarray | None = None,
        paths: str = DATA_CONFIGS["eicu"],
    ) -> EncodedTaskDataset:
        """Open encoded eICU samples using the configured joint hospital history."""
        if cache is None or (sequences is None and isinstance(cache, (str, os.PathLike))):
            configured = load_paths(paths, "eicu")
            if cache is None:
                cache = os.path.join(configured["downstream"], "task_samples.pt")
            if sequences is None:
                sequences = configured["ntp_adapter"]
        return EncodedTaskDataset(
            cache,
            split=split,
            sequences=sequences,
            max_events=max_events,
            component_mapping=component_mapping,
            sequence_reader=read_eicu_sequence,
        )

    def __init__(
        self,
        root_dir=None,
        processed_dir=None,
        sample_info_path=None,
        sample_info=None,
        task_name=None,
        lazy_mode=False,
        shuffle=True,
        max_samples=None,
        obs_size=12,
        gap_size=12,
        pred_size=24,
        use_table_length_cache=False,
    ):
        self.random = random.Random(42)
        self.root_dir = root_dir
        self.processed_dir = processed_dir or load_paths(DATA_CONFIGS["eicu"], "eicu")["timeline"]
        patients = os.path.join(self.processed_dir, "patients")
        self.patient_dir = patients if os.path.isdir(patients) else self.processed_dir
        self.sample_info_path = sample_info_path
        self.lazy_mode = lazy_mode
        self.obs_size = int(obs_size)
        self.gap_size = int(gap_size)
        self.pred_size = int(pred_size)
        self.task_name = task_name
        self.task_schema = get_task_info()
        self.use_table_length_cache = use_table_length_cache
        self.local_rank = int(os.environ.get("LOCAL_RANK", "-1"))
        self.table_length_cache_dir = os.path.join(self.processed_dir, "cache", "table_length")
        self.measurement_cache_dir = os.path.join(self.processed_dir, "cache", "measurement_table")
        if self.use_table_length_cache:
            os.makedirs(self.table_length_cache_dir, exist_ok=True)
        sample_info_name = (
            os.path.basename(self.sample_info_path)
            if self.sample_info_path
            else "sample_info_memory.json"
        )
        self.table_length_cache_file = os.path.join(
            self.table_length_cache_dir, f"{sample_info_name}.table_length.json"
        )

        if sample_info is None:
            self.sample_info = self._load_sample_info(sample_info_path)
        else:
            self.sample_info = list(sample_info)

        supported_tasks = self.task_schema.keys() | {"pretraining_context"}
        if task_name not in {None, "all"}:
            if task_name not in supported_tasks:
                raise ValueError(f"Unsupported eICU task {task_name!r}")
            supported_tasks = {task_name}
        self.sample_info = [
            sample
            for sample in self.sample_info
            if sample.get("task_name", sample.get("task")) in supported_tasks
        ]

        if self.use_table_length_cache and self.sample_info:
            self._ensure_table_lengths_cached()

        if shuffle:
            self.random.shuffle(self.sample_info)

        if max_samples is not None and max_samples < len(self.sample_info):
            self.sample_info = self._balance_samples(self.sample_info, max_samples)

        self.data = []
        if not self.lazy_mode:
            for idx in tqdm(range(len(self.sample_info)), desc="Pre-processing"):
                self.data.append(self._process_item(idx))

    def _load_sample_info(self, sample_info_path):
        if str(sample_info_path).endswith(".csv"):
            df = pd.read_csv(sample_info_path)
            records = df.to_dict(orient="records")
            for record in records:
                label = record.get("label")
                if isinstance(label, str) and label.strip().startswith("["):
                    record["label"] = ast.literal_eval(label)
            return records
        with open(sample_info_path, encoding="utf-8") as f:
            return json.load(f)

    def _table_length_cache_key(self, sample_info):
        return _eicu_table_length_cache_key_from_sample(
            sample_info, self.patient_dir, self.obs_size
        )

    def _load_table_length_cache(self):
        if not os.path.exists(self.table_length_cache_file):
            return {}
        with open(self.table_length_cache_file, encoding="utf-8") as f:
            return {str(k): int(v) for k, v in json.load(f).items()}

    def _save_table_length_cache(self, cache_data):
        with open(self.table_length_cache_file, "w", encoding="utf-8") as f:
            json.dump(cache_data, f)

    def _ensure_table_lengths_cached(self):
        cache_data = self._load_table_length_cache()
        missing_indices = []

        for idx, sample_info in enumerate(self.sample_info):
            cache_key = self._table_length_cache_key(sample_info)
            if cache_key in cache_data:
                sample_info["table_length"] = int(cache_data[cache_key])
            else:
                missing_indices.append(idx)

        if not missing_indices:
            return

        if self.local_rank not in (-1, 0):
            wait_seconds = int(os.environ.get("EICU_TABLE_LENGTH_WAIT_SECONDS", "7200"))
            deadline = time.time() + max(1, wait_seconds)
            while time.time() < deadline:
                cache_data = self._load_table_length_cache()
                unresolved = 0
                for idx in missing_indices:
                    cache_key = self._table_length_cache_key(self.sample_info[idx])
                    if cache_key in cache_data:
                        self.sample_info[idx]["table_length"] = int(cache_data[cache_key])
                    else:
                        unresolved += 1
                if unresolved == 0:
                    return
                time.sleep(2)
            return

        tasks = [(idx, self.sample_info[idx]) for idx in missing_indices]
        requested_workers = int(
            os.environ.get("EICU_TABLE_LENGTH_WORKERS", str(os.cpu_count() or 1))
        )
        num_workers = max(1, min(requested_workers, len(tasks)))

        if num_workers == 1:
            _init_eicu_table_length_worker(self.processed_dir, self.obs_size)
            iterator = (_compute_eicu_table_length_worker(task) for task in tasks)
            for idx, cache_key, table_length in tqdm(
                iterator, total=len(tasks), desc="Computing eICU table_length"
            ):
                self.sample_info[idx]["table_length"] = table_length
                cache_data[cache_key] = table_length
        else:
            chunk_size = max(
                1, min(int(os.environ.get("EICU_TABLE_LENGTH_CHUNK_SIZE", "64")), len(tasks))
            )
            with mp.get_context("fork").Pool(
                processes=num_workers,
                initializer=_init_eicu_table_length_worker,
                initargs=(self.processed_dir, self.obs_size),
            ) as pool:
                for idx, cache_key, table_length in tqdm(
                    pool.imap_unordered(
                        _compute_eicu_table_length_worker, tasks, chunksize=chunk_size
                    ),
                    total=len(tasks),
                    desc=f"Computing eICU table_length ({num_workers} workers)",
                ):
                    self.sample_info[idx]["table_length"] = table_length
                    cache_data[cache_key] = table_length

        self._save_table_length_cache(cache_data)

    def _balance_samples(self, all_samples, max_samples):
        if max_samples is None or max_samples >= len(all_samples):
            return all_samples

        label_groups = defaultdict(list)
        for sample in all_samples:
            lbl = str(sample.get("label", "pretraining_context"))
            label_groups[lbl].append(sample)

        if len(label_groups) == 0:
            return all_samples

        sorted_labels = sorted(label_groups.keys(), key=lambda k: len(label_groups[k]))
        balanced_samples = []
        remaining_quota = max_samples
        remaining_classes = len(sorted_labels)

        for lbl in sorted_labels:
            group = label_groups[lbl]
            self.random.shuffle(group)
            fair_share = remaining_quota // max(remaining_classes, 1)
            take_count = min(len(group), fair_share)
            balanced_samples.extend(group[:take_count])
            remaining_quota -= take_count
            remaining_classes -= 1

        self.random.shuffle(balanced_samples)
        return balanced_samples

    def _load_patient_timeline(self, icustay_id, context_begin, context_end):
        """Read one stay within inclusive minute offsets from ICU admission."""
        if not (math.isfinite(context_begin) and math.isfinite(context_end)):
            raise ValueError("Timeline bounds must be finite minute offsets")
        if not 0 <= context_begin <= context_end:
            raise ValueError("Expected 0 <= context_begin <= context_end")
        timeline_path = os.path.join(self.patient_dir, f"{icustay_id}.parquet")
        columns = ["Time", "Item", "Code", "Value", "Unit", "Category"]
        if not os.path.isfile(timeline_path):
            raise FileNotFoundError(f"Patient Timeline not found: {timeline_path}")

        timeline = pd.read_parquet(timeline_path)
        required_columns = {"time", "item", "code", "value", "unit", "category"}
        missing_columns = sorted(required_columns - set(timeline.columns))
        if missing_columns:
            raise ValueError(f"{timeline_path} is missing Timeline columns: {missing_columns}")

        offsets = pd.to_numeric(timeline["time"], errors="coerce")
        invalid_offsets = offsets.isna() | ~offsets.map(math.isfinite)
        if invalid_offsets.any():
            raise ValueError(
                f"{timeline_path} contains {int(invalid_offsets.sum())} invalid time offsets"
            )
        timeline = timeline[offsets.between(context_begin, context_end, inclusive="both")].copy()
        timeline["time"] = pd.Timestamp("2000-01-01") + pd.to_timedelta(
            offsets.loc[timeline.index], unit="m"
        )
        timeline = timeline.rename(
            columns={
                "time": "Time",
                "item": "Item",
                "code": "Code",
                "value": "Value",
                "unit": "Unit",
                "category": "Category",
            }
        )
        for column in ("Item", "Code", "Value", "Unit", "Category"):
            timeline[column] = timeline[column].fillna("")
        return timeline[columns].sort_values("Time", kind="stable").reset_index(drop=True)

    def structed_EHR_input_process(self, sample):
        icustay_id = sample.get("icustay_id")
        if sample.get("task") == "pretraining_context":
            context_begin = float(sample["context_begin"])
            context_end = float(sample["context_end"])
        else:
            context_begin = 0.0
            context_end = float(sample.get("obs_hours", self.obs_size)) * 60
        return self._load_patient_timeline(icustay_id, context_begin, context_end)

    def _process_item(self, index):
        sample = self.sample_info[index]
        if sample.get("task") == "pretraining_context":
            measurement_df = self._cached_measurement_table(sample)
            output_sample = {
                "idx": index,
                "input": "",
                "output": "",
                "task_info": {"task": "pretraining_context"},
                "instruction": "",
                "measurement_table": measurement_df,
                "table_length": len(measurement_df),
            }
            return output_sample

        label = sample["label"]

        measurement_df = self._cached_measurement_table(sample)
        task_info = self.task_schema[str(sample["task_name"])]
        output_sample = {
            "idx": index,
            "input": "",
            "output": label if isinstance(label, str) else str(label),
            "task_info": task_info,
            "instruction": task_info["instruction"],
            "measurement_table": measurement_df,
            "table_length": len(measurement_df),
        }

        return output_sample

    def _cached_measurement_table(self, sample):
        if not self.use_table_length_cache:
            return self.structed_EHR_input_process(sample)
        cache_key = stable_cache_key(
            _MEASUREMENT_CACHE_VERSION,
            sample.get("icustay_id"),
            sample.get("task_name"),
            sample.get("obs_hours", self.obs_size),
            sample.get("context_begin"),
            sample.get("context_end"),
            os.stat(os.path.join(self.patient_dir, f"{sample['icustay_id']}.parquet")).st_mtime_ns,
        )
        return get_or_build_measurement_table(
            self.measurement_cache_dir,
            cache_key,
            lambda: self.structed_EHR_input_process(sample),
        )

    def __len__(self):
        return len(self.sample_info)

    def __getitem__(self, index):
        if self.lazy_mode:
            sample = self._process_item(index)
        else:
            sample = self.data[index]

        return sample
