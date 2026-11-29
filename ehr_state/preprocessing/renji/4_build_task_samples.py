"""Build one cache for the 19 Renji predictions from their fixed patient splits."""

from __future__ import annotations

import argparse
import logging
import os
from collections import Counter
from importlib import import_module

import numpy as np
import pandas as pd
import torch

from ehr_state.config import DATA_CONFIGS, load_paths
from ehr_state.datasets.renji.dataset import SPLITS, read_split_membership
from ehr_state.datasets.renji.task_info import RECORD_TARGETS, TASK_PROTOCOL, task_specs

logger = logging.getLogger(__name__)
text = import_module("ehr_state.preprocessing.renji.2_generate_text_embeddings")
DAY_NS = 86_400_000_000_000
COLUMNS = {
    "sequence_index": "int32",
    "cutoff": "int32",
    "sample_length": "int32",
    "task_id": "int16",
    "label": "int8",
    "event_observed": "float32",
    "target_time_ns": "int64",
    "postoperative_day": "float64",
    "source_row": "int32",
    "source_row_count": "int16",
}


def daily_targets(frame: pd.DataFrame) -> tuple[list[dict], Counter]:
    """Collapse agreeing same-day labels; omit conflicts without inventing an order."""
    records, audit = [], Counter()
    dates = pd.to_datetime(frame["报告日期"], errors="coerce", format="mixed").dt.normalize()
    days = pd.to_numeric(frame["术后天数"], errors="coerce")
    in_year = dates.notna() & days.between(0, 365, inclusive="both")
    audit["raw_rows_in_year"] = int(in_year.sum())
    for task, (column, _) in enumerate(RECORD_TARGETS.values()):
        if column not in frame or column + "_label" not in frame:
            continue
        label = pd.to_numeric(frame[column + "_label"], errors="coerce")
        value = frame[column].astype("string").str.strip().str.lower()
        present = frame[column].notna() & ~value.isin(
            ["", "/", "-", "--", "nan", "none", "未查", "缺失", "待报"]
        )
        selected = in_year & present & label.isin([0, 1])
        candidates = pd.DataFrame(
            {
                "target_time_ns": dates[selected].to_numpy(dtype="datetime64[ns]").astype("int64"),
                "postoperative_day": days[selected],
                "label": label[selected],
                "source_row": np.flatnonzero(selected),
            }
        )
        grouped = candidates.groupby("target_time_ns", sort=True)
        unique = grouped[["label", "postoperative_day"]].nunique()
        consistent = unique.eq(1).all(axis=1)
        audit["conflicting_patient_day_metric"] += int((~consistent).sum())
        daily = grouped.first().loc[consistent]
        daily["source_row_count"] = grouped.size().loc[consistent]
        audit["same_day_duplicate_rows_collapsed"] += int((daily.source_row_count - 1).sum())
        records.extend(
            dict(
                task_id=task,
                target_time_ns=int(row.Index),
                label=int(row.label),
                postoperative_day=float(row.postoperative_day),
                source_row=int(row.source_row),
                source_row_count=int(row.source_row_count),
            )
            for row in daily.itertuples()
        )
    return sorted(records, key=lambda x: (x["target_time_ns"], x["task_id"])), audit


def strict_prefix(sequence: dict, target_time_ns: int) -> int:
    times = np.asarray(sequence["times"], dtype=np.float64)
    if not np.isfinite(times).all() or np.any(times < 0) or np.any(np.diff(times) < 0):
        raise ValueError("Patient ages must be finite, nonnegative, and ordered")
    birth = int(np.datetime64(sequence["start_time"], "ns").astype(np.int64))
    target_age = (target_time_ns - birth) / DAY_NS + float(sequence.get("time_origin_days", 0.0))
    cutoff = int(np.searchsorted(times, target_age, side="left"))
    if cutoff and times[cutoff - 1] >= target_age:
        raise ValueError("Target-day information enters the history")
    if cutoff < len(times) and times[cutoff] < target_age:
        raise ValueError("A historical event was dropped at the date boundary")
    return cutoff


def collect_samples(sequences: list[dict], raw: str, membership: dict[str, str]) -> dict:
    """Build columnar labels with strictly exclusive cutoffs."""
    records = {split: [] for split in SPLITS}
    audit = Counter()
    total = len(sequences)
    for sequence_index, sequence in enumerate(sequences):
        name = os.path.splitext(os.path.basename(str(sequence["subject_id"])))[0]
        split = membership[name]
        frame = pd.read_csv(os.path.join(raw, "follow_ups", name + ".csv"), low_memory=False)
        targets, counts = daily_targets(frame)
        audit.update(counts)
        prefixes = {
            date: strict_prefix(sequence, date)
            for date in {row["target_time_ns"] for row in targets}
        }
        for row in targets:
            cutoff = prefixes[row["target_time_ns"]]
            if cutoff <= 1:
                audit["labels_without_prior_clinical_history"] += 1
                continue
            records[split].append(
                {
                    "sequence_index": sequence_index,
                    "cutoff": cutoff,
                    "sample_length": cutoff,
                    "event_observed": 0.0,
                    **row,
                }
            )
        if (sequence_index + 1) % 500 == 0:
            logger.info("Read %d/%d Renji follow-ups", sequence_index + 1, total)
    logger.info(
        "Renji label counts by split %s; exclusions %s",
        {split: len(rows) for split, rows in records.items()},
        dict(audit),
    )
    return {
        split: {
            "columns": {
                key: np.asarray([row[key] for row in rows], dtype=dtype)
                for key, dtype in COLUMNS.items()
            },
            "task_types": [0] * len(RECORD_TARGETS),
            "task_output_counts": [2] * len(RECORD_TARGETS),
        }
        for split, rows in records.items()
    }


@torch.inference_mode()
def build(paths: dict[str, str], model: str, device: torch.device) -> None:
    output = paths["downstream"]
    if os.path.exists(output):
        raise FileExistsError(output)
    payload = torch.load(paths["patient_sequences"], map_location="cpu", weights_only=False)
    bank = torch.load(paths["text_embeddings"], map_location="cpu", weights_only=False)
    metadata = payload["metadata"]
    if metadata["time_unit"] != "days":
        raise ValueError("Expected Renji sequences in age days")
    if (
        metadata["component_vocab"] != bank["component_vocab"]
        or bank["type_vocab"] != metadata["type_vocab"]
    ):
        raise ValueError("Renji sequence vocabulary and text embeddings differ")
    if bank["model_name_or_path"] != model:
        raise ValueError("The event and label text embeddings must use the same text model")
    membership = read_split_membership(paths["splits"])
    splits = collect_samples(payload["sequences"], paths["raw"], membership)
    specs = task_specs()
    texts = {
        key: phrase
        for spec in specs
        for key, phrase in zip(spec["prototype_keys"], spec["label_texts"], strict=True)
    }
    vectors = text.encode_texts(list(texts.values()), model, device=device, batch_size=32)
    stat = os.stat(paths["patient_sequences"])
    payload["metadata"] = dict(
        metadata,
        task_specs=specs,
        candidate_vocab={},
        task_protocol=TASK_PROTOCOL,
        postoperative_days=[0, 365],
        label_meaning={"0": "within reference range", "1": "outside reference range"},
        tacrolimus_scope={"task": "per_test_day_binary", "postoperative_days": [0, 365]},
        semantic_task_names=list(RECORD_TARGETS),
        patient_sequence_signature=[stat.st_size, stat.st_mtime_ns],
    )
    payload.update(splits)
    os.makedirs(output)
    torch.save(
        {
            "model_name_or_path": model,
            "component_vocab": bank["component_vocab"],
            "embedding_matrix": bank["embedding_matrix"],
        },
        os.path.join(output, "component_embeddings.pt"),
    )
    torch.save(
        {"model_name_or_path": model, "embeddings": dict(zip(texts, vectors, strict=True))},
        os.path.join(output, "semantic_embeddings.pt"),
    )
    torch.save(payload, os.path.join(output, "task_samples.pt"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DATA_CONFIGS["renji"])
    parser.add_argument("--text-model", default=text.BIOLORD)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    build(load_paths(args.config, "renji"), args.text_model, torch.device(args.device))


if __name__ == "__main__":
    main()
