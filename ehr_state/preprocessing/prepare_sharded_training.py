"""Prepare component lookup and compact NTP indexes for completed layer-2 caches."""

from __future__ import annotations

import argparse
import csv
import fcntl
import json
import logging
import os
from collections import defaultdict
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pyarrow.parquet as pq
import torch
from tqdm import tqdm

from ehr_state.config import TRAIN_CONFIG, load_paths

logger = logging.getLogger(__name__)

OMOP_CLINICAL_TYPE_VOCAB = {
    "person": 1,
    "observation_period": 2,
    "visit_occurrence": 3,
    "visit_detail": 4,
    "condition_occurrence": 5,
    "drug_exposure": 6,
    "procedure_occurrence": 7,
    "device_exposure": 8,
    "measurement": 9,
    "observation": 10,
    "death": 11,
    "note": 12,
    "note_nlp": 13,
    "specimen": 14,
    "fact_relationship": 15,
}


def _read_json(path: str) -> dict | list:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def _file_signature(path: str) -> list[int]:
    stat = os.stat(path)
    return [stat.st_size, stat.st_mtime_ns]


def _write_json(path: str, payload: dict | list) -> None:
    temporary = os.path.splitext(path)[0] + ".tmp"
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    os.replace(temporary, path)


def _index_shard(job: tuple[str, list[dict], str, str]) -> list[dict]:
    filename, records, destination, fingerprint = job
    output = os.fspath(destination)
    stat = os.stat(filename)
    signature = [stat.st_size, stat.st_mtime_ns]
    if os.path.exists(output):
        payload = _read_json(output)
        if payload["signature"] != signature or payload["fingerprint"] != fingerprint:
            raise ValueError("Target-index checkpoint input mismatch")
        return payload["records"]
    identity_fields = ("sequence_id", "dataset", "subject_id", "split", "encounter_id", "stay_id")
    table = pq.read_table(filename, columns=["time_offset_minutes", *identity_fields])
    times = table["time_offset_minutes"].to_numpy()
    expected_begin = 0
    for row in records:
        begin, count = int(row["row_start"]), int(row["row_count"])
        values = times[begin : begin + count]
        if (
            len(values) != count
            or not count
            or not np.isfinite(values).all()
            or np.any(np.diff(values) < 0)
        ):
            raise ValueError("Invalid sequence range or time ordering in target-index input")
        if begin != expected_begin:
            raise ValueError("Sequence index ranges overlap or leave unindexed events")
        for field in identity_fields:
            if any(value != row[field] for value in table[field].slice(begin, count).to_pylist()):
                raise ValueError(f"Sequence index has inconsistent {field}")
        expected_begin = begin + count
        row["initial_count"] = int(np.searchsorted(values, values[0], side="right"))
    if expected_begin != len(table):
        raise ValueError("Sequence index does not cover the complete event shard")
    _write_json(output, dict(signature=signature, fingerprint=fingerprint, records=records))
    return records


def _component_payload(layer2: str, catalog: str, embeddings_path: str, dictionary: str) -> dict:
    with open(dictionary, newline="") as handle:
        events = list(csv.DictReader(handle))
    if [int(row["id"]) for row in events] != list(range(len(events))):
        raise ValueError("Token IDs must be contiguous and start at zero")
    descriptions = {}
    contents = _read_json(catalog)
    for dataset, field in (("mimic_iv", "description"), ("eicu", "raw_description")):
        for row in contents[dataset]:
            code = " ".join(row["code"].split())
            descriptions.setdefault(code, " ".join(row[field].split()))
    keys = set()
    for row in events[2:]:
        keys.add(row["code"])
        if row["unit"]:
            keys.add(row["unit"])
        if row["kind"] == "text":
            keys.add(row["value_token"])
    components = {key: index for index, key in enumerate(sorted(keys), 2)}
    payload = torch.load(embeddings_path, map_location="cpu", weights_only=False)
    vectors = payload["embeddings"]
    dimension = int(payload["text_dim"])
    matrix = torch.zeros(len(components) + 2, dimension)
    matrix[1] = vectors["Unknown clinical event"]
    missing = []
    for key, index in components.items():
        text = descriptions.get(key, key)
        if text not in vectors:
            missing.append(text)
        else:
            matrix[index] = vectors[text]
    if missing:
        raise ValueError(f"Shared embedding cache lacks {len(missing)} component texts")
    if not torch.isfinite(matrix).all():
        raise ValueError("Component embeddings contain nonfinite values")
    lookup = np.zeros((len(events), 3), dtype=np.int64)
    lookup[1] = 1
    for row in events[2:]:
        lookup[int(row["id"])] = [
            components[row["code"]],
            components.get(row["unit"], 0),
            components[row["value_token"]] if row["kind"] == "text" else 0,
        ]
    # A numeric event ignores its text vector; an absent text/unit has the zero
    # vector. These are component sentinels, not padding events.
    bins = _read_json(os.path.join(layer2, "numeric_bins.json"))
    features = sorted(
        {(components[row["code"]] << 32) + components.get(row["unit"], 0) for row in bins}
    )
    return {
        "metadata": {
            "format_version": "sharded_ntp.v1",
            "time_unit": "hours",
            "event_vocab_size": len(events),
            "component_vocab": components,
            "component_vocab_size": len(matrix),
            "numeric_feature_keys": features,
            "type_vocab": dict(OMOP_CLINICAL_TYPE_VOCAB),
        },
        "embedding_matrix": matrix,
        "event_components": lookup,
        "layer2_dir": os.path.realpath(layer2),
        "dictionary_signature": _file_signature(dictionary),
    }


def prepare(args: argparse.Namespace) -> None:
    """Build immutable, resumable adapter assets without rewriting source events."""
    os.makedirs(args.output_dir, exist_ok=True)
    with open(os.path.join(args.output_dir, ".prepare.lock"), "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _prepare_locked(args)


def _prepare_locked(args: argparse.Namespace) -> None:
    layer2, output = os.path.realpath(args.layer2_dir), os.path.realpath(args.output_dir)
    dictionary = os.path.realpath(args.token_dictionary)
    bins = os.path.join(layer2, "numeric_bins.json")
    if args.workers < 1:
        raise ValueError("--workers must be positive")
    completion = _read_json(os.path.join(layer2, "complete.json"))
    vocabulary = _read_json(os.path.join(layer2, "vocab_complete.json"))
    for filename, key in (
        (dictionary, "dictionary_signature"),
        (bins, "bins_signature"),
    ):
        current = _file_signature(filename)
        recorded = vocabulary.get(key)
        if recorded is not None and current != recorded:
            raise ValueError(f"Layer-2 file signature mismatch: {filename}")
    os.makedirs(os.path.join(output, "parts"), exist_ok=True)
    sources = [
        os.path.join(layer2, "complete.json"),
        os.path.join(layer2, "sequence_index.csv"),
        dictionary,
        bins,
        os.path.join(layer2, "vocab_complete.json"),
        os.path.realpath(args.catalog),
        os.path.realpath(args.text_embeddings),
        __file__,
    ]
    manifest = {
        "sources": {str(path): _file_signature(path) for path in sources},
        "config": {
            key: str(value) if isinstance(value, os.PathLike) else value
            for key, value in vars(args).items()
            if key != "paths"
        },
    }
    manifest_path = os.path.join(output, "manifest.json")
    if os.path.exists(manifest_path) and _read_json(manifest_path) != manifest:
        raise ValueError("Adapter inputs/configuration changed; use a new --output-dir")
    _write_json(manifest_path, manifest)
    fingerprint = _file_signature(manifest_path)
    grouped = defaultdict(list)
    with open(os.path.join(layer2, "sequence_index.csv"), newline="") as handle:
        for row in csv.DictReader(handle):
            shard = os.path.realpath(os.path.join(layer2, row["file"]))
            if os.path.commonpath((shard, layer2)) != layer2:
                raise ValueError("Sequence shard paths must stay within layer2")
            grouped[row["file"]].append(row)
    if completion["fingerprint"] != vocabulary["fingerprint"]:
        raise ValueError("Layer-2 events and vocabulary have different fingerprints")
    if sum(map(len, grouped.values())) != completion["sequences"]:
        raise ValueError("Sequence index count disagrees with layer-2 completion")
    for split in ("train", "val", "test"):
        count = sum(
            int(row["row_count"])
            for rows in grouped.values()
            for row in rows
            if row["split"] == split
        )
        if count != completion["audit"][f"events:{split}"]:
            raise ValueError(f"Sequence index event count mismatch for {split}")
    jobs = [
        (
            str(os.path.join(layer2, name)),
            records,
            str(os.path.join(output, "parts", f"{index:05}.json")),
            fingerprint,
        )
        for index, (name, records) in enumerate(sorted(grouped.items()))
    ]
    logger.info("Preparing %d shards in %s", len(jobs), output)
    index_path = os.path.join(output, "sequence_index.csv")
    with open((os.path.splitext(index_path)[0] + ".tmp"), "w", newline="") as handle:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            writer = None
            for records in tqdm(
                executor.map(_index_shard, jobs),
                total=len(jobs),
                desc="NTP target indexes",
                unit="shards",
            ):
                if writer is None:
                    writer = csv.DictWriter(handle, fieldnames=list(records[0]))
                    writer.writeheader()
                writer.writerows(records)
    os.replace((os.path.splitext(index_path)[0] + ".tmp"), index_path)
    payload = _component_payload(layer2, args.catalog, args.text_embeddings, dictionary)
    payload["shard_signatures"] = {
        name: _read_json(os.fspath(job[2]))["signature"]
        for name, job in zip(sorted(grouped), jobs, strict=True)
    }
    target = os.path.join(output, "adapter.pt")
    torch.save(payload, (os.path.splitext(target)[0] + ".tmp"))
    os.replace((os.path.splitext(target)[0] + ".tmp"), target)
    _write_json(
        os.path.join(output, "complete.json"),
        {
            "format": "ehr_state.sharded_ntp.v1",
            "fingerprint": fingerprint,
            "signature": {
                name: _file_signature(os.path.join(output, name))
                for name in ("adapter.pt", "sequence_index.csv")
            },
            "event_vocab_size": payload["metadata"]["event_vocab_size"],
            "component_vocab_size": payload["metadata"]["component_vocab_size"],
        },
    )
    logger.info("Prepared adapter complete: %s", output)


def main(argv: Sequence[str] | None = None) -> int:
    """Parse explicit input paths and prepare a sharded NTP adapter."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=TRAIN_CONFIG)
    parser.add_argument("--layer2-dir")
    parser.add_argument("--token-dictionary")
    parser.add_argument("--catalog")
    parser.add_argument("--text-embeddings")
    parser.add_argument("--output-dir")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(argv)
    if None in (args.layer2_dir, args.catalog, args.text_embeddings, args.output_dir):
        joint = load_paths(args.config, "joint_timeline")
        if args.layer2_dir is None:
            args.layer2_dir = os.path.join(os.path.dirname(joint["adapter"]), "tokens")
            args.token_dictionary = args.token_dictionary or joint["token_dictionary"]
        args.catalog = args.catalog or joint["catalog"]
        args.text_embeddings = args.text_embeddings or joint["text_embeddings"]
        args.output_dir = args.output_dir or joint["sharded_adapter"]
    args.token_dictionary = args.token_dictionary or os.path.join(
        args.layer2_dir, "token_dictionary.csv"
    )
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    prepare(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
