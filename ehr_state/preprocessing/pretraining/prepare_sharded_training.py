"""Prepare component lookup and compact NTP indexes for completed layer-2 caches."""

from __future__ import annotations

import argparse
import csv
import fcntl
import json
import logging
from collections import defaultdict
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from tqdm import tqdm

from ehr_state.datasets.sharded_timeline import file_digest
from ehr_state.preprocessing.build_sequence_cache import OMOP_CLINICAL_TYPE_VOCAB

logger = logging.getLogger(__name__)


def _write_json(path: Path, payload: dict | list) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def _index_shard(job: tuple[str, list[dict], str, str]) -> list[dict]:
    filename, records, destination, fingerprint = job
    output = Path(destination)
    stat = Path(filename).stat()
    signature = [stat.st_size, stat.st_mtime_ns]
    if output.exists():
        payload = json.loads(output.read_text())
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


def _component_payload(layer2: Path, catalog: Path, embeddings_path: Path) -> dict:
    with (layer2 / "token_dictionary.csv").open(newline="") as handle:
        events = list(csv.DictReader(handle))
    if [int(row["id"]) for row in events] != list(range(len(events))):
        raise ValueError("Token IDs must be contiguous and start at zero")
    descriptions = {}
    contents = json.loads(catalog.read_text())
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
    bins = json.loads((layer2 / "numeric_bins.json").read_text())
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
        "layer2_dir": str(layer2.resolve()),
        "dictionary_sha256": file_digest(layer2 / "token_dictionary.csv"),
    }


def prepare(args: argparse.Namespace) -> None:
    """Build immutable, resumable adapter assets without rewriting source events."""
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / ".prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _prepare_locked(args)


def _prepare_locked(args: argparse.Namespace) -> None:
    layer2, output = args.layer2_dir.resolve(), args.output_dir.resolve()
    if args.workers < 1:
        raise ValueError("--workers must be positive")
    if not (layer2 / "complete.json").is_file():
        raise ValueError("--layer2-dir must contain a completed layer-2 cache")
    vocabulary = json.loads((layer2 / "vocab_complete.json").read_text())
    for filename, key in (
        ("token_dictionary.csv", "dictionary_sha256"),
        ("numeric_bins.json", "bins_sha256"),
    ):
        if file_digest(layer2 / filename) != vocabulary[key]:
            raise ValueError(f"Layer-2 checksum mismatch: {filename}")
    output.mkdir(parents=True, exist_ok=True)
    (output / "parts").mkdir(exist_ok=True)
    sources = [
        layer2 / "complete.json",
        layer2 / "sequence_index.csv",
        layer2 / "token_dictionary.csv",
        layer2 / "numeric_bins.json",
        layer2 / "vocab_complete.json",
        args.catalog.resolve(),
        args.text_embeddings.resolve(),
        Path(__file__),
    ]
    manifest = {
        "sources": {str(path): file_digest(path) for path in sources},
        "config": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
    }
    manifest_path = output / "manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        raise ValueError("Adapter inputs/configuration changed; use a new --output-dir")
    _write_json(manifest_path, manifest)
    fingerprint = file_digest(manifest_path)
    grouped = defaultdict(list)
    with (layer2 / "sequence_index.csv").open(newline="") as handle:
        for row in csv.DictReader(handle):
            if not (layer2 / row["file"]).resolve().is_relative_to(layer2):
                raise ValueError("Sequence shard paths must stay within layer2")
            grouped[row["file"]].append(row)
    completion = json.loads((layer2 / "complete.json").read_text())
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
        (str(layer2 / name), records, str(output / "parts" / f"{index:05}.json"), fingerprint)
        for index, (name, records) in enumerate(sorted(grouped.items()))
    ]
    logger.info("Preparing %d shards in %s", len(jobs), output)
    index_path = output / "sequence_index.csv"
    with index_path.with_suffix(".tmp").open("w", newline="") as handle:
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
    index_path.with_suffix(".tmp").replace(index_path)
    payload = _component_payload(layer2, args.catalog, args.text_embeddings)
    payload["shard_signatures"] = {
        name: json.loads(Path(job[2]).read_text())["signature"]
        for name, job in zip(sorted(grouped), jobs, strict=True)
    }
    target = output / "adapter.pt"
    torch.save(payload, target.with_suffix(".tmp"))
    target.with_suffix(".tmp").replace(target)
    _write_json(
        output / "complete.json",
        {
            "format": "ehr_state.sharded_ntp.v1",
            "fingerprint": fingerprint,
            "sha256": {
                name: file_digest(output / name) for name in ("adapter.pt", "sequence_index.csv")
            },
            "event_vocab_size": payload["metadata"]["event_vocab_size"],
            "component_vocab_size": payload["metadata"]["component_vocab_size"],
        },
    )
    logger.info("Prepared adapter complete: %s", output)


def main(argv: Sequence[str] | None = None) -> int:
    """Parse explicit input paths and prepare a sharded NTP adapter."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layer2-dir", type=Path, required=True)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--text-embeddings", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    prepare(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
