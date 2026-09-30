"""Generate BioLORD embeddings for text used by MIMIC-IV patient Timelines."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import shutil
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import pandas as pd
import torch
import torch.nn.functional as functional
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer, PreTrainedModel, PreTrainedTokenizerBase

from ehr_state.datasets.mimic_iv.dataset import build_timeline_rows, read_patient_timeline
from ehr_state.datasets.mimic_iv.event_mapping import MIMICIVStringConvertor

logger = logging.getLogger(__name__)

_worker_converter: MIMICIVStringConvertor | None = None


def _clean_text(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none"}:
        return None
    return text


def _is_numeric(text: str) -> bool:
    try:
        float(text)
    except ValueError:
        return False
    return True


def _is_datetime(text: str) -> bool:
    """Identify ISO-like dates accidentally stored as values rather than event times."""
    return (
        re.fullmatch(
            r"\d{4}-\d{2}-\d{2}(?:[ T]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?)?"
            r"(?:Z|[+-]\d{2}:?\d{2})?",
            text,
        )
        is not None
    )


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(f"{path.suffix}.tmp")
    with temporary_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, sort_keys=True)
    temporary_path.replace(path)


def _read_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return payload


def _save_torch(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(f"{path.suffix}.tmp")
    torch.save(payload, temporary_path)
    temporary_path.replace(path)


def _file_signature(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Required input file not found: {path}")
    stat = path.stat()
    return {
        "path": str(path.resolve()),
        "size": stat.st_size,
        "modified_time_ns": stat.st_mtime_ns,
    }


def _hash_texts(texts: Sequence[str]) -> str:
    digest = hashlib.sha256()
    for text in texts:
        encoded = text.encode("utf-8")
        digest.update(len(encoded).to_bytes(8, byteorder="big"))
        digest.update(encoded)
    return digest.hexdigest()


def _list_patient_paths(timeline_dir: Path) -> list[Path]:
    if not timeline_dir.is_dir():
        raise FileNotFoundError(f"Patient Timeline directory not found: {timeline_dir}")
    patient_paths = sorted(timeline_dir.glob("*.parquet"))
    if not patient_paths:
        raise ValueError(f"No patient parquet files found in {timeline_dir}")
    return patient_paths


def _build_harvest_manifest(
    patient_paths: Sequence[Path],
    timeline_dir: Path,
    source_data_dir: Path,
    harvest_chunk_size: int,
) -> dict[str, Any]:
    mapping_paths = [
        source_data_dir / "hosp" / "d_labitems.csv.gz",
        source_data_dir / "hosp" / "d_icd_procedures.csv.gz",
        source_data_dir / "icu" / "d_items.csv.gz",
    ]
    return {
        "format": "ehr_state.mimic_iv_text_harvest.v1",
        "timeline_dir": str(timeline_dir.resolve()),
        "timeline_modified_time_ns": timeline_dir.stat().st_mtime_ns,
        "patient_count": len(patient_paths),
        "patient_names_sha256": _hash_texts([path.name for path in patient_paths]),
        "source_files": [_file_signature(path) for path in mapping_paths],
        "harvest_chunk_size": harvest_chunk_size,
        "text_value_rule": "nonempty, nonnumeric, and not an ISO-like date or datetime",
    }


def _prepare_manifest(
    manifest_path: Path,
    expected_manifest: dict[str, Any],
    data_dir: Path,
    overwrite: bool,
) -> None:
    if manifest_path.is_file():
        existing_manifest = _read_json(manifest_path)
        if existing_manifest == expected_manifest:
            return
        legacy_manifest = dict(existing_manifest)
        legacy_manifest.pop("catalog", None)
        if legacy_manifest == expected_manifest:
            _write_json(manifest_path, expected_manifest)
            return
        if not overwrite:
            raise ValueError(
                f"Checkpoint inputs do not match {manifest_path}. "
                "Use --overwrite to rebuild this output."
            )
        shutil.rmtree(data_dir)
    _write_json(manifest_path, expected_manifest)


def _initialize_harvest_worker(source_data_dir: str) -> None:
    global _worker_converter
    _worker_converter = MIMICIVStringConvertor(source_data_dir)


def _harvest_patient_chunk(
    part_index: int,
    patient_paths: Sequence[str],
    part_path: str,
) -> tuple[int, int, int, int, int]:
    if _worker_converter is None:
        raise RuntimeError("The MIMIC-IV string converter was not initialized")

    descriptions: set[str] = set()
    text_values: set[str] = set()
    units: set[str] = set()
    excluded_datetime_values = 0
    ignored_event_types = {"diagnosis", "diagnoses_icd", "edstays", "icustays"}

    for patient_path in patient_paths:
        for block in read_patient_timeline(patient_path):
            event_type = str(block.get("file_name", ""))
            if event_type in ignored_event_types:
                continue
            for row in build_timeline_rows(block, _worker_converter):
                description = _clean_text(row.get("Item"))
                unit = _clean_text(row.get("Unit"))
                value = _clean_text(row.get("Value"))
                if description:
                    descriptions.add(description)
                if unit:
                    units.add(unit)
                if value and not _is_numeric(value):
                    if _is_datetime(value):
                        excluded_datetime_values += 1
                    else:
                        text_values.add(value)

    payload = {
        "format": "ehr_state.mimic_iv_text_harvest_part.v1",
        "part_index": part_index,
        "patient_count": len(patient_paths),
        "descriptions": sorted(descriptions),
        "text_values": sorted(text_values),
        "units": sorted(units),
        "excluded_datetime_values": excluded_datetime_values,
    }
    _write_json(Path(part_path), payload)
    return (
        part_index,
        len(descriptions),
        len(text_values),
        len(units),
        excluded_datetime_values,
    )


def _catalog_texts(catalog_path: Path) -> tuple[set[str], set[str]]:
    frame = pd.read_csv(
        catalog_path,
        usecols=["description", "unit"],
        dtype=str,
        keep_default_na=False,
    )
    descriptions = {
        text for value in frame["description"] if (text := _clean_text(value)) is not None
    }
    units = {text for value in frame["unit"] if (text := _clean_text(value)) is not None}
    return descriptions, units


def _load_harvest_part(path: Path, expected_part_index: int) -> dict[str, Any]:
    payload = _read_json(path)
    if payload.get("format") != "ehr_state.mimic_iv_text_harvest_part.v1":
        raise ValueError(f"Unsupported harvest checkpoint format in {path}")
    if payload.get("part_index") != expected_part_index:
        raise ValueError(f"Unexpected part index in {path}")
    return payload


def harvest_texts(
    patient_paths: Sequence[Path],
    source_data_dir: Path,
    catalog_path: Path,
    work_dir: Path,
    num_workers: int,
    harvest_chunk_size: int,
) -> dict[str, Any]:
    """Collect unique descriptions, categorical values, and units from all Timelines."""
    harvest_dir = work_dir / "harvest"
    parts_dir = harvest_dir / "parts"
    parts_dir.mkdir(parents=True, exist_ok=True)
    chunks = [
        patient_paths[start : start + harvest_chunk_size]
        for start in range(0, len(patient_paths), harvest_chunk_size)
    ]
    catalog_descriptions, catalog_units = _catalog_texts(catalog_path)

    pending_parts = []
    for part_index, chunk in enumerate(chunks):
        part_path = parts_dir / f"part_{part_index:06d}.json"
        if not part_path.is_file():
            pending_parts.append((part_index, chunk, part_path))

    logger.info(
        "Harvesting Timeline text: %d patients, %d/%d pending parts",
        len(patient_paths),
        len(pending_parts),
        len(chunks),
    )
    if pending_parts:
        worker_count = min(num_workers, len(pending_parts))
        with ProcessPoolExecutor(
            max_workers=worker_count,
            initializer=_initialize_harvest_worker,
            initargs=(str(source_data_dir),),
        ) as executor:
            futures = [
                executor.submit(
                    _harvest_patient_chunk,
                    part_index,
                    [str(path) for path in chunk],
                    str(part_path),
                )
                for part_index, chunk, part_path in pending_parts
            ]
            with tqdm(
                total=len(futures), desc="Harvesting Timeline parts", unit="part"
            ) as progress:
                for future in as_completed(futures):
                    future.result()
                    progress.update()

    descriptions = set(catalog_descriptions)
    text_values: set[str] = set()
    units = set(catalog_units)
    excluded_datetime_values = 0
    processed_patients = 0

    for part_index in range(len(chunks)):
        part_path = parts_dir / f"part_{part_index:06d}.json"
        if not part_path.is_file():
            raise FileNotFoundError(f"Missing harvest checkpoint: {part_path}")
        payload = _load_harvest_part(part_path, part_index)
        descriptions.update(payload["descriptions"])
        text_values.update(payload["text_values"])
        units.update(payload["units"])
        excluded_datetime_values += int(payload["excluded_datetime_values"])
        processed_patients += int(payload["patient_count"])

    if processed_patients != len(patient_paths):
        raise ValueError(
            f"Harvest checkpoints contain {processed_patients} patients; "
            f"expected {len(patient_paths)}"
        )

    description_list = sorted(descriptions)
    text_value_list = sorted(text_values)
    unit_list = sorted(units)
    all_texts = sorted(descriptions | text_values | units)
    result = {
        "format": "ehr_state.mimic_iv_text_vocabulary.v1",
        "descriptions": description_list,
        "text_values": text_value_list,
        "units": unit_list,
        "all_texts": all_texts,
        "all_texts_sha256": _hash_texts(all_texts),
        "patient_count": processed_patients,
        "excluded_datetime_values": excluded_datetime_values,
    }
    _write_json(harvest_dir / "texts.json", result)
    logger.info(
        "Harvest complete: %d descriptions, %d text values, %d units, %d total strings",
        len(description_list),
        len(text_value_list),
        len(unit_list),
        len(all_texts),
    )
    return result


def _mean_pool(model_output: Any, attention_mask: torch.Tensor) -> torch.Tensor:
    token_embeddings = model_output.last_hidden_state
    expanded_mask = (
        attention_mask.unsqueeze(-1).expand(token_embeddings.shape).to(token_embeddings.dtype)
    )
    summed_embeddings = torch.sum(token_embeddings * expanded_mask, dim=1)
    token_counts = torch.clamp(expanded_mask.sum(dim=1), min=1e-9)
    return summed_embeddings / token_counts


def _load_embedding_part(path: Path, expected_start: int, expected_end: int) -> dict[str, Any]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("format") != "ehr_state.text_embedding_part.v1":
        raise ValueError(f"Unsupported embedding checkpoint format in {path}")
    if payload.get("start") != expected_start or payload.get("end") != expected_end:
        raise ValueError(f"Unexpected text range in {path}")
    embeddings = payload.get("embeddings")
    if not isinstance(embeddings, torch.Tensor) or embeddings.ndim != 2:
        raise ValueError(f"Invalid embedding tensor in {path}")
    if embeddings.shape[0] != expected_end - expected_start:
        raise ValueError(f"Embedding row count does not match the text range in {path}")
    return payload


def _encode_text_part(
    texts: Sequence[str],
    tokenizer: PreTrainedTokenizerBase,
    model: PreTrainedModel,
    device: torch.device,
    batch_size: int,
    max_length: int,
) -> torch.Tensor:
    batches = []
    for start in range(0, len(texts), batch_size):
        batch_texts = list(texts[start : start + batch_size])
        tokens = tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        tokens = {name: tensor.to(device) for name, tensor in tokens.items()}
        with torch.inference_mode():
            model_output = model(**tokens)
            embeddings = _mean_pool(model_output, tokens["attention_mask"])
            embeddings = functional.normalize(embeddings, p=2, dim=1)
        batches.append(embeddings.float().cpu())
    return torch.cat(batches, dim=0)


def encode_texts(
    vocabulary: dict[str, Any],
    model_name_or_path: str,
    output_path: Path,
    work_dir: Path,
    device_name: str,
    batch_size: int,
    embedding_part_size: int,
    max_length: int,
    overwrite: bool,
) -> None:
    """Encode harvested strings with attention-mask-aware mean pooling."""
    texts = vocabulary["all_texts"]
    embedding_dir = work_dir / "embedding"
    parts_dir = embedding_dir / "parts"
    expected_manifest = {
        "format": "ehr_state.text_embedding_manifest.v1",
        "model_name_or_path": model_name_or_path,
        "pooling": "attention_mask_mean",
        "l2_normalized": True,
        "max_length": max_length,
        "embedding_part_size": embedding_part_size,
        "text_count": len(texts),
        "all_texts_sha256": vocabulary["all_texts_sha256"],
    }
    _prepare_manifest(
        embedding_dir / "manifest.json",
        expected_manifest,
        embedding_dir,
        overwrite,
    )
    parts_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")

    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
    model = AutoModel.from_pretrained(model_name_or_path).to(device)
    model.eval()

    ranges = [
        (start, min(start + embedding_part_size, len(texts)))
        for start in range(0, len(texts), embedding_part_size)
    ]
    pending_ranges = [
        (part_index, start, end)
        for part_index, (start, end) in enumerate(ranges)
        if not (parts_dir / f"part_{part_index:06d}.pt").is_file()
    ]
    logger.info(
        "Encoding %d strings with %s on %s: %d/%d pending parts",
        len(texts),
        model_name_or_path,
        device,
        len(pending_ranges),
        len(ranges),
    )
    with tqdm(total=len(pending_ranges), desc="Encoding text parts", unit="part") as progress:
        for part_index, start, end in pending_ranges:
            embeddings = _encode_text_part(
                texts[start:end],
                tokenizer,
                model,
                device,
                batch_size,
                max_length,
            )
            _save_torch(
                parts_dir / f"part_{part_index:06d}.pt",
                {
                    "format": "ehr_state.text_embedding_part.v1",
                    "start": start,
                    "end": end,
                    "embeddings": embeddings,
                },
            )
            progress.update()

    embedding_cache: dict[str, torch.Tensor] = {}
    text_dimension = 0
    for part_index, (start, end) in enumerate(ranges):
        part_path = parts_dir / f"part_{part_index:06d}.pt"
        if not part_path.is_file():
            raise FileNotFoundError(f"Missing embedding checkpoint: {part_path}")
        payload = _load_embedding_part(part_path, start, end)
        embeddings = payload["embeddings"]
        text_dimension = int(embeddings.shape[1])
        embedding_cache.update(zip(texts[start:end], embeddings, strict=True))

    if len(embedding_cache) != len(texts):
        raise ValueError(
            f"Merged {len(embedding_cache)} embeddings for {len(texts)} unique strings"
        )

    _save_torch(
        output_path,
        {
            "format": "ehr_state.text_embeddings.v1",
            "embeddings": embedding_cache,
            "text_dim": text_dimension,
            "model_path": model_name_or_path,
            "pooling": "attention_mask_mean",
            "l2_normalized": True,
            "counts": {
                "descriptions": len(vocabulary["descriptions"]),
                "text_values": len(vocabulary["text_values"]),
                "units": len(vocabulary["units"]),
                "unique_texts": len(texts),
            },
            "all_texts_sha256": vocabulary["all_texts_sha256"],
        },
    )
    _write_json(
        work_dir / "complete.json",
        {
            "format": "ehr_state.mimic_iv_text_embeddings_complete.v1",
            "output": _file_signature(output_path),
            "counts": {
                "descriptions": len(vocabulary["descriptions"]),
                "text_values": len(vocabulary["text_values"]),
                "units": len(vocabulary["units"]),
                "unique_texts": len(texts),
            },
            "model_name_or_path": model_name_or_path,
        },
    )
    logger.info(
        "Saved %d embeddings with dimension %d to %s",
        len(embedding_cache),
        text_dimension,
        output_path,
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate BioLORD embeddings for every unique description, nonnumeric text value, "
            "and unit used by MIMIC-IV patient Timelines."
        )
    )
    parser.add_argument(
        "--timeline-dir",
        type=Path,
        required=True,
        help="Directory containing one preprocessed patient Timeline parquet per patient.",
    )
    parser.add_argument(
        "--source-data-dir",
        type=Path,
        required=True,
        help="MIMIC-IV root containing the hosp and icu mapping tables.",
    )
    parser.add_argument(
        "--catalog-path",
        type=Path,
        required=True,
        help="Current MIMIC-IV catalog CSV containing description and unit columns.",
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        required=True,
        help="Destination .pt file for the compatible text-to-embedding mapping.",
    )
    parser.add_argument(
        "--model-name-or-path",
        default="FremyCompany/BioLORD-2023",
        help="Hugging Face model identifier or local model directory.",
    )
    parser.add_argument(
        "--device",
        default="cuda:0",
        help="Torch device used for embedding generation.",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=16,
        help="Number of CPU processes used to scan patient Timelines.",
    )
    parser.add_argument(
        "--harvest-chunk-size",
        type=int,
        default=1000,
        help="Number of patient files covered by one resumable harvest checkpoint.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=512,
        help="Number of strings encoded in each model batch.",
    )
    parser.add_argument(
        "--embedding-part-size",
        type=int,
        default=10000,
        help="Number of strings covered by one resumable embedding checkpoint.",
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=512,
        help="Maximum number of tokens per string.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace the final output and incompatible checkpoints.",
    )
    return parser.parse_args(argv)


def _validate_args(args: argparse.Namespace) -> None:
    positive_values = {
        "--num-workers": args.num_workers,
        "--harvest-chunk-size": args.harvest_chunk_size,
        "--batch-size": args.batch_size,
        "--embedding-part-size": args.embedding_part_size,
        "--max-length": args.max_length,
    }
    for argument, value in positive_values.items():
        if value <= 0:
            raise ValueError(f"{argument} must be positive")
    if args.output_path.suffix != ".pt":
        raise ValueError("--output-path must end with .pt")


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    _validate_args(args)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")

    timeline_dir = args.timeline_dir.expanduser().resolve()
    source_data_dir = args.source_data_dir.expanduser().resolve()
    catalog_path = args.catalog_path.expanduser().resolve()
    output_path = args.output_path.expanduser().resolve()
    work_dir = output_path.with_suffix(".work")

    if output_path.exists():
        if not args.overwrite:
            raise FileExistsError(
                f"Output already exists: {output_path}. Use --overwrite to replace it."
            )
        output_path.unlink()

    patient_paths = _list_patient_paths(timeline_dir)
    harvest_manifest = _build_harvest_manifest(
        patient_paths,
        timeline_dir,
        source_data_dir,
        args.harvest_chunk_size,
    )
    harvest_dir = work_dir / "harvest"
    _prepare_manifest(
        harvest_dir / "manifest.json",
        harvest_manifest,
        harvest_dir,
        args.overwrite,
    )
    vocabulary = harvest_texts(
        patient_paths,
        source_data_dir,
        catalog_path,
        work_dir,
        args.num_workers,
        args.harvest_chunk_size,
    )
    encode_texts(
        vocabulary,
        args.model_name_or_path,
        output_path,
        work_dir,
        args.device,
        args.batch_size,
        args.embedding_part_size,
        args.max_length,
        args.overwrite,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
