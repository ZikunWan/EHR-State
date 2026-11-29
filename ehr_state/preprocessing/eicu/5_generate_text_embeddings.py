"""Generate BioLORD embeddings for text used by GenHPF-style eICU events."""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import shutil
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Any

import pandas as pd
import torch
from torch.nn import functional as F
from tqdm.auto import tqdm
from transformers import AutoModel, AutoTokenizer

from ehr_state.config import DATA_CONFIGS, TRAIN_CONFIG, load_paths


def encode_texts(
    texts: list[str],
    model_name_or_path: str,
    *,
    device: torch.device,
    batch_size: int = 256,
    max_length: int = 128,
) -> torch.Tensor:
    """Mean-pool and L2-normalize text encoder representations."""
    if batch_size < 1 or max_length < 1:
        raise ValueError("batch_size and max_length must be positive")
    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
    encoder = AutoModel.from_pretrained(model_name_or_path).to(device).eval()
    chunks = []
    for start in tqdm(range(0, len(texts), batch_size), desc="Semantic embeddings"):
        tokens = tokenizer(
            texts[start : start + batch_size],
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        tokens = {key: value.to(device) for key, value in tokens.items()}
        hidden = encoder(**tokens).last_hidden_state
        mask = tokens["attention_mask"].unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
        chunks.append(F.normalize(pooled.float(), dim=-1).cpu())
    return torch.cat(chunks) if chunks else torch.empty(0, encoder.config.hidden_size)


logger = logging.getLogger(__name__)


def _clean_text(value: Any) -> str | None:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    text = str(value).strip()
    return None if not text or text.lower() in {"nan", "none", "null", "<na>"} else text


def _is_numeric(text: str) -> bool:
    try:
        float(text)
    except ValueError:
        return False
    return True


def _write_json(path: str, payload: dict[str, Any]) -> None:
    os.makedirs((os.path.dirname(path) or "."), exist_ok=True)
    temporary_path = os.fspath(path) + ".tmp"
    with open(temporary_path, "w", encoding="utf-8") as output_file:
        json.dump(payload, output_file, ensure_ascii=False, sort_keys=True)
        output_file.write("\n")
    os.replace(temporary_path, path)


def _read_json(path: str) -> dict[str, Any]:
    with open(path, encoding="utf-8") as input_file:
        payload = json.load(input_file)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return payload


def _save_torch(path: str, payload: dict[str, Any]) -> None:
    os.makedirs((os.path.dirname(path) or "."), exist_ok=True)
    temporary_path = os.fspath(path) + ".tmp"
    torch.save(payload, temporary_path)
    os.replace(temporary_path, path)


def _file_signature(path: str) -> dict[str, Any]:
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Required input file not found: {path}")
    stat = os.stat(path)
    return {
        "path": os.path.realpath(path),
        "size": stat.st_size,
        "modified_time_ns": stat.st_mtime_ns,
    }


def _patient_paths(patient_events_dir: str) -> list[str]:
    if not os.path.isdir(patient_events_dir):
        raise FileNotFoundError(f"eICU patient event directory not found: {patient_events_dir}")
    paths = sorted(
        os.path.join(patient_events_dir, name)
        for name in os.listdir(patient_events_dir)
        if name.endswith(".parquet")
    )
    if not paths:
        raise FileNotFoundError(f"No eICU patient event files found in {patient_events_dir}")
    return paths


def _read_patient_events(path: str) -> list[dict[str, Any]]:
    frame = pd.read_parquet(path)
    required_columns = {"time", "item", "code", "value", "unit", "category"}
    missing_columns = sorted(required_columns - set(frame.columns))
    if missing_columns:
        raise ValueError(f"{path} is missing required columns: {missing_columns}")
    return frame.to_dict(orient="records")


def _event_text(event: dict[str, Any]) -> tuple[str | None, set[str], set[str]]:
    """Separate one canonical Timeline row into EHR-State text components."""
    item = _clean_text(event.get("item"))
    unit = _clean_text(event.get("unit"))
    value = _clean_text(event.get("value"))
    units = {unit} if unit is not None else set()
    text_values = {value} if value is not None and not _is_numeric(value) else set()
    return item, text_values, units


def _harvest_patient_chunk(
    part_index: int,
    patient_paths: Sequence[str],
    output_path: str,
) -> tuple[int, int]:
    descriptions: set[str] = set()
    text_values: set[str] = set()
    units: set[str] = set()
    for patient_path in patient_paths:
        for event in _read_patient_events(os.fspath(patient_path)):
            description, event_values, event_units = _event_text(event)
            if description is not None:
                descriptions.add(description)
            text_values.update(event_values)
            units.update(event_units)

    _write_json(
        os.fspath(output_path),
        {
            "format": "ehr_state.eicu_text_harvest_part.v1",
            "part_index": part_index,
            "patient_count": len(patient_paths),
            "descriptions": sorted(descriptions),
            "text_values": sorted(text_values),
            "units": sorted(units),
        },
    )
    return part_index, len(patient_paths)


def _catalog_texts(catalog_path: str) -> tuple[set[str], set[str]]:
    if catalog_path.endswith(".json"):
        frame = pd.DataFrame(_read_json(catalog_path)["eicu"])
    else:
        frame = pd.read_csv(
            catalog_path,
            usecols=["raw_description", "unit"],
            dtype=str,
            keep_default_na=False,
        )
    descriptions = {
        text for value in frame["raw_description"] if (text := _clean_text(value)) is not None
    }
    units = {text for value in frame["unit"] if (text := _clean_text(value)) is not None}
    return descriptions, units


def _prepare_harvest(
    harvest_dir: str,
    manifest: dict[str, Any],
    *,
    overwrite: bool,
) -> None:
    manifest_path = os.path.join(harvest_dir, "manifest.json")
    if os.path.isfile(manifest_path) and _read_json(manifest_path) == manifest:
        return
    if os.path.exists(harvest_dir):
        if not overwrite:
            raise ValueError(
                f"Text-harvest inputs do not match {manifest_path}. "
                "Use --overwrite to rebuild the checkpoint."
            )
        shutil.rmtree(harvest_dir)
    _write_json(manifest_path, manifest)


def harvest_texts(
    patient_paths: Sequence[str],
    catalog_path: str,
    work_dir: str,
    *,
    num_workers: int,
    patients_per_chunk: int,
) -> dict[str, Any]:
    """Collect text from GenHPF-style ICU-stay event files and the raw catalog."""
    chunks = [
        patient_paths[start : start + patients_per_chunk]
        for start in range(0, len(patient_paths), patients_per_chunk)
    ]
    parts_dir = os.path.join(work_dir, "harvest", "parts")
    os.makedirs(parts_dir, exist_ok=True)
    pending_parts = [
        (part_index, chunk, os.path.join(parts_dir, f"part_{part_index:06d}.json"))
        for part_index, chunk in enumerate(chunks)
        if not os.path.isfile(os.path.join(parts_dir, f"part_{part_index:06d}.json"))
    ]

    if pending_parts:
        with ProcessPoolExecutor(max_workers=min(num_workers, len(pending_parts))) as executor:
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
                total=len(futures), desc="Harvesting eICU Timeline text", unit="chunk"
            ) as bar:
                for future in as_completed(futures):
                    future.result()
                    bar.update()

    timeline_descriptions: set[str] = set()
    text_values: set[str] = set()
    timeline_units: set[str] = set()
    for part_index in range(len(chunks)):
        part_path = os.path.join(parts_dir, f"part_{part_index:06d}.json")
        payload = _read_json(part_path)
        if payload.get("format") != "ehr_state.eicu_text_harvest_part.v1":
            raise ValueError(f"Unsupported harvest checkpoint in {part_path}")
        if payload.get("part_index") != part_index:
            raise ValueError(f"Unexpected part index in {part_path}")
        timeline_descriptions.update(payload["descriptions"])
        text_values.update(payload["text_values"])
        timeline_units.update(payload["units"])

    catalog_descriptions, catalog_units = _catalog_texts(catalog_path)
    descriptions = timeline_descriptions | catalog_descriptions
    units = timeline_units | catalog_units
    all_texts = sorted(descriptions | text_values | units)
    vocabulary = {
        "format": "ehr_state.eicu_text_vocabulary.v1",
        "timeline_descriptions": sorted(timeline_descriptions),
        "catalog_descriptions": sorted(catalog_descriptions),
        "descriptions": sorted(descriptions),
        "text_values": sorted(text_values),
        "timeline_units": sorted(timeline_units),
        "catalog_units": sorted(catalog_units),
        "units": sorted(units),
        "all_texts": all_texts,
    }
    _write_json(os.path.join(work_dir, "harvest", "texts.json"), vocabulary)
    logger.info(
        "Harvested %d descriptions, %d text values, and %d units",
        len(descriptions),
        len(text_values),
        len(units),
    )
    return vocabulary


def generate_embeddings(
    vocabulary: dict[str, Any],
    model_name_or_path: str,
    output_path: str,
    *,
    device_name: str,
    batch_size: int,
    max_length: int,
) -> None:
    texts = vocabulary["all_texts"]
    matrix = encode_texts(
        texts,
        model_name_or_path,
        device=torch.device(device_name),
        batch_size=batch_size,
        max_length=max_length,
    )
    if matrix.ndim != 2 or matrix.shape[0] != len(texts):
        raise ValueError(f"Generated shape {tuple(matrix.shape)} for {len(texts)} strings")
    _save_torch(
        output_path,
        {
            "format": "ehr_state.text_embeddings.v1",
            "embeddings": dict(zip(texts, matrix, strict=True)),
            "text_dim": int(matrix.shape[1]),
            "model_path": model_name_or_path,
            "pooling": "attention_mask_mean",
            "l2_normalized": True,
            "counts": {
                "descriptions": len(vocabulary["descriptions"]),
                "text_values": len(vocabulary["text_values"]),
                "units": len(vocabulary["units"]),
                "unique_texts": len(texts),
            },
        },
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate eICU BioLORD text embeddings.")
    parser.add_argument(
        "--patient-events-dir",
        help="Directory containing this project's GenHPF-style eICU patient events.",
    )
    parser.add_argument("--catalog-path")
    parser.add_argument("--config", default=DATA_CONFIGS["eicu"])
    parser.add_argument("--train-config", default=TRAIN_CONFIG)
    parser.add_argument("--output-path")
    parser.add_argument("--model-name-or-path", default="FremyCompany/BioLORD-2023")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--patients-per-chunk", type=int, default=1_000)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if None in (args.patient_events_dir, args.catalog_path, args.output_path):
        paths = load_paths(args.config, "eicu")
        args.patient_events_dir = args.patient_events_dir or paths["timeline"]
        args.catalog_path = args.catalog_path or load_paths(args.train_config, "joint_timeline")["catalog"]
        args.output_path = args.output_path or paths["text_embeddings"]
    for argument, value in {
        "--num-workers": args.num_workers,
        "--patients-per-chunk": args.patients_per_chunk,
        "--batch-size": args.batch_size,
        "--max-length": args.max_length,
    }.items():
        if value < 1:
            raise ValueError(f"{argument} must be positive")
    if os.path.splitext(args.output_path)[1] != ".pt":
        raise ValueError("--output-path must end with .pt")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    if os.path.exists(args.output_path) and not args.overwrite:
        raise FileExistsError(
            f"Output already exists: {args.output_path}. Use --overwrite to replace it."
        )

    patient_paths = _patient_paths(args.patient_events_dir)
    manifest = {
        "format": "ehr_state.eicu_text_harvest.v1",
        "patient_events_dir": os.path.realpath(args.patient_events_dir),
        "patient_count": len(patient_paths),
        "patient_files_signature": [_file_signature(path) for path in patient_paths],
        "catalog": _file_signature(args.catalog_path),
        "patients_per_chunk": args.patients_per_chunk,
        "text_value_rule": "nonempty and nonnumeric",
    }
    work_dir = os.path.splitext(args.output_path)[0] + ".work"
    _prepare_harvest(os.path.join(work_dir, "harvest"), manifest, overwrite=args.overwrite)
    vocabulary = harvest_texts(
        patient_paths,
        args.catalog_path,
        work_dir,
        num_workers=args.num_workers,
        patients_per_chunk=args.patients_per_chunk,
    )
    generate_embeddings(
        vocabulary,
        args.model_name_or_path,
        args.output_path,
        device_name=args.device,
        batch_size=args.batch_size,
        max_length=args.max_length,
    )
    logger.info("Saved %d text embeddings to %s", len(vocabulary["all_texts"]), args.output_path)
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    raise SystemExit(main())
