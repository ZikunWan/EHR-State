"""Generate BioLORD embeddings for text used by GenHPF-style eICU events."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import shutil
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from tqdm.auto import tqdm

from ehr_state.preprocessing.embed_semantics import encode_texts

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


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(f"{path.suffix}.tmp")
    with temporary_path.open("w", encoding="utf-8") as output_file:
        json.dump(payload, output_file, ensure_ascii=False, sort_keys=True)
        output_file.write("\n")
    temporary_path.replace(path)


def _read_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as input_file:
        payload = json.load(input_file)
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


def _hash_patient_files(paths: Sequence[Path]) -> str:
    digest = hashlib.sha256()
    for path in paths:
        stat = path.stat()
        digest.update(path.name.encode("utf-8"))
        digest.update(stat.st_size.to_bytes(8, byteorder="big"))
        digest.update(stat.st_mtime_ns.to_bytes(8, byteorder="big"))
    return digest.hexdigest()


def _patient_paths(patient_events_dir: Path) -> list[Path]:
    if not patient_events_dir.is_dir():
        raise FileNotFoundError(f"eICU patient event directory not found: {patient_events_dir}")
    paths = sorted(patient_events_dir.glob("*.parquet"))
    if not paths:
        raise FileNotFoundError(f"No eICU patient event files found in {patient_events_dir}")
    return paths


def _read_patient_events(path: Path) -> list[dict[str, Any]]:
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
        for event in _read_patient_events(Path(patient_path)):
            description, event_values, event_units = _event_text(event)
            if description is not None:
                descriptions.add(description)
            text_values.update(event_values)
            units.update(event_units)

    _write_json(
        Path(output_path),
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


def _catalog_texts(catalog_path: Path) -> tuple[set[str], set[str]]:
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
    harvest_dir: Path,
    manifest: dict[str, Any],
    *,
    overwrite: bool,
) -> None:
    manifest_path = harvest_dir / "manifest.json"
    if manifest_path.is_file() and _read_json(manifest_path) == manifest:
        return
    if harvest_dir.exists():
        if not overwrite:
            raise ValueError(
                f"Text-harvest inputs do not match {manifest_path}. "
                "Use --overwrite to rebuild the checkpoint."
            )
        shutil.rmtree(harvest_dir)
    _write_json(manifest_path, manifest)


def harvest_texts(
    patient_paths: Sequence[Path],
    catalog_path: Path,
    work_dir: Path,
    *,
    num_workers: int,
    patients_per_chunk: int,
) -> dict[str, Any]:
    """Collect text from GenHPF-style ICU-stay event files and the raw catalog."""
    chunks = [
        patient_paths[start : start + patients_per_chunk]
        for start in range(0, len(patient_paths), patients_per_chunk)
    ]
    parts_dir = work_dir / "harvest" / "parts"
    parts_dir.mkdir(parents=True, exist_ok=True)
    pending_parts = [
        (part_index, chunk, parts_dir / f"part_{part_index:06d}.json")
        for part_index, chunk in enumerate(chunks)
        if not (parts_dir / f"part_{part_index:06d}.json").is_file()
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
        part_path = parts_dir / f"part_{part_index:06d}.json"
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
        "all_texts_sha256": _hash_texts(all_texts),
    }
    _write_json(work_dir / "harvest" / "texts.json", vocabulary)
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
    output_path: Path,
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
            "all_texts_sha256": vocabulary["all_texts_sha256"],
        },
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate eICU BioLORD text embeddings.")
    parser.add_argument(
        "--patient-events-dir",
        type=Path,
        required=True,
        help="Directory containing this project's GenHPF-style eICU patient events.",
    )
    parser.add_argument("--catalog-path", type=Path, required=True)
    parser.add_argument("--output-path", type=Path, required=True)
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
    for argument, value in {
        "--num-workers": args.num_workers,
        "--patients-per-chunk": args.patients_per_chunk,
        "--batch-size": args.batch_size,
        "--max-length": args.max_length,
    }.items():
        if value < 1:
            raise ValueError(f"{argument} must be positive")
    if args.output_path.suffix != ".pt":
        raise ValueError("--output-path must end with .pt")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    if args.output_path.exists() and not args.overwrite:
        raise FileExistsError(
            f"Output already exists: {args.output_path}. Use --overwrite to replace it."
        )

    patient_paths = _patient_paths(args.patient_events_dir)
    manifest = {
        "format": "ehr_state.eicu_text_harvest.v1",
        "patient_events_dir": str(args.patient_events_dir.resolve()),
        "patient_count": len(patient_paths),
        "patient_files_sha256": _hash_patient_files(patient_paths),
        "catalog": _file_signature(args.catalog_path),
        "patients_per_chunk": args.patients_per_chunk,
        "text_value_rule": "nonempty and nonnumeric",
    }
    work_dir = args.output_path.with_suffix(".work")
    _prepare_harvest(work_dir / "harvest", manifest, overwrite=args.overwrite)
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
