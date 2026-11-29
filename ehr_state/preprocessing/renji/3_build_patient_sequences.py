"""Build encoded patient sequences with ages expressed in days."""

import argparse
import os
from importlib import import_module

import pandas as pd
import torch
from tqdm import tqdm

from ehr_state.config import DATA_CONFIGS, load_paths

text = import_module("ehr_state.preprocessing.renji.2_generate_text_embeddings")
DAY_NS = 86_400_000_000_000


def encode_patient(
    subject: str, frame: pd.DataFrame, vocab: dict[str, int], types: dict[str, int]
) -> dict:
    """Keep historical event order and encode nonnumeric values with text IDs."""
    timestamps = pd.to_datetime(frame["Time"]).astype("datetime64[ns]")
    if timestamps.isna().any() or not timestamps.is_monotonic_increasing:
        raise ValueError("Expected dated Renji events sorted by time")
    if frame["Item"].iat[0] != "SNOMEDCT/3950001":
        raise ValueError("Renji patient sequence must start at its birth event")
    origin = timestamps.iat[0]
    ages = (timestamps.astype("int64").to_numpy() - origin.value) / DAY_NS
    keys = {
        key: []
        for key in (
            "item_ids",
            "unit_ids",
            "value_text_ids",
            "numeric_values",
            "numeric_mask",
            "type_ids",
        )
    }
    for row in frame.itertuples(index=False):
        item = text.normalize_text(row.Item)
        unit = text.normalize_text(row.Unit)
        value = text.normalize_text(row.Value)
        number = text.numeric_value(value)
        keys["item_ids"].append(vocab[item])
        keys["unit_ids"].append(vocab[unit] if unit else 0)
        keys["value_text_ids"].append(vocab[value] if value and number is None else 0)
        keys["numeric_values"].append(number if number is not None else 0.0)
        keys["numeric_mask"].append(float(number is not None))
        keys["type_ids"].append(types[row.Category])
    return {
        "subject_id": subject,
        "start_time": origin.isoformat(),
        "event_ids": [1] * len(frame),
        "times": ages.tolist(),
        **keys,
    }


def build(paths: dict[str, str]) -> None:
    output = paths["patient_sequences"]
    if os.path.exists(output):
        raise FileExistsError(output)
    bank = torch.load(paths["text_embeddings"], map_location="cpu", weights_only=False)
    vocab, types = bank["component_vocab"], bank["type_vocab"]
    sequences = []
    numeric_features = set()
    for path in tqdm(text.timeline_files(paths["timeline"]), desc="Encode Renji histories"):
        subject = os.path.splitext(os.path.basename(path))[0]
        sequence = encode_patient(subject, pd.read_parquet(path), vocab, types)
        sequences.append(sequence)
        numeric_features.update(
            (item << 32) | unit
            for item, unit, numeric in zip(
                sequence["item_ids"], sequence["unit_ids"], sequence["numeric_mask"], strict=True
            )
            if numeric
        )
    metadata = {
        "format_version": "renji_patient_sequences.v1",
        "dataset": "renji",
        "time_unit": "days",
        "time_origin": "birth_event",
        "event_vocab_size": 2,
        "component_vocab": vocab,
        "component_vocab_size": len(bank["embedding_matrix"]),
        "type_vocab": types,
        "numeric_feature_keys": sorted(numeric_features),
    }
    os.makedirs(os.path.dirname(output), exist_ok=True)
    with open(output, "xb") as handle:
        torch.save({"metadata": metadata, "sequences": sequences}, handle)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DATA_CONFIGS["renji"])
    args = parser.parse_args()
    build(load_paths(args.config, "renji"))


if __name__ == "__main__":
    main()
