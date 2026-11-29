"""Encode the text components of the Renji patient timelines with BioLORD."""

import argparse
import math
import os
from importlib import import_module

import pandas as pd
import torch
from tqdm import tqdm

from ehr_state.config import DATA_CONFIGS, load_paths

BIOLORD = "FremyCompany/BioLORD-2023"
encode_texts = import_module("ehr_state.preprocessing.eicu.5_generate_text_embeddings").encode_texts


def normalize_text(value: object) -> str:
    """Use the same whitespace normalization for vocabulary lookup and encoding."""
    return "" if pd.isna(value) else " ".join(str(value).split())


def numeric_value(value: str) -> float | None:
    """Separate scalar measurements from categorical text."""
    try:
        number = float(value)
    except ValueError:
        return None
    return number if math.isfinite(number) else None


def timeline_files(directory: str) -> list[str]:
    """List patient timelines in the stable order used by the sequence cache."""
    files = sorted(
        os.path.join(directory, name) for name in os.listdir(directory) if name.endswith(".parquet")
    )
    if not files:
        raise ValueError(f"No Renji patient timelines in {directory}")
    return files


@torch.inference_mode()
def build(paths: dict[str, str], model: str, device: torch.device, batch_size: int) -> None:
    output = paths["text_embeddings"]
    if os.path.exists(output):
        raise FileExistsError(output)
    adapter = torch.load(paths["ntp_adapter"], map_location="cpu", weights_only=False)
    vocab = dict(adapter["metadata"]["component_vocab"])
    embeddings = adapter["embedding_matrix"].float()
    terms = set()
    for path in tqdm(timeline_files(paths["timeline"]), desc="Renji timeline text"):
        frame = pd.read_parquet(path, columns=["Item", "Unit", "Value"])
        for column in ("Item", "Unit"):
            terms.update(normalize_text(value) for value in frame[column].unique())
        terms.update(
            text
            for value in frame["Value"].unique()
            if numeric_value(text := normalize_text(value)) is None
        )
    missing = sorted(terms - vocab.keys() - {""})
    if missing:
        new_vectors = encode_texts(missing, model, device=device, batch_size=batch_size)
        vocab.update({text: len(embeddings) + i for i, text in enumerate(missing)})
        embeddings = torch.cat([embeddings, new_vectors])
    os.makedirs(os.path.dirname(output), exist_ok=True)
    with open(output, "xb") as handle:
        torch.save(
            {
                "component_vocab": vocab,
                "type_vocab": adapter["metadata"]["type_vocab"],
                "embedding_matrix": embeddings,
                "model_name_or_path": model,
            },
            handle,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DATA_CONFIGS["renji"])
    parser.add_argument("--text-model", default=BIOLORD)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args()
    build(
        load_paths(args.config, "renji"), args.text_model, torch.device(args.device), args.batch_size
    )


if __name__ == "__main__":
    main()
