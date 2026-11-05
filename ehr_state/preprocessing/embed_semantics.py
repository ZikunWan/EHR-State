from __future__ import annotations

import argparse
import json
import os
import re
from collections.abc import Sequence

import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from tqdm.auto import tqdm
from transformers import AutoModel, AutoTokenizer


def normalize_text(value) -> str:
    if value is None or pd.isna(value):
        return ""
    return re.sub(r"\s+", " ", str(value)).strip()


@torch.inference_mode()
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


def load_catalog_descriptions(paths: Sequence[str | os.PathLike[str]]) -> dict[str, str]:
    descriptions = {}
    for raw_path in paths:
        path = os.path.expanduser(raw_path)
        frame = pd.read_csv(path, low_memory=False)
        required = {"code", "description"}
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"{path} is missing catalog columns: {sorted(missing)}")
        for code, description in zip(frame["code"], frame["description"], strict=True):
            text = normalize_text(description)
            key = normalize_text(code) or text
            if key:
                descriptions.setdefault(key, text or key)
    return descriptions


def component_texts(metadata: dict, descriptions: dict[str, str]) -> list[str]:
    texts = [""] * int(metadata["component_vocab_size"])
    texts[0] = "Padding"
    if len(texts) > 1:
        texts[1] = "Unknown clinical event"
    for component, token_id in metadata["component_vocab"].items():
        texts[int(token_id)] = descriptions.get(component, component or "No unit")
    return texts


def _load_text_mapping(path: str | os.PathLike[str]) -> dict[str, str]:
    input_path = os.path.expanduser(path)
    with open(input_path, encoding="utf-8") as handle:
        payload = (
            yaml.safe_load(handle) if os.path.splitext(input_path)[1] in {".yaml", ".yml"} else json.load(handle)
        )
    if not isinstance(payload, dict) or not payload:
        raise ValueError("Prototype text file must contain a non-empty key-to-text mapping")
    return {str(key): str(value) for key, value in payload.items()}


def _atomic_save(payload: dict, output: str | os.PathLike[str]) -> None:
    path = os.path.expanduser(output)
    os.makedirs((os.path.dirname(path) or "."), exist_ok=True)
    torch.save(payload, path)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Cache frozen semantic embeddings")
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--sequence-cache")
    parser.add_argument("--catalogs", nargs="*", default=[])
    parser.add_argument("--prototype-texts")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--max-length", type=int, default=128)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if bool(args.sequence_cache) == bool(args.prototype_texts):
        raise ValueError("Set exactly one of --sequence-cache and --prototype-texts")
    if args.sequence_cache:
        cache = torch.load(args.sequence_cache, map_location="cpu", weights_only=False)
        texts = component_texts(cache["metadata"], load_catalog_descriptions(args.catalogs))
        embeddings = encode_texts(
            texts,
            args.model,
            device=torch.device(args.device),
            batch_size=args.batch_size,
            max_length=args.max_length,
        )
        embeddings[0].zero_()
        payload = {
            "model_name_or_path": args.model,
            "components": texts,
            "component_embeddings": embeddings,
        }
    else:
        mapping = _load_text_mapping(args.prototype_texts)
        keys = sorted(mapping)
        values = encode_texts(
            [mapping[key] for key in keys],
            args.model,
            device=torch.device(args.device),
            batch_size=args.batch_size,
            max_length=args.max_length,
        )
        payload = {
            "model_name_or_path": args.model,
            "embeddings": {key: value for key, value in zip(keys, values, strict=True)},
        }
    _atomic_save(payload, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
