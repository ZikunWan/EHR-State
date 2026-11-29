"""Build derived training inputs at the paths declared in train.yaml."""

import argparse
import json
import os
import shutil
from importlib import import_module

import numpy as np
import torch
from tqdm.auto import tqdm

from ehr_state.config import TRAIN_CONFIG, load_yaml, resolve_paths
from ehr_state.datasets.mimic_iv.dataset import (
    IndexedTimelineWindows,
    ParquetSequenceStore,
)
from ehr_state.models.precomputed_embedding_adapter import (
    supervised_component_metadata,
    union_components,
)
from ehr_state.training.pretraining.value_ranking import ContinuousRankingDataset
from ehr_state.training.pretraining.value_unit_cache import (
    build_cache as build_value_unit,
)
from ehr_state.utils.input_text import (
    EMBEDDING_FORMAT,
    _validate_standard_texts,
    load_standard_embeddings,
    standard_descriptions,
)


def signature(path: str) -> list[int]:
    stat = os.stat(path)
    return [stat.st_size, stat.st_mtime_ns]


def write_cache(output: str, payload: dict) -> None:
    os.makedirs(os.path.dirname(output) or ".", exist_ok=True)
    with open(output, "xb") as handle:
        try:
            torch.save(payload, handle)
        except BaseException:
            os.unlink(output)
            raise


@torch.inference_mode()
def build_standard_codes(adapter: str, output: str, assets: dict[str, str], device: str) -> None:
    """Re-encode vocabulary names while preserving component IDs and free-text vectors."""
    adapter_path = os.path.join(adapter, "adapter.pt")
    before = signature(adapter_path)
    cache = torch.load(adapter_path, map_location="cpu", weights_only=False)
    vocab = cache["metadata"]["component_vocab"]
    loinc = os.path.join(assets["loinc"], "LoincTable", "Loinc.csv")
    descriptions = standard_descriptions(vocab, assets["omop_concepts"], loinc)
    _validate_standard_texts(descriptions, vocab)
    names = sorted(set(descriptions.values()))
    encode = import_module("ehr_state.preprocessing.eicu.5_generate_text_embeddings").encode_texts
    vectors = encode(names, assets["biolord"], device=torch.device(device))
    matrix = cache["embedding_matrix"].float()
    if vectors.shape != (len(names), matrix.size(1)) or not torch.isfinite(vectors).all():
        raise ValueError("Standard-code vector shape or values differ from the source matrix")
    index = {name: i for i, name in enumerate(names)}
    matrix[[vocab[code] for code in descriptions]] = vectors[
        [index[name] for name in descriptions.values()]
    ]
    if signature(adapter_path) != before:
        raise ValueError(f"Source adapter changed during encoding: {adapter_path}")
    write_cache(
        output,
        {
            "component_vocab": vocab,
            "descriptions": descriptions,
            "embedding_matrix": matrix,
            "report": {"format": EMBEDDING_FORMAT, "adapter_signature": before},
        },
    )


def build_encoder_assets(
    joint_adapter: str,
    native_adapter: str,
    joint_vectors: str,
    native_vectors: str,
    output: str,
) -> None:
    """Build the frozen asset bank in the same ID order used by post-training."""
    joint_file = os.path.join(joint_adapter, "adapter.pt")
    native_file = os.path.join(native_adapter, "adapter.pt")
    joint = torch.load(joint_file, map_location="cpu", weights_only=False)["metadata"]
    native = torch.load(native_file, map_location="cpu", weights_only=False)["metadata"]
    joint_matrix = load_standard_embeddings(joint_vectors, joint_file, joint)
    native_matrix = load_standard_embeddings(native_vectors, native_file, native)
    _, matrix, _ = union_components(joint, native, native_matrix, joint_matrix)
    metadata = supervised_component_metadata(joint, native, len(matrix))
    write_cache(
        output,
        {
            "component_vocab": metadata["component_vocab"],
            "component_vocab_size": metadata["component_vocab_size"],
            "numeric_feature_keys": metadata["numeric_feature_keys"],
            "embedding_matrix": matrix.to(torch.bfloat16),
        },
    )


def build_ranking(adapter: str, output: str, *, context: int, seed: int) -> None:
    """Write the train-only, 32-patient quantile groups used by Value Ranking."""
    sequences = ParquetSequenceStore(adapter, split="train", cached_shards=8)
    ranked = ContinuousRankingDataset(sequences, context, seed=seed, time_unit="days")
    groups = []
    for query in ranked.queries:
        bins = []
        for bin_id in range(ranked.ranking_bins):
            members = []
            for index in ranked.members[query][bin_id]:
                observations = ranked.observations[query][index]
                anchor, _, value = observations[len(observations) // 2]
                members.append((index, anchor, value))
            bins.append(members)
        groups.append(bins)
    write_cache(
        output,
        {
            "groups": groups,
            "groups_per_query": 8,
            "source_cache_identity": sequences.cache_identity,
        },
    )


def build_windows(adapter: str, output: str, *, split: str | None) -> None:
    """Build event windows in the adapter's original index order for the given split."""
    source = ParquetSequenceStore(adapter, split=split, cached_shards=8)
    lengths = source.index["row_count"].to_numpy(dtype=np.int64)
    offsets = np.r_[0, np.cumsum(lengths)]
    os.makedirs(output)
    try:
        data = {
            name: np.memmap(
                os.path.join(output, f"{name}.bin"),
                mode="w+",
                dtype=dtype,
                shape=(int(offsets[-1]),),
            )
            for name, dtype in IndexedTimelineWindows.DTYPES.items()
        }
        for index in tqdm(range(len(source)), desc="Writing window index", unit="sequence"):
            row = source[index]
            start, stop = offsets[index : index + 2]
            for field, values in data.items():
                values[start:stop] = row[field]
        for values in data.values():
            values.flush()
        np.save(os.path.join(output, "offsets.npy"), offsets, allow_pickle=False)
        complete = {
            "events": int(offsets[-1]),
            "split": split,
            "source_cache_identity": source.cache_identity,
            "signatures": {
                name: signature(os.path.join(output, name)) for name in sorted(os.listdir(output))
            },
        }
        with open(os.path.join(output, "complete.json"), "x", encoding="utf-8") as handle:
            json.dump(complete, handle, indent=2)
        if split is None:
            with open(os.path.join(output, "verified.json"), "x", encoding="utf-8") as handle:
                json.dump({"complete": signature(os.path.join(output, "complete.json"))}, handle)
    except BaseException:
        shutil.rmtree(output)
        raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "target",
        choices=(
            "joint-standard-codes",
            "mimic-standard-codes",
            "encoder-assets",
            "value-ranking",
            "value-unit",
            "joint-windows",
            "mimic-windows",
        ),
    )
    parser.add_argument("--config", default=TRAIN_CONFIG)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args(argv)
    config = load_yaml(args.config)
    pretraining = resolve_paths(args.config, config["pretraining"]["paths"])
    post = resolve_paths(args.config, config["post_training"]["paths"])
    assets = resolve_paths(args.config, config["training_assets"])
    settings = config["pretraining"]["settings"]
    match args.target:
        case "joint-standard-codes":
            build_standard_codes(
                pretraining["sequence_cache"],
                pretraining["component_embedding_cache"],
                assets,
                args.device,
            )
        case "mimic-standard-codes":
            build_standard_codes(
                post["native_sequence_cache"],
                post["standard_code_embeddings"],
                assets,
                args.device,
            )
        case "encoder-assets":
            output = resolve_paths(args.config, {"encoder_assets": config["encoder_assets"]})[
                "encoder_assets"
            ]
            build_encoder_assets(
                pretraining["sequence_cache"],
                post["native_sequence_cache"],
                pretraining["component_embedding_cache"],
                post["standard_code_embeddings"],
                output,
            )
        case "value-ranking":
            build_ranking(
                pretraining["sequence_cache"],
                pretraining["ranking_cache"],
                context=settings["pretraining"]["ranking_context_events"],
                seed=settings["training"]["seed"],
            )
        case "value-unit":
            payload = build_value_unit(
                pretraining["sequence_cache"],
                assets["loinc"],
                seed=settings["training"]["seed"],
            )
            write_cache(pretraining["value_unit_cache"], payload)
            print(json.dumps(payload["summary"]), flush=True)
        case "joint-windows":
            build_windows(post["sequence_cache"], post["indexed_sequence_cache"], split="train")
        case "mimic-windows":
            build_windows(post["native_sequence_cache"], post["native_indexed_cache"], split=None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
