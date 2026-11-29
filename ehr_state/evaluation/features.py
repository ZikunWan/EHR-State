"""Extract frozen patient states from the encoded Dataset interface."""

from collections.abc import Iterable, Sequence

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset

from ehr_state.config import EVAL_CONFIG
from ehr_state.models.ehr_encoder.config import EHREncoderConfig
from ehr_state.models.precomputed_embedding_adapter import (
    FIXED_BIOLORD,
    PrecomputedEmbeddingAdapter,
    union_components,
    validate_label_projection_checkpoint,
)
from ehr_state.utils.checkpoint import (
    NUMERIC_FEATURE_KEYS,
    component_metadata_sha256,
    load_checkpoint_weights,
    load_model_config,
)

COMPONENT_FIELDS = ("item_ids", "unit_ids", "value_text_ids")
INPUT_DTYPES = {
    **dict.fromkeys((*COMPONENT_FIELDS, "type_ids"), torch.long),
    **dict.fromkeys(("times", "numeric_values", "numeric_mask"), torch.float32),
}


def load_encoder(
    checkpoint: str,
    source: dict,
    target: dict,
    component_bank: torch.Tensor | None,
    device: torch.device,
    *,
    paths: str = EVAL_CONFIG,
) -> tuple[PrecomputedEmbeddingAdapter, np.ndarray]:
    """Load the encoder and align dataset component IDs by vocabulary name."""
    values = load_model_config(checkpoint, paths=paths)
    weights = load_checkpoint_weights(checkpoint, paths=paths)
    expected_metadata = values.pop("component_metadata_sha256", None)
    if expected_metadata is None:
        validate_label_projection_checkpoint(values, weights)
        if values["label_projection"] != FIXED_BIOLORD:
            raise ValueError("Expected a fixed-BioLORD checkpoint")
        source_matrix = weights["component_embedding.weight"]
    else:
        if component_metadata_sha256(source) != expected_metadata:
            raise ValueError("Local component metadata does not match the exported encoder")
        if "embedding_matrix" not in source:
            raise ValueError("The exported encoder requires a local component embedding matrix")
        source_matrix = source["embedding_matrix"]
        values["numeric_feature_keys"] = source["numeric_feature_keys"]
        weights[NUMERIC_FEATURE_KEYS] = torch.as_tensor(
            source["numeric_feature_keys"], dtype=torch.long
        )
        weights["component_embedding.weight"] = source_matrix
    if source_matrix.ndim != 2 or source_matrix.shape[1] != values["text_dim"]:
        raise ValueError("Component embeddings do not match the encoder text dimension")
    if source["component_vocab_size"] != len(source_matrix):
        raise ValueError("Checkpoint vocabulary size differs from its embedding matrix")
    if source["numeric_feature_keys"] != values["numeric_feature_keys"]:
        raise ValueError("Checkpoint vocabulary has different numeric feature keys")
    source_ids, target_ids = source["component_vocab"], target["component_vocab"]
    size = target["component_vocab_size"]
    for vocab, count in ((source_ids, len(source_matrix)), (target_ids, size)):
        if set(vocab.values()) != set(range(2, count)):
            raise ValueError("Component vocabulary must cover its IDs after padding and unknown")

    if component_bank is None:
        missing = target_ids.keys() - source_ids.keys()
        if missing:
            raise ValueError(f"Provide a component embedding bank for {len(missing)} unseen terms")
        mapping = np.arange(size, dtype=np.int64)
        for name, index in target_ids.items():
            mapping[index] = source_ids[name]
        matrix = source_matrix
    else:
        if component_bank.shape != (size, source_matrix.shape[1]):
            raise ValueError("Dataset component embedding shape does not match its vocabulary")
        mapping, matrix, _ = union_components(source, target, component_bank, source_matrix)

    model = PrecomputedEmbeddingAdapter(EHREncoderConfig(**values), source_matrix)
    # The supervised task head is irrelevant to frozen patient states.
    encoder = {
        name: value
        for name, value in weights.items()
        if name not in {"task_prototypes", "prototype_mask"}
    }
    model.load_state_dict(encoder, strict=True)
    if len(matrix) != len(source_matrix):
        model.component_embedding = nn.Embedding.from_pretrained(
            matrix.float(), freeze=True, padding_idx=0
        )
    return model.to(device).eval().requires_grad_(False), mapping


def _batches(dataset: Dataset, indices: Iterable[int], budget: int):
    batch, tokens = [], 0
    for index in indices:
        sample = dataset[int(index)]
        length = len(sample["times"])
        if not 0 < length <= budget:
            raise ValueError("Every encoded history must fit the positive event budget")
        if batch and tokens + length > budget:
            yield batch
            batch, tokens = [], 0
        batch.append(sample)
        tokens += length
    if batch:
        yield batch


def _pack(samples: list[dict], mapping: np.ndarray, device: torch.device) -> dict:
    lengths = [len(sample["times"]) for sample in samples]
    batch = {}
    for name, dtype in INPUT_DTYPES.items():
        fields = [np.asarray(sample[name]) for sample in samples]
        if any(field.shape != (length,) for field, length in zip(fields, lengths, strict=True)):
            raise ValueError(f"Dataset field {name} does not align with its history")
        values = np.concatenate(fields)
        if name in COMPONENT_FIELDS:
            if np.any((values < 0) | (values >= len(mapping))):
                raise ValueError(f"Out-of-vocabulary component ID in {name}")
            values = mapping[values.astype(np.int64)]
        batch[name] = torch.as_tensor(values, dtype=dtype, device=device).unsqueeze(0)
    batch["seq_mask"] = torch.ones_like(batch["times"], dtype=torch.bool)
    batch["cu_seqlens"] = torch.tensor([0, *np.cumsum(lengths)], device=device, dtype=torch.int32)
    batch["packed_max_seqlen"] = torch.tensor(max(lengths), dtype=torch.int32, device=device)
    return batch


def extract_features(
    model: PrecomputedEmbeddingAdapter,
    dataset: Dataset,
    indices: Sequence[int] | np.ndarray,
    mapping: np.ndarray,
    *,
    token_budget: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode already-masked age-day histories in dataset order and preserve class indices."""
    vectors = torch.empty((len(indices), model.config.dim), dtype=torch.float32)
    labels = torch.empty(len(indices), dtype=torch.long)
    start = 0
    for samples in _batches(dataset, indices, token_budget):
        batch = _pack(samples, mapping, device)
        with (
            torch.inference_mode(),
            torch.autocast(
                device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
            ),
        ):
            states = model.pooled(batch, apply_readout=False)
        stop = start + len(samples)
        vectors[start:stop] = states.float().cpu()
        target = [sample["label"] for sample in samples]
        if any(not np.isfinite(value) or int(value) != value for value in target):
            raise ValueError("Expected integer class indices in Dataset labels")
        labels[start:stop] = torch.tensor(target, dtype=torch.long)
        start = stop
    if not torch.isfinite(vectors).all():
        raise ValueError("Nonfinite frozen patient features")
    return vectors, labels
