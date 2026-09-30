from __future__ import annotations

import json
import logging
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

logger = logging.getLogger(__name__)


def save_model_safetensors(state_dict: dict[str, torch.Tensor], path: str | Path) -> None:
    """Write one portable BF16 model file from a full state dict."""
    tensors = {
        name: tensor.detach().cpu().to(torch.bfloat16).contiguous()
        if tensor.is_floating_point()
        else tensor.detach().cpu().contiguous()
        for name, tensor in state_dict.items()
    }
    save_file(tensors, str(path))


def restore_deepspeed_buffers(
    state_dict: dict[str, torch.Tensor], checkpoint_dir: str | Path
) -> dict[str, torch.Tensor]:
    """Restore buffers that DeepSpeed's FP32 consolidation casts to float."""
    directory = Path(checkpoint_dir)
    candidates = sorted(directory.glob("mp_rank_*_model_states.pt"))
    if not candidates:
        candidates = sorted(directory.glob("zero_pp_rank_*_model_states.pt"))
    if not candidates:
        raise FileNotFoundError(f"DeepSpeed model state missing in {directory}")
    model_state_path = candidates[0]
    payload = torch.load(model_state_path, map_location="cpu", weights_only=False)
    module = payload["module"]
    for name in payload["buffer_names"]:
        state_dict[name] = module[name]
    return state_dict


def load_state_dict(path: str | Path) -> tuple[dict[str, torch.Tensor], dict]:
    """Load a project checkpoint or a standalone PyTorch/Safetensors state dict."""
    checkpoint_path = Path(path).expanduser()
    if checkpoint_path.is_dir():
        for name in (
            "checkpoint_latest.pt",
            "mp_rank_00_model_states.pt",
            "model.safetensors",
            "pytorch_model.bin",
        ):
            candidate = checkpoint_path / name
            if candidate.is_file():
                checkpoint_path = candidate
                break
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"No checkpoint found at {path}")
    metadata = {}
    for parent in checkpoint_path.parents:
        resolved = parent / "resolved_config.json"
        if resolved.is_file():
            metadata["model_config"] = json.loads(resolved.read_text()).get("model", {})
            break
    if checkpoint_path.suffix == ".safetensors":
        return load_file(str(checkpoint_path)), metadata
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if "module" in payload:
        if "model_config" not in payload and metadata:
            payload = dict(payload)
            payload.update(metadata)
        return payload["module"], payload
    if "model" in payload:
        return payload["model"], payload
    if "state_dict" in payload:
        return payload["state_dict"], payload
    return payload, metadata


def load_prediction_checkpoint(
    model: torch.nn.Module,
    path: str | Path,
    *,
    include_pretraining_head: bool = True,
) -> tuple[list[str], list[str]]:
    """Load the encoder and, when compatible, the shared MTS semantic head."""
    state_dict, _ = load_state_dict(path)
    state_dict = {key.removeprefix("module."): value for key, value in state_dict.items()}
    remapped = {}
    for key, value in state_dict.items():
        if key.startswith(("encoder.", "component_embedding.")):
            remapped[key] = value
        elif include_pretraining_head and key.startswith("mts."):
            suffix = key.removeprefix("mts.")
            if suffix.startswith("state_projection."):
                remapped["prediction_head." + suffix] = value
    if not any(key.startswith("encoder.") for key in remapped):
        raise ValueError(f"Checkpoint does not contain EHR-State encoder weights: {path}")
    expected = model.state_dict()
    feature_key = "encoder.embedding.numeric_embedding.feature_keys"
    frequency_key = "encoder.embedding.numeric_embedding.frequencies"
    if feature_key in remapped and frequency_key in remapped:
        source_keys = remapped[feature_key].long()
        target_keys = expected[feature_key].long()
        if not torch.equal(source_keys, target_keys):
            source_frequencies = remapped[frequency_key]
            target_frequencies = expected[frequency_key].clone()
            positions = torch.searchsorted(source_keys, target_keys)
            matched = positions < source_keys.numel()
            matched &= (
                source_keys[positions.clamp_max(source_keys.numel() - 1)] == target_keys
            )
            target_rows = torch.nonzero(matched, as_tuple=False).flatten() + 1
            target_frequencies[target_rows] = source_frequencies[
                positions[matched] + 1
            ].to(target_frequencies.dtype)
            remapped[frequency_key] = target_frequencies
            remapped.pop(feature_key)
            logger.info(
                "Reused %d pretrained numeric PLR frequencies; initialized %d downstream frequencies",
                int(matched.sum()),
                int((~matched).sum()),
            )
    remapped = {
        key: value
        for key, value in remapped.items()
        if key in expected and expected[key].shape == value.shape
    }
    missing_layers = [key for key in expected if key.startswith("encoder.layers.") and key.endswith(".weight") and key not in remapped]
    if missing_layers:
        raise ValueError(f"Pretrained encoder architecture mismatch: {len(missing_layers)} layer weights could not be loaded; first={missing_layers[0]}")
    incompatible = model.load_state_dict(remapped, strict=False)
    return list(incompatible.missing_keys), list(incompatible.unexpected_keys)


def apply_fine_tune_mode(model: torch.nn.Module, mode: str) -> None:
    """Configure full fine-tuning or a frozen-encoder semantic probe."""
    if mode == "full":
        model.requires_grad_(True)
        model.component_embedding.weight.requires_grad_(False)
        return
    if mode == "frozen_encoder":
        model.requires_grad_(False)
        model.prediction_head.state_projection.requires_grad_(True)
        return
    raise ValueError("fine_tune_mode must be 'full' or 'frozen_encoder'")


__all__ = [
    "apply_fine_tune_mode",
    "load_prediction_checkpoint",
    "load_state_dict",
    "restore_deepspeed_buffers",
    "save_model_safetensors",
]
