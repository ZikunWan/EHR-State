from __future__ import annotations

import filecmp
import hashlib
import json
import os
from glob import glob
from tempfile import TemporaryDirectory

import torch
from safetensors.torch import load_file, save_file

from ehr_state.config import EVAL_CONFIG, load_paths


def save_model_safetensors(
    state_dict: dict[str, torch.Tensor], path: str | os.PathLike[str]
) -> None:
    """Write one portable BF16 model file from a full state dict."""
    tensors = {
        name: tensor.detach().cpu().to(torch.bfloat16).contiguous()
        if tensor.is_floating_point()
        else tensor.detach().cpu().contiguous()
        for name, tensor in state_dict.items()
    }
    save_file(tensors, str(path))


NUMERIC_FEATURE_KEYS = "encoder.embedding.numeric_embedding.feature_keys"


def component_metadata_sha256(metadata: dict) -> str:
    """Fingerprint the component IDs and numeric feature order expected by the encoder."""
    keys = ("component_vocab", "component_vocab_size", "numeric_feature_keys")
    payload = json.dumps({key: metadata[key] for key in keys}, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()


def export_best_model(checkpoint: str, directory: str, component_metadata: dict) -> None:
    """Export the frozen 2048-dimensional encoder without dataset-derived assets."""
    source = os.path.join(checkpoint, "model.safetensors")
    settings = read_checkpoint_config(checkpoint)["model"]
    state = load_file(source)
    keys = settings.pop("numeric_feature_keys")
    if keys != component_metadata["numeric_feature_keys"] or not torch.equal(
        state[NUMERIC_FEATURE_KEYS], torch.as_tensor(keys, dtype=torch.long)
    ):
        raise ValueError("Checkpoint and component metadata disagree on numeric feature order")

    tensors = {
        name: value
        for name, value in state.items()
        if name.startswith("encoder.") and name != NUMERIC_FEATURE_KEYS
    }
    settings.pop("label_projection", None)
    settings.pop("patient_embedding_dim", None)
    settings["architectures"] = ["EHREncoder"]
    settings["component_metadata_sha256"] = component_metadata_sha256(component_metadata)

    parent = os.path.dirname(os.path.abspath(directory))
    os.makedirs(parent, exist_ok=True)
    with TemporaryDirectory(dir=parent) as staging:
        ready = os.path.join(staging, "encoder")
        os.mkdir(ready)
        save_file(tensors, os.path.join(ready, "model.safetensors"))
        with open(os.path.join(ready, "config.json"), "w", encoding="utf-8") as handle:
            json.dump(settings, handle, indent=2)
            handle.write("\n")
        try:
            os.rename(ready, directory)
        except OSError:
            if not os.path.isdir(directory):
                raise
            names = {"model.safetensors", "config.json"}
            if set(os.listdir(directory)) != names or not all(
                filecmp.cmp(os.path.join(ready, name), os.path.join(directory, name), shallow=False)
                for name in names
            ):
                raise FileExistsError(
                    f"Refusing to replace a different model export in {directory}"
                ) from None


def restore_deepspeed_buffers(
    state_dict: dict[str, torch.Tensor], checkpoint_dir: str | os.PathLike[str]
) -> dict[str, torch.Tensor]:
    """Restore buffers that DeepSpeed's FP32 consolidation casts to float."""
    directory = os.fspath(checkpoint_dir)
    candidates = sorted(glob(os.path.join(directory, "mp_rank_*_model_states.pt")))
    if not candidates:
        candidates = sorted(glob(os.path.join(directory, "zero_pp_rank_*_model_states.pt")))
    if not candidates:
        raise FileNotFoundError(f"DeepSpeed model state missing in {directory}")
    model_state_path = candidates[0]
    payload = torch.load(model_state_path, map_location="cpu", weights_only=False)
    module = payload["module"]
    for name in payload["buffer_names"]:
        state_dict[name] = module[name]
    return state_dict


def read_checkpoint_config(directory: str) -> dict:
    """Read the model and run settings from a checkpoint or run directory."""
    with open(os.path.join(directory, "config.json"), encoding="utf-8") as handle:
        model = json.load(handle)
    run = model.pop("run") if "run" in model else {}
    return {**run, "model": model}


def load_model_config(
    path: str | os.PathLike[str] | None = None, *, paths: str = EVAL_CONFIG
) -> dict:
    """Read the architecture alongside the configured or supplied checkpoint."""
    if path is None:
        path = load_paths(paths, "model")["checkpoint"]
    directory = os.path.abspath(path if os.path.isdir(path) else os.path.dirname(path))
    while True:
        if os.path.isfile(os.path.join(directory, "config.json")):
            return read_checkpoint_config(directory)["model"]
        parent = os.path.dirname(directory)
        if directory == parent:
            raise FileNotFoundError(f"No config.json for checkpoint {path}")
        directory = parent


def load_checkpoint_weights(
    path: str | os.PathLike[str] | None = None, *, paths: str = EVAL_CONFIG
) -> dict[str, torch.Tensor]:
    """Read the configured model, or load an explicitly supplied checkpoint or selector."""
    if path is None:
        path = load_paths(paths, "model")["checkpoint"]
    path = os.fspath(path)
    if os.path.basename(path) in {"latest", "best"} and os.path.isfile(path):
        with open(path, encoding="utf-8") as handle:
            path = os.path.join(os.path.dirname(path) or ".", handle.read().strip())
    if os.path.isdir(path):
        for filename in ("model.safetensors", "model.safetensors.index.json", "model.pt"):
            candidate = os.path.join(path, filename)
            if os.path.isfile(candidate):
                return load_checkpoint_weights(candidate)
        from deepspeed.utils.zero_to_fp32 import (
            get_fp32_state_dict_from_zero_checkpoint,
        )

        state = get_fp32_state_dict_from_zero_checkpoint(
            str(os.path.dirname(path) or "."), tag=os.path.basename(path)
        )
        return restore_deepspeed_buffers(state, path)
    if path.endswith(".safetensors.index.json"):
        with open(path, encoding="utf-8") as handle:
            shards = set(json.load(handle)["weight_map"].values())
        state = {}
        for filename in sorted(shards):
            state.update(load_file(os.path.join(os.path.dirname(path), filename)))
        return state
    if os.path.splitext(path)[1] == ".safetensors":
        return load_file(str(path))
    state = torch.load(path, map_location="cpu", weights_only=False)
    for key in ("model", "module"):
        if key in state:
            return state[key]
    return state


__all__ = [
    "export_best_model",
    "load_checkpoint_weights",
    "load_model_config",
    "read_checkpoint_config",
    "restore_deepspeed_buffers",
    "save_model_safetensors",
]
