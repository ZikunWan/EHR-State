from __future__ import annotations

import filecmp
import json
import os
import shutil
from glob import glob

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


def export_best_model(checkpoint: str, directory: str, component_metadata: dict) -> None:
    """Export a validation-selected model and the component IDs used by its weights."""
    source = os.path.join(checkpoint, "model.safetensors")
    settings = read_checkpoint_config(checkpoint)["model"]
    weights = os.path.join(directory, "model.safetensors")
    config = os.path.join(directory, "config.json")
    metadata = os.path.join(directory, "component_metadata.json")
    os.makedirs(directory, exist_ok=True)
    if os.path.exists(metadata):
        with open(metadata, encoding="utf-8") as handle:
            previous = json.load(handle)
        if any(previous.get(key) != value for key, value in component_metadata.items()):
            raise FileExistsError(f"Different component vocabulary already exists in {directory}")
    if os.path.exists(weights) or os.path.exists(config):
        if not (
            os.path.isfile(weights)
            and filecmp.cmp(source, weights, shallow=False)
            and (
                not os.path.exists(config) or read_checkpoint_config(directory)["model"] == settings
            )
        ):
            raise FileExistsError(f"Refusing to replace a different model export in {directory}")
    else:
        with open(source, "rb") as fin, open(weights, "xb") as fout:
            try:
                shutil.copyfileobj(fin, fout)
            except BaseException:
                os.unlink(weights)
                raise
    for path, payload in ((metadata, component_metadata), (config, settings)):
        if not os.path.exists(path):
            with open(path, "x", encoding="utf-8") as handle:
                try:
                    json.dump(payload, handle, indent=2)
                    handle.write("\n")
                except BaseException:
                    os.unlink(path)
                    raise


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
