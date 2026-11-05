from __future__ import annotations

import json
import os

import torch
from safetensors.torch import load_file, save_file

from ehr_state.utils import glob_paths, read_text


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


def restore_deepspeed_buffers(
    state_dict: dict[str, torch.Tensor], checkpoint_dir: str | os.PathLike[str]
) -> dict[str, torch.Tensor]:
    """Restore buffers that DeepSpeed's FP32 consolidation casts to float."""
    directory = os.fspath(checkpoint_dir)
    candidates = sorted(glob_paths(directory, "mp_rank_*_model_states.pt"))
    if not candidates:
        candidates = sorted(glob_paths(directory, "zero_pp_rank_*_model_states.pt"))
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
    model = json.loads(read_text(os.path.join(directory, "config.json")))
    run = model.pop("run") if "run" in model else {}
    return {**run, "model": model}


def load_model_config(path: str) -> dict:
    """Read the architecture recorded alongside a checkpoint or in its run directory."""
    directory = os.path.abspath(path if os.path.isdir(path) else os.path.dirname(path))
    while True:
        if os.path.isfile(os.path.join(directory, "config.json")):
            return read_checkpoint_config(directory)["model"]
        parent = os.path.dirname(directory)
        if directory == parent:
            raise FileNotFoundError(f"No config.json for checkpoint {path}")
        directory = parent


def load_checkpoint_weights(path: str | os.PathLike[str]) -> dict[str, torch.Tensor]:
    """Read model tensors from a saved epoch, a checkpoint file, or a selector."""
    path = os.fspath(path)
    if os.path.basename(path) in {"latest", "best"} and os.path.isfile(path):
        path = os.path.join((os.path.dirname(path) or "."), read_text(path).strip())
    if os.path.isdir(path):
        for filename in ("model.safetensors", "model.safetensors.index.json", "model.pt"):
            candidate = os.path.join(path, filename)
            if os.path.isfile(candidate):
                return load_checkpoint_weights(candidate)
        from deepspeed.utils.zero_to_fp32 import get_fp32_state_dict_from_zero_checkpoint

        state = get_fp32_state_dict_from_zero_checkpoint(
            str(os.path.dirname(path) or "."), tag=os.path.basename(path)
        )
        return restore_deepspeed_buffers(state, path)
    if path.endswith(".safetensors.index.json"):
        shards = set(json.loads(read_text(path))["weight_map"].values())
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
    "load_checkpoint_weights",
    "load_model_config",
    "read_checkpoint_config",
    "restore_deepspeed_buffers",
    "save_model_safetensors",
]
