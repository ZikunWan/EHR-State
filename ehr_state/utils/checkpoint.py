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


def resolved_model_config(path: str) -> dict:
    """Read the architecture recorded alongside a checkpoint or in its run directory."""
    directory = os.path.abspath(path if os.path.isdir(path) else os.path.dirname(path))
    while True:
        resolved = os.path.join(directory, "resolved_config.json")
        if os.path.isfile(resolved):
            return json.loads(read_text(resolved)).get("model", {})
        parent = os.path.dirname(directory)
        if directory == parent:
            return {}
        directory = parent


def load_checkpoint_weights(path: str | os.PathLike[str]) -> dict[str, torch.Tensor]:
    """Read model tensors from a saved epoch, a checkpoint file, or a selector."""
    path = os.fspath(path)
    if os.path.basename(path) in {"latest", "best"} and os.path.isfile(path):
        path = os.path.join((os.path.dirname(path) or "."), read_text(path).strip())
    if os.path.isdir(path):
        local = os.path.join(path, "model.pt")
        if os.path.isfile(local):
            path = local
        else:
            from deepspeed.utils.zero_to_fp32 import get_fp32_state_dict_from_zero_checkpoint

            state = get_fp32_state_dict_from_zero_checkpoint(
                str(os.path.dirname(path) or "."), tag=os.path.basename(path)
            )
            return restore_deepspeed_buffers(state, path)
    if os.path.splitext(path)[1] == ".safetensors":
        return load_file(str(path))
    state = torch.load(path, map_location="cpu", weights_only=False)
    return state.get("model", state.get("module", state))


__all__ = [
    "load_checkpoint_weights",
    "resolved_model_config",
    "restore_deepspeed_buffers",
    "save_model_safetensors",
]
