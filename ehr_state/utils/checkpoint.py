from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors.torch import save_file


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


def resolved_model_config(path: Path) -> dict:
    """Read the architecture recorded alongside a checkpoint or in its run directory."""
    directory = path if path.is_dir() else path.parent
    for parent in (directory, *directory.parents):
        resolved = parent / "resolved_config.json"
        if resolved.is_file():
            return json.loads(resolved.read_text()).get("model", {})
    return {}


__all__ = ["resolved_model_config", "restore_deepspeed_buffers", "save_model_safetensors"]
