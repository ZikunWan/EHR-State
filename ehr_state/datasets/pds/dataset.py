"""Read one trial of the PDS SAE benchmark."""

import os
from collections.abc import Mapping

import torch

from ehr_state.config import DATA_CONFIGS, load_paths
from ehr_state.datasets.mimic_iv.dataset import EncodedTaskDataset
from ehr_state.datasets.pds.task_info import SAE_PROTOCOL, SAE_TASK, TRIALS


class PDSDataset(EncodedTaskDataset):
    """Preserve the stored source-row ranges and forecast cutoffs."""

    @classmethod
    def from_cache(
        cls,
        cache: Mapping | str | os.PathLike[str] | None = None,
        *,
        split: str,
        trial: str | None = None,
        paths: str = DATA_CONFIGS["pds"],
        **kwargs,
    ) -> "PDSDataset":
        if cache is None:
            if trial not in TRIALS:
                raise ValueError("Choose one of the nine formal PDS trials")
            directory = load_paths(paths, "pds")["clinical"]
            cache = os.path.join(directory, trial, "task_samples.pt")
        if isinstance(cache, (str, os.PathLike)):
            cache = torch.load(cache, map_location="cpu", weights_only=False)
        metadata = cache["metadata"]
        stored_trial = str(metadata["trial_id"])
        if stored_trial not in TRIALS or (trial is not None and stored_trial != trial):
            raise ValueError("PDS cache trial does not match the selected trial")
        if (
            metadata["time_unit"] != "days"
            or metadata["task_protocol"] != SAE_PROTOCOL
            or [task["name"] for task in metadata["task_specs"]] != [SAE_TASK]
        ):
            raise ValueError("Expected an age-days PDS next-visit SAE cache")
        return cls(cache, split=split, **kwargs)
