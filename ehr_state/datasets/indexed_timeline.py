"""Read canonical patient windows from a verified, columnar memory map."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch


class IndexedTimelineWindows:
    """Derived cache only: patient order and event order match the source adapter."""

    DTYPES = dict(event_ids="int32", type_ids="uint8", times="float64",
                  numeric_values="float64", numeric_mask="uint8")

    def __init__(self, directory, *, source_directory, expected_identity):
        self.directory = Path(directory)
        metadata = json.loads((self.directory / "complete.json").read_text())
        if metadata["source_cache_identity"] != expected_identity:
            raise ValueError("Indexed windows belong to a different patient/split/vocabulary cache")
        for name, signature in metadata["signatures"].items():
            stat = (self.directory / name).stat()
            if [stat.st_size, stat.st_mtime_ns] != signature:
                raise ValueError(f"Indexed window file changed after verification: {name}")
        self.offsets = np.load(self.directory / "offsets.npy", mmap_mode="r")
        adapter = torch.load(Path(source_directory) / "adapter.pt", map_location="cpu", weights_only=False)
        self.components = np.asarray(adapter["event_components"], dtype=np.int64)
        self.arrays = {
            key: np.memmap(self.directory / f"{key}.bin", mode="r", dtype=dtype,
                           shape=(metadata["events"],))
            for key, dtype in self.DTYPES.items()
        }

    def __len__(self):
        return len(self.offsets) - 1

    def get_window(self, index, start, stop):
        length = int(self.offsets[index + 1] - self.offsets[index])
        if not 0 <= start < stop <= length:
            raise IndexError("Patient window exceeds the verified sequence")
        left = int(self.offsets[index]) + start
        right = int(self.offsets[index]) + stop
        # Copy just the requested window; callers may create writable Torch views.
        sample = {key: value[left:right].copy() for key, value in self.arrays.items()}
        components = self.components[sample["event_ids"]]
        sample.update(item_ids=components[:, 0], unit_ids=components[:, 1],
                      value_text_ids=components[:, 2])
        return sample

    def __getitem__(self, index):
        return self.get_window(index, 0, int(self.offsets[index + 1] - self.offsets[index]))
