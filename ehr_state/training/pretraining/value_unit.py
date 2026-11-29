from __future__ import annotations

import math
import random

import torch
from torch.utils.data import Dataset


class ValueUnitDataset(Dataset):
    """Groups equivalent unit renderings of the same reference-scale quantity.

    Each input record must provide ``family_id``, ``quantity_id``, ``item_id``,
    ``unit_id``, ``raw_value``, and ``reference_value``. Conversion into the
    reference scale is a preprocessing responsibility, so conversion provenance
    remains auditable outside the model.
    """

    def __init__(
        self,
        records: list[dict],
        *,
        quantities_per_family: int = 4,
        renderings_per_quantity: int = 2,
        groups_per_family: int = 1,
        seed: int = 0,
    ) -> None:
        if quantities_per_family < 2 or renderings_per_quantity < 2:
            raise ValueError("VU needs at least two quantities and two Code/unit renderings")
        self.quantities_per_family = int(quantities_per_family)
        self.renderings_per_quantity = int(renderings_per_quantity)
        self.groups_per_family = int(groups_per_family)
        self.seed = int(seed)
        self.epoch = 0
        self.finite = bool(records and "rows" in records[0])
        self.items = records if self.finite else None
        if self.finite:
            for item in records:
                rows = item["rows"]
                quantities = {int(r["quantity_id"]) for r in rows}
                if (
                    len(rows) != self.quantities_per_family * self.renderings_per_quantity
                    or len(quantities) != self.quantities_per_family
                    or {int(r["family_id"]) for r in rows} != {int(item["family_id"])}
                    or any(
                        sum(r["quantity_id"] == q for r in rows) != self.renderings_per_quantity
                        for q in quantities
                    )
                ):
                    raise ValueError("Invalid finite VU item shape")
            records = [row for item in records for row in item["rows"]]
        grouped: dict[int, dict[int, list[dict]]] = {}
        required = {
            "family_id",
            "quantity_id",
            "item_id",
            "unit_id",
            "raw_value",
            "reference_value",
        }
        for row in records:
            missing = required - row.keys()
            if missing:
                raise KeyError(f"VU record is missing fields: {sorted(missing)}")
            if not math.isfinite(float(row["raw_value"])) or not math.isfinite(
                float(row["reference_value"])
            ):
                raise ValueError("VU values must be finite")
            if float(row["reference_value"]) <= 0:
                raise ValueError("VU reference values must be positive for log-distance targets")
            grouped.setdefault(int(row["family_id"]), {}).setdefault(
                int(row["quantity_id"]), []
            ).append(row)
        for quantities in grouped.values():
            for rows in quantities.values():
                if len({(int(r["item_id"]), int(r["unit_id"])) for r in rows}) != len(rows):
                    raise ValueError("Duplicate Code/unit rendering of a VU quantity")
                if not all(
                    math.isclose(
                        float(r["reference_value"]),
                        float(rows[0]["reference_value"]),
                        rel_tol=1e-9,
                        abs_tol=0,
                    )
                    for r in rows
                ):
                    raise ValueError("VU quantity renderings have different reference values")
        self.families = {
            family: {
                quantity: rows
                for quantity, rows in quantities.items()
                if len(rows) >= self.renderings_per_quantity
            }
            for family, quantities in grouped.items()
        }
        self.families = {
            family: quantities
            for family, quantities in self.families.items()
            if len(quantities) >= self.quantities_per_family
        }
        self.family_ids = sorted(self.families)
        if not self.family_ids:
            raise ValueError("No VU family has enough quantities and unit renderings")

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.items) if self.finite else len(self.family_ids) * self.groups_per_family

    def __getitem__(self, index: int) -> dict:
        if index < 0 or index >= len(self):
            raise IndexError(index)
        if self.finite:
            return self.items[index]
        family_id = self.family_ids[index // self.groups_per_family]
        rng = random.Random(f"{self.seed}:{self.epoch}:{index}:{family_id}")
        quantities = rng.sample(sorted(self.families[family_id]), self.quantities_per_family)
        rows = []
        for quantity_id in quantities:
            candidates = self.families[family_id][quantity_id]
            by_item = {}
            for row in candidates:
                by_item.setdefault(int(row["item_id"]), []).append(row)
            if len(by_item) >= 2:
                # Spend the existing two-rendering budget on cross-Code supervision.
                items = rng.sample(sorted(by_item), 2)
                renderings = [rng.choice(by_item[item]) for item in items]
                remaining = [r for r in candidates if r not in renderings]
                renderings.extend(rng.sample(remaining, self.renderings_per_quantity - 2))
            else:
                renderings = rng.sample(candidates, self.renderings_per_quantity)
            rows.extend(renderings)
        return {"rows": rows}


def collate_value_unit(groups: list[dict]) -> dict[str, torch.Tensor | int]:
    rows = [row for group in groups for row in group["rows"]]
    return {
        "item_ids": torch.tensor([row["item_id"] for row in rows], dtype=torch.long),
        "unit_ids": torch.tensor([row["unit_id"] for row in rows], dtype=torch.long),
        "numeric_values": torch.tensor([row["raw_value"] for row in rows], dtype=torch.float32),
        "reference_values": torch.tensor(
            [row["reference_value"] for row in rows], dtype=torch.float32
        ),
        "quantity_ids": torch.tensor([row["quantity_id"] for row in rows], dtype=torch.long),
        "family_ids": torch.tensor([row["family_id"] for row in rows], dtype=torch.long),
        "group_count": len(groups),
    }


__all__ = ["ValueUnitDataset", "collate_value_unit"]
