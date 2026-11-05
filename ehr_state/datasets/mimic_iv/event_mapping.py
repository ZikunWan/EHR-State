from __future__ import annotations

import copy
import os
from typing import Any

import pandas as pd

Item = dict[str, Any]


def safe_read(value: Any) -> Any:
    """Return an empty string for missing scalar values and stringify numbers."""
    if isinstance(value, list):
        return value
    if value is None:
        return ""
    if isinstance(value, str):
        return "" if value.strip().lower() in {"nan", "none"} else value
    if pd.isna(value):
        return ""
    if isinstance(value, (float, int)):
        return str(value)
    return value


def _read_index_csv(path: str, required_columns: tuple[str, ...]) -> pd.DataFrame:
    frame = pd.read_csv(path, dtype=str)
    missing_columns = sorted(set(required_columns) - set(frame.columns))
    if missing_columns:
        raise ValueError(f"Missing columns in {path}: {missing_columns}")
    return frame


def _clean_text(value: Any) -> str | None:
    if value is None or pd.isna(value):
        return None
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none"}:
        return None
    return text


def _load_icd_index(path: str) -> dict[str, dict[str, str]]:
    frame = _read_index_csv(path, ("icd_code", "icd_version", "long_title"))
    index: dict[str, dict[str, str]] = {}
    for icd_code, icd_version, long_title in frame[
        ["icd_code", "icd_version", "long_title"]
    ].itertuples(index=False, name=None):
        code = _clean_text(icd_code)
        version = _clean_text(icd_version)
        title = _clean_text(long_title)
        if code and version and title:
            index.setdefault(version, {})[code] = title
    return index


def _load_item_index(path: str) -> dict[str, str]:
    frame = _read_index_csv(path, ("itemid", "label"))
    index: dict[str, str] = {}
    for item_id, label in frame[["itemid", "label"]].itertuples(index=False, name=None):
        source_code = _clean_text(item_id)
        description = _clean_text(label)
        if source_code and description:
            index[source_code] = description
    return index


def _load_concept_index(path: str) -> dict[str, str]:
    source_column = "itemid (omop_source_code)"
    vocabulary_column = "omop_vocabulary_id"
    code_column = "omop_concept_code"
    frame = _read_index_csv(path, (source_column, vocabulary_column, code_column))

    index: dict[str, str] = {}
    for source_value, vocabulary_value, code_value in frame[
        [source_column, vocabulary_column, code_column]
    ].itertuples(index=False, name=None):
        source_code = _clean_text(source_value)
        vocabulary = _clean_text(vocabulary_value)
        concept_code = _clean_text(code_value)
        if source_code and concept_code:
            index[source_code] = f"{vocabulary}/{concept_code}" if vocabulary else concept_code
    return index


def _normalize_ndc(value: Any) -> str | None:
    text = _clean_text(value)
    if text is None:
        return None
    return text.split(".", 1)[0].zfill(11)


def _load_ndc_rxnorm_index(path: str) -> dict[str, list[str]]:
    frame = _read_index_csv(path, ("ndc", "canonical_rxcuis"))
    index: dict[str, list[str]] = {}
    for ndc_value, rxcui_value in frame[["ndc", "canonical_rxcuis"]].itertuples(
        index=False,
        name=None,
    ):
        ndc = _normalize_ndc(ndc_value)
        rxcui_text = _clean_text(rxcui_value)
        if ndc is None or rxcui_text is None:
            continue

        codes = []
        for rxcui in rxcui_text.split(";"):
            code = _clean_text(rxcui)
            if code:
                rxnorm_code = f"RxNorm/{code}"
                if rxnorm_code not in codes:
                    codes.append(rxnorm_code)
        if codes:
            index[ndc] = codes
    return index


class MIMICIVStringConvertor:
    """Map MIMIC-IV source identifiers to descriptions or standard codes."""

    def __init__(
        self,
        origin_data_dir: str | os.PathLike[str],
        itemid_representation: str = "description",
        concept_map_dir: str | os.PathLike[str] | None = None,
    ) -> None:
        if itemid_representation not in {"description", "code"}:
            raise ValueError(
                f"Unsupported itemid_representation={itemid_representation}. "
                "Use one of: description, code."
            )

        self.origin_data_dir = os.fspath(origin_data_dir)
        self.itemid_representation = itemid_representation
        self.concept_map_dir = os.fspath(concept_map_dir) if concept_map_dir else None
        self._item_indexes = self._load_item_indexes()
        self._icd_indexes = self._load_icd_indexes()
        self._ndc_rxnorm_index = self._load_ndc_rxnorm_index()

    def _load_item_indexes(self) -> dict[str, dict[str, str]]:
        hosp_dir = os.path.join(self.origin_data_dir, "hosp")
        icu_dir = os.path.join(self.origin_data_dir, "icu")
        sources = {
            "labevents": (os.path.join(hosp_dir, "d_labitems.csv.gz"), ("d_labitems_to_loinc",)),
            "chartevents": (os.path.join(icu_dir, "d_items.csv.gz"), ("meas_chartevents_main",)),
            "inputevents": (os.path.join(icu_dir, "d_items.csv.gz"), ("inputevents_to_rxnorm",)),
            "outputevents": (os.path.join(icu_dir, "d_items.csv.gz"), ("outputevents_to_loinc",)),
            "procedureevents": (os.path.join(icu_dir, "d_items.csv.gz"), ("proc_itemid",)),
        }

        indexes = {}
        for event_name, (source_path, concept_files) in sources.items():
            source_index = _load_item_index(source_path)
            if self.itemid_representation == "description":
                indexes[event_name] = source_index
                continue

            concept_index = {}
            if self.concept_map_dir is not None:
                for concept_file in concept_files:
                    concept_path = os.path.join(self.concept_map_dir, f"{concept_file}.csv")
                    if os.path.isfile(concept_path):
                        concept_index.update(_load_concept_index(concept_path))
            indexes[event_name] = {
                item_id: concept_index.get(item_id, f"ITEMID/{item_id}") for item_id in source_index
            }
        return indexes

    def _load_icd_indexes(
        self,
    ) -> dict[str, dict[str, dict[str, dict[str, str]]]]:
        hosp_dir = os.path.join(self.origin_data_dir, "hosp")
        return {
            "procedures_icd": {
                "procedures": _load_icd_index(os.path.join(hosp_dir, "d_icd_procedures.csv.gz")),
            },
        }

    def _load_ndc_rxnorm_index(self) -> dict[str, list[str]]:
        if self.concept_map_dir is None:
            return {}
        path = os.path.join(self.concept_map_dir, "mimic_iv_ndc_rxnorm_mapping.csv")
        return _load_ndc_rxnorm_index(path) if os.path.isfile(path) else {}

    @staticmethod
    def _lookup_icd(
        index: dict[str, dict[str, str]],
        item: Item,
    ) -> str | None:
        icd_code = safe_read(item.get("icd_code"))
        icd_version = safe_read(item.get("icd_version"))
        if not icd_code or not icd_version:
            return None
        return index.get(str(icd_version), {}).get(str(icd_code))

    def map_event_items(self, event_name: str, items: list[Item]) -> list[Item]:
        """Return event items with configured description or code fields added."""
        has_mapping = (
            event_name in self._item_indexes
            or event_name in self._icd_indexes
            or event_name == "medrecon"
        )
        if not has_mapping:
            return items

        mapped_items = copy.deepcopy(items)
        for item in mapped_items:
            if event_name in self._item_indexes:
                item_id = safe_read(item.get("itemid"))
                item["item_name"] = self._item_indexes[event_name].get(str(item_id))

            for output_name, index in self._icd_indexes.get(event_name, {}).items():
                item[output_name] = self._lookup_icd(index, item)

            if event_name == "medrecon":
                ndc = _normalize_ndc(item.get("ndc"))
                item["rxnorm_codes"] = self._ndc_rxnorm_index.get(ndc, []) if ndc else []
        return mapped_items
