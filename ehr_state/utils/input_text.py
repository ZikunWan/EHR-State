"""Load validated standard-code component embeddings."""

import csv
import os
from collections import defaultdict

import torch

EMBEDDING_FORMAT = "ehr_state.standard_code_embeddings.v1"


VOCABULARIES = {
    "ATC": "ATC",
    "CPT4": "CPT4",
    "HCPCS": "HCPCS",
    "ICD10": "ICD10",
    "ICD10CM": "ICD10CM",
    "ICD10PCS": "ICD10PCS",
    "ICD9CM": "ICD9CM",
    "ICD9Proc": "ICD9PROC",
    "LOINC": "LOINC",
    "RxNorm": "RxNorm",
    "RxNorm Extension": "RxNorm Extension",
    "SNOMED": "SNOMED",
}


NAMESPACE_ALIASES = {"SNOMEDCT": "SNOMED", "ICD9Proc": "ICD9PROC"}


def _code_key(namespace: str, code: str) -> tuple[str, str]:
    code = code.strip()
    return namespace, code.replace(".", "") if namespace.startswith("ICD") else code


def standard_descriptions(
    vocabulary: dict[str, int], omop_path: str, loinc_path: str
) -> dict[str, str]:
    """Resolve OMOP vocabulary names, with LOINC release names taking precedence."""
    wanted: dict[tuple[str, str], list[str]] = defaultdict(list)
    for component in vocabulary:
        namespace, separator, code = component.partition("/")
        namespace = NAMESPACE_ALIASES.get(namespace, namespace)
        if separator and namespace in VOCABULARIES.values():
            wanted[_code_key(namespace, code)].append(component)
    names: dict[tuple[str, str], tuple[tuple[bool, bool], str]] = {}
    with open(omop_path, encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file, delimiter="\t", quoting=csv.QUOTE_NONE):
            namespace = VOCABULARIES.get(row["vocabulary_id"])
            if namespace is None:
                continue
            key = _code_key(namespace, row["concept_code"])
            if key in wanted and (name := " ".join(row["concept_name"].split())):
                rank = (not row["invalid_reason"], row["standard_concept"] == "S")
                previous = names.get(key)
                if previous is None or rank > previous[0]:
                    names[key] = rank, name
    with open(loinc_path, encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            key = ("LOINC", row["LOINC_NUM"])
            if key in wanted and (name := " ".join(row["LONG_COMMON_NAME"].split())):
                names[key] = (True, True), name
    return {
        component: names[key][1]
        for key, components in wanted.items()
        if key in names
        for component in components
    }


def _validate_standard_texts(descriptions: dict[str, str], vocabulary: dict[str, int]) -> None:
    if not isinstance(descriptions, dict) or not descriptions:
        raise ValueError(
            "Standard-code embeddings require the vocabulary descriptions used to encode them"
        )
    for code, description in descriptions.items():
        if (
            code not in vocabulary
            or not isinstance(description, str)
            or not description.strip()
            or description.partition("|")[0].strip() == code
            or description.strip().casefold() == "[description unavailable]"
        ):
            raise ValueError(f"Expected a standard vocabulary description for {code}")


def load_standard_embeddings(path: str, adapter_path: str, metadata: dict) -> torch.Tensor:
    """Load a replacement matrix tied to this adapter and its original component IDs."""
    payload = torch.load(path, map_location="cpu", weights_only=False)
    report = payload.get("report", {})
    stat = os.stat(adapter_path)
    if (
        report.get("format") != EMBEDDING_FORMAT
        or report.get("adapter_signature") != [stat.st_size, stat.st_mtime_ns]
        or payload.get("component_vocab") != metadata["component_vocab"]
    ):
        raise ValueError(f"Standard-code embeddings do not match adapter {adapter_path}: {path}")
    _validate_standard_texts(payload.get("descriptions"), metadata["component_vocab"])
    matrix = payload["embedding_matrix"]
    if matrix.ndim != 2 or matrix.size(0) != int(metadata["component_vocab_size"]):
        raise ValueError(f"Invalid standard-code embedding shape in {path}: {tuple(matrix.shape)}")
    return matrix.float()
