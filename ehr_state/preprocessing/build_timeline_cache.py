"""Standardize and tokenize the joint MIMIC-IV/eICU event cache.

Diagnoses enter Layer 1 at their availability boundary. The shared tokenizer
retains base token IDs and appends train-only diagnosis codes.
"""

from __future__ import annotations

import argparse
import bisect
import csv
import fcntl
import gzip
import hashlib
import json
import math
import os
from collections import Counter, defaultdict
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm

from ehr_state.config import DATA_CONFIGS, TRAIN_CONFIG, load_paths
from ehr_state.datasets.mimic_iv.dataset import build_timeline_rows, event_available_time
from ehr_state.datasets.mimic_iv.event_context import age_at_time, event_context
from ehr_state.datasets.mimic_iv.event_mapping import MIMICIVStringConvertor

AUX = {
    "labtypeid",
    "labresulttext",
    "labmeasurenamesystem",
    "labmeasurenameinterface",
    "drugivadmixture",
    "prn",
    "routeadmin",
    "frequency",
    "infusionrate",
    "volumeoffluid",
    "drugamount",
    "patientweight",
    "loadingdose",
}
BLOCKED = {"edstays", "icustays"}
DIAGNOSES = {"diagnosis", "diagnoses_icd"}
STRINGS = [
    "dataset",
    "subject_id",
    "encounter_id",
    "stay_id",
    "sequence_id",
    "split",
    "source_file",
    "source_event_type",
    "itemid",
    "description",
    "code",
    "raw_value",
    "text_value",
    "unit",
    "category",
    "kind",
]
SCHEMA = pa.schema(
    [(k, pa.string()) for k in STRINGS]
    + [
        ("time", pa.timestamp("us")),
        ("time_offset_minutes", pa.float64()),
        ("numeric_value", pa.float64()),
        ("source_order", pa.int64()),
        ("anchor_year", pa.int32()),
        ("timeline_block_index", pa.int32()),
        ("available_time", pa.timestamp("us")),
    ]
)
CFG = {}
MAPPING = None
PEOPLE = {}
EICU_DISCHARGE = {}
EICU_DIAGNOSES = {}
MIMIC_TITLES = {}
SPLITS = {}
CONTEXTS = {}
TOKENS = {}
EDGES = {}


def clean(value):
    return "" if value is None else str(value).strip()


def norm(value):
    return " ".join(clean(value).split())


def rows(path: str) -> Iterator[dict[str, str]]:
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8", newline="") as handle:
        yield from csv.DictReader(handle)


def read_json(path: str):
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def file_signature(path: str) -> list[int]:
    info = os.stat(path)
    return [info.st_size, info.st_mtime_ns]


def parquet_paths(directory: str) -> list[str]:
    return sorted(
        os.path.join(directory, name) for name in os.listdir(directory) if name.endswith(".parquet")
    )


def atomic_json(path, obj):
    path = os.fspath(path)
    temp = os.fspath(path) + ".tmp"
    with open(temp, "w", encoding="utf-8") as handle:
        json.dump(obj, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    os.replace(temp, path)


def atomic_parquet(path, table, metadata):
    path = os.fspath(path)
    temp = os.path.splitext(path)[0] + ".tmp"
    table = table.replace_schema_metadata({b"cache": json.dumps(metadata).encode()})
    pq.write_table(table, temp, compression="zstd")
    os.replace(temp, path)


class Catalog:
    def __init__(self, path, index_mapping):
        data = read_json(os.fspath(path))
        self.index = {"eicu": defaultdict(set), "mimic_iv": defaultdict(set)}
        self.domains = defaultdict(set)
        self.lab = defaultdict(set)
        for ds, description, category in [
            ("eicu", "raw_description", "domain"),
            ("mimic_iv", "description", "OMOP"),
        ]:
            for r in data[ds]:
                d, c, u = (
                    clean(r[description]),
                    clean(r["code"]) or clean(r[description]),
                    clean(r["unit"]),
                )
                key = ("", norm(d).casefold()) if ds == "eicu" else (r["source_event_type"], d)
                self.index[ds][key].add((c, u))
                self.domains[(ds, key, c, u)].add(clean(r[category]))
        self.eicu_codes = {c for values in self.index["eicu"].values() for c, u in values}
        self.eicu_diagnoses = defaultdict(set)
        for row in data["eicu"]:
            code = clean(row["code"])
            if row.get("domain") == "condition_occurrence" and len(code.split()) == 1:
                self.eicu_diagnoses[norm(row["raw_description"]).casefold()].add(code)
        for r in data["labevents_item_lookup"]:
            self.lab[(r["itemid"], clean(r["unit"]))].add(
                clean(r["code"]) or clean(r["description"])
            )
        self.converter = MIMICIVStringConvertor(str(index_mapping))

    def resolve(self, ds, source, description, code, unit, original_category=""):
        key = ("", norm(description).casefold()) if ds == "eicu" else (source, description)
        candidates = self.index[ds].get(key, set())
        if not candidates:
            possible = (
                {c.strip() for c in code.split(";")} & self.eicu_codes if ds == "eicu" else set()
            )
            if len(possible) == 1:
                return norm(next(iter(possible))), norm(unit), norm(original_category)
            raise ValueError(f"Unmapped clinical item: {ds} {source} {description!r} {unit!r}")
        if ds == "eicu":
            exact = {(c, u) for c, u in candidates if u == unit}
            byunit = {(c, u) for c, u in candidates if u.casefold() == unit.casefold()}
            if not byunit and unit:
                byunit = {(c, u) for c, u in candidates if not u}
            chosen = exact if len(exact) == 1 else byunit or candidates
            codes, units = {c for c, u in chosen}, {u for c, u in chosen}
            if len(codes) != 1:
                raise ValueError(f"Ambiguous eICU code: {description}")
            c = next(iter(codes))
            u = next(iter(units)) if len(units) == 1 and next(iter(units)) else unit
        elif len(candidates) == 1:
            c, default_unit = next(iter(candidates))
            u = unit or default_unit
            chosen = candidates
        else:
            exact = {(c, u) for c, u in candidates if c == code and u == unit}
            byunit = {(c, u) for c, u in candidates if u == unit}
            bycode = {(c, u) for c, u in candidates if c == code}
            chosen = exact if len(exact) == 1 else byunit if len(byunit) == 1 else bycode
            if len(chosen) == 1:
                c, u = next(iter(chosen))
                u = unit or u
            elif len({c for c, u in candidates}) == 1 and unit:
                chosen = candidates
                c, u = next(iter(candidates))[0], unit
            else:
                raise ValueError(f"Ambiguous MIMIC code: {source} {description} {unit}")
        domains = set().union(*(self.domains[(ds, key, a, b)] for a, b in chosen)) - {""}
        category = next(iter(domains)) if len(domains) == 1 else ""
        return norm(c), norm(u), category


def initialize(config, tokens=False, eicu_diagnoses=None):
    global CFG, MAPPING, PEOPLE, SPLITS, CONTEXTS, TOKENS, EDGES
    global EICU_DISCHARGE, EICU_DIAGNOSES, MIMIC_TITLES
    CFG = config
    MAPPING = Catalog(config["catalog"], config["mimic_raw"])
    PEOPLE, EICU_DISCHARGE = {}, {}
    for row in rows(config["eicu_patients"]):
        stay = row["patientunitstayid"]
        PEOPLE[stay] = (row["uniquepid"], row["patienthealthsystemstayid"])
        EICU_DISCHARGE[stay] = row["unitdischargeoffset"]
    EICU_DIAGNOSES = eicu_diagnoses or {}
    if eicu_diagnoses is not None:
        MIMIC_TITLES = {
            (row["icd_code"].strip().replace(".", ""), row["icd_version"]): row["long_title"]
            for row in rows(config["mimic_diagnosis_dictionary"])
        }
    SPLITS, CONTEXTS = {}, {}
    for split in ("train", "val", "test"):
        for r in rows(os.path.join(config["mimic_splits"], f"{split}.csv")):
            key = ("mimic_iv", r.get("subject_id") or r["patient_id"])
            assert key not in SPLITS, key
            SPLITS[key] = split
        for r in rows(os.path.join(config["eicu_splits"], f"{split}.csv")):
            key = ("eicu", r["patient_id"])
            if key in SPLITS:
                raise ValueError("Duplicate eICU patient split assignment")
            SPLITS[key] = split
        for r in rows(os.path.join(config["eicu_tasks"], split, "pretraining.csv")):
            key = ("eicu", r["patient_id"])
            if SPLITS.get(key) != split:
                raise ValueError("eICU context disagrees with the fixed patient split")
            stay = r["icustay_id"]
            assert stay not in CONTEXTS, stay
            assert stay in PEOPLE and PEOPLE[stay][0] == r["patient_id"], stay
            CONTEXTS[stay] = (float(r["context_begin"]), float(r["context_end"]))
    if tokens:
        directory = os.path.join(os.fspath(config["output"]), "tokens")
        TOKENS = {
            (r["code"], r["value_token"], r["unit"]): int(r["id"])
            for r in rows(config["token_dictionary"])
            if r["kind"] != "special"
        }
        EDGES = {
            (r["code"], r["unit"]): r["edges"]
            for r in read_json(os.path.join(directory, "numeric_bins.json"))
        }


def classify(value):
    value = clean(value)
    if not value or value.lower() in {"none", "null", "nan"}:
        return "empty", None, ""
    try:
        number = float(value)
        if math.isfinite(number):
            return "numeric", number, ""
    except ValueError:
        pass
    return "text", None, norm(value)


def individual_blocks(block: dict, audit: Counter):
    """Expand legacy grouped records without inheriting their time/admission."""
    items = json.loads(block["items"]) if isinstance(block["items"], str) else block["items"]
    if not isinstance(items, list):
        raise ValueError("Grouped Timeline items must be a list")
    source = block["file_name"]
    for item in items:
        timestamp, encounter = event_context(source, item)
        if timestamp is None and source not in {"patients", "diagnoses_icd"}:
            audit["missing_item_time:" + source] += 1
        if not encounter and source not in {"patients", "diagnosis"}:
            audit["missing_item_admission:" + source] += 1
        if timestamp is not None and timestamp.isoformat(sep=" ") != clean(block["starttime"]):
            audit["corrected_block_time:" + source] += 1
        if encounter != clean(block["hadm_id"]).removesuffix(".0"):
            audit["corrected_block_admission:" + source] += 1
        yield dict(file_name=source, starttime=timestamp, hadm_id=encounter, items=[item])


def retained_blocks(blocks, audit):
    for index, block in enumerate(blocks):
        source = block["file_name"]
        if source in BLOCKED:
            audit["excluded_block:" + source] += 1
            continue
        for event in individual_blocks(block, audit):
            yield index, event


def standard_file(ds, path):
    source_id = os.path.splitext(os.path.basename(path))[0]
    output, audit = [], Counter()
    diagnosis_rows, diagnosis_keys = [], set()
    if ds == "eicu":
        person, encounter = PEOPLE.get(source_id, ("", ""))
        # Keep unindexed stays in layer 1 but never silently assign them to train.
        subject = person or f"unlinked-stay-{source_id}"
        split = SPLITS.get((ds, person), "unassigned")
        for index, r in enumerate(pq.read_table(path).to_pylist()):
            description = clean(r["item"])
            if description in AUX:
                audit["excluded_auxiliary:" + description] += 1
                continue
            offset = float(r["time"])
            if not math.isfinite(offset):
                raise ValueError(f"Invalid offset in {path}")
            code, unit, category = MAPPING.resolve(
                ds, "", description, clean(r["code"]), clean(r["unit"]), clean(r["category"])
            )
            kind, number, text = classify(r["value"])
            output.append(
                dict(
                    dataset=ds,
                    subject_id=subject,
                    encounter_id=encounter,
                    stay_id=source_id,
                    sequence_id=f"eicu:stay:{source_id}",
                    split=split,
                    source_file=source_id,
                    source_event_type="timeline",
                    itemid="",
                    description=description,
                    code=code,
                    raw_value=clean(r["value"]),
                    text_value=text,
                    unit=unit,
                    category=category,
                    kind=kind,
                    time=None,
                    time_offset_minutes=offset,
                    numeric_value=number,
                    source_order=index,
                )
            )
        for diagnosis_id, offset_text, description in EICU_DIAGNOSES.get(source_id, ()):
            codes = MAPPING.eicu_diagnoses.get(norm(description).casefold(), set())
            if len(codes) != 1:
                audit["eicu_diagnosis_unmapped_or_ambiguous"] += 1
                continue
            try:
                offset = float(offset_text)
                discharge = float(EICU_DISCHARGE.get(source_id, ""))
            except ValueError:
                audit["eicu_diagnosis_invalid_offset"] += 1
                continue
            if not math.isfinite(offset) or not math.isfinite(discharge) or offset > discharge:
                audit["eicu_diagnosis_invalid_offset"] += 1
                continue
            code = next(iter(codes))
            key = (code, offset)
            if key in diagnosis_keys:
                audit["duplicate_diagnoses"] += 1
                continue
            diagnosis_keys.add(key)
            diagnosis_rows.append(
                dict(
                    dataset=ds,
                    subject_id=subject,
                    encounter_id=encounter,
                    stay_id=source_id,
                    sequence_id=f"eicu:stay:{source_id}",
                    split=split,
                    source_file=source_id,
                    source_event_type="diagnosis",
                    itemid=diagnosis_id,
                    description=description,
                    code=code,
                    raw_value="",
                    text_value="",
                    unit="",
                    category="condition_occurrence",
                    kind="empty",
                    time_offset_minutes=offset,
                )
            )
    else:
        split = SPLITS.get((ds, source_id), "unassigned")
        order = 0
        blocks = pq.read_table(path).to_pylist()
        admissions, ed_stays = {}, {}
        for block in blocks:
            source = block["file_name"]
            if source not in {"admissions", "edstays"}:
                continue
            items = (
                json.loads(block["items"]) if isinstance(block["items"], str) else block["items"]
            )
            for item in items:
                start, admission = event_context(source, item)
                end = clean(item.get("dischtime" if source == "admissions" else "outtime"))
                if not end or end.casefold() in {"nan", "none", "nat", "null"} or start is None:
                    continue
                boundary = datetime.fromisoformat(end)
                if boundary < start:
                    continue
                if source == "admissions":
                    admissions[admission] = boundary
                else:
                    ed_stays[clean(item.get("stay_id")).removesuffix(".0")] = (admission, boundary)
        for block_index, block in retained_blocks(blocks, audit):
            source = block["file_name"]
            timestamp = block["starttime"]
            encounter = block["hadm_id"]
            item = block["items"][0]
            extracted = []
            if source in DIAGNOSES:
                if source == "diagnosis":
                    encounter, timestamp = ed_stays.get(
                        clean(item.get("stay_id")).removesuffix(".0"), (encounter, None)
                    )
                else:
                    timestamp = admissions.get(encounter)
                if timestamp is None:
                    audit["mimic_diagnosis_no_availability_boundary"] += 1
                    continue
                version = clean(item.get("icd_version")).removesuffix(".0")
                raw_code = clean(item.get("icd_code")).replace(".", "")
                title = MIMIC_TITLES.get((raw_code, version)) or (
                    clean(item.get("icd_title")) if source == "diagnosis" else ""
                )
                if not raw_code or version not in {"9", "10"} or not title:
                    audit["mimic_diagnosis_missing_code_or_description"] += 1
                    continue
                point = 4 if version == "9" and raw_code.startswith("E") else 3
                dotted = (
                    raw_code
                    if len(raw_code) <= point
                    else raw_code[:point] + "." + raw_code[point:]
                )
                code = ("ICD9CM/" if version == "9" else "ICD10CM/") + dotted
                key = (encounter or clean(item.get("stay_id")), code, timestamp)
                if key in diagnosis_keys:
                    audit["duplicate_diagnoses"] += 1
                    continue
                diagnosis_keys.add(key)
                diagnosis_rows.append(
                    dict(
                        dataset=ds,
                        subject_id=source_id,
                        encounter_id=encounter,
                        stay_id="",
                        sequence_id=f"mimic_iv:{source_id}:hadm:{encounter}" if encounter else "",
                        split=split,
                        source_file=source_id,
                        source_event_type=source,
                        itemid="",
                        description=title,
                        code=code,
                        raw_value="",
                        text_value="",
                        unit="",
                        category="condition_occurrence",
                        kind="empty",
                        time=timestamp,
                        timeline_block_index=block_index,
                        available_time=timestamp,
                    )
                )
                continue
            if source in {"labevents", "chartevents", "outputevents"}:
                for item in block["items"]:
                    itemid = clean(item.get("itemid"))
                    description = MAPPING.converter._item_indexes[source].get(itemid)
                    value = next(
                        (
                            clean(item.get(k))
                            for k in ("valuenum", "value")
                            if clean(item.get(k)).lower() not in {"", "nan", "none"}
                        ),
                        None,
                    )
                    if not description or value is None:
                        audit["missing_description_or_value:" + source] += 1
                        continue
                    unit = clean(item.get("valueuom"))
                    codes = (
                        MAPPING.lab.get((itemid, unit), set()) if source == "labevents" else set()
                    )
                    extracted.append(
                        (
                            description,
                            value,
                            unit,
                            itemid,
                            next(iter(codes)) if len(codes) == 1 else "",
                        )
                    )
            else:
                extracted = [
                    (clean(r["Item"]), clean(r["Value"]), clean(r["Unit"]), "", "")
                    for r in build_timeline_rows(block, MAPPING.converter)
                ]
            available = event_available_time(timestamp, item) if timestamp is not None else None
            for description, value, unit, itemid, original_code in extracted:
                code, unit, category = MAPPING.resolve(ds, source, description, original_code, unit)
                kind, number, text = classify(value)
                output.append(
                    dict(
                        dataset=ds,
                        subject_id=source_id,
                        encounter_id=encounter,
                        stay_id="",
                        sequence_id=f"mimic_iv:{source_id}:hadm:{encounter}" if encounter else "",
                        split=split,
                        source_file=source_id,
                        source_event_type=source,
                        itemid=itemid,
                        description=description,
                        code=code,
                        raw_value=value,
                        anchor_year=(
                            int(block["items"][0]["anchor_year"]) if source == "patients" else None
                        ),
                        text_value=text,
                        unit=unit,
                        category=category,
                        kind=kind,
                        time=timestamp,
                        time_offset_minutes=None,
                        numeric_value=number,
                        source_order=order,
                        timeline_block_index=-1 if source == "patients" else block_index,
                        available_time=available,
                    )
                )
                order += 1
    # Retain the legacy chronological tie order: ordinary events come first.
    next_order = max((row["source_order"] for row in output), default=-1) + 1
    for order, row in enumerate(diagnosis_rows, next_order):
        row["source_order"] = order
    output.extend(diagnosis_rows)
    audit[f"{ds}_diagnosis_events"] += len(diagnosis_rows)
    audit["events"] = len(output)
    audit["source_files"] = 1
    return output, audit


def standard_job(job):
    ds, part, files = job
    target = os.path.join(os.fspath(CFG["output"]), "events", f"{ds}.{part:05}.parquet")
    # Atomic file with embedded metadata is both data and completion checkpoint.
    if os.path.exists(target):
        metadata = json.loads(pq.read_metadata(target).metadata[b"cache"])
        assert metadata["fingerprint"] == CFG["fingerprint"]
        return metadata["audit"]
    records, audit = [], Counter()
    for path, size, mtime in files:
        stat = os.stat(path)
        assert (stat.st_size, stat.st_mtime_ns) == (size, mtime), path
        batch, counts = standard_file(ds, path)
        records.extend(batch)
        audit.update(counts)
    table = pa.Table.from_pylist(records, schema=SCHEMA)
    metadata = {"fingerprint": CFG["fingerprint"], "files": files, "audit": dict(audit)}
    atomic_parquet(target, table, metadata)
    return dict(audit)


def eligible_records(path):
    """Time-sort and isolate admissions; attach person metadata per MIMIC admission."""
    records = pq.read_table(path).to_pylist()
    groups, demographics, audit = defaultdict(list), defaultdict(list), Counter()
    diagnoses_by_sequence = defaultdict(list)
    for r in records:
        if r["split"] == "unassigned":
            audit["excluded_unassigned"] += 1
            continue
        if r["source_event_type"] in DIAGNOSES:
            diagnoses_by_sequence[r["sequence_id"]].append(r)
            continue
        if r["dataset"] == "eicu":
            bounds = CONTEXTS.get(r["stay_id"])
            if bounds is None or not bounds[0] <= r["time_offset_minutes"] <= bounds[1]:
                audit["excluded_outside_pretraining_context"] += 1
                continue
        elif r["source_event_type"] == "patients":
            demographics[r["subject_id"]].append(r)
            continue
        elif not r["encounter_id"] or r["time"] is None:
            audit["excluded_no_admission_or_time"] += 1
            continue
        groups[r["sequence_id"]].append(r)
    audit["excluded_diagnosis_without_existing_sequence"] += sum(
        len(rows) for seq, rows in diagnoses_by_sequence.items() if seq not in groups
    )
    for seq, events in sorted(groups.items()):
        events.extend(diagnoses_by_sequence.get(seq, ()))
        is_mimic = events[0]["dataset"] == "mimic_iv"
        timekey = "time" if is_mimic else "time_offset_minutes"
        first = min(r[timekey] for r in events)
        if is_mimic:
            for r in demographics[events[0]["subject_id"]]:
                attached = dict(
                    r, sequence_id=seq, encounter_id=events[0]["encounter_id"], time=first
                )
                if r["description"] == "Age" and r["kind"] == "numeric":
                    attached["numeric_value"] = age_at_time(
                        r["numeric_value"], r["anchor_year"], first
                    )
                    audit["corrected_age_at_sequence_start"] += (
                        attached["numeric_value"] != r["numeric_value"]
                    )
                events.append(attached)
                audit["attached_person_events"] += 1
        events.sort(key=lambda r: (r[timekey], r["source_order"]))
        for r in events:
            r["time_offset_minutes"] = (
                (r["time"] - first).total_seconds() / 60 if is_mimic else r["time_offset_minutes"]
            )
        yield seq, events, audit
        audit = Counter()
    if audit:
        yield "", [], audit


FREQ_SCHEMA = pa.schema(
    [
        ("code", pa.string()),
        ("unit", pa.string()),
        ("kind", pa.string()),
        ("value", pa.string()),
        ("count", pa.int64()),
    ]
)


def fit_job(path):
    target = os.path.join(os.fspath(CFG["output"]), "tokens/fit", os.path.basename(path))
    if os.path.exists(target):
        metadata = json.loads(pq.read_metadata(target).metadata[b"cache"])
        if metadata["fingerprint"] != CFG["fingerprint"]:
            raise ValueError("Train histogram checkpoint fingerprint mismatch")
        return
    frequencies = Counter()
    for _seq, records, _audit in eligible_records(path):
        for r in records:
            if r["split"] == "train":
                value = repr(r["numeric_value"]) if r["kind"] == "numeric" else r["text_value"]
                kind = "diagnosis" if r["source_event_type"] in DIAGNOSES else r["kind"]
                frequencies[(r["code"], r["unit"], kind, value)] += 1
    table = pa.Table.from_pylist(
        [dict(zip(FREQ_SCHEMA.names, (*key, n), strict=True)) for key, n in frequencies.items()],
        schema=FREQ_SCHEMA,
    )
    atomic_parquet(target, table, {"fingerprint": CFG["fingerprint"]})


def quantiles(hist):
    ordered = sorted(hist.items())
    values = np.array([v for v, n in ordered])
    counts = np.array([n for v, n in ordered], dtype=np.int64).cumsum()
    edges = []
    for q in np.arange(1, 10) / 10:
        pos = (int(counts[-1]) - 1) * q
        lo, hi = math.floor(pos), math.ceil(pos)
        a, b = values[np.searchsorted(counts, [lo, hi], side="right")]
        edges.append(float(a + (b - a) * (pos - lo)))
    return edges


def fit_dictionary(config):
    directory = os.path.join(os.fspath(config["output"]), "tokens")
    if os.path.exists(os.path.join(directory, "vocab_complete.json")):
        marker = read_json(os.path.join(directory, "vocab_complete.json"))
        if marker["fingerprint"] != config["fingerprint"]:
            raise ValueError("Vocabulary fingerprint mismatch")
        if file_signature(config["token_dictionary"]) != marker["dictionary_signature"]:
            raise ValueError("Token dictionary changed after fitting")
        if file_signature(os.path.join(directory, "numeric_bins.json")) != marker["bins_signature"]:
            raise ValueError("Numeric bins changed after fitting")
        return
    numeric, literals, diagnosis_counts = defaultdict(Counter), Counter(), Counter()
    for path in tqdm(parquet_paths(os.path.join(directory, "fit")), desc="merge train frequencies"):
        for r in pq.read_table(path).to_pylist():
            if r["kind"] == "diagnosis":
                diagnosis_counts[(r["code"], "[NONE]", "")] += r["count"]
            elif r["kind"] == "numeric":
                numeric[(r["code"], r["unit"])][float(r["value"])] += r["count"]
            else:
                if r["kind"] == "text" and r["value"] == "[NONE]":
                    raise ValueError("Literal text collides with empty-value marker")
                literals[
                    (r["code"], r["value"] if r["kind"] == "text" else "[NONE]", r["unit"])
                ] += r["count"]
    tokens, kinds, bins = (
        Counter(literals),
        {key: "empty" if key[1] == "[NONE]" else "text" for key in literals},
        [],
    )
    for (code, unit), hist in tqdm(sorted(numeric.items()), desc="fit train deciles"):
        edges = quantiles(hist)
        counts = [0] * 10
        for value, n in hist.items():
            i = bisect.bisect_left(edges, value)
            key = (code, f"[Q{i}]", unit)
            assert key not in literals, "Numeric marker collides with literal text"
            tokens[key] += n
            kinds[key] = "numeric"
            counts[i] += n
        bins.append(dict(code=code, unit=unit, edges=edges, counts=counts))
    ordered_tokens = sorted(tokens) + sorted(diagnosis_counts.keys() - tokens.keys())
    for key, count in diagnosis_counts.items():
        tokens[key] += count
        kinds.setdefault(key, "empty")
    atomic_json(os.path.join(directory, "numeric_bins.json"), bins)
    target = config["token_dictionary"]
    os.makedirs(os.path.dirname(target) or ".", exist_ok=True)
    temp = os.path.splitext(target)[0] + ".tmp"
    with open(temp, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id", "code", "value_token", "unit", "kind", "count"])
        writer.writerow([0, "", "[PAD]", "", "special", 0])
        writer.writerow([1, "", "[UNK]", "", "special", 0])
        for i, key in enumerate(ordered_tokens, 2):
            writer.writerow([i, *key, kinds[key], tokens[key]])
    os.replace(temp, target)
    atomic_json(
        os.path.join(directory, "vocab_complete.json"),
        dict(
            fingerprint=config["fingerprint"],
            vocabulary_size=len(tokens) + 2,
            train_events=sum(tokens.values()),
            numeric_pairs=len(bins),
            dictionary_signature=file_signature(target),
            bins_signature=file_signature(os.path.join(directory, "numeric_bins.json")),
        ),
    )


TOKEN_SCHEMA = pa.schema(
    [
        (k, pa.string())
        for k in ["dataset", "subject_id", "encounter_id", "stay_id", "sequence_id", "split"]
    ]
    + [
        ("time", pa.timestamp("us")),
        ("time_offset_minutes", pa.float64()),
        ("token_id", pa.int32()),
        ("numeric_value", pa.float64()),
        ("category", pa.string()),
        ("source_order", pa.int64()),
    ]
)


def encode_job(path):
    directory = os.path.join(os.fspath(CFG["output"]), "tokens")
    target = os.path.join(directory, "events", os.path.basename(path))
    index_path = os.path.join(
        directory, "indices", os.path.splitext(os.path.basename(path))[0] + ".json"
    )
    if os.path.exists(target) and os.path.exists(index_path):
        metadata = json.loads(pq.read_metadata(target).metadata[b"cache"])
        index_payload = read_json(index_path)
        if (
            metadata["fingerprint"] != CFG["fingerprint"]
            or index_payload.get("fingerprint") != CFG["fingerprint"]
        ):
            raise ValueError("Encoded shard checkpoint fingerprint mismatch")
        return index_payload["audit"]
    output, index, audit = [], [], Counter()
    for seq, records, excluded in eligible_records(path):
        audit.update(excluded)
        if not records:
            continue
        start = len(output)
        for r in records:
            if r["kind"] == "numeric":
                edges = EDGES.get((r["code"], r["unit"]))
                value = (
                    "[Q_UNK]"
                    if edges is None
                    else f"[Q{bisect.bisect_left(edges, r['numeric_value'])}]"
                )
            else:
                value = r["text_value"] if r["kind"] == "text" else "[NONE]"
            token_id = TOKENS.get((r["code"], value, r["unit"]), 1)
            audit["events:" + r["split"]] += 1
            audit["unknown:" + r["split"]] += token_id == 1
            if r["split"] == "train":
                assert token_id != 1, "Training token absent from train vocabulary"
            output.append({k: token_id if k == "token_id" else r[k] for k in TOKEN_SCHEMA.names})
        r = records[0]
        index.append(
            dict(
                sequence_id=seq,
                dataset=r["dataset"],
                subject_id=r["subject_id"],
                split=r["split"],
                encounter_id=r["encounter_id"],
                stay_id=r["stay_id"],
                file="events/" + os.path.basename(target),
                row_start=start,
                row_count=len(records),
            )
        )
        audit["sequences:" + r["split"]] += 1
    atomic_parquet(
        target,
        pa.Table.from_pylist(output, schema=TOKEN_SCHEMA),
        {"fingerprint": CFG["fingerprint"]},
    )
    atomic_json(
        index_path, dict(fingerprint=CFG["fingerprint"], sequences=index, audit=dict(audit))
    )
    return dict(audit)


def run_jobs(function, jobs, config, label, tokens=False, eicu_diagnoses=None):
    totals = Counter()
    with ProcessPoolExecutor(
        max_workers=config["workers"],
        initializer=initialize,
        initargs=(config, tokens, eicu_diagnoses),
    ) as executor:
        for result in tqdm(
            executor.map(function, jobs, chunksize=1), total=len(jobs), desc=label, unit="shards"
        ):
            if result:
                totals.update(result)
    return dict(totals)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=TRAIN_CONFIG)
    parser.add_argument("--mimic-config", default=DATA_CONFIGS["mimic_iv"])
    parser.add_argument("--eicu-config", default=DATA_CONFIGS["eicu"])
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--files-per-shard", type=int, default=64)
    parser.add_argument(
        "--limit", type=int, default=0, help="Smoke test only; use a separate output directory"
    )
    parser.add_argument("--stage", choices=["standardize", "tokenize", "all"], default="all")
    args = parser.parse_args()
    if args.workers < 1 or args.files_per_shard < 1 or args.limit < 0:
        parser.error("workers and files-per-shard must be positive; limit must be nonnegative")
    mimic = load_paths(args.mimic_config, "mimic_iv")
    joint = load_paths(args.config, "joint_timeline")
    eicu = load_paths(args.eicu_config, "eicu")
    config = {
        "mimic_raw": mimic["raw"],
        "mimic_timeline": mimic["timeline"],
        "mimic_splits": mimic["splits"],
        "catalog": joint["catalog"],
        "token_dictionary": joint["token_dictionary"],
        "eicu_timeline": eicu["timeline"],
        "eicu_tasks": eicu["tasks"],
        "eicu_splits": eicu["splits"],
        "eicu_raw": eicu["raw"],
    }
    out = os.path.dirname(joint["adapter"])
    config.update(output=out, workers=args.workers)
    config["eicu_patients"] = os.path.join(config["eicu_raw"], "patient.csv.gz")
    config["eicu_diagnosis_table"] = os.path.join(config["eicu_raw"], "diagnosis.csv.gz")
    config["mimic_diagnosis_dictionary"] = os.path.join(
        config["mimic_raw"], "hosp/d_icd_diagnoses.csv.gz"
    )
    sources = {
        ds: config[key] for ds, key in (("mimic_iv", "mimic_timeline"), ("eicu", "eicu_timeline"))
    }
    from ehr_state.datasets.mimic_iv import dataset, event_mapping
    from ehr_state.datasets.mimic_iv import event_context as context_module

    inputs = [
        config["catalog"],
        config["eicu_patients"],
        config["eicu_diagnosis_table"],
        config["mimic_diagnosis_dictionary"],
        __file__,
        dataset.__file__,
        event_mapping.__file__,
        context_module.__file__,
    ]
    inputs.extend(
        os.path.join(config["mimic_raw"], path)
        for path in (
            "hosp/d_labitems.csv.gz",
            "hosp/d_icd_procedures.csv.gz",
            "icu/d_items.csv.gz",
        )
    )
    for split in ("train", "val", "test"):
        inputs.extend(
            (
                os.path.join(config["mimic_splits"], f"{split}.csv"),
                os.path.join(config["eicu_splits"], f"{split}.csv"),
                os.path.join(config["eicu_tasks"], split, "pretraining.csv"),
            )
        )
    signatures = {path: file_signature(path) for path in inputs}
    config["fingerprint"] = hashlib.sha256(
        json.dumps([signatures, args.limit, args.files_per_shard], sort_keys=True).encode()
    ).hexdigest()
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, ".build.lock"), "a", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest_path = os.path.join(out, "manifest.json")
        if not os.path.exists(manifest_path) and any(
            os.path.exists(os.path.join(out, layer)) for layer in ("events", "tokens")
        ):
            raise FileExistsError(
                "Choose a new output directory for the integrated timeline builder"
            )
        if os.path.exists(manifest_path):
            manifest = read_json(manifest_path)
            assert manifest["fingerprint"] == config["fingerprint"], (
                "Inputs or builder changed: use a new cache directory"
            )
            for ds, files in manifest["sources"].items():
                for path, size, mtime in tqdm(files, desc="verify " + ds, unit="files"):
                    stat = os.stat(path)
                    assert (stat.st_size, stat.st_mtime_ns) == (size, mtime), path
        else:
            inventories = {}
            for ds, root in sources.items():
                paths = parquet_paths(root)
                if not paths:
                    raise ValueError(f"No preprocessed patient files for {ds}")
                if args.limit:
                    paths = paths[: args.limit]
                inventories[ds] = []
                for p in tqdm(paths, desc="inventory " + ds, unit="files"):
                    stat = os.stat(p)
                    inventories[ds].append([str(p), stat.st_size, stat.st_mtime_ns])
            manifest = dict(
                fingerprint=config["fingerprint"],
                signatures=signatures,
                sources=inventories,
                scope="eICU: existing pretraining contexts/splits. MIMIC: existing patient splits, one sequence per nonempty hadm_id; no unassigned patients used for training.",
                schema_version=3,
                files_per_shard=args.files_per_shard,
                smoke_limit=args.limit,
            )
            atomic_json(manifest_path, manifest)
        atomic_json(os.path.join(out, "config.json"), config)
        print("Output:", out, "fingerprint:", config["fingerprint"], flush=True)
        os.makedirs(os.path.join(out, "events"), exist_ok=True)
        jobs = [
            (ds, i // args.files_per_shard, files[i : i + args.files_per_shard])
            for ds, files in manifest["sources"].items()
            for i in range(0, len(files), args.files_per_shard)
        ]
        if args.stage in {"standardize", "all"}:
            eicu_diagnoses = defaultdict(list)
            for row in rows(config["eicu_diagnosis_table"]):
                eicu_diagnoses[row["patientunitstayid"]].append(
                    (row["diagnosisid"], row["diagnosisoffset"], row["diagnosisstring"])
                )
            audit = run_jobs(
                standard_job, jobs, config, "layer 1 standardize", eicu_diagnoses=eicu_diagnoses
            )
            del eicu_diagnoses
            assert audit["source_files"] == sum(
                len(files) for files in manifest["sources"].values()
            )
            atomic_json(
                os.path.join(out, "events/complete.json"),
                dict(fingerprint=config["fingerprint"], shards=len(jobs), audit=audit),
            )
            print("Layer 1 complete:", audit, flush=True)
        if args.stage in {"tokenize", "all"}:
            assert os.path.exists(os.path.join(out, "events/complete.json")), (
                "Complete layer 1 first"
            )
            paths = parquet_paths(os.path.join(out, "events"))
            assert len(paths) == len(jobs)
            for sub in ("fit", "events", "indices"):
                os.makedirs(os.path.join(out, "tokens", sub), exist_ok=True)
            run_jobs(fit_job, paths, config, "layer 2 train histograms")
            fit_dictionary(config)
            audit = run_jobs(encode_job, paths, config, "layer 2 encode", tokens=True)
            vocabulary = read_json(os.path.join(out, "tokens/vocab_complete.json"))
            assert audit.get("events:train", 0) == vocabulary["train_events"]
            target = os.path.join(out, "tokens/sequence_index.csv")
            with open((os.path.splitext(target)[0] + ".tmp"), "w", newline="") as handle:
                writer = csv.DictWriter(
                    handle,
                    fieldnames=[
                        "sequence_id",
                        "dataset",
                        "subject_id",
                        "split",
                        "encounter_id",
                        "stay_id",
                        "file",
                        "row_start",
                        "row_count",
                    ],
                )
                writer.writeheader()
                seen = set()
                indices = os.path.join(out, "tokens/indices")
                for filename in sorted(os.listdir(indices)):
                    if not filename.endswith(".json"):
                        continue
                    for r in read_json(os.path.join(indices, filename))["sequences"]:
                        assert r["sequence_id"] not in seen
                        seen.add(r["sequence_id"])
                        writer.writerow(r)
            os.replace((os.path.splitext(target)[0] + ".tmp"), target)
            atomic_json(
                os.path.join(out, "tokens/complete.json"),
                dict(fingerprint=config["fingerprint"], audit=audit, sequences=len(seen)),
            )
            print("Layer 2 complete:", audit, flush=True)


if __name__ == "__main__":
    main()
