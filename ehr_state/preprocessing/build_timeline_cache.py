"""Two-layer, resumable MIMIC-IV/eICU cache. Fit token artifacts on train only.

Layer 1 retains raw values and source identity. Layer 2 stores one row per event,
with encounter-local sequence IDs, token IDs and row-range sequence indexes.
This is a sharded Parquet cache, not the trainer's monolithic torch checkpoint.
"""

from __future__ import annotations

import argparse
import bisect
import csv
import fcntl
import gzip
import json
import math
import os
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm

from ehr_state.datasets.mimic_iv.dataset import build_timeline_rows
from ehr_state.datasets.mimic_iv.event_context import age_at_time, event_context
from ehr_state.datasets.mimic_iv.event_mapping import MIMICIVStringConvertor
from ehr_state.utils import file_signature, glob_paths, matches_signature, read_text, write_text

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
BLOCKED = {"diagnosis", "diagnoses_icd", "edstays", "icustays"}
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
    ]
)
CFG = {}
MAPPING = None
PEOPLE = {}
SPLITS = {}
CONTEXTS = {}
TOKENS = {}
EDGES = {}


def clean(value):
    return "" if value is None else str(value).strip()


def norm(value):
    return " ".join(clean(value).split())


def rows(path):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", newline="") as handle:
        return list(csv.DictReader(handle))


def atomic_json(path, obj):
    path = os.fspath(path)
    temp = os.fspath(path) + ".tmp"
    write_text(temp, json.dumps(obj, ensure_ascii=False, indent=2) + "\n")
    os.replace(temp, path)


def atomic_parquet(path, table, metadata):
    path = os.fspath(path)
    temp = (os.path.splitext(path)[0] + ".tmp")
    table = table.replace_schema_metadata({b"cache": json.dumps(metadata).encode()})
    pq.write_table(table, temp, compression="zstd")
    os.replace(temp, path)


class Catalog:
    def __init__(self, path, index_mapping):
        data = json.loads(read_text(os.fspath(path)))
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


def initialize(config, tokens=False):
    global CFG, MAPPING, PEOPLE, SPLITS, CONTEXTS, TOKENS, EDGES
    CFG = config
    root = os.fspath(config["workspace_root"])
    MAPPING = Catalog(config["catalog"], os.path.join(root, "mimic-iv-3.1_tabular/index_mapping"))
    PEOPLE = {
        r["patientunitstayid"]: (r["uniquepid"], r["patienthealthsystemstayid"])
        for r in rows(config["eicu_patients"])
    }
    SPLITS, CONTEXTS = {}, {}
    for split in ("train", "val", "test"):
        for r in rows(os.path.join(root, f"input/metadata/splits/mimic_iv/{split}.csv")):
            key = ("mimic_iv", r["patient_id"])
            assert key not in SPLITS, key
            SPLITS[key] = split
        for r in rows(os.path.join(root, f"input/tasks/pretraining/eicu/indices/sample_info_{split}.csv")):
            key = ("eicu", r["patient_id"])
            assert key not in SPLITS or SPLITS[key] == split, key
            SPLITS[key] = split
            stay = r["icustay_id"]
            assert stay not in CONTEXTS, stay
            assert stay in PEOPLE and PEOPLE[stay][0] == r["patient_id"], stay
            CONTEXTS[stay] = (float(r["context_begin"]), float(r["context_end"]))
    if tokens:
        directory = os.path.join(os.fspath(config["output"]), "layer2")
        TOKENS = {
            (r["code"], r["value_token"], r["unit"]): int(r["id"])
            for r in rows(os.path.join(directory, "token_dictionary.csv"))
            if r["kind"] != "special"
        }
        EDGES = {
            (r["code"], r["unit"]): r["edges"]
            for r in json.loads(read_text(os.path.join(directory, "numeric_bins.json")))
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
        if timestamp is None and source != "patients":
            audit["missing_item_time:" + source] += 1
        if not encounter and source != "patients":
            audit["missing_item_admission:" + source] += 1
        if timestamp is not None and timestamp.isoformat(sep=" ") != clean(block["starttime"]):
            audit["corrected_block_time:" + source] += 1
        if encounter != clean(block["hadm_id"]).removesuffix(".0"):
            audit["corrected_block_admission:" + source] += 1
        yield dict(file_name=source, starttime=timestamp, hadm_id=encounter, items=[item])


def retained_blocks(path, audit):
    for block in pq.read_table(path).to_pylist():
        source = block["file_name"]
        if source in BLOCKED:
            audit["excluded_block:" + source] += 1
            continue
        yield from individual_blocks(block, audit)


def standard_file(ds, path):
    source_id = os.path.splitext(os.path.basename(path))[0]
    output, audit = [], Counter()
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
    else:
        split = SPLITS.get((ds, source_id), "unassigned")
        order = 0
        for block in retained_blocks(path, audit):
            source = block["file_name"]
            timestamp = block["starttime"]
            encounter = block["hadm_id"]
            extracted = []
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
                    )
                )
                order += 1
    audit["events"] = len(output)
    audit["source_files"] = 1
    return output, audit


def standard_job(job):
    ds, part, files = job
    target = os.path.join(os.fspath(CFG["output"]), "layer1", f"{ds}.{part:05}.parquet")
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
    for r in records:
        if r["split"] == "unassigned":
            audit["excluded_unassigned"] += 1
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
    for seq, events in sorted(groups.items()):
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
    target = os.path.join(os.fspath(CFG["output"]), "layer2/fit", os.path.basename(path))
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
                frequencies[(r["code"], r["unit"], r["kind"], value)] += 1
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
    directory = os.path.join(os.fspath(config["output"]), "layer2")
    if os.path.exists(os.path.join(directory, "vocab_complete.json")):
        marker = json.loads(read_text(os.path.join(directory, "vocab_complete.json")))
        if marker["fingerprint"] != config["fingerprint"]:
            raise ValueError("Vocabulary fingerprint mismatch")
        assert matches_signature(os.path.join(directory, "token_dictionary.csv"), marker.get("dictionary_signature"))
        assert matches_signature(os.path.join(directory, "numeric_bins.json"), marker.get("bins_signature"))
        return
    numeric, literals = defaultdict(Counter), Counter()
    for path in tqdm(sorted(glob_paths(os.path.join(directory, "fit"), "*.parquet")), desc="merge train frequencies"):
        for r in pq.read_table(path).to_pylist():
            if r["kind"] == "numeric":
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
    atomic_json(os.path.join(directory, "numeric_bins.json"), bins)
    target = os.path.join(directory, "token_dictionary.csv")
    temp = (os.path.splitext(target)[0] + ".tmp")
    with open(temp, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id", "code", "value_token", "unit", "kind", "count"])
        writer.writerow([0, "", "[PAD]", "", "special", 0])
        writer.writerow([1, "", "[UNK]", "", "special", 0])
        for i, (key, n) in enumerate(sorted(tokens.items()), 2):
            writer.writerow([i, *key, kinds[key], n])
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
    directory = os.path.join(os.fspath(CFG["output"]), "layer2")
    target = os.path.join(directory, "events", os.path.basename(path))
    index_path = os.path.join(directory, "indices", os.path.splitext(os.path.basename(path))[0] + ".json")
    if os.path.exists(target) and os.path.exists(index_path):
        metadata = json.loads(pq.read_metadata(target).metadata[b"cache"])
        index_payload = json.loads(read_text(index_path))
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


def run_jobs(function, jobs, config, label, tokens=False):
    totals = Counter()
    with ProcessPoolExecutor(
        max_workers=config["workers"], initializer=initialize, initargs=(config, tokens)
    ) as executor:
        for result in tqdm(
            executor.map(function, jobs, chunksize=1), total=len(jobs), desc=label, unit="shards"
        ):
            if result:
                totals.update(result)
    return dict(totals)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--workspace-root",
        required=True,
        help="Root containing input/ and mimic-iv-3.1_tabular/index_mapping/",
    )
    parser.add_argument(
        "--eicu-patients", required=True, help="Original eICU patient.csv or patient.csv.gz"
    )
    parser.add_argument("--catalog", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--files-per-shard", type=int, default=64)
    parser.add_argument(
        "--limit", type=int, default=0, help="Smoke test only; use a separate output directory"
    )
    parser.add_argument("--stage", choices=["standardize", "tokenize", "all"], default="all")
    args = parser.parse_args()
    if args.workers < 1 or args.files_per_shard < 1 or args.limit < 0:
        parser.error("workers and files-per-shard must be positive; limit must be nonnegative")
    root = os.path.realpath(args.workspace_root)
    config = vars(args).copy()
    out = os.fspath(args.output)
    os.makedirs(out, exist_ok=True)
    lock = open(os.path.join(out, ".build.lock"), "a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    sources = {
        "eicu": os.path.join(root, "input/tables/eicu/timeline/patients"),
        "mimic_iv": os.path.join(root, "input/tables/mimic_iv/timeline/patients_ehr"),
    }
    from ehr_state.datasets.mimic_iv import dataset, event_mapping
    from ehr_state.datasets.mimic_iv import event_context as context_module

    signatures = {
        str(p): file_signature(p)
        for p in [
            os.fspath(args.catalog),
            __file__,
            os.fspath(dataset.__file__),
            os.fspath(event_mapping.__file__),
            os.fspath(context_module.__file__),
            os.fspath(args.eicu_patients),
        ]
    }
    mapping_dir = os.path.join(root, "mimic-iv-3.1_tabular/index_mapping")
    for directory, _, filenames in os.walk(mapping_dir):
        for name in filenames:
            path = os.path.join(directory, name)
            if os.path.isfile(path):
                signatures[path] = file_signature(path)
    for split in ("train", "val", "test"):
        for p in [
            os.path.join(root, f"input/metadata/splits/mimic_iv/{split}.csv"),
            os.path.join(root, f"input/tasks/pretraining/eicu/indices/sample_info_{split}.csv"),
        ]:
            signatures[str(p)] = file_signature(p)
    config["fingerprint"] = json.dumps(
        [
            signatures,
            {
                k: config[k]
                for k in (
                    "workspace_root",
                    "eicu_patients",
                    "catalog",
                    "limit",
                    "files_per_shard",
                )
            },
        ],
        sort_keys=True,
    )
    manifest_path = os.path.join(out, "manifest.json")
    if os.path.exists(manifest_path):
        manifest = json.loads(read_text(manifest_path))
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
            paths = sorted(glob_paths(root, "*.parquet"))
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
            schema_version=2,
            files_per_shard=args.files_per_shard,
            smoke_limit=args.limit,
        )
        atomic_json(manifest_path, manifest)
    atomic_json(os.path.join(out, "resolved_config.json"), config)
    print("Output:", out, "fingerprint:", config["fingerprint"], flush=True)
    os.makedirs(os.path.join(out, "layer1"), exist_ok=True)
    jobs = [
        (ds, i // args.files_per_shard, files[i : i + args.files_per_shard])
        for ds, files in manifest["sources"].items()
        for i in range(0, len(files), args.files_per_shard)
    ]
    if args.stage in {"standardize", "all"}:
        audit = run_jobs(standard_job, jobs, config, "layer 1 standardize")
        assert audit["source_files"] == sum(len(files) for files in manifest["sources"].values())
        atomic_json(
            os.path.join(out, "layer1/complete.json"),
            dict(fingerprint=config["fingerprint"], shards=len(jobs), audit=audit),
        )
        print("Layer 1 complete:", audit, flush=True)
    if args.stage in {"tokenize", "all"}:
        assert os.path.exists(os.path.join(out, "layer1/complete.json")), "Complete layer 1 first"
        paths = sorted(glob_paths(os.path.join(out, "layer1"), "*.parquet"))
        assert len(paths) == len(jobs)
        for sub in ("fit", "events", "indices"):
            os.makedirs(os.path.join(out, "layer2", sub), exist_ok=True)
        run_jobs(fit_job, paths, config, "layer 2 train histograms")
        fit_dictionary(config)
        audit = run_jobs(encode_job, paths, config, "layer 2 encode", tokens=True)
        vocabulary = json.loads(read_text(os.path.join(out, "layer2/vocab_complete.json")))
        assert audit.get("events:train", 0) == vocabulary["train_events"]
        target = os.path.join(out, "layer2/sequence_index.csv")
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
            for path in sorted(glob_paths(os.path.join(out, "layer2/indices"), "*.json")):
                for r in json.loads(read_text(path))["sequences"]:
                    assert r["sequence_id"] not in seen
                    seen.add(r["sequence_id"])
                    writer.writerow(r)
        os.replace((os.path.splitext(target)[0] + ".tmp"), target)
        atomic_json(
            os.path.join(out, "layer2/complete.json"),
            dict(fingerprint=config["fingerprint"], audit=audit, sequences=len(seen)),
        )
        print("Layer 2 complete:", audit, flush=True)


if __name__ == "__main__":
    main()
