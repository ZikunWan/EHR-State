"""Build the shared Laboratory input and pair each anchor to its first later test."""

import json
import os
from collections import defaultdict

import numpy as np
import pandas as pd

LAB_DTYPE = np.dtype(
    [("hadm", "<i4"), ("target", "<i2"), ("time", "<i8"), ("row_id", "<i8"), ("label", "i1")]
)
HOUR = 3_600_000_000_000
KEY = np.dtype([("target", "<i2"), ("time", "<i8")])


def read_json(path: str) -> dict | list:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def file_signature(path: str) -> list[int]:
    stat = os.stat(path)
    return [stat.st_size, stat.st_mtime_ns]


def matches_signature(path: str, recorded: list[int] | None) -> bool:
    current = file_signature(path)
    return recorded is None or current == recorded


def write_json(path, data):
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def log(**data):
    print(json.dumps(data, ensure_ascii=False), flush=True)


def classify(values, lower, upper):
    values, lower, upper = map(lambda a: np.asarray(a, dtype=float), (values, lower, upper))
    valid = np.isfinite(values) & np.isfinite(lower) & np.isfinite(upper) & (lower < upper)
    return np.where(valid, np.where(values < lower, 0, np.where(values > upper, 2, 1)), -1).astype(
        np.int8
    )


def pair_next(drugs, tests):
    """One first-next test per latest-medication context and target, before validity.

    Inputs concern ONE admission. Same-clock test ties have already been
    resolved by original row identity. Drug times must be sorted; their indices
    are positions in the complete patient history, including diagnoses.
    """
    if not len(drugs) or not len(tests):
        return np.empty(0, dtype=int), np.empty(0, dtype=int)
    positions = np.searchsorted(drugs["time"].to_numpy(), tests["time"].to_numpy(), side="left") - 1
    chosen = np.flatnonzero(positions >= 0)
    if not len(chosen):
        return chosen, chosen
    # Multiple tests with no intervening medication share an anchor. Only its
    # first test is next; an invalid first test blocks later tests as well.
    keys = pd.DataFrame({"anchor": positions[chosen], "target": tests["target"].to_numpy()[chosen]})
    chosen = chosen[~keys.duplicated().to_numpy()]
    chosen = chosen[tests["label"].to_numpy()[chosen] >= 0]
    return positions[chosen], chosen


def prepare_labs(
    labevents: str, catalog_path: str, output: str, targets: list[dict], admission_ids: set[int]
) -> None:
    dest = os.path.join(output, "hosp_labs.npy")
    marker = os.path.join(output, "labs_complete.json")
    if os.path.exists(marker):
        if not matches_signature(dest, read_json(marker).get("signature")):
            raise ValueError("Previously prepared lab array changed")
        return
    catalog = read_json(catalog_path)
    code_to_target = {t["code"]: i for i, t in enumerate(targets) if t["source"] == "hosp"}
    exact, fallback = defaultdict(set), defaultdict(set)
    for row in catalog["labevents_item_lookup"]:
        if row["code"] in code_to_target:
            target = code_to_target[row["code"]]
            exact[(int(row["itemid"]), str(row["unit"]).strip())].add(target)
            fallback[int(row["itemid"])].add(target)
    # Preserve unresolved units as invalid observations of every plausible
    # target for that item. They block skipping ahead to a more convenient test.
    pieces, scanned = [], 0
    columns = [
        "labevent_id",
        "hadm_id",
        "itemid",
        "charttime",
        "valuenum",
        "valueuom",
        "ref_range_lower",
        "ref_range_upper",
    ]
    for chunk in pd.read_csv(labevents, usecols=columns, chunksize=1_000_000):
        scanned += len(chunk)
        chunk = chunk.loc[chunk.hadm_id.isin(admission_ids) & chunk.itemid.isin(fallback)].copy()
        if len(chunk):
            chunk["valueuom"] = chunk.valueuom.fillna("").str.strip()
            groups = chunk.groupby(["itemid", "valueuom"], sort=False)
            for (itemid, unit), group in groups:
                matched = exact.get((int(itemid), unit), set())
                candidates = matched if len(matched) == 1 else fallback[int(itemid)]
                labels = classify(group.valuenum, group.ref_range_lower, group.ref_range_upper)
                if len(matched) != 1:
                    labels[:] = -1
                times = (
                    pd.to_datetime(group.charttime, errors="coerce")
                    .to_numpy(dtype="datetime64[ns]")
                    .astype(np.int64)
                )
                valid_time = times != np.iinfo(np.int64).min
                for target in candidates:
                    rows = np.empty(int(valid_time.sum()), dtype=LAB_DTYPE)
                    rows["hadm"] = group.hadm_id.to_numpy()[valid_time]
                    rows["target"] = target
                    rows["time"] = times[valid_time]
                    rows["row_id"] = group.labevent_id.to_numpy()[valid_time]
                    rows["label"] = labels[valid_time]
                    pieces.append(rows)
        if scanned % 10_000_000 == 0:
            log(stage="raw_labs", scanned=scanned)
    if not pieces:
        raise ValueError("No matching source lab records")
    labs = np.concatenate(pieces)
    del pieces
    order = np.lexsort((labs["row_id"], labs["time"], labs["target"], labs["hadm"]))
    labs = labs[order]
    first = np.ones(len(labs), dtype=bool)
    first[1:] = (
        (labs["hadm"][1:] != labs["hadm"][:-1])
        | (labs["target"][1:] != labs["target"][:-1])
        | (labs["time"][1:] != labs["time"][:-1])
    )
    labs = labs[first]
    np.save(dest, labs, allow_pickle=False)
    write_json(
        marker,
        dict(
            raw_rows=scanned,
            observations=len(labs),
            valid=int((labs["label"] >= 0).sum()),
            signature=file_signature(dest),
        ),
    )
    log(stage="labs_complete", observations=len(labs))


def observation_anchors(times, categories, admit, discharge):
    within = (times >= admit) & (times < discharge)
    observations = np.unique(times[within & (categories == "measurement")])
    drugs = np.unique(times[within & (categories == "drug_exposure")])
    if len(observations) and len(drugs):
        positions = np.searchsorted(drugs, observations)
        concurrent = (positions < len(drugs)) & (
            drugs[np.minimum(positions, len(drugs) - 1)] == observations
        )
        observations = observations[~concurrent]
    if not len(observations):
        return observations
    windows = (observations - admit) // (6 * HOUR)
    return observations[np.r_[windows[1:] != windows[:-1], True]]


def next_targets(anchors, keys, labels):
    """Return input and test positions, plus within-branch target multiplicity."""
    if not len(anchors) or not len(keys):
        empty = np.empty(0, dtype=np.int64)
        return empty, empty, np.empty(0, dtype=np.uint16)
    present = np.unique(keys["target"])
    query = np.empty(len(anchors) * len(present), dtype=KEY)
    query["target"] = np.tile(present, len(anchors))
    query["time"] = np.repeat(anchors, len(present))
    positions = np.searchsorted(keys, query, side="right")
    safe = np.minimum(positions, len(keys) - 1)
    good = (positions < len(keys)) & (keys["target"][safe] == query["target"])
    good &= labels[safe] >= 0
    selected = np.flatnonzero(good)
    positions = positions[selected]
    _, inverse, counts = np.unique(positions, return_inverse=True, return_counts=True)
    if len(counts) and counts.max() > np.iinfo(np.uint16).max:
        raise ValueError("Target multiplicity exceeds the cache dtype")
    return selected // len(present), positions, counts[inverse].astype(np.uint16)


def prefix_cutoffs(times, anchors):
    if np.any(np.diff(times) < 0):
        raise ValueError("Canonical chronology cannot represent a safe contiguous prefix")
    cutoffs = np.searchsorted(times, anchors, side="right")
    if np.any(cutoffs == 0) or np.any(times[cutoffs - 1] != anchors):
        raise ValueError("Observation anchor is absent from its canonical patient history")
    return cutoffs.astype(np.int32)
