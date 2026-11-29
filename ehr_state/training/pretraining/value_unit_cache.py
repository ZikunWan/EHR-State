"""Build train-only VU renderings across compatible LOINC Groups (2.83)."""

from __future__ import annotations

import csv
import json
import math
import os
import random
import re
from collections import Counter, defaultdict
from itertools import combinations, pairwise

import torch

from ehr_state.datasets.mimic_iv.dataset import ParquetSequenceStore

FLOW = {
    "Flowsheet - laboratory",
    "Flowsheet - vital signs",
    "Flowsheet - weight, height, and head circumference",
}
MASS_MOLAR = "Mass-Molar conversion"


def _unit_registry():
    import pint

    registry = pint.UnitRegistry(autoconvert_offset_to_baseunit=True)
    registry.define("cell = []")
    # Equivalents remain distinct from moles; no universal valence is assumed.
    registry.define("chemical_equivalent = [chemical_equivalent] = Eq")
    registry.define("hpf = [high_power_field] = HPF")
    return registry


def _parse_unit(registry, raw: str):
    text = str(raw).strip().replace("µ", "u").replace("μ", "u").replace("°", "deg")
    text = text.replace("mcg", "ug").replace("mm Hg", "mmHg")
    text = text.replace("MEQ", "mEq").replace("meq", "mEq").replace("MMOL", "mmol")
    text = text.replace("mm3", "mm**3")
    if text.startswith("/"):
        text = "1" + text
    replacements = {
        "#": "cell",
        "K/": "kilocell/",
        "k/": "kilocell/",
        "m/": "megacell/",
        "M/": "megacell/",
        "10^3/": "kilocell/",
        "10^6/": "megacell/",
        "10^9/": "gigacell/",
        "10^12/": "teracell/",
    }
    for source, target in replacements.items():
        if text.startswith(source):
            text = target + text[len(source) :]
            break
    return registry.parse_units(text)


def file_signature(path: str) -> list[int]:
    info = os.stat(path)
    return [info.st_size, info.st_mtime_ns]


def read_csv(path):
    with open(os.fspath(path), encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def load_loinc(root, wanted):
    root = os.fspath(root)
    terms = {
        r["LOINC_NUM"]: r
        for r in read_csv(os.path.join(root, "LoincTable/Loinc.csv"))
        if r["LOINC_NUM"] in wanted
    }
    directory = os.path.join(root, "AccessoryFiles/GroupFile")
    groups = {
        r["GroupId"]: r
        for r in read_csv(os.path.join(directory, "Group.csv"))
        if r["Status"].lower() == "active"
    }
    weights = {}
    for row in read_csv(os.path.join(directory, "GroupAttributes.csv")):
        if row["Type"] == "MolecularWeightOfAnalyte":
            match = re.fullmatch(r"\s*([\d.eE+\-]+)\s*(kDa|Da|g/mol|g/mole)?\s*", row["Value"])
            if not match:
                continue
            value = float(match[1]) * (1000 if match[2] == "kDa" else 1)
            if math.isfinite(value) and value > 0:
                weights[row["GroupId"]] = value
    members = defaultdict(set)
    categories = {}
    for row in read_csv(os.path.join(directory, "GroupLoincTerms.csv")):
        gid, code = row["GroupId"], row["LoincNumber"]
        if gid in groups and code in terms and terms[code]["SCALE_TYP"] == "Qn":
            members[gid].add("LOINC/" + code)
            categories[gid] = row["Category"]
    return terms, groups, members, categories, weights


def build_records(
    bins, vocabulary, numeric_feature_keys, loinc_root, *, minimum_reference_values=4
):
    registry = _unit_registry()
    wanted = {r["code"].split("/", 1)[1] for r in bins if r["code"].startswith("LOINC/")}
    terms, groups, members, categories, weights = load_loinc(loinc_root, wanted)
    features = set(map(int, numeric_feature_keys))
    nodes = defaultdict(list)
    skipped = []
    seen = set()
    for row in bins:
        code, raw_unit = row["code"], row["unit"]
        key = (code, raw_unit)
        assert key not in seen, f"Duplicate training numeric bin: {key}"
        seen.add(key)
        if code not in vocabulary or raw_unit not in vocabulary:
            skipped.append(dict(code=code, unit=raw_unit, reason="not_in_component_vocabulary"))
            continue
        item_id, unit_id = int(vocabulary[code]), int(vocabulary[raw_unit])
        if item_id * (1 << 32) + unit_id not in features:
            skipped.append(dict(code=code, unit=raw_unit, reason="not_a_train_numeric_feature"))
            continue
        if not raw_unit:
            skipped.append(dict(code=code, unit=raw_unit, reason="missing_unit"))
            continue
        try:
            unit = _parse_unit(registry, raw_unit)
            zero = float(registry.Quantity(0, unit).to_base_units().magnitude)
            base = registry.Quantity(1, unit).to_base_units()
            scale = float(base.magnitude) - zero
            if not math.isfinite(scale) or scale <= 0 or not math.isfinite(zero):
                raise ValueError("non-positive or non-finite conversion")
        except Exception as error:
            skipped.append(
                dict(code=code, unit=raw_unit, reason="unparseable_unit", error=str(error))
            )
            continue
        nodes[(code, str(base.units))].append(
            dict(
                code=code,
                unit=raw_unit,
                item_id=item_id,
                unit_id=unit_id,
                scale=scale,
                offset=zero,
                edges=sorted({float(x) for x in row["edges"] if math.isfinite(float(x))}),
            )
        )
    by_code = defaultdict(list)
    for node in nodes:
        by_code[node[0]].append(node)
    graph = defaultdict(list)
    rejected_edges = []
    mass_dim = (registry.kilogram / registry.meter**3).dimensionality
    mol_dim = (registry.mole / registry.meter**3).dimensionality
    number_dim = (registry.cell / registry.meter**3).dimensionality
    equivalent_dim = (registry.Eq / registry.meter**3).dimensionality
    dimensions = {"MCnc": [mass_dim], "SCnc": [mol_dim, equivalent_dim], "NCnc": [number_dim]}
    for gid, codes in sorted(members.items()):
        category = categories[gid]
        if category not in FLOW | {MASS_MOLAR}:
            continue
        for ca, cb in combinations(sorted(codes & by_code.keys()), 2):
            a, b = terms[ca.split("/")[1]], terms[cb.split("/")[1]]
            if (a["COMPONENT"], a["TIME_ASPCT"]) != (b["COMPONENT"], b["TIME_ASPCT"]):
                rejected_edges.append(
                    dict(group=gid, codes=[ca, cb], reason="component_or_time_differs")
                )
                continue
            for na in by_code[ca]:
                for nb in by_code[cb]:
                    ratio = None  # base quantity at nb = ratio * base quantity at na
                    da = registry.parse_units(na[1]).dimensionality
                    db = registry.parse_units(nb[1]).dimensionality
                    if (
                        a["PROPERTY"] in dimensions
                        and da not in dimensions[a["PROPERTY"]]
                        or b["PROPERTY"] in dimensions
                        and db not in dimensions[b["PROPERTY"]]
                    ):
                        rejected_edges.append(
                            dict(
                                group=gid,
                                codes=[ca, cb],
                                units=[na[1], nb[1]],
                                reason="observed_unit_incompatible_with_loinc_quantity_property",
                            )
                        )
                        continue
                    if da == db and a["PROPERTY"] == b["PROPERTY"]:
                        ratio = float(
                            registry.Quantity(1, registry.parse_units(na[1])).to(nb[1]).magnitude
                        )
                    elif category == MASS_MOLAR and gid in weights:
                        weight_kg = weights[gid] * 1e-3
                        if (
                            a["PROPERTY"] == "MCnc"
                            and b["PROPERTY"] == "SCnc"
                            and da == mass_dim
                            and db == mol_dim
                        ):
                            ratio = 1 / weight_kg
                        elif (
                            a["PROPERTY"] == "SCnc"
                            and b["PROPERTY"] == "MCnc"
                            and da == mol_dim
                            and db == mass_dim
                        ):
                            ratio = weight_kg
                    if ratio is None:
                        rejected_edges.append(
                            dict(
                                group=gid,
                                codes=[ca, cb],
                                units=[na[1], nb[1]],
                                reason="no_verified_property_and_dimension_conversion",
                            )
                        )
                        continue
                    graph[na].append((nb, ratio, gid))
                    graph[nb].append((na, 1 / ratio, gid))
    # Only validated conversion edges are joined. Reject conflicting cycles as a whole.
    components, visited, conflicts = [], set(), []
    for root in sorted(nodes):
        if root in visited:
            continue
        factors, stack, used_groups, inconsistent = {root: 1.0}, [root], set(), False
        while stack:
            node = stack.pop()
            for other, ratio, gid in graph[node]:
                factor = factors[node] / ratio
                used_groups.add(gid)
                if other in factors:
                    inconsistent |= not math.isclose(
                        factors[other], factor, rel_tol=1e-9, abs_tol=0
                    )
                else:
                    factors[other] = factor
                    stack.append(other)
        visited.update(factors)
        if inconsistent:
            conflicts.append(dict(nodes=[list(n) for n in factors], groups=sorted(used_groups)))
            components.extend((n, {n: 1.0}, set()) for n in sorted(factors))
        else:
            components.append((root, factors, used_groups))
    records, families, excluded_families = [], [], []
    quantity_id = 0
    for root, factors, gids in components:
        variants = []
        for node, factor in sorted(factors.items()):
            for original in nodes[node]:
                r = dict(original)
                r["scale"] *= factor
                r["offset"] *= factor
                variants.append(r)
        assert len({(r["item_id"], r["unit_id"]) for r in variants}) == len(variants)
        if len(variants) < 2:
            excluded_families.append(
                dict(root=list(root), reason="fewer_than_two_code_unit_renderings")
            )
            continue
        references = sorted(
            {
                float(f"{v:.12g}")
                for r in variants
                for x in r["edges"]
                if math.isfinite(v := r["scale"] * x + r["offset"]) and v > 0
            }
        )
        if len(references) < minimum_reference_values:
            excluded_families.append(
                dict(root=list(root), reason="insufficient_positive_reference_values")
            )
            continue
        references = references[:100000]
        family_id = len(families)
        start = len(records)
        for reference in references:
            for r in variants:
                raw = (reference - r["offset"]) / r["scale"]
                assert math.isfinite(raw)
                assert math.isclose(
                    raw * r["scale"] + r["offset"], reference, rel_tol=1e-9, abs_tol=1e-12
                )
                records.append(
                    dict(
                        family_id=family_id,
                        quantity_id=quantity_id,
                        item_id=r["item_id"],
                        unit_id=r["unit_id"],
                        raw_value=raw,
                        reference_value=reference,
                    )
                )
            quantity_id += 1
        families.append(
            dict(
                family_id=family_id,
                reference_code=root[0],
                reference_unit=root[1],
                loinc_groups=sorted(gids),
                codes=sorted({r["code"] for r in variants}),
                variants=[{k: v for k, v in r.items() if k != "edges"} for r in variants],
                quantities=len(references),
                records=len(records) - start,
            )
        )
    cross = [f for f in families if len(f["codes"]) >= 2]
    summary = dict(
        families=len(families),
        codes=len({c for f in families for c in f["codes"]}),
        code_unit_renderings=sum(len(f["variants"]) for f in families),
        records=len(records),
        quantities=quantity_id,
        cross_code_families=len(cross),
        cross_code_codes=len({c for f in cross for c in f["codes"]}),
        cross_code_records=sum(f["records"] for f in cross),
        cross_code_quantities=sum(f["quantities"] for f in cross),
        possible_cross_code_pairs=sum(
            f["quantities"]
            * sum(
                a * b
                for a, b in combinations(Counter(r["code"] for r in f["variants"]).values(), 2)
            )
            for f in cross
        ),
        skipped_renderings=len(skipped),
        excluded_families=len(excluded_families),
        inconsistent_components=len(conflicts),
    )
    return dict(
        train=records,
        families=families,
        summary=summary,
        audit=dict(
            skipped_renderings=skipped,
            rejected_group_edges=rejected_edges,
            excluded_families=excluded_families,
            inconsistent_components=conflicts,
        ),
    )


def continuous_items(payload, bins, *, items_per_family=128, seed=42):
    """Finite, interval-balanced draws within both renderings' train ranges.

    This is synthetic equivalence supervision, not empirical patient resampling.
    Cross-Code pairs take priority; no extrapolation beyond either member's bins.
    """
    if items_per_family < 1:
        raise ValueError("items_per_family must be positive")
    edges = {(r["code"], r["unit"]): r["edges"] for r in bins}
    items, families, excluded = [], [], []
    quantity_id = 0
    for original in payload["families"]:
        pairs = []
        variants = original["variants"]
        for a, b in combinations(variants, 2):
            transformed = [
                sorted(
                    {
                        float(x) * v["scale"] + v["offset"]
                        for x in edges[v["code"], v["unit"]]
                        if math.isfinite(float(x))
                    }
                )
                for v in (a, b)
            ]
            if any(len(v) < 2 for v in transformed):
                continue
            low = max(transformed[0][0], transformed[1][0], torch.finfo(torch.float32).tiny)
            high = min(transformed[0][-1], transformed[1][-1])
            intervals = sorted(
                {
                    (max(lo, low), min(hi, high))
                    for values in transformed
                    for lo, hi in pairwise(values)
                    if max(lo, low) < min(hi, high)
                }
            )
            if intervals:
                pairs.append((a, b, intervals, (low, high)))
        cross = [pair for pair in pairs if pair[0]["item_id"] != pair[1]["item_id"]]
        pairs = cross or pairs
        if not pairs:
            excluded.append(
                dict(
                    family_id=original["family_id"],
                    codes=original["codes"],
                    reason="no_positive_nonzero_width_shared_training_range",
                )
            )
            continue
        family_id = len(families)
        rng = random.Random(f"{seed}:{original['family_id']}")
        rng.shuffle(pairs)
        used = set()
        for index in range(items_per_family):
            rows, draws = [], []
            selected = [pairs[(index * 4 + j) % len(pairs)] for j in range(4)]
            rng.shuffle(selected)  # Neither position nor pair order encodes quantity rank.
            for a, b, intervals, shared_range in selected:
                low, high = rng.choice(intervals)
                reference = low + (high - low) * rng.random()
                reference = max(
                    math.nextafter(low, high), min(math.nextafter(high, low), reference)
                )
                expressions = [a, b]
                rng.shuffle(expressions)
                for v in expressions:
                    raw = (reference - v["offset"]) / v["scale"]
                    if not math.isfinite(raw) or abs(raw) > torch.finfo(torch.float32).max:
                        raise ValueError(f"Non-representable VU value in {original['codes']}")
                    rows.append(
                        dict(
                            family_id=family_id,
                            quantity_id=quantity_id,
                            item_id=v["item_id"],
                            unit_id=v["unit_id"],
                            raw_value=raw,
                            reference_value=reference,
                        )
                    )
                    used.add((v["item_id"], v["unit_id"]))
                draws.append(
                    dict(
                        quantity_id=quantity_id,
                        interval=[low, high],
                        shared_range=list(shared_range),
                    )
                )
                quantity_id += 1
            items.append(
                dict(
                    family_id=family_id,
                    family_item_index=index,
                    training_item_id=len(items),
                    rows=rows,
                    draws=draws,
                )
            )
        actual_variants = [v for v in variants if (v["item_id"], v["unit_id"]) in used]
        families.append(
            dict(
                original,
                family_id=family_id,
                source_family_id=original["family_id"],
                variants=actual_variants,
                codes=sorted({v["code"] for v in actual_variants}),
                quantities=items_per_family * 4,
                records=items_per_family * 8,
                training_items=items_per_family,
                eligible_pairs=len(pairs),
            )
        )
    if not items:
        raise ValueError("No VU families have overlapping train ranges")
    cross_families = [f for f in families if len(f["codes"]) > 1]
    summary = dict(
        families=len(families),
        training_items=len(items),
        items_per_family=items_per_family,
        records=len(items) * 8,
        quantities=quantity_id,
        codes=len({c for f in families for c in f["codes"]}),
        code_unit_renderings=sum(len(f["variants"]) for f in families),
        cross_code_families=len(cross_families),
        cross_code_codes=len({c for f in cross_families for c in f["codes"]}),
        cross_code_training_items=sum(f["training_items"] for f in cross_families),
        cross_code_quantities=sum(f["quantities"] for f in cross_families),
        cross_code_records=sum(f["records"] for f in cross_families),
        source_families=payload["summary"]["families"],
        excluded_shared_range_families=len(excluded),
    )
    return dict(
        train=items,
        families=families,
        summary=summary,
        audit=dict(payload["audit"], excluded_shared_range_families=excluded),
    )


def build_cache(
    sequence_dir: str, loinc_root: str, *, items_per_family: int = 128, seed: int = 42
) -> dict:
    """Generate the finite pool of equivalent unit renderings from train-only bins."""
    source = ParquetSequenceStore(sequence_dir, split="train", cached_shards=1)
    bins_path = os.path.join(source.layer2, "numeric_bins.json")
    with open(bins_path, encoding="utf-8") as handle:
        bins = json.load(handle)
    meta = source.metadata
    # Continuous draws need a shared interval, not four distinct old grid points.
    payload = build_records(
        bins,
        meta["component_vocab"],
        meta["numeric_feature_keys"],
        loinc_root,
        minimum_reference_values=0,
    )
    payload = continuous_items(payload, bins, items_per_family=items_per_family, seed=seed)
    files = [os.path.join(loinc_root, "LoincTable", "Loinc.csv")]
    files.extend(
        os.path.join(loinc_root, "AccessoryFiles", "GroupFile", name)
        for name in ("Group.csv", "GroupAttributes.csv", "GroupLoincTerms.csv")
    )
    payload["metadata"] = dict(
        version="loinc_groups_continuous_v2",
        finite=True,
        seed=seed,
        items_per_family=items_per_family,
        loinc_version="2.83",
        source_cache_identity=source.cache_identity,
        adapter_signature=file_signature(os.path.join(sequence_dir, "adapter.pt")),
        numeric_bins_signature=file_signature(bins_path),
        loinc_files={
            str(os.path.relpath(f, loinc_root)): file_signature(f)
            for f in files
            if os.path.isfile(f)
        },
        train_only=True,
        reference_values="uniform continuous draws inside train quantile intervals clipped to both renderings train ranges",
        sampling="interval-balanced synthetic sampling; cross-Code priority; 4 quantities x 2 renderings per item; one finite pass per run",
        renderings="original train-observed (Code, unit); synthetic equivalent values; no patient matching",
        unit_conversion="Pint base units; LOINC Group molecular weight only for MCnc/SCnc concentration bridges",
        time_unit=meta["time_unit"],
        sequence_granularity=meta["sequence_granularity"],
        sequence_granularity_by_dataset=meta["sequence_granularity_by_dataset"],
    )
    return payload
