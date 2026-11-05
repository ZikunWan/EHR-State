"""Frozen paired unit controls and event attribution; never updates parameters."""
import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ehr_state.preprocessing.pretraining.prepare_auxiliary_caches import _parse_unit, _unit_registry
from ehr_state.training.direct_cosine import digest, exact_history, frozen_bundle, stratified_indices, supervised_component_metadata
from ehr_state.training.frozen_evaluate import classification_metrics, history_key, pooled_states
from ehr_state.training.supervised import collate
from ehr_state.training.ntp import collate_sequences


ACTIVITY_CODES = {"LOINC/1742-6", "LOINC/1920-8", "LOINC/2324-2", "LOINC/6768-6"}
ACTIVITY_UNITS = {"U/L", "IU/L", "Units/L"}
STRESS_GROUPS = [
    ["g/L", "g/dL", "mg/dL"], ["mmol/L", "umol/L", "μmol/L", "µmol/L"],
    ["K/uL", "10^9/L", "10^3/uL", "k/uL"], ["mmHg", "kPa"],
    ["degC", "degF", "°C", "°F"], ["mg", "ug", "μg", "g"],
]


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2))


def equivalent_conversion(registry, code, source, target):
    if not source or not target:
        raise ValueError("Missing units cannot be inferred")
    if source == target:
        return 1., 0.
    if source in ACTIVITY_UNITS or target in ACTIVITY_UNITS:
        if code in ACTIVITY_CODES and source in ACTIVITY_UNITS and target in ACTIVITY_UNITS:
            return 1., 0.
        raise ValueError("Activity units require an analyte-specific reviewed alias")
    a, b = _parse_unit(registry, source), _parse_unit(registry, target)
    offset = float(registry.Quantity(0., a).to(b).magnitude)
    scale = float(registry.Quantity(1., a).to(b).magnitude) - offset
    if not math.isfinite(scale) or scale <= 0 or not math.isfinite(offset):
        raise ValueError("Invalid unit conversion")
    for value in [0., 1., 37., 1000.]:
        back = float(registry.Quantity(value * scale + offset, b).to(a).magnitude)
        if not math.isclose(value, back, rel_tol=1e-8, abs_tol=1e-8):
            raise ValueError("Unit conversion failed its round trip")
    return scale, offset


class UnitRules:
    def __init__(self, vocabulary, features):
        self.vocab, self.inverse = vocabulary, {int(v): k for k, v in vocabulary.items()}
        self.features = set(map(int, features))
        self.units = defaultdict(list)
        for key in sorted(self.features):
            self.units[key >> 32].append(key & 0xffffffff)
        self.registry, self.cache = _unit_registry(), {}

    def row(self, item, unit):
        return (int(item) << 32) + int(unit) in self.features

    def get(self, item, unit, mode):
        key = (int(item), int(unit), mode)
        if key in self.cache:
            return self.cache[key]
        code, original = self.inverse.get(int(item), ""), self.inverse.get(int(unit), "")
        result = None
        if unit > 1 and original:
            if mode == "align" and not self.row(item, unit):
                candidates = sorted(self.units.get(int(item), []), key=lambda u: self.inverse.get(u, ""))
            elif mode == "stress":
                texts = next((group for group in STRESS_GROUPS if original in group), [])
                if original in ACTIVITY_UNITS and code in ACTIVITY_CODES:
                    texts = ["IU/L", "U/L", "Units/L"]
                candidates = [self.vocab[t] for t in texts if t != original and t in self.vocab]
            else:
                candidates = []
            for new_unit in candidates:
                target = self.inverse.get(int(new_unit), "")
                try:
                    scale, offset = equivalent_conversion(self.registry, code, original, target)
                except Exception:
                    continue
                result = (int(new_unit), scale, offset)
                break
        self.cache[key] = result
        return result

    def convert(self, sample, mode, only_pair=None):
        result = dict(sample, unit_ids=sample["unit_ids"].copy(), numeric_values=sample["numeric_values"].copy())
        changed = np.zeros(len(sample["item_ids"]), dtype=bool)
        numeric = np.asarray(sample["numeric_mask"]) > 0
        packed = (sample["item_ids"][numeric].astype(np.int64) << 32) + sample["unit_ids"][numeric]
        for key in np.unique(packed):
            item, unit = int(key) >> 32, int(key) & 0xffffffff
            if only_pair is not None and (item, unit) != only_pair:
                continue
            rule = self.get(item, unit, mode)
            if rule is None:
                continue
            rows = numeric & (sample["item_ids"] == item) & (sample["unit_ids"] == unit)
            new_unit, scale, offset = rule
            result["unit_ids"][rows] = new_unit
            result["numeric_values"][rows] = sample["numeric_values"][rows] * scale + offset
            changed[rows] = True
        if not np.isfinite(result["numeric_values"]).all():
            raise ValueError("Conversion created non-finite values")
        return result, changed

    def report(self):
        return [dict(code=self.inverse.get(i, ""), original_unit=self.inverse.get(u, ""), mode=m,
                     replacement_unit=self.inverse.get(r[0], ""), scale=r[1], offset=r[2],
                     original_plr_known=self.row(i, u), replacement_plr_known=self.row(i, r[0]))
                for (i, u, m), r in self.cache.items() if r is not None]


def integrated_gradients(function, actual, baseline, steps):
    nodes, weights = np.polynomial.legendre.leggauss(steps)
    total = torch.zeros_like(actual, dtype=torch.float32)
    for node, weight in zip((nodes + 1) / 2, weights / 2):
        point = (baseline + float(node) * (actual - baseline)).detach().requires_grad_(True)
        score = function(point)
        gradient, = torch.autograd.grad(score, point)
        if not torch.isfinite(gradient).all():
            raise ValueError("Non-finite attribution gradient")
        total += float(weight) * gradient.float()
    return total


def matched_random_events(important, sample, rng):
    """Match event type, numeric/text branch and position quintile when available."""
    length = len(sample["type_ids"])
    eligible = np.arange(max(0, length-1))
    bins = np.minimum(4, eligible * 5 // max(1, length-1))
    selected, levels = [], []
    for event in important:
        free = ~np.isin(eligible, np.r_[important, selected])
        same = ((np.asarray(sample["type_ids"])[eligible] == sample["type_ids"][event])
                & (np.asarray(sample["numeric_mask"])[eligible] == sample["numeric_mask"][event]))
        position_bin = min(4, int(event)*5//max(1, length-1))
        for level, condition in [("type_numeric_position", free & same & (bins == position_bin)),
                                 ("type_numeric", free & same), ("unmatched", free),
                                 ("overlap_unavoidable", ~np.isin(eligible, selected))]:
            candidates = eligible[condition]
            if len(candidates):
                selected.append(int(rng.choice(candidates))); levels.append(level)
                break
    return np.asarray(selected, dtype=int), levels


def prepare(args):
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    weights = args.root / "outputs/posttraining/60M-State"
    checkpoint = weights / ("checkpoint_best.pt" if args.version == "Best" else "model.safetensors")
    cache, semantic, model, mapping, _, appended = frozen_bundle(args.root, weights, args.dataset,
                                                               args.max_events, checkpoint_override=checkpoint)
    assert not any(p.requires_grad for p in model.parameters())
    root = args.root / "input/cache"
    source = torch.load(root / "timeline_mimic_iv_eicu/v5_diagnoses/ntp_adapter_patient_mimic_hospital_eicu/adapter.pt",
                        map_location="cpu", weights_only=False)["metadata"]
    native = torch.load(root / "ehr_bench/patient/adapter_age_days/adapter.pt", map_location="cpu", weights_only=False)["metadata"]
    meta = supervised_component_metadata(source, native, len(model.component_embedding.weight) - appended)
    vocabulary = dict(meta["component_vocab"])
    for text, index in cache["metadata"]["component_vocab"].items():
        vocabulary[text] = int(mapping[int(index)])
    rules = UnitRules(vocabulary, model.encoder.embedding.numeric_embedding.feature_keys.cpu().numpy())
    specs = cache["metadata"]["task_specs"]
    protos = {i: F.normalize(torch.stack([semantic[k] for k in spec["prototype_keys"]]).cuda().float(), dim=-1)
              for i, spec in enumerate(specs)}
    protocol = dict(dataset=args.dataset, checkpoint_sha256=digest(checkpoint), checkpoint=str(checkpoint),
                    model_parameters_frozen=True, optimizer_steps=0, max_events=args.max_events, seed=args.seed,
                    original_label_vectors=True, exact_input_ranges=True,
                    code_changed=False, cache_changed=False, unit_policy="same Code; verified affine conversions; no guessing missing units")
    return cache, model, mapping, rules, protos, protocol


def sample_record(cache, columns, index, mapping, max_events, positions=False):
    record = {key: values[index] for key, values in columns.items()}
    sequence = cache["sequences"][int(record["sequence_index"])]
    sample = exact_history(sequence, record, max_events)
    original_positions = None
    if positions:
        # Reuse the exact boundary/range logic with index sentinels; never feed these to the model.
        proxy = dict(sequence, event_ids=np.arange(len(sequence["times"]), dtype=np.int64) + 1)
        original_positions = exact_history(proxy, record, max_events)["event_ids"] - 1
        np.testing.assert_array_equal(np.asarray(sequence["times"])[original_positions], sample["times"])
    for key in ["item_ids", "unit_ids", "value_text_ids"]:
        sample[key] = mapping[np.asarray(sample[key], dtype=np.int64)]
    return sample, original_positions


def task_directory(args, task):
    return args.root / "outputs" / args.dataset / ("EHR-State-Input-" + args.version) / str(args.seed) / task / "attempts" / args.attempt


def select_control_records(columns, specs, cap, seed):
    rng, selected = np.random.default_rng(seed), {}
    y, tids = np.asarray(columns["label"], dtype=int), np.asarray(columns["task_id"])
    for tid, spec in enumerate(specs):
        ids = np.flatnonzero(tids == tid)
        selected[tid] = stratified_indices(ids, y, cap, rng) if cap else ids
    return selected


def run_units(args):
    cache, model, mapping, rules, protos, protocol = prepare(args)
    specs, columns = cache["metadata"]["task_specs"], cache["test"]["columns"]
    selected = select_control_records(columns, specs, args.samples, args.seed)
    history_ids, representatives, record_history = {}, [], {}
    for ids in selected.values():
        for index in ids:
            key = history_key(columns, index)
            if key not in history_ids:
                history_ids[key] = len(representatives)
                representatives.append(int(index))
            record_history[int(index)] = history_ids[key]
    vectors = {name: np.zeros((len(representatives), model.config.dim), dtype=np.float32)
               for name in ["baseline", "align", "stress"]}
    changes = {name: np.zeros(len(representatives), dtype=np.int32) for name in ["align", "stress"]}
    numeric = np.zeros(len(representatives), dtype=np.int32)
    pending = {name: [] for name in vectors}
    pending_ids = {name: [] for name in vectors}
    tokens = dict.fromkeys(vectors, 0)

    def flush(name):
        if not pending[name]:
            return
        batch = collate([dict(s, task_ids=[0], labels=[0]) for s in pending[name]])
        batch = {k: v.cuda() for k, v in batch.items()}
        result = pooled_states(model, batch).cpu().numpy()
        if not np.isfinite(result).all():
            raise ValueError("Non-finite patient states")
        vectors[name][pending_ids[name]] = result
        pending[name].clear(); pending_ids[name].clear(); tokens[name] = 0

    order = sorted(range(len(representatives)), key=lambda h: int(columns["sequence_index"][representatives[h]]))
    print(json.dumps(dict(stage="prepared", histories=len(order), tasks=len(specs))), flush=True)
    for count, h in enumerate(order, 1):
        sample, _ = sample_record(cache, columns, representatives[h], mapping, args.max_events)
        numeric[h] = int(np.asarray(sample["numeric_mask"]).sum())
        for name in vectors:
            if name == "baseline":
                converted = sample
            else:
                converted, changed = rules.convert(sample, name)
                changes[name][h] = int(changed.sum())
                if not changed.any():
                    continue
            size = len(converted["event_ids"])
            if pending[name] and tokens[name] + size > args.tokens_per_batch:
                flush(name)
            pending[name].append(converted); pending_ids[name].append(h); tokens[name] += size
        if count % 1000 == 0:
            print(json.dumps(dict(stage="encoding", completed=count, total=len(order))), flush=True)
    for name in vectors:
        flush(name)
    for name in changes:
        vectors[name][changes[name] == 0] = vectors["baseline"][changes[name] == 0]
    report = dict(protocol=protocol, sample_cap_per_task=args.samples, tasks={}, unit_rules=rules.report())
    for tid, spec in enumerate(specs):
        ids = selected[tid]; hs = np.asarray([record_history[int(i)] for i in ids]); y = np.asarray(columns["label"])[ids].astype(int)
        arrays = dict(source_test_record_indices=ids, labels=y, history_ids=hs)
        metrics = {}
        for name, states in vectors.items():
            cosine = torch.from_numpy(states[hs]).cuda() @ protos[tid].T
            p = torch.softmax(cosine / .07, dim=-1).cpu().numpy()
            arrays[name + "_probabilities"] = p
            metrics[name], _ = classification_metrics(y, p)
            if name != "baseline":
                affected = changes[name][hs] > 0
                arrays[name + "_changed_events"] = changes[name][hs]
                arrays[name + "_numeric_events"] = numeric[hs]
                subset, _ = classification_metrics(y[affected], p[affected])
                original, _ = classification_metrics(y[affected], arrays["baseline_probabilities"][affected])
                metrics[name].update(changed_records=int(affected.sum()), changed_event_positions=int(changes[name][hs].sum()),
                    affected_subset=subset, baseline_affected_subset=original,
                    mean_absolute_probability_change=float(np.abs(p-arrays["baseline_probabilities"]).mean()),
                    prediction_flip_rate=float((p.argmax(1)!=arrays["baseline_probabilities"].argmax(1)).mean()))
        out = task_directory(args, spec["name"]) / "unit_control"
        out.mkdir(parents=True, exist_ok=True)
        np.savez(out / "predictions.npz", **arrays)
        write_json(out / "metrics.json", dict(protocol=protocol, **metrics))
        report["tasks"][spec["name"]] = metrics
    assert not any(p.grad is not None for p in model.parameters())
    write_json(args.output, report)


class FusedScorer:
    def __init__(self, model, sample, prototypes):
        self.model, self.prototypes, self.override = model, prototypes, None
        self.batch = {k: v.cuda() for k, v in collate_sequences([sample]).items()}
        self.embedding = model.encoder.embedding
        self.captured = None
        self.handle = self.embedding.register_forward_hook(self.hook)
        with torch.no_grad():
            self.actual_logits = self.logits().detach()
            self.actual = self.captured.detach().clone()
            self.parts, self.defaults, self.type_part = self.components()
            manual = self.assemble(self.parts)
            if not torch.equal(manual, self.actual):
                if not torch.allclose(manual, self.actual, atol=1e-5, rtol=1e-5):
                    raise ValueError("Manual fusion differs from the deployed embedding")
            self.baseline = self.assemble(self.defaults)
            self.baseline_logits = self.logits(self.baseline).detach()

    def hook(self, module, inputs, output):
        self.captured = output
        return self.override if self.override is not None else output

    def logits(self, fused=None):
        self.override = fused
        with torch.autocast("cuda", dtype=torch.bfloat16):
            state = self.model.state_projection(self.model.pooled(self.batch))
        return F.normalize(state.float(), dim=-1)[0] @ self.prototypes.T

    def components(self):
        e, b = self.embedding, self.batch
        with torch.autocast("cuda", dtype=torch.bfloat16):
            item_text = self.model.component_embedding(b["item_ids"])
            unit_text = self.model.component_embedding(b["unit_ids"])
            value_text = self.model.component_embedding(b["value_text_ids"])
            item, unit = e.item_proj(item_text), e.unit_proj(unit_text)
            numeric = e.numeric_proj(e.numeric_embedding(b["numeric_values"], self.model.encoder.numeric_feature_ids(b["item_ids"], b["unit_ids"])))
            mask = b["numeric_mask"].unsqueeze(-1)
            value = mask * numeric + (1-mask) * e.value_text_proj(value_text)
            zero = torch.zeros_like(item_text)
            defaults = dict(item=e.item_proj(zero), unit=e.unit_proj(zero), value=e.value_text_proj(zero).float())
            types = e.type_embedding(b["type_ids"])
        return dict(item=item.detach(), unit=unit.detach(), value=value.detach()), defaults, types.detach()

    def assemble(self, parts):
        return parts["item"] + parts["value"] + parts["unit"] + self.type_part

    def patched(self, positions, component=None):
        parts = {k: v.clone() for k, v in self.parts.items()}
        for key in parts:
            if component is None or component == key:
                parts[key][:, positions] = self.defaults[key][:, positions]
        return self.assemble(parts)

    def close(self):
        self.handle.remove()


def select_attribution_cases(args, cache, specs):
    rng, jobs = np.random.default_rng(args.seed), []
    for tid, spec in enumerate(specs):
        previous = args.root / "outputs" / args.dataset / ("EHR-State-State-"+args.version) / str(args.seed) / spec["name"] / "predictions.npz"
        with np.load(previous) as a:
            ids, y, p = a["source_test_record_indices"], a["labels"], a["probabilities"]
        correct = p.argmax(1) == y
        for label in np.unique(y):
            for is_correct in [False, True]:
                available = np.flatnonzero((y == label) & (correct == is_correct))
                chosen = rng.choice(available, min(args.cases_per_stratum, len(available)), replace=False)
                for pos in chosen:
                    jobs.append(dict(task_id=tid, record_index=int(ids[pos]), label=int(label),
                                     historical_correct=bool(is_correct), historical_probabilities=p[pos].tolist()))
    return [dict(job, case_number=i) for i, job in enumerate(jobs) if i % args.shard_count == args.shard_id]


def run_attribution(args):
    cache, model, mapping, rules, protos, protocol = prepare(args)
    specs, columns = cache["metadata"]["task_specs"], cache["test"]["columns"]
    jobs = select_attribution_cases(args, cache, specs)
    if args.case_limit:
        jobs = jobs[:args.case_limit]
    summaries = []
    print(json.dumps(dict(stage="prepared", cases=len(jobs), shard=args.shard_id)), flush=True)
    for n, job in enumerate(jobs, 1):
        tid, index, y = job["task_id"], job["record_index"], job["label"]
        spec = specs[tid]
        assert int(columns["task_id"][index]) == tid and int(columns["label"][index]) == y
        sample, positions = sample_record(cache, columns, index, mapping, args.max_events, positions=True)
        scorer = FusedScorer(model, sample, protos[tid])
        try:
            other = scorer.actual_logits.clone(); other[y] = -torch.inf
            rival = int(other.argmax())
            function = lambda fused: (scorer.logits(fused)[y] - scorer.logits(fused)[rival])
            actual_score = float((scorer.actual_logits[y]-scorer.actual_logits[rival]).item())
            baseline_score = float((scorer.baseline_logits[y]-scorer.baseline_logits[rival]).item())
            delta = scorer.actual - scorer.baseline
            for steps in [16, 32, 64]:
                gradient = integrated_gradients(function, scorer.actual, scorer.baseline, steps)
                attribution = (delta.float()*gradient).sum(-1)[0].detach().cpu().numpy()
                error = float(abs(attribution.sum()-(actual_score-baseline_score)))
                if error <= max(.002, .05*abs(actual_score-baseline_score)):
                    break
            components = {key: ((scorer.parts[key].float()-scorer.defaults[key].float())*gradient).sum(-1)[0].detach().cpu().numpy()
                          for key in scorer.parts}
            rounding = attribution-sum(components.values())
            length = len(attribution)
            top = np.argsort(-np.abs(attribution))[:min(20, length)]
            # The pooled final position is evaluated separately, since no random event can match that readout role.
            eligible = np.arange(max(0, length-1))
            k = min(5, len(eligible))
            important = eligible[np.argsort(-np.abs(attribution[eligible]))[:k]]
            adverse = eligible[np.argsort(attribution[eligible])[:k]]
            adverse = adverse[attribution[adverse] < 0]
            rng = np.random.default_rng([args.seed, job["case_number"]])
            controls = [matched_random_events(important, sample, rng) for _ in range(3)]
            random_masks = [ids for ids, _ in controls]
            interventions = {}
            plans = {"important5": (important, None), "adverse5": (adverse, None),
                     "terminal_only": (np.array([length-1]), None),
                     **{f"random5_{i}": (ids, None) for i, ids in enumerate(random_masks)},
                     **{key+"_important5": (important, key) for key in ["item", "unit", "value"]}}
            with torch.no_grad():
                for name, (ids, component) in plans.items():
                    logits = scorer.logits(scorer.patched(ids, component))
                    margin = float((logits[y]-logits[rival]).item())
                    interventions[name] = dict(positions=ids.tolist(), true_margin=margin,
                        delta_true_margin=margin-actual_score, predicted_class=int(logits.argmax()),
                        probabilities=torch.softmax(logits/.07, dim=-1).cpu().tolist())
                individual = []
                for position in top[:10]:
                    logits = scorer.logits(scorer.patched(np.array([position])))
                    individual.append(dict(position=int(position), delta_true_margin=float((logits[y]-logits[rival]).item())-actual_score))
            prediction = int(scorer.actual_logits.argmax())
            event_rows = []
            for position in top:
                i = int(position); item, unit = int(sample["item_ids"][i]), int(sample["unit_ids"][i])
                key = (item << 32) + unit
                event_rows.append(dict(position=i, source_sequence_position=int(positions[i]),
                    code=rules.inverse.get(item, "(unknown)"), unit=rules.inverse.get(unit, "(empty)"),
                    numeric=bool(sample["numeric_mask"][i]), value=float(sample["numeric_values"][i]) if sample["numeric_mask"][i] else rules.inverse.get(int(sample["value_text_ids"][i]), ""),
                    type_id=int(sample["type_ids"][i]), hours_before_last_input=float((sample["times"][-1]-sample["times"][i])*24),
                    plr_known=key in rules.features, attribution=float(attribution[i]),
                    component_attributions={k:float(v[i]) for k,v in components.items()}, rounding_attribution=float(rounding[i]),
                    is_terminal=i==length-1))
            case = dict(**job, task=spec["name"], rival=rival, predicted_class=prediction,
                correct=prediction==y, input_events=length, actual_score=actual_score, baseline_score=baseline_score,
                actual_probabilities=torch.softmax(scorer.actual_logits/.07,dim=-1).cpu().tolist(),
                type_time_only_probabilities=torch.softmax(scorer.baseline_logits/.07,dim=-1).cpu().tolist(),
                ig_steps=steps, completeness_error=error,
                completeness_pass=error<=max(.002,.05*abs(actual_score-baseline_score)),
                interventions=interventions, individual_event_masks=individual, top_events=event_rows,
                component_total_attribution={k:float(v.sum()) for k,v in components.items()},
                clinical_content_delta=actual_score-baseline_score)
            case["random_match_levels"] = [levels for _, levels in controls]
            out = task_directory(args, spec["name"]) / "input_attribution" / f"case_{job['case_number']:04d}"
            write_json(out / "case.json", case)
            np.savez(out / "event_attributions.npz", source_sequence_positions=positions,
                item_ids=sample["item_ids"], unit_ids=sample["unit_ids"], value_text_ids=sample["value_text_ids"],
                numeric_values=sample["numeric_values"], numeric_mask=sample["numeric_mask"], times=sample["times"],
                type_ids=sample["type_ids"], attribution=attribution, **components, rounding=rounding)
            summaries.append(case)
        finally:
            scorer.close()
        assert not any(p.grad is not None for p in model.parameters())
        print(json.dumps(dict(stage="attribution", completed=n, total=len(jobs), task=spec["name"],
                              input_events=length, completeness_error=error, ig_steps=steps)), flush=True)
        write_json(args.output.with_suffix(".progress.json"), dict(completed=n, total=len(jobs)))
    write_json(args.output, dict(protocol=dict(protocol, reference="empty clinical field projections; retains event types, times, and projection biases",
        attribution_target="true class cosine minus fixed highest competing class cosine", max_ig_steps=64,
        random_control="3 equal-count random sets; match type/numeric branch/position quintile when possible; final pooled event excluded",
        selected_for_diagnostics_only=True), cases=summaries))


def run_probes(args):
    """Split equivalent-input effects into unit-text and value-block interventions."""
    cache, model, mapping, rules, protos, protocol = prepare(args)
    columns, specs = cache["test"]["columns"], cache["metadata"]["task_specs"]
    folder = args.output.parent
    cases = []
    for shard in [0, 1]:
        cases += json.loads((folder / f"{args.dataset}_attribution_{shard}.json").read_text())["cases"]
    cases = [c for c in cases if c["case_number"] % args.shard_count == args.shard_id]
    report = []
    print(json.dumps(dict(stage="prepared", cases=len(cases))), flush=True)
    for count, case in enumerate(cases, 1):
        sample, _ = sample_record(cache, columns, case["record_index"], mapping, args.max_events)
        scorer = FusedScorer(model, sample, protos[case["task_id"]])
        y, rival = case["label"], case["rival"]
        baseline = float((scorer.actual_logits[y]-scorer.actual_logits[rival]).item())
        plans = [("align_all", "align", None), ("stress_all", "stress", None)]
        pairs = []
        for event in case["top_events"]:
            if event["numeric"]:
                i = event["position"]
                pair = (int(sample["item_ids"][i]), int(sample["unit_ids"][i]))
                if pair not in pairs and (rules.get(*pair, "align") or rules.get(*pair, "stress")):
                    pairs.append(pair)
                if len(pairs) == 2:
                    break
        for i, pair in enumerate(pairs):
            mode = "align" if rules.get(*pair, "align") else "stress"
            plans.append((f"pair_{i}", mode, pair))
        probes = []
        try:
            with torch.no_grad():
                for name, mode, pair in plans:
                    converted, changed = rules.convert(sample, mode, only_pair=pair)
                    if not changed.any():
                        continue
                    old_batch = scorer.batch
                    converted_batch = {k:v.cuda() for k,v in collate_sequences([converted]).items()}
                    scorer.batch = converted_batch
                    new_parts, _, _ = scorer.components()
                    scorer.batch = old_batch
                    effects = {}
                    for part in ["unit", "value", "joint"]:
                        blocks = dict(scorer.parts)
                        if part in ["unit", "joint"]:
                            blocks["unit"] = new_parts["unit"]
                        if part in ["value", "joint"]:
                            blocks["value"] = new_parts["value"]
                        logits = scorer.logits(scorer.assemble(blocks))
                        margin = float((logits[y]-logits[rival]).item())
                        effects[part] = dict(delta_true_margin=margin-baseline,
                            probabilities=torch.softmax(logits/.07, dim=-1).cpu().tolist(), predicted_class=int(logits.argmax()))
                    scorer.batch = converted_batch
                    direct = scorer.logits()
                    scorer.batch = old_batch
                    if not torch.allclose(direct, logits, atol=1e-5, rtol=1e-5):
                        raise ValueError("Joint unit/value patch differs from the equivalent raw-input forward")
                    probes.append(dict(name=name, mode=mode, changed_events=int(changed.sum()),
                        code=rules.inverse.get(pair[0], "") if pair else None,
                        original_unit=rules.inverse.get(pair[1], "") if pair else None,
                        effects=effects))
        finally:
            scorer.close()
        report.append(dict(case_number=case["case_number"], task=case["task"], label=y, rival=rival,
                           baseline_score=baseline, probes=probes))
        print(json.dumps(dict(stage="unit_probes", completed=count, total=len(cases))), flush=True)
    assert not any(p.grad is not None for p in model.parameters())
    write_json(args.output, dict(protocol=dict(protocol,
        intervention="unit/value projected activation blocks; joint is a valid equivalent input; isolated blocks are mechanism probes"),
        cases=report, unit_rules=rules.report()))


def run_groups(args):
    """Validate repeated clinical-item groups with direct masked forwards."""
    cache, model, mapping, rules, protos, protocol = prepare(args)
    columns = cache["test"]["columns"]
    cases = sum([json.loads((args.output.parent / f"{args.dataset}_attribution_{i}.json").read_text())["cases"]
                 for i in [0, 1]], [])
    cases = [c for c in cases if c["case_number"] % args.shard_count == args.shard_id]
    result = []
    for number, case in enumerate(cases, 1):
        sample, _ = sample_record(cache, columns, case["record_index"], mapping, args.max_events)
        event_path = task_directory(args, case["task"]) / "input_attribution" / f"case_{case['case_number']:04d}" / "event_attributions.npz"
        with np.load(event_path) as saved:
            attribution = saved["attribution"]
        items = np.asarray(sample["item_ids"])
        unique, inv = np.unique(items[:-1], return_inverse=True)
        mass = np.bincount(inv, weights=np.abs(attribution[:-1]))
        selected = unique[np.argsort(-mass)[:3]]
        scorer = FusedScorer(model, sample, protos[case["task_id"]])
        y, rival = case["label"], case["rival"]
        baseline = float((scorer.actual_logits[y]-scorer.actual_logits[rival]).item())
        rows = []
        try:
            with torch.no_grad():
                for item in selected:
                    positions = np.flatnonzero(items[:-1] == item)
                    rng = np.random.default_rng([args.seed, case["case_number"], int(item)])
                    free = np.flatnonzero(items[:-1] != item)
                    mask_types = np.asarray(sample["type_ids"])[positions]
                    mask_numeric = np.asarray(sample["numeric_mask"])[positions]
                    matched = free[(np.asarray(sample["type_ids"])[free] == mask_types[0])
                                   & (np.asarray(sample["numeric_mask"])[free] == mask_numeric[0])]
                    pool = matched if len(matched) >= len(positions) else free
                    if len(pool) < len(positions):
                        pool = np.arange(len(items)-1)
                    controls = [rng.choice(pool, len(positions), replace=False) for _ in [0, 1]]
                    effects = {}
                    plans = {"group":(positions,None),"unit_group":(positions,"unit"),
                             "value_group":(positions,"value"),"item_group":(positions,"item"),
                             "random0":(controls[0],None),"random1":(controls[1],None)}
                    for name,(indices,part) in plans.items():
                        logits = scorer.logits(scorer.patched(indices,part))
                        margin = float((logits[y]-logits[rival]).item())
                        effects[name] = dict(delta_true_margin=margin-baseline,predicted_class=int(logits.argmax()),
                            probabilities=torch.softmax(logits/.07,dim=-1).cpu().tolist())
                    rows.append(dict(code=rules.inverse.get(int(item),'(unknown)'),events_masked=len(positions),
                        final_readout_preserved=True,
                        random_type_numeric_matched=bool(np.all(mask_types==mask_types[0])
                            and np.all(mask_numeric==mask_numeric[0]) and len(matched)>=len(positions)),effects=effects))
        finally:
            scorer.close()
        result.append(dict(case_number=case['case_number'],task=case['task'],label=y,rival=rival,
                           baseline_score=baseline,groups=rows))
        print(json.dumps(dict(stage='group_masks',completed=number,total=len(cases))),flush=True)
    write_json(args.output,dict(protocol=dict(protocol,final_readout_preserved=True),cases=result))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--dataset", choices=["ehrshot", "renji"], required=True)
    parser.add_argument("--version", choices=["Best", "Final"], default="Best")
    parser.add_argument("--mode", choices=["units", "attribution", "probes", "groups"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=1000)
    parser.add_argument("--cases-per-stratum", type=int, default=2)
    parser.add_argument("--case-limit", type=int, default=0)
    parser.add_argument("--attempt", default="input_diagnostics")
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--max-events", type=int, default=32768)
    parser.add_argument("--tokens-per-batch", type=int, default=131072)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.mode == "units":
        run_units(args)
    elif args.mode == "attribution":
        run_attribution(args)
    elif args.mode == "probes":
        run_probes(args)
    else:
        run_groups(args)


if __name__ == "__main__":
    main()
