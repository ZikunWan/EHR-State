"""Publish sampled supervised histories and fixed, explicit semantic labels."""
import json
import os

import numpy as np

from ehr_state.datasets.eicu.task_info import TASK_INFO as EICU
from ehr_state.datasets.mimic_iv.task_info import TASK_INFO as MIMIC
from ehr_state.preprocessing.build_posttraining_cache import file_signature, write_json


def export_samples(args, clinical, measurement, clinical_tasks, targets, budget):
    out = args.export
    os.makedirs(out, exist_ok=True)
    if os.path.exists(os.path.join(out, "complete.json")):
        raise FileExistsError("Sampled cache is already complete")
    texts, specs = {}, []
    for task in clinical_tasks:
        info = (MIMIC if task["dataset"] == "mimic_iv" else EICU)[task["name"]]
        prompts = info["candidate_prompts"]
        if task["name"] in {"final_acuity", "imminent_discharge"}:
            # GenHPF uses pandas' lexicographic categorical encoding, rather
            # than the display order of candidate prompts.
            keys = sorted(prompts)
            if task["name"] == "imminent_discharge":
                keys = sorted(keys, key=lambda x: "No Discharge" if x == "No discharge" else x)
            labels = [prompts[key] for key in keys]
        else:
            labels = list(prompts.values())
        if len(labels) != len(task["prototype_keys"]):
            raise ValueError(f"Label semantics differ from numeric classes: {task['name']}")
        task_id = len(specs)
        keys = [f"posttraining:{task_id}:{i}" for i in range(len(labels))]
        texts.update(zip(keys, labels))
        specs.append(dict(task, task_id=task_id, prototype_keys=keys, label_texts=labels))
    offset = len(specs)
    label_lookup = np.full((len(targets), 3), -1, dtype=np.int8)
    for i, target in enumerate(targets):
        labels = target["label_values"]
        label_lookup[i, labels] = np.arange(len(labels))
        keys = [f"posttraining:{offset+i}:{j}" for j in range(len(labels))]
        texts.update(zip(keys, target["prototype_texts"]))
        specs.append(dict(name=target["key"], type="classification", task_id=offset+i,
            group="medication_response", prototype_keys=keys, label_values=labels,
            label_texts=target["prototype_texts"], binary=len(labels) == 2))
    order = np.lexsort((measurement[:, 2], measurement[:, 1], measurement[:, 0]))
    med = measurement[order]
    starts = np.r_[0, np.flatnonzero(np.any(med[1:, :2] != med[:-1, :2], axis=1)) + 1]
    counts = np.diff(np.r_[starts, len(med)])
    n = len(clinical)
    np.savez(os.path.join(out, "inputs.npz"),
        sequence_source=np.r_[clinical.sequence_source.to_numpy(), np.zeros(len(starts))].astype(np.uint8),
        sequence_index=np.r_[clinical.sequence_index.to_numpy(), med[starts, 0]].astype(np.int32),
        cutoff=np.r_[clinical.length.to_numpy(), med[starts, 1]].astype(np.int32),
        label_start=np.r_[np.arange(n), n + starts].astype(np.int32),
        label_count=np.r_[np.ones(n), counts].astype(np.int16))
    mapped = label_lookup[med[:, 2], med[:, 3]]
    if (mapped < 0).any():
        raise ValueError("Selected label is absent from the training class set")
    np.savez(os.path.join(out, "labels.npz"),
        task_id=np.r_[clinical.budget_task_id.to_numpy(), offset + med[:, 2]].astype(np.int16),
        label=np.r_[clinical.label.to_numpy(), mapped].astype(np.int8))
    write_json(os.path.join(out, "task_specs.json"), specs)
    write_json(os.path.join(out, "prototype_texts.json"), texts)
    write_json(os.path.join(out, "budget.json"), budget)
    write_json(os.path.join(out, "complete.json"), dict(format="ehr_state.supervised_histories.v1", split="train",
        cap_per_task=args.cap, seed=args.seed, inputs=n+len(starts), labels=n+len(med), tasks=len(specs),
        signature={os.path.basename(p): file_signature(p) for p in (os.path.join(out, name) for name in os.listdir(out)) if os.path.isfile(p)},
        source_cache=str(args.cache), empty_histories_excluded=budget["empty_clinical_histories_excluded"]))
    print(json.dumps(dict(stage="sampled_cache_exported", inputs=n+len(starts), labels=n+len(med))), flush=True)
