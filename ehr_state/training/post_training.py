"""Run supervised post-training and downstream evaluation."""

from __future__ import annotations

import argparse
import heapq
import json
import math
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
import torch.nn.functional as F
from safetensors.torch import load_file
from sklearn.metrics import accuracy_score, average_precision_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset

from ehr_state.datasets.ehrshot.dataset import EHRSHOTDataset
from ehr_state.datasets.eicu.dataset import EICUDataset
from ehr_state.datasets.mimic_iv.dataset import (
    IndexedTimelineWindows,
    MimicIVDataset,
    ParquetSequenceStore,
)
from ehr_state.datasets.mimic_iv.dataset import exact_history as exact_history
from ehr_state.datasets.pds.dataset import PDSDataset
from ehr_state.datasets.renji.dataset import RenjiDataset
from ehr_state.models.ehr_encoder.config import EHREncoderConfig
from ehr_state.models.precomputed_embedding_adapter import PrecomputedEmbeddingAdapter
from ehr_state.models.predictor import SemanticSFT
from ehr_state.preprocessing.build_lab_evaluation_cache import sample_rows
from ehr_state.training.pretraining.ntp import collate_sequences
from ehr_state.utils import file_signature, matches_signature, read_text, write_text
from ehr_state.utils.checkpoint import (
    load_checkpoint_weights,
    resolved_model_config,
    save_model_safetensors,
)


def stratified_indices(available, labels, limit, rng):
    if len(available) <= limit:
        return np.asarray(available)
    classes, counts = np.unique(labels[available], return_counts=True)
    expected = counts * (limit / len(available))
    quotas = np.minimum(counts, np.maximum(1, np.floor(expected).astype(int)))
    while quotas.sum() < limit:
        candidates = np.where(quotas < counts, expected - quotas, -np.inf)
        quotas[int(np.argmax(candidates))] += 1
    while quotas.sum() > limit:
        candidates = np.where(quotas > 1, quotas - expected, -np.inf)
        quotas[int(np.argmax(candidates))] -= 1
    return np.sort(np.concatenate([rng.choice(available[labels[available] == value], int(quota), replace=False)
                                  for value, quota in zip(classes, quotas)]))


def union_components(source, target, target_matrix, source_matrix):
    """Keep every pretrained ID/PLR lookup intact; append unseen frozen texts."""
    vocab = dict(source["component_vocab"])
    mapping = np.zeros(int(target["component_vocab_size"]), dtype=np.int64)
    mapping[1] = 1
    additions = []
    for text, index in target["component_vocab"].items():
        index = int(index)
        if index in (0, 1):
            continue
        if text not in vocab:
            vocab[text] = len(source_matrix) + len(additions)
            additions.append(target_matrix[index])
        mapping[index] = int(vocab[text])
    matrix = torch.cat([source_matrix.float(), torch.stack(additions).float()]) if additions else source_matrix.float()
    return mapping, matrix, len(additions)


def supervised_component_metadata(source, native, matrix_rows):
    """Replay the SFT union so its appended text IDs remain stable at transfer."""
    result = dict(source, component_vocab=dict(source["component_vocab"]))
    next_id = int(source["component_vocab_size"])
    for text, index in native["component_vocab"].items():
        if int(index) not in (0, 1) and text not in result["component_vocab"]:
            result["component_vocab"][text] = next_id
            next_id += 1
    if next_id != matrix_rows:
        raise ValueError("SFT component vocabulary does not match the checkpoint")
    result["component_vocab_size"] = next_id
    return result


def frozen_bundle(root, weights, dataset, max_events, cache_directory=None, checkpoint_override=None):
    folder = ("downstream_code_age_days_units_v2_icdo3_care_site" if dataset == "ehrshot" else "downstream_record_year1_age_days")
    directory = os.fspath(cache_directory) if cache_directory is not None else os.path.join(root, "input/cache", dataset, folder)
    source_directory = os.path.join(root, "input/cache/timeline_mimic_iv_eicu/v5_diagnoses/ntp_adapter_patient_mimic_hospital_eicu")
    source_payload = torch.load(os.path.join(source_directory, "adapter.pt"), map_location="cpu", weights_only=False)
    native = torch.load(os.path.join(root, "input/cache/ehr_bench/patient/adapter_age_days/adapter.pt"),
                        map_location="cpu", weights_only=False)
    if dataset in ("mimic_iv", "eicu"):
        from ehr_state.datasets.mimic_iv.dataset import ParquetSequenceStore
        directory = os.fspath(cache_directory) if cache_directory is not None else os.path.join(root, "input/cache", "ehr_bench" if dataset == "mimic_iv" else "genhpf")
        cache = torch.load(os.path.join(directory, "downstream.pt" if cache_directory is not None else "downstream_age_days.pt"), map_location="cpu", weights_only=False)
        canonical = cache["metadata"].get("sequence_cache") == "v5_diagnoses"
        components = source_payload if canonical or dataset == "eicu" else native
        metadata, target_matrix = components["metadata"], components["embedding_matrix"]
        if canonical:
            sequences = ParquetSequenceStore(source_directory, split=None)
        elif dataset == "mimic_iv":
            sequences = ParquetSequenceStore(os.path.join(root, "input/cache/ehr_bench/patient/adapter_age_days"), split=None)
        else:
            from ehr_state.datasets.eicu.dataset import legacy_eicu_stay_positions

            sequences = ParquetSequenceStore(source_directory, split=None)
            positions, age_days = legacy_eicu_stay_positions(
                root, sequences.index, sequences.segments, split="test"
            )
            old_ids = np.asarray(cache["test"]["columns"]["sequence_index"], dtype=np.int64)
            cache["test"]["columns"] = dict(cache["test"]["columns"])
            columns = cache["test"]["columns"]
            columns["sequence_index"] = positions[old_ids]
            columns["cutoff_age"] = age_days[old_ids] + columns["cutoff_hours"] / 24
        cache["sequences"] = sequences
        semantic = None
    else:
        cache = torch.load(os.path.join(directory, "downstream.pt"), map_location="cpu", weights_only=False)
        metadata = cache["metadata"]
        components = torch.load(os.path.join(directory, "component_embeddings.pt"), map_location="cpu", weights_only=False)
        target_matrix = components.get("embedding_matrix", components.get("component_embeddings"))
        semantic = torch.load(os.path.join(directory, "semantic_embeddings.pt"), map_location="cpu", weights_only=False)
        semantic = semantic.get("embeddings", semantic)
    if metadata.get("time_unit") != "days":
        raise ValueError("Age-RoPE evaluation requires age in days")
    source = source_payload["metadata"]
    checkpoint = os.fspath(checkpoint_override) if checkpoint_override is not None else os.path.join(weights, "model.safetensors")
    state = load_checkpoint_weights(checkpoint)
    if "task_prototypes" in state or "state_projection.weight" in state:
        source = supervised_component_metadata(source, native["metadata"], len(state["component_embedding.weight"]))
    resolved = json.loads(read_text(os.path.join(weights, "resolved_config.json")))
    values = resolved["model"]
    if semantic is None:
        specs = json.loads(read_text(os.path.join(os.fspath(resolved["sampled_cache"]), "task_specs.json")))
        semantic = {}
        for spec in cache["metadata"]["task_specs"]:
            if spec["type"] != "classification" or spec["name"].casefold() == "diagnosis":
                continue
            if "source_task_id" in spec:
                matched = specs[int(spec["source_task_id"])]
                if matched["name"] != spec["source_task_name"] or matched["label_values"] != spec["label_values"]:
                    raise ValueError("Evaluation labels differ from the frozen source task")
            else:
                matched = next(s for s in specs if s.get("dataset") == dataset and s["name"] == spec["name"])
            assert len(spec["prototype_keys"]) == len(matched["prototype_keys"])
            for j, key in enumerate(spec["prototype_keys"]):
                semantic[key] = state["task_prototypes"][matched["task_id"], j].float()
    if values.get("dim") != 768 or values.get("depth") != 9 or values.get("position_encoding") != "age_rope":
        raise ValueError("Unexpected pretrained architecture")
    values = dict(values, numeric_feature_keys=source["numeric_feature_keys"],
                  text_dim=int(target_matrix.shape[1]), max_sequence_length=max_events)
    mapping, matrix, appended = union_components(source, metadata, target_matrix, state["component_embedding.weight"])
    model = PrecomputedEmbeddingAdapter(EHREncoderConfig(**values), matrix)
    encoder_state = {key: value for key, value in state.items() if key.startswith("encoder.")}
    encoder_state["component_embedding.weight"] = model.component_embedding.weight.detach()
    model.load_state_dict(encoder_state, strict=True)
    if "state_projection.weight" in state:
        projection = torch.nn.Linear(values["dim"], values["text_dim"])
        projection.load_state_dict({key: state["state_projection." + key] for key in ("weight", "bias")}, strict=True)
        model.state_projection = projection
    model.requires_grad_(False)
    model.eval()
    device = torch.device("cuda:0")
    model.to(device)
    del state, matrix, target_matrix, encoder_state
    return cache, semantic, model, mapping, checkpoint, appended


def initialize_supervised_stage(model, checkpoint):
    """Warm-start a new objective, preserving the learned shared projection."""
    checkpoint = os.fspath(checkpoint)
    values = json.loads(read_text(os.path.join(os.path.dirname(checkpoint), "resolved_config.json")))["model"]
    for key in ("heads", "kv_heads", "position_encoding", "rope_base"):
        if values[key] != getattr(model.config, key):
            raise ValueError(f"Supervised initialization differs at {key}")
    state = load_file(str(checkpoint))
    projected = isinstance(model.state_projection, torch.nn.Linear)
    # Task IDs and their fixed semantic vectors must retain their meaning.
    for key in ("task_prototypes", "prototype_mask"):
        expected = getattr(model, key).detach().cpu()
        if not torch.equal(state[key], expected.to(state[key].dtype)):
            raise ValueError(f"Supervised initialization changes {key}")
    model.load_state_dict(state, strict=True)
    return dict(path=str(checkpoint), signature=file_signature(checkpoint),
                projection_restored=projected, optimizer="fresh for the new supervised stage")


def collate(samples):
    lengths = torch.tensor([len(s["event_ids"]) for s in samples], dtype=torch.long)
    result = {}
    for key in ["event_ids", "item_ids", "unit_ids", "value_text_ids", "type_ids"]:
        result[key] = torch.cat([torch.as_tensor(s[key], dtype=torch.long) for s in samples]).unsqueeze(0)
    for key in ["times", "numeric_values", "numeric_mask"]:
        result[key] = torch.cat([torch.as_tensor(s[key], dtype=torch.float32) for s in samples]).unsqueeze(0)
    result["seq_mask"] = torch.ones_like(result["event_ids"], dtype=torch.bool)
    result["cu_seqlens"] = torch.cat([torch.zeros(1,dtype=torch.int32), lengths.cumsum(0).to(torch.int32)])
    result["packed_max_seqlen"] = lengths.max().to(torch.int32)
    result["sample_ids"] = torch.repeat_interleave(torch.arange(len(samples)), torch.tensor([len(s["labels"]) for s in samples]))
    result["task_ids"] = torch.cat([torch.as_tensor(s["task_ids"], dtype=torch.long) for s in samples])
    result["labels"] = torch.cat([torch.as_tensor(s["labels"], dtype=torch.long) for s in samples])
    if "transition_pre_classes" in samples[0]:
        before = torch.cat([torch.as_tensor(s["transition_pre_classes"], dtype=torch.long) for s in samples])
        indices = torch.nonzero(before >= 0, as_tuple=True)[0]
        result["transition_rows"] = indices
        result["transition_pre_classes"] = before[indices]
    return result


def batches(lengths, budget=65536, max_samples=256, seed=42, shuffle=True, world_size=1, target_steps=None):
    if len(lengths) == 0 or np.any(np.asarray(lengths) <= 0) or np.max(lengths) > budget:
        raise ValueError("Invalid input lengths or token budget")
    order = np.random.default_rng(seed).permutation(len(lengths)) if shuffle else np.arange(len(lengths))
    result, current, tokens = [], [], 0
    for raw in order:
        index = int(raw)
        n = int(lengths[index])
        if current and (tokens+n > budget or len(current) == max_samples):
            result.append(current)
            current, tokens = [], 0
        current.append(index)
        tokens += n
    if current:
        result.append(current)
    if target_steps is not None:
        target = int(target_steps) * world_size
        if not len(result) <= target <= len(lengths):
            raise ValueError(f"Cannot fit all inputs in {target_steps} steps with token budget {budget}; need at least {math.ceil(len(result)/world_size)}")
        heap = [(-len(group), i) for i, group in enumerate(result) if len(group) > 1]
        heapq.heapify(heap)
        while len(result) < target:
            _, i = heapq.heappop(heap)
            group = result[i]
            middle = len(group) // 2
            result[i] = group[:middle]
            result.append(group[middle:])
            for j in (i, len(result)-1):
                if len(result[j]) > 1:
                    heapq.heappush(heap, (-len(result[j]), j))
        # Mix split and original batches so the extra steps are not a short-input tail.
        np.random.default_rng(seed+1).shuffle(result)
    while len(result) % world_size:
        index = max((i for i,b in enumerate(result) if len(b)>1), key=lambda i:len(result[i]))
        group = result[index]
        middle = len(group)//2
        result[index:index+1] = [group[:middle],group[middle:]]
    return result


class Histories(Dataset):
    def __init__(self, root, cache, native_mapping, max_events, validation=None, transition_classes=None):
        self.max_events, self.mapping, self.validation = max_events, native_mapping, validation
        base = os.path.join(root, "input/cache/timeline_mimic_iv_eicu/v5_diagnoses")
        source = ParquetSequenceStore(os.path.join(base, "ntp_adapter_patient_mimic_hospital_eicu"), split=None)
        self.full = source if validation is not None else None
        self.native = ParquetSequenceStore(os.path.join(root, "input/cache/ehr_bench/patient/adapter_age_days"), split=None)
        self.indexed = None
        self.native_indexed = None
        if validation is None:
            self.indexed = IndexedTimelineWindows(os.fspath(os.environ.get('EHR_SFT_V5_INDEX',os.path.join(base, "vr_indexed_patient_mimic_hospital_eicu"))), source_directory=source.directory, expected_identity=source.cache_identity)
            self.to_train = np.full(len(source), -1, dtype=np.int32)
            mask = source.index.split.eq("train").to_numpy()
            self.to_train[mask] = np.arange(mask.sum())
            native_index_path = os.fspath(os.environ.get(
                "EHR_SFT_NATIVE_INDEX", os.path.join(root, "input/cache/posttraining/native_indexed_200k")
            ))
            if os.path.exists(os.path.join(native_index_path, "verified.json")):
                self.native_indexed = IndexedTimelineWindows(
                    native_index_path, source_directory=self.native.directory,
                    expected_identity=self.native.cache_identity,
                )
            self.inputs = dict(np.load(os.path.join(cache, "inputs.npz")))
            self.labels = dict(np.load(os.path.join(cache, "labels.npz")))
            self.transition_classes = None
            if transition_classes is not None:
                self.transition_classes = np.load(transition_classes, mmap_mode="r", allow_pickle=False)
                if (self.transition_classes.shape != self.labels["label"].shape
                        or self.transition_classes.dtype != np.int8):
                    raise ValueError("Transition classes must align with the supervised labels")

    def __len__(self):
        return len(self.validation) if self.validation is not None else len(self.inputs["cutoff"])

    def __getitem__(self, index):
        if self.validation is not None:
            row = self.validation[index]
            source = self.native if row["sequence_source"] else self.full
            sequence = source[row["sequence_index"]]
            sample = exact_history(sequence,row,self.max_events)
            source_id = row["sequence_source"]
            task_ids = row.get("task_ids", [row["task_id"]])
            labels = row.get("labels", [row["label"]])
        else:
            source_id = int(self.inputs["sequence_source"][index])
            sequence = int(self.inputs["sequence_index"][index])
            cutoff = int(self.inputs["cutoff"][index])
            backend = self.native_indexed if source_id else self.indexed
            if not source_id:
                sequence = int(self.to_train[sequence])
                if sequence < 0:
                    raise ValueError("Training history belongs to a held-out patient")
            if backend is None:
                original = self.native[sequence]
                if cutoff > len(original["event_ids"]):
                    raise ValueError("Native prefix exceeds patient history")
                sample = {
                    key: np.asarray(original[key])[max(0, cutoff - self.max_events):cutoff]
                    for key in (
                        "event_ids", "item_ids", "unit_ids", "value_text_ids", "times",
                        "numeric_values", "numeric_mask", "type_ids",
                    )
                }
            else:
                sample = backend.get_window(sequence, max(0, cutoff - self.max_events), cutoff)
            start = int(self.inputs["label_start"][index])
            count = int(self.inputs["label_count"][index])
            task_ids,labels = self.labels["task_id"][start:start+count],self.labels["label"][start:start+count]
            if self.transition_classes is not None:
                sample["transition_pre_classes"] = self.transition_classes[start:start+count].copy()
        if source_id:
            for key in ["item_ids","unit_ids","value_text_ids"]:
                sample[key] = self.mapping[np.asarray(sample[key],dtype=np.int64)]
        sample.update(task_ids=task_ids,labels=labels)
        return sample


def validation_records(root, specs, limit=128):
    from ehr_state.datasets.eicu.dataset import legacy_eicu_stay_positions

    base = os.path.join(root, "input/cache/timeline_mimic_iv_eicu/v5_diagnoses/ntp_adapter_patient_mimic_hospital_eicu")
    index = pd.read_csv(os.path.join(base, "sequence_index.csv"),dtype=str,keep_default_na=False)
    segments = pd.read_csv(os.path.join(base, "segments.csv"),dtype=str,keep_default_na=False)
    eicu_positions, eicu_age_days = legacy_eicu_stay_positions(root, index, segments, split="val")
    rng = np.random.default_rng(42)
    result=[]
    for ds,cache_name in [("mimic_iv","ehr_bench"),("eicu","genhpf")]:
        payload=torch.load(os.path.join(root, "input/cache", cache_name, "downstream_age_days.pt"),map_location="cpu",weights_only=False)
        columns=payload["validation"]["columns"]
        for old_id,spec in enumerate(payload["metadata"]["task_specs"]):
            match=next((s for s in specs if s.get("dataset")==ds and s["name"]==spec["name"]),None)
            if match is None:continue
            y=np.asarray(columns["label"],dtype=np.int64)
            chosen=stratified_indices(np.flatnonzero(columns["task_id"]==old_id),y,limit,rng)
            for i in chosen:
                row=dict(task_id=match["task_id"],label=int(y[i]),sequence_source=1 if ds=="mimic_iv" else 0)
                old_seq=int(columns["sequence_index"][i])
                if ds=="mimic_iv":
                    row.update(sequence_index=old_seq,cutoff_time_ns=int(columns["cutoff_time_ns"][i]))
                    for key in ("input_idx_ranges","event_ranges"):
                        if key in columns:row[key]=str(columns[key][i])
                else:
                    sequence_index = int(eicu_positions[old_seq])
                    if sequence_index < 0:
                        continue
                    row.update(
                        sequence_index=sequence_index,
                        cutoff_age=float(eicu_age_days[old_seq]) + float(columns["cutoff_hours"][i]) / 24,
                    )
                result.append(row)
    return result


def train(args):
    import deepspeed
    rank=int(os.environ.get("RANK",0));world=int(os.environ.get("WORLD_SIZE",1));local=int(os.environ.get("LOCAL_RANK",0))
    torch.cuda.set_device(local);dist.init_process_group("nccl");device=torch.device("cuda",local)
    torch.set_num_threads(2);torch.manual_seed(42)
    config=json.loads(read_text(args.config));root=os.fspath(config["root"]);cache=os.fspath(config.get("sampled_cache",os.path.join(root, "input/cache/posttraining/sampled_200k")));output=os.fspath(config["output"])
    max_events=int(config.get("max_events",16384))
    os.makedirs(output, exist_ok=True)
    state=load_checkpoint_weights(config["pretrained_checkpoint"])
    source=torch.load(os.path.join(root, "input/cache/timeline_mimic_iv_eicu/v5_diagnoses/ntp_adapter_patient_mimic_hospital_eicu/adapter.pt"),map_location="cpu",weights_only=False)
    native=torch.load(os.path.join(root, "input/cache/ehr_bench/patient/adapter_age_days/adapter.pt"),map_location="cpu",weights_only=False)
    mapping,matrix,_=union_components(source["metadata"],native["metadata"],native["embedding_matrix"],state["component_embedding.weight"])
    specs=json.loads(read_text(os.path.join(cache, "task_specs.json")));semantic=torch.load(os.path.join(cache, "semantic_embeddings.pt"),map_location="cpu",weights_only=False)["embeddings"]
    width=max(len(s["prototype_keys"]) for s in specs);proto=torch.zeros(len(specs),width,768);mask=torch.zeros(len(specs),width,dtype=torch.bool)
    for i,s in enumerate(specs):
        for j,key in enumerate(s["prototype_keys"]):proto[i,j]=semantic[key];mask[i,j]=True
    values=resolved_model_config(os.fspath(config["pretrained_checkpoint"]))
    values.update(text_dim=768,numeric_feature_keys=source["metadata"]["numeric_feature_keys"],max_sequence_length=max_events)
    model=SemanticSFT(EHREncoderConfig(**values),matrix,proto,mask,
                      use_state_projection=bool(config.get("use_state_projection",True)))
    loaded = {key: value for key, value in model.state_dict().items() if not key.startswith("encoder.")}
    loaded.update((key, value) for key, value in state.items() if key.startswith("encoder."))
    model.load_state_dict(loaded, strict=True)
    initialization = initialize_supervised_stage(model, config["initial_supervised_checkpoint"]) if config.get("initial_supervised_checkpoint") else None
    model.encoder.activation_checkpointing=bool(config.get("activation_checkpointing",True))
    if rank==0:
        frozen_heads={k:v for k,v in state.items() if k.startswith(("ntp.","value_ranking.","value_unit."))}
        save_model_safetensors(frozen_heads,os.path.join(output, "frozen_pretraining_heads.safetensors"))
        write_text(os.path.join(output, "generation_heads.json"), json.dumps(dict(source=config["pretrained_checkpoint"],signature=file_signature(os.path.join(output, "frozen_pretraining_heads.safetensors")),usage="Merge these frozen heads with the supervised encoder for trajectory generation"),indent=2))
    del state,source,native,matrix,loaded
    transition_classes = config.get("transition_classes")
    if transition_classes is not None:
        model.transition_weights = tuple(config["transition_weights"])
    train=Histories(root,cache,mapping,max_events,transition_classes=transition_classes)
    lengths=np.minimum(train.inputs["cutoff"],max_events)
    plan=batches(lengths,budget=int(config.get("tokens_per_gpu",65536)),max_samples=int(config.get("samples_per_gpu",256)),world_size=world,target_steps=config.get("target_steps"))
    train_loader=DataLoader(train,batch_sampler=plan[rank::world],num_workers=4,collate_fn=collate,pin_memory=True,persistent_workers=True)
    if config.get("validation_cache"):
        validation_payload=torch.load(config["validation_cache"],map_location="cpu",weights_only=False)
        if validation_payload["task_specs"]!=specs:
            raise ValueError("Validation task identity differs from training")
        vals=validation_payload["rows"]
    else:
        if len(specs)>29:
            raise ValueError("All-task post-training requires validation_cache covering every task")
        vals=validation_records(root,specs)
    val=Histories(root,cache,mapping,max_events,validation=vals)
    # Filter rare empty validation prefixes without extending the input clock.
    valid=[]
    for i in range(len(val)):
        try:val[i];valid.append(i)
        except ValueError as error:
            if "empty history" not in str(error).lower():raise
    val.validation=[vals[i] for i in valid]
    val_loader=DataLoader(val,batch_size=2,sampler=list(range(rank,len(val),world)),num_workers=2,collate_fn=collate,pin_memory=True)
    groups=[dict(params=[p for n,p in model.named_parameters() if p.requires_grad and not n.startswith("state_projection")],lr=1e-5)]
    projection_parameters=list(model.state_projection.parameters())
    if projection_parameters:groups.append(dict(params=projection_parameters,lr=1e-4))
    optimizer=torch.optim.AdamW(groups,weight_decay=.01)
    engine,optimizer,_,_=deepspeed.initialize(model=model,optimizer=optimizer,config={"train_micro_batch_size_per_gpu":1,"train_batch_size":world,"gradient_accumulation_steps":1,"bf16":{"enabled":True},"gradient_clipping":1.,"zero_optimization":{"stage":2,"overlap_comm":True,"contiguous_gradients":True,"reduce_bucket_size":50000000,"allgather_bucket_size":50000000},"steps_per_print":1000000000})
    total=len(train_loader);run=None
    if rank==0:
        import wandb
        wandb_dir=os.fspath(config.get("wandb_dir",output));os.makedirs(wandb_dir, exist_ok=True)
        run=wandb.init(project="ehr-training",entity="zackarywan-",name=config.get("run_name","100M-Post-training"),mode="online",dir=str(wandb_dir),config=dict(config,steps=total,epochs=1))
        write_text(os.path.join(output, "resolved_config.json"), json.dumps(dict(config,model=model.config.to_dict(),steps=total,epochs=1),indent=2))
        write_text(os.path.join(output, "initialization_verified.json"), json.dumps(dict(initialization_ready=True,world_size=world,steps=total,train_inputs=len(train),validation_records=len(val),wandb_url=run.url,supervised_initialization=initialization,
            use_state_projection=bool(config.get("use_state_projection",True)),
            state_projection_parameters=sum(p.numel() for p in engine.module.state_projection.parameters()),
            state_projection_keys=[k for k in engine.module.state_dict() if k.startswith("state_projection.")]),indent=2))
    dist.barrier();engine.train();started=time.monotonic();last=started;meter=torch.zeros(4,device=device,dtype=torch.float64);best_validation=-float('inf')
    for step,batch in enumerate(train_loader,1):
        batch={k:v.to(device,non_blocking=True) for k,v in batch.items()}
        n=batch["cu_seqlens"].numel()-1;global_n=torch.tensor(float(n),device=device);dist.all_reduce(global_n)
        progress=(step-1)/max(total,1)
        multiplier=min(1.,(step/max(1,total*.02))) if progress<.8 else .1+.9*max(0.,(1-progress)/.2)
        for group,base_lr in zip(optimizer.param_groups,[1e-5,1e-4]):group['lr']=base_lr*multiplier
        with torch.autocast("cuda",dtype=torch.bfloat16):result=engine(batch)
        loss=result["loss_sum"]*world/global_n
        if not torch.isfinite(loss):raise FloatingPointError("Nonfinite supervised loss")
        engine.backward(loss);engine.step()
        if step==1 and rank==0:
            write_text(os.path.join(output, "launch_verified.json"), json.dumps(dict(training_started=True,first_optimizer_step=1,world_size=world,steps=total,wandb_url=run.url),indent=2))
        meter+=torch.tensor([float(result["loss_sum"].detach()),n,len(batch["labels"]),batch["event_ids"].numel()],device=device)
        if step%10==0 or step==total:
            dist.all_reduce(meter);torch.cuda.synchronize();now=time.monotonic()
            memory=torch.tensor([torch.cuda.max_memory_allocated(),torch.cuda.max_memory_reserved()],device=device,dtype=torch.float64)
            dist.all_reduce(memory,op=dist.ReduceOp.MAX)
            if rank==0:
                record=dict(step=step,total_steps=total,loss=float(meter[0]/meter[1]),histories=int(meter[1]),labels=int(meter[2]),tokens=int(meter[3]),seconds_per_step=(now-last)/(10 if step%10==0 else step%10),learning_rate=optimizer.param_groups[0]['lr'],peak_allocated_gb=float(memory[0]/2**30),peak_reserved_gb=float(memory[1]/2**30))
                with open(os.path.join(output, "train_losses.jsonl"), "a") as f:f.write(json.dumps(record)+"\n")
                run.log({"trainer/step":step,**{"train/"+k:v for k,v in record.items() if isinstance(v,(int,float))}});print(json.dumps(record),flush=True)
            meter.zero_();last=now
        if step%500==0 or step==total:
            engine.eval();pred=[];val_loss=torch.zeros(2,device=device,dtype=torch.float64)
            with torch.inference_mode():
                for vb in val_loader:
                    vb={k:v.to(device) for k,v in vb.items()}
                    with torch.autocast("cuda",dtype=torch.bfloat16):res=engine(vb)
                    val_loss[0]+=res["loss_sum"].double();val_loss[1]+=vb["cu_seqlens"].numel()-1
                    probabilities=res["logits"].float().softmax(-1).cpu().numpy()
                    pred.extend(zip(vb['task_ids'].tolist(),vb['labels'].tolist(),probabilities.tolist()))
            dist.all_reduce(val_loss);gathered=[None]*world;dist.all_gather_object(gathered,pred)
            if rank==0:
                metrics={}
                for task in range(len(specs)):
                    rows=[r for part in gathered for r in part if r[0]==task]
                    if not rows:continue
                    y=np.array([r[1] for r in rows]);k=int(mask[task].sum());p=np.array([r[2][:k] for r in rows])
                    if len(np.unique(y))==k:metrics[specs[task]['name']]=float(roc_auc_score(y,p[:,1])) if k==2 else float(roc_auc_score(y,p,multi_class='ovr',average='macro'))
                if len(metrics)!=len(specs):
                    raise ValueError("Validation must provide an AUROC for every supervised task")
                record=dict(step=step,val_loss=float(val_loss[0]/val_loss[1]),mean_auroc=float(np.mean(list(metrics.values()))),tasks=metrics,task_coverage=len(metrics))
                with open(os.path.join(output, "val_losses.jsonl"), "a") as f:f.write(json.dumps(record)+"\n")
                run.log({"trainer/step":step,"val/loss":record['val_loss'],"val/mean_auroc":record['mean_auroc'],**{"val/"+k:v for k,v in metrics.items()}})
                print(json.dumps(record),flush=True)
                if record['mean_auroc']>best_validation:
                    best_validation=record['mean_auroc']
                    torch.save(dict(model={k:v.detach().cpu() for k,v in engine.module.state_dict().items()},model_config=engine.module.config.to_dict(),step=step,validation=record),os.path.join(output, 'checkpoint_best.pt'))
            engine.save_checkpoint(str(os.path.join(output, "checkpoints")),tag=f"step_{step:09d}",client_state=dict(step=step,epochs=1,seed=42,rng_state=torch.get_rng_state(),cuda_rng_state=torch.cuda.get_rng_state(),sampled_cache_signature=file_signature(os.path.join(cache, "complete.json"))))
            if rank==0:save_model_safetensors(engine.module.state_dict(),os.path.join(output, "model.safetensors"))
            engine.train();last=time.monotonic()
        if args.max_steps and step>=args.max_steps:break
    if rank==0:
        if not args.max_steps:write_text(os.path.join(output, "complete.json"), json.dumps(dict(steps=total,epochs=1,elapsed_seconds=time.monotonic()-started)))
        run.finish()
    dist.barrier();dist.destroy_process_group()


def train_main(argv: list[str] | None = None) -> None:
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config', required=True);p.add_argument('--max-steps',type=int,default=0);p.add_argument('--local_rank',type=int,default=0);train(p.parse_args(argv))


DATASETS = {
    "mimic_iv": MimicIVDataset,
    "eicu": EICUDataset,
    "ehrshot": EHRSHOTDataset,
    "renji": RenjiDataset,
    "pds": PDSDataset,
}


def history_key(columns, index):
    fields = ("sequence_index", "cutoff_time_ns", "cutoff_hours", "cutoff_age", "cutoff",
              "input_idx_ranges", "event_ranges")
    return tuple((name, str(columns[name][index])) for name in fields if name in columns)


def shard_indices(indices, sequence_ids, shard_id, shard_count):
    return indices[np.asarray(sequence_ids)[indices] % shard_count == shard_id]


def pooled_states(model, batch):
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        states = model.pooled(batch)
        if hasattr(model, "state_projection"):
            states = model.state_projection(states)
    return F.normalize(states.float(), dim=-1)


def classification_metrics(labels, probabilities, raw_labels=None, label_values=None):
    labels = np.asarray(labels, dtype=np.int64)
    supported = (labels >= 0) & (labels < probabilities.shape[1])
    truth, scores = labels[supported], probabilities[supported]
    counts = dict(zip(*[a.tolist() for a in np.unique(truth, return_counts=True)]))
    auc = None
    if len(counts) == probabilities.shape[1]:
        auc = float(roc_auc_score(truth, scores[:, 1])) if scores.shape[1] == 2 else float(
            roc_auc_score(truth, scores, multi_class="ovr", average="macro"))
    result = dict(n=len(labels), native_supported_records=len(truth),
        unsupported_source_class_records=int((~supported).sum()), class_counts=counts,
        metric="AUROC" if probabilities.shape[1] == 2 else "macro AUROC", auroc=auc,
        accuracy=float(accuracy_score(truth, scores.argmax(-1))) if len(truth) else None)
    binary = {}
    if raw_labels is not None:
        if label_values is None or 1 not in label_values:
            raise ValueError("Lab task lacks a source-trained normal class")
        raw_labels = np.asarray(raw_labels)
        if not np.isin(raw_labels, [0, 1, 2]).all():
            raise ValueError("Invalid raw lab class")
        abnormal = (raw_labels != 1).astype(np.int8)
        probability = 1. - probabilities[:, list(label_values).index(1)]
        binary = dict(raw_labels=raw_labels, binary_labels=abnormal, binary_probabilities=probability)
        result.update(binary_n=len(abnormal), binary_abnormal_records=int(abnormal.sum()),
            binary_auroc=float(roc_auc_score(abnormal, probability)) if len(np.unique(abnormal)) == 2 else None,
            binary_accuracy=float(accuracy_score(abnormal, probability >= .5)) if len(abnormal) else None,
            binary_scoring="P(abnormal)=1-P(source normal class); no new head or fitting")
    return result, binary


def replace_label_vectors(semantic, target_specs, source_specs, bank, replacements):
    updated, changes = dict(semantic), {}
    for target_name, source_name in replacements.items():
        target = next((s for s in target_specs if s["name"] == target_name), None)
        source = next((s for s in source_specs if s["name"] == source_name and s.get("dataset") == "mimic_iv"), None)
        if target is None or source is None:
            raise ValueError("Unknown target task or MIMIC-IV source task")
        if len(target["prototype_keys"]) != 2 or len(source["prototype_keys"]) != 2:
            raise ValueError("Label replacement currently requires two binary tasks")
        for label, key in enumerate(target["prototype_keys"]):
            vector = bank[source["task_id"], label].float()
            if vector.shape != semantic[key].shape:
                raise ValueError("Source and target text dimensions differ")
            updated[key] = vector
        changes[target_name] = dict(source_task=source_name, source_task_id=source["task_id"],
            original_label_texts=target.get("label_texts"), replacement_label_texts=source["label_texts"],
            vector_source="frozen checkpoint task_prototypes", class_order="negative, positive")
    return updated, changes


def frozen_evaluate(args):
    if args.dataset == "pds" and args.cache_directory is None:
        raise ValueError("PDS requires an explicit trial-specific SAE classification cache")
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    started = time.monotonic()
    cache, semantic, model, mapping, checkpoint, appended = frozen_bundle(
        args.root, args.weights, args.dataset, args.max_events,
        checkpoint_override=args.checkpoint, cache_directory=getattr(args, "cache_directory", None))
    split = getattr(args, "split", "test")
    dataset = DATASETS[args.dataset].from_cache(
        cache, split=split, max_events=args.max_events, component_mapping=mapping
    )
    columns = cache[split]["columns"]
    labels = np.asarray(columns["label"], dtype=np.int64)
    specs = cache["metadata"]["task_specs"]
    trial = None
    if args.dataset == "pds":
        from ehr_state.datasets.pds.task_info import SAE_PROTOCOL, SAE_TASK

        trial = str(cache["metadata"]["trial_id"])
        if (len(specs) != 1 or specs[0]["name"] != SAE_TASK or not specs[0].get("binary")
                or cache["metadata"].get("task_protocol") != SAE_PROTOCOL):
            raise ValueError("Expected the PDS visit-level SAE classification cache")
    if "raw_label" in columns:
        branch = cache["metadata"]["task_protocol"].split("_")[1]
        specs = [dict(s, name=s["name"].replace("lab_", "lab_"+branch+"_", 1)) for s in specs]
    tasks = [(i, s) for i, s in enumerate(specs) if s["type"] == "classification"
             and s["name"].casefold() != "diagnosis"
             and (not args.tasks or s["name"] in args.tasks)]
    if not tasks:
        raise ValueError("No eligible classification tasks")
    original_semantic, label_changes = semantic, {}
    if getattr(args, "label_overrides", None) is not None:
        replacements = json.loads(read_text(args.label_overrides))
        if set(replacements) - {s["name"] for _, s in tasks}:
            raise ValueError("Label override names a task outside this evaluation")
        resolved = json.loads(read_text(os.path.join(args.weights, "resolved_config.json")))
        source_specs = json.loads(read_text(os.path.join(os.fspath(resolved["sampled_cache"]), "task_specs.json")))
        if os.path.splitext(checkpoint)[1] == ".safetensors":
            from safetensors import safe_open
            with safe_open(str(checkpoint), framework="pt", device="cpu") as handle:
                bank = handle.get_tensor("task_prototypes")
        else:
            bank = load_checkpoint_weights(checkpoint)["task_prototypes"]
        semantic, label_changes = replace_label_vectors(semantic, specs, source_specs, bank, replacements)
        del bank
    rng = np.random.default_rng(args.seed)
    selected, keys, representatives = {}, {}, []
    record_to_history = np.full(len(labels), -1, dtype=np.int64)
    for task_id, spec in tasks:
        available = np.flatnonzero(np.asarray(columns["task_id"]) == task_id)
        available = shard_indices(available, columns["sequence_index"], args.shard_id, args.shard_count)
        indices = available if not args.samples else stratified_indices(available, labels, args.samples, rng)
        selected[task_id] = indices
        for index in indices:
            key = history_key(columns, index)
            if key not in keys:
                keys[key] = len(representatives)
                representatives.append(int(index))
            record_to_history[index] = keys[key]
    print(json.dumps(dict(stage="prepared", dataset=args.dataset, tasks=len(tasks),
                          records=sum(map(len, selected.values())), histories=len(keys))), flush=True)
    features = np.full((len(keys), model.config.dim), np.nan, dtype=np.float32)
    lengths = np.zeros(len(keys), dtype=np.int32)
    device = next(model.parameters()).device
    pending, pending_ids, tokens, checked = [], [], 0, False

    def flush():
        nonlocal pending, pending_ids, tokens, checked
        if not pending:
            return
        # Dummy collator labels never enter model.pooled or its attention input.
        packed = collate([dict(s, task_ids=[0], labels=[0]) for s in pending])
        batch = {key: value.to(device) for key, value in packed.items()}
        values = pooled_states(model, batch)
        if not checked:
            example = {key: value.to(device) for key, value in collate_sequences([pending[0]]).items()}
            alone = pooled_states(model, example)
            agreement = float(F.cosine_similarity(values[:1], alone).item())
            if agreement < .999:
                raise ValueError(f"Packed/individual representation mismatch: {agreement}")
            checked = True
            print(json.dumps(dict(stage="packing_verified", cosine=agreement)), flush=True)
        if not torch.isfinite(values).all():
            raise ValueError("Non-finite patient states")
        features[pending_ids] = values.cpu().numpy()
        pending, pending_ids, tokens = [], [], 0

    order = sorted(range(len(representatives)), key=lambda h: (
        int(columns["sequence_index"][representatives[h]]), history_key(columns, representatives[h])))
    for position, history_id in enumerate(order):
        index = representatives[history_id]
        try:
            sample = dataset[index]
        except ValueError as error:
            if str(error) not in {
                "No matching sequence in the fixed patient split",
                "Empty history at the permitted prediction boundary",
            }:
                raise
            continue
        size = len(sample["event_ids"])
        if pending and (tokens + size > args.tokens_per_batch or len(pending) == 128):
            flush()
        lengths[history_id] = size
        pending.append(sample)
        pending_ids.append(history_id)
        tokens += size
        if position and position % 5000 == 0:
            print(json.dumps(dict(stage="encoding", completed=position, total=len(order),
                                  seconds=time.monotonic()-started)), flush=True)
    flush()
    report = dict(dataset=args.dataset, pretrained_signature=file_signature(checkpoint),
        checkpoint=str(checkpoint), seed=args.seed, split=split, optimizer_steps=0,
        trainable_parameters=0, projection=hasattr(model, "state_projection"), source_component_ids_preserved=True,
        unseen_component_texts_appended=appended, full_benchmark=args.samples == 0 and args.shard_count == 1,
        shard_id=args.shard_id, shard_count=args.shard_count,
        max_events=args.max_events, temperature=.07, task_protocol=cache["metadata"].get("task_protocol", "native"),
        domain="internal" if args.dataset in ("mimic_iv", "eicu") else "external",
        source_tasks_seen=args.dataset in ("mimic_iv", "eicu"),
        scoring=("cosine(source-trained projection(final valid state), fixed label embedding)"
                 if hasattr(model, "state_projection") else "cosine(final valid state, fixed label embedding)"),
        unique_histories=len(keys), encoded_histories=int((lengths > 0).sum()),
        packed_individual_parity_checked=checked, results={})
    if label_changes:
        report.update(label_prototype_overrides=label_changes, ground_truth_unchanged=True,
                      same_states_for_both_label_sets=True,
                      label_overrides_signature=file_signature(args.label_overrides))
    if getattr(args, "cache_directory", None) is not None:
        report.update(evaluation_cache=str(args.cache_directory),
                      evaluation_cache_signature=file_signature(os.path.join(args.cache_directory, "downstream.pt")),
                      sample_cap_per_task=cache["metadata"].get("sample_cap_per_task"))
    if trial is not None:
        report["trial_id"] = trial
    for task_id, spec in tasks:
        indices = selected[task_id]
        history_ids = record_to_history[indices]
        valid = lengths[history_ids] > 0
        kept, dropped = indices[valid], indices[~valid]
        prototypes = F.normalize(torch.stack([semantic[key] for key in spec["prototype_keys"]]).to(device).float(), dim=-1)
        original_prototypes = (F.normalize(torch.stack([original_semantic[key] for key in spec["prototype_keys"]]).to(device).float(), dim=-1)
                               if spec["name"] in label_changes else None)
        parts, original_parts = [], []
        with torch.inference_mode():
            for start in range(0, len(kept), 8192):
                states = torch.from_numpy(features[history_ids[valid][start:start+8192]]).to(device)
                parts.append((states @ prototypes.T).cpu().numpy())
                if original_prototypes is not None:
                    original_parts.append((states @ original_prototypes.T).cpu().numpy())
        cosine = np.concatenate(parts) if parts else np.empty((0, len(prototypes)), dtype=np.float32)
        probabilities = torch.softmax(torch.from_numpy(cosine) / .07, dim=-1).numpy()
        truth = labels[kept]
        raw = np.asarray(columns["raw_label"])[kept] if "raw_label" in columns else None
        result, binary = classification_metrics(truth, probabilities, raw, spec.get("label_values"))
        if trial is not None:
            result["auprc"] = (
                float(average_precision_score(truth, probabilities[:, 1]))
                if len(np.unique(truth)) == 2 else None
            )
        if original_prototypes is not None:
            original_cosine = (np.concatenate(original_parts) if original_parts
                               else np.empty((0, len(original_prototypes)), dtype=np.float32))
            original_probabilities = torch.softmax(torch.from_numpy(original_cosine) / .07, dim=-1).numpy()
            original_metrics, _ = classification_metrics(truth, original_probabilities, raw, spec.get("label_values"))
            result.update(original_labels=original_metrics,
                          delta_auroc=result["auroc"]-original_metrics["auroc"]
                          if result["auroc"] is not None and original_metrics["auroc"] is not None else None)
            binary.update(original_cosine=original_cosine, original_probabilities=original_probabilities)
        result.update(requested=len(indices), skipped=len(dropped),
            mean_input_events=float(lengths[history_ids[valid]].mean()) if len(kept) else None,
            predicted_class_counts={str(i): int((cosine.argmax(-1) == i).sum()) for i in range(len(prototypes))})
        task_name = spec["name"] if trial is None else f"trial_{trial}__{spec['name']}"
        directory = os.path.join(args.root, "outputs", args.dataset, args.model_name, str(args.seed), task_name)
        if args.shard_count > 1:
            directory = os.path.join(directory, "attempts", f"shard_{args.shard_id}_of_{args.shard_count}")
        os.makedirs(os.path.join(directory, "metrics"), exist_ok=True)
        np.savez(os.path.join(directory, "predictions.npz"), source_test_record_indices=kept, labels=truth,
                 cosine=cosine, probabilities=probabilities, skipped_record_indices=dropped, **binary)
        protocol = {key: value for key, value in report.items() if key != "results"}
        write_text(os.path.join(directory, "metrics/metrics.json"), json.dumps(dict(result, protocol=protocol), indent=2))
        report["results"][spec["name"]] = result
        print(json.dumps(dict(task=spec["name"], **result)), flush=True)
    report["elapsed_seconds"] = time.monotonic() - started
    os.makedirs((os.path.dirname(args.output) or "."), exist_ok=True)
    write_text(args.output, json.dumps(report, indent=2))
    print(json.dumps(dict(completed=True, dataset=args.dataset, output=str(args.output))), flush=True)


def evaluate_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--dataset", choices=list(DATASETS), required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--cache-directory")
    parser.add_argument("--split", choices=["test", "validation"], default="test")
    parser.add_argument("--label-overrides", help="JSON mapping target tasks to binary MIMIC-IV task names; keeps original labels as paired controls")
    parser.add_argument("--samples", type=int, default=0)
    parser.add_argument("--tasks", nargs="+")
    parser.add_argument("--max-events", type=int, default=32768)
    parser.add_argument("--tokens-per-batch", type=int, default=65536)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    args = parser.parse_args(argv)
    if args.max_events > args.tokens_per_batch or args.max_events < 1:
        raise ValueError("Invalid event/token budget")
    if not 0 <= args.shard_id < args.shard_count:
        raise ValueError("Invalid inference shard")
    frozen_evaluate(args)


BRANCHES=('clinical','action_response','state_transition')


def write(path,value):
    os.makedirs((os.path.dirname(path) or "."), exist_ok=True)
    write_text(path, json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False))


def history_identity(row):
    return tuple((k,str(row[k])) for k in ['sequence_source','sequence_index','cutoff',
        'cutoff_age','cutoff_time_ns','input_idx_ranges','event_ranges'] if k in row)


def prepare(args):
    os.nice(10)
    root=args.root
    semantics=os.path.join(root, 'input/cache/posttraining/joint_full')
    specs=json.loads(read_text(os.path.join(semantics, 'task_specs.json')))
    if len(specs)!=183:
        raise ValueError('Unexpected task panel')
    rows=[dict(r,branch=0,raw_label=-1) for r in validation_records(root,specs,limit=args.cap)]
    provenance={}
    counts=np.zeros((2,2,154,3),dtype=np.int64)
    pieces=[]
    for branch,name in enumerate(['medication','observation']):
        directory=os.path.join(root, 'input/cache/lab_evaluation_full', name)
        path=os.path.join(directory, 'downstream.pt')
        if not matches_signature(path, json.loads(read_text(os.path.join(directory, "complete.json"))).get("signature")):
            raise ValueError('Validation source cache changed')
        cache=torch.load(path,map_location='cpu',weights_only=False)
        columns=cache['validation']['columns']
        for i,s in enumerate(cache['metadata']['task_specs']):
            if s['source_task_id']!=29+i or s['source_task_name']!=specs[29+i]['name'] or s['label_values']!=specs[29+i]['label_values']:
                raise ValueError('Validation label meaning differs from training')
        frame=pd.DataFrame({k:columns[k] for k in ['sequence_index','cutoff','raw_label','anchor_time_ns',
            'target_time_ns','target_record_id','hadm_id','record_uid','label']})
        frame['target_id']=columns['task_id']
        frame['branch']=branch
        frame['split']=0
        if not (frame.target_time_ns>frame.anchor_time_ns).all() or (frame.label<0).any():
            raise ValueError('Invalid future target or unsupported training class')
        packed=frame.target_id.to_numpy(dtype=np.int64)*3+frame.raw_label.to_numpy()
        counts[0,branch]=np.bincount(packed,minlength=154*3).reshape(154,3)
        pieces.append(frame)
        provenance[name]=dict(path=str(path),signature=file_signature(path),full_validation_records=len(frame))
    sampled=sample_rows(pd.concat(pieces,ignore_index=True),counts,args.cap,args.seed)
    for r in sampled.itertuples():
        rows.append(dict(sequence_source=0,sequence_index=int(r.sequence_index),cutoff=int(r.cutoff),
            task_id=29+int(r.target_id),label=int(r.label),raw_label=int(r.raw_label),branch=1+int(r.branch),
            anchor_time_ns=int(r.anchor_time_ns),target_time_ns=int(r.target_time_ns),
            target_record_id=int(r.target_record_id),hadm_id=int(r.hadm_id),source_record_uid=int(r.record_uid)))
    del sampled,pieces
    base=os.path.join(root, 'input/cache/timeline_mimic_iv_eicu/v5_diagnoses/ntp_adapter_patient_mimic_hospital_eicu')
    source=torch.load(os.path.join(base, 'adapter.pt'),map_location='cpu',weights_only=False)
    native=torch.load(os.path.join(root, 'input/cache/ehr_bench/patient/adapter_age_days/adapter.pt'),map_location='cpu',weights_only=False)
    mapping,_,_=union_components(source['metadata'],native['metadata'],native['embedding_matrix'],source['embedding_matrix'])
    # Read-only input access also checks the original adapter/layer2 identities.
    reader=Histories(root,semantics,mapping,args.max_events,validation=rows)
    native_patients=reader.native.index
    canonical_patients=reader.full.index
    groups,lookup,retained,dropped=[],{},[],[]
    for source_index,row in enumerate(rows):
        patient=(native_patients if row['sequence_source'] else canonical_patients).iloc[row['sequence_index']]
        if str(patient.split)!='val':
            raise ValueError('Validation includes a training or test patient')
        key=history_identity(row)
        if key not in lookup:
            try:
                reader[source_index]
            except ValueError as error:
                if 'empty history' not in str(error).lower():
                    raise
                dropped.append(source_index)
                continue
            lookup[key]=len(groups)
            groups.append(dict(row,task_ids=[],labels=[],record_indices=[],branches=[]))
        group=groups[lookup[key]]
        record_index=len(retained)
        retained.append(row)
        group['task_ids'].append(row['task_id']);group['labels'].append(row['label'])
        group['record_indices'].append(record_index);group['branches'].append(row['branch'])
    per_task=[]
    for task,spec in enumerate(specs):
        labels=[r['label'] for r in retained if r['task_id']==task]
        if set(labels)!=set(range(len(spec['prototype_keys']))):
            raise ValueError(f'Validation lacks a source class for {spec["name"]}')
        per_task.append(dict(task_id=task,name=spec['name'],records=len(labels),
                             class_counts=np.bincount(labels,minlength=len(spec['prototype_keys'])).tolist()))
    coverage={name:len({r['task_id'] for r in retained if r['branch']==i}) for i,name in enumerate(BRANCHES)}
    if coverage!=dict(clinical=29,action_response=154,state_transition=154):
        raise ValueError('Every supervised task and both lab conditions must be represented')
    payload=dict(rows=groups,records=retained,task_specs=specs,
        metadata=dict(split='validation',seed=args.seed,cap_per_task_per_condition=args.cap,
                      max_events=args.max_events,source_cache=provenance,uses_test_for_selection=False,
                      task_specs_signature=file_signature(os.path.join(semantics, 'task_specs.json'))))
    os.makedirs(args.cache, exist_ok=True)
    torch.save(payload,os.path.join(args.cache, 'validation.pt'))
    report=dict(verified=True,task_count=183,condition_count=337,coverage=coverage,
        records=len(retained),unique_histories=len(groups),empty_histories_excluded=len(dropped),
        cap_per_task_per_condition=args.cap,full_validation_records=False,
        native_source_ranges_enforced=True,all_patients_in_validation=True,
        future_lab_targets_strictly_after_anchor=True,all_training_classes_covered_per_task=True,
        signature=file_signature(os.path.join(args.cache, 'validation.pt')),task_specs_signature=payload['metadata']['task_specs_signature'],
        selection='Equal-task mean AUROC over all 183 tasks; lab conditions pooled within each task; CE tie-break',
        source_cache=provenance,per_task=per_task)
    write(os.path.join(args.cache, 'complete.json'),report)
    print(json.dumps({k:v for k,v in report.items() if k not in ['per_task','source_cache']}),flush=True)


def metrics(labels,probabilities):
    classes=probabilities.shape[1]
    observed=np.unique(labels)
    auc=None
    if np.array_equal(observed,np.arange(classes)):
        auc=float(roc_auc_score(labels,probabilities[:,1])) if classes==2 else float(
            roc_auc_score(labels,probabilities,multi_class='ovr',average='macro'))
    return dict(n=len(labels),auroc=auc,observed_classes=observed.tolist(),
        expected_classes=classes,loss=float(-np.log(np.maximum(probabilities[np.arange(len(labels)),labels],1e-30)).mean()))


def summarize(records,probabilities,specs):
    tasks=np.array([r['task_id'] for r in records]);labels=np.array([r['label'] for r in records])
    branches=np.array([r['branch'] for r in records]);raw_labels=np.array([r['raw_label'] for r in records]);report={}
    for task,spec in enumerate(specs):
        keep=tasks==task
        if not keep.any():
            raise ValueError('A supervised task is missing from validation')
        value=metrics(labels[keep],probabilities[keep,:len(spec['prototype_keys'])])
        if value['auroc'] is None:
            raise ValueError('Complete-task selection requires all source classes in validation')
        value['conditions']={}
        for branch,name in enumerate(BRANCHES):
            selected=keep&(branches==branch)
            if selected.any():
                part=metrics(labels[selected],probabilities[selected,:len(spec['prototype_keys'])])
                if task>=29:
                    raw=raw_labels[selected]
                    abnormal=1-probabilities[selected,spec['label_values'].index(1)]
                    part['normal_abnormal_auroc']=float(roc_auc_score(raw!=1,abnormal)) if len(np.unique(raw!=1))==2 else None
                value['conditions'][name]=part
        report[spec['name']]=value
    groups={}
    for name in BRANCHES:
        parts=[r['conditions'][name] for r in report.values() if name in r['conditions']]
        defined=[r['auroc'] for r in parts if r['auroc'] is not None]
        binary=[r['normal_abnormal_auroc'] for r in parts if r.get('normal_abnormal_auroc') is not None]
        groups[name]=dict(tasks=len(parts),defined_native_auroc_tasks=len(defined),
            mean_native_auroc=float(np.mean(defined)) if defined else None,
            defined_normal_abnormal_tasks=len(binary),mean_normal_abnormal_auroc=float(np.mean(binary)) if binary else None,
            mean_loss=float(np.mean([r['loss'] for r in parts])),
            undefined_tasks=[n for n,r in report.items() if name in r['conditions'] and r['conditions'][name]['auroc'] is None])
    return dict(task_count=len(report),mean_auroc=float(np.mean([r['auroc'] for r in report.values()])),
                mean_task_loss=float(np.mean([r['loss'] for r in report.values()])),groups=groups,tasks=report)


def load_model(args):
    from safetensors.torch import load_file
    saved=(load_file(str(args.checkpoint)) if os.path.splitext(args.checkpoint)[1]=='.safetensors'
           else torch.load(args.checkpoint,map_location='cpu',weights_only=False))
    state=saved.get('module',saved.get('model',saved))
    values=json.loads(read_text(os.path.join(args.weights, 'resolved_config.json')))['model']
    if values['dim']!=768 or values['depth']!=9 or values['position_encoding']!='age_rope':
        raise ValueError('Unexpected checkpoint architecture')
    values=dict(values,max_sequence_length=args.max_events)
    model=SemanticSFT(EHREncoderConfig(**values),state['component_embedding.weight'],
                      state['task_prototypes'],state['prototype_mask'],
                      use_state_projection='state_projection.weight' in state)
    model.load_state_dict(state,strict=True)
    model.requires_grad_(False);model.eval()
    source=torch.load(os.path.join(args.root, 'input/cache/timeline_mimic_iv_eicu/v5_diagnoses/ntp_adapter_patient_mimic_hospital_eicu/adapter.pt'),map_location='cpu',weights_only=False)
    native=torch.load(os.path.join(args.root, 'input/cache/ehr_bench/patient/adapter_age_days/adapter.pt'),map_location='cpu',weights_only=False)
    metadata=supervised_component_metadata(source['metadata'],native['metadata'],len(state['component_embedding.weight']))
    mapping,_,added=union_components(metadata,native['metadata'],native['embedding_matrix'],state['component_embedding.weight'])
    if added:
        raise ValueError('Validation changed the checkpoint input vocabulary')
    return model,mapping,int(saved.get('step',args.step))


def evaluate(args):
    started=time.monotonic()
    receipt=json.loads(read_text(os.path.join(args.cache, 'complete.json')))
    if not matches_signature(os.path.join(args.cache, "validation.pt"), receipt.get("signature")):
        raise ValueError('Validation cohort changed')
    payload=torch.load(os.path.join(args.cache, 'validation.pt'),map_location='cpu',weights_only=False)
    if args.max_events!=payload['metadata']['max_events']:
        raise ValueError('Validation history budget differs from the fixed cohort protocol')
    if not matches_signature(os.path.join(args.root, "input/cache/posttraining/joint_full/task_specs.json"), receipt.get("task_specs_signature")):
        raise ValueError('Training task meanings changed')
    model,mapping,step=load_model(args)
    model.to('cuda')
    dataset=Histories(args.root,os.path.join(args.root, 'input/cache/posttraining/joint_full'),mapping,args.max_events,validation=payload['rows'])
    probabilities=np.full((len(payload['records']),model.task_prototypes.shape[1]),np.nan,dtype=np.float32)
    pending,indices,tokens=[],[],0
    checked=False

    def flush():
        nonlocal pending,indices,tokens,checked
        if not pending:return
        batch={k:v.to('cuda') for k,v in collate(pending).items()}
        with torch.inference_mode():
            if not checked:
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    packed=model.pooled(batch)[:1].float()
                    alone=model.pooled({k:v.to('cuda') for k,v in collate_sequences([pending[0]]).items()}).float()
                if float(F.cosine_similarity(packed,alone).item())<.999:
                    raise ValueError('Packed validation changes a patient representation')
                checked=True
            scores=model(batch)['logits'].float().softmax(-1).cpu().numpy()
        probabilities[np.asarray(indices,dtype=np.int64)]=scores
        pending,indices,tokens=[],[],0

    for i,row in enumerate(payload['rows']):
        sample=dataset[i]
        n=len(sample['event_ids'])
        if pending and (tokens+n>args.tokens_per_batch or len(pending)>=256):flush()
        pending.append(sample);indices.extend(row['record_indices']);tokens+=n
    flush()
    if not np.isfinite(probabilities).all() or not np.allclose(probabilities.sum(1),1,atol=1e-5):
        raise ValueError('Incomplete or invalid validation probabilities')
    summary=summarize(payload['records'],probabilities,payload['task_specs'])
    summary.update(step=step,checkpoint=str(args.checkpoint),checkpoint_signature=file_signature(args.checkpoint),
        validation_signature=file_signature(os.path.join(args.cache, 'validation.pt')),split='validation',optimizer_steps=0,
        task_coverage=183,conditions=337,records=len(probabilities),unique_histories=len(dataset),
        state_projection_parameters=sum(p.numel() for p in model.state_projection.parameters()),
        packed_individual_parity_checked=checked,elapsed_seconds=time.monotonic()-started)
    os.makedirs(args.output, exist_ok=True)
    np.savez(os.path.join(args.output, 'predictions.npz'),probabilities=probabilities,
        labels=np.array([r['label'] for r in payload['records']],dtype=np.int16),
        task_ids=np.array([r['task_id'] for r in payload['records']],dtype=np.int16),
        branches=np.array([r['branch'] for r in payload['records']],dtype=np.int8))
    write(os.path.join(args.output, 'metrics.json'),summary)
    print(json.dumps({k:v for k,v in summary.items() if k!='tasks'}),flush=True)


def validation_main(argv: list[str] | None = None) -> None:
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=['prepare','evaluate'],required=True)
    p.add_argument('--root', required=True)
    p.add_argument('--weights')
    p.add_argument('--checkpoint')
    p.add_argument('--cache', required=True)
    p.add_argument('--output')
    p.add_argument('--step',type=int,default=0)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--cap',type=int,default=128)
    p.add_argument('--max-events',type=int,default=32768)
    p.add_argument('--tokens-per-batch',type=int,default=131072)
    args = p.parse_args(argv)
    torch.set_num_threads(2)
    if args.output:
        os.makedirs(args.output, exist_ok=True)
    try:
        {"prepare": prepare, "evaluate": evaluate}[args.mode](args)
    except Exception as error:
        if args.output:
            write(os.path.join(args.output, "status.json"), dict(phase="failed", error=repr(error)))
        raise


def merge_task(
    directory, columns, task_id, spec, shard_count, checkpoint_signature, cache_signature,
    *, checkpoint_path=None, cache_path=None,
):
    pieces, skipped, protocols = [], [], []
    for shard in range(shard_count):
        source = os.path.join(directory, "attempts", f"shard_{shard}_of_{shard_count}")
        metrics = json.loads(read_text(os.path.join(source, "metrics/metrics.json")))
        protocol = metrics["protocol"]
        if "pretrained_signature" in protocol:
            same_inputs = (
                protocol["pretrained_signature"] == checkpoint_signature
                and protocol["evaluation_cache_signature"] == cache_signature
            )
        else:
            same_inputs = (
                checkpoint_path is not None and cache_path is not None
                and os.path.realpath(protocol["checkpoint"]) == os.path.realpath(checkpoint_path)
                and os.path.join(os.path.realpath(protocol["evaluation_cache"]), "downstream.pt") == os.path.realpath(cache_path)
            )
        if not same_inputs or protocol["optimizer_steps"] != 0 or protocol["trainable_parameters"] != 0:
            raise ValueError("Inconsistent checkpoint/cache or non-frozen inference")
        protocols.append(protocol)
        with np.load(os.path.join(source, "predictions.npz")) as saved:
            pieces.append({key: saved[key] for key in saved.files if key != "skipped_record_indices"})
            skipped.append(saved["skipped_record_indices"])
    arrays = {key: np.concatenate([piece[key] for piece in pieces]) for key in pieces[0]}
    order = np.argsort(arrays["source_test_record_indices"])
    arrays = {key: values[order] for key, values in arrays.items()}
    arrays["skipped_record_indices"] = np.sort(np.concatenate(skipped))
    kept, dropped = arrays["source_test_record_indices"], arrays["skipped_record_indices"]
    expected = np.flatnonzero(np.asarray(columns["task_id"]) == task_id)
    np.testing.assert_array_equal(np.sort(np.r_[kept, dropped]), expected)
    np.testing.assert_array_equal(arrays["labels"], np.asarray(columns["label"])[kept])
    raw = arrays.get("raw_labels")
    if "raw_label" in columns:
        np.testing.assert_array_equal(raw, np.asarray(columns["raw_label"])[kept])
    p = arrays["probabilities"]
    logits = arrays["cosine"] / .07
    logits -= logits.max(1, keepdims=True)
    exp = np.exp(logits)
    np.testing.assert_allclose(p, exp / exp.sum(1, keepdims=True), atol=2e-6, equal_nan=False)
    result, binary = classification_metrics(arrays["labels"], p, raw, spec.get("label_values"))
    for key, values in binary.items():
        np.testing.assert_allclose(arrays[key], values, atol=1e-7)
    capped = protocols[0].get("sample_cap_per_task") not in (None, 0)
    protocol = dict(protocols[0], shard_count=shard_count, shards_merged=True,
                    full_benchmark=not capped, full_fixed_test_cache=True, fixed_capped_test_cache=capped,
                    unique_histories=sum(p["unique_histories"] for p in protocols),
                    encoded_histories=sum(p["encoded_histories"] for p in protocols))
    protocol.pop("shard_id", None)
    result.update(requested=len(expected), skipped=len(dropped), protocol=protocol)
    os.makedirs(os.path.join(directory, "metrics"), exist_ok=True)
    np.savez(os.path.join(directory, "predictions.npz"), **arrays)
    write_text(os.path.join(directory, "metrics/metrics.json"), json.dumps(result, indent=2))
    files = {}
    for name in ["predictions.npz", "metrics/metrics.json"]:
        path = os.path.join(directory, name)
        stat = os.stat(path)
        files[name] = dict(size=stat.st_size, stamp=[stat.st_size, stat.st_mtime_ns])
    return result, files


def verify(root, folder, shard_count, cache_root=None, model_suffix=""):
    import fcntl

    cache_root = os.fspath(cache_root) if cache_root is not None else os.path.join(root, "input/cache/lab_evaluation")
    index = pd.read_csv(os.path.join(root, "input/cache/timeline_mimic_iv_eicu/v5_diagnoses/ntp_adapter_patient_mimic_hospital_eicu/sequence_index.csv"),
                        dtype=str, keep_default_na=False)
    weights = os.path.join(root, "outputs/posttraining/60M-State")
    checkpoints = {"Best": os.path.join(weights, "checkpoint_best.pt"), "Final": os.path.join(weights, "model.safetensors")}
    identities = {key: file_signature(path) for key, path in checkpoints.items()}
    results, entries = {}, []
    for branch in ["medication", "observation"]:
        cache_path = os.path.join(cache_root, branch, "downstream.pt")
        cache = torch.load(cache_path, map_location="cpu", weights_only=False)
        cache_signature = file_signature(cache_path)
        columns = cache["test"]["columns"]
        if not (index.iloc[np.asarray(columns["sequence_index"])] .split == "test").all():
            raise ValueError("Evaluation includes non-test patients")
        if not (np.asarray(columns["target_time_ns"]) > np.asarray(columns["anchor_time_ns"])).all():
            raise ValueError("Evaluation target is not strictly future")
        validation_subjects = set(index.iloc[np.asarray(cache["validation"]["columns"]["sequence_index"])].subject_id)
        if validation_subjects.intersection(index.iloc[np.asarray(columns["sequence_index"])].subject_id):
            raise ValueError("Validation and test patients overlap")
        for version in checkpoints:
            model_name = "EHR-State-State-" + version + model_suffix
            summary = {}
            for task_id, original in enumerate(cache["metadata"]["task_specs"]):
                name = original["name"].replace("lab_", "lab_"+branch+"_", 1)
                directory = os.path.join(root, "outputs/mimic_iv", model_name, "42", name)
                result, files = merge_task(directory, columns, task_id, original, shard_count,
                                           identities[version], cache_signature,
                                           checkpoint_path=checkpoints[version], cache_path=cache_path)
                summary[name] = {key: value for key, value in result.items() if key != "protocol"}
                entries.append(dict(benchmark="mimic_iv", model=model_name, display_model=model_name,
                    seed=42, task=name, kind="current_result", status="verified", source=str(directory),
                    target=str(directory), metrics_file=str(os.path.join(directory, "metrics/metrics.json")), files=files,
                    protocol="frozen_source_projection_heldout_labs_no_target_training"))
            results[branch+"_"+version] = summary
    os.makedirs(folder, exist_ok=True)
    report = dict(checkpoint_signature=identities, tasks_per_branch=154,
                  verified_task_evaluations=len(entries), results=results)
    write_text(os.path.join(folder, "verified_results.json"), json.dumps(report, indent=2))
    lock = os.path.join(root, "outputs/.layout/publisher.lock")
    os.makedirs((os.path.dirname(lock) or "."), exist_ok=True)
    with open(lock, "a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        path = os.path.join(root, "outputs/index.json")
        output_index = json.loads(read_text(path))
        keys = {(e["benchmark"], e["model"], e["seed"], e["task"]) for e in entries}
        output_index["entries"] = [e for e in output_index["entries"]
            if (e.get("benchmark"), e.get("model"), e.get("seed"), e.get("task")) not in keys] + entries
        write_text(path, json.dumps(output_index, indent=2))
    print(json.dumps(dict(verified_task_evaluations=len(entries))), flush=True)
    return report


def merge_labs_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--shard-count", type=int, default=2)
    parser.add_argument("--cache-root")
    parser.add_argument("--model-suffix", default="")
    args = parser.parse_args(argv)
    verify(args.root, args.output, args.shard_count, args.cache_root, args.model_suffix)


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    commands = {
        "train": train_main,
        "evaluate": evaluate_main,
        "validation": validation_main,
        "merge-labs": merge_labs_main,
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=commands)
    commands[parser.parse_args(args[:1]).command](args[1:])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
