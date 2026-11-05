"""One-pass supervised post-training with shared-history semantic supervision."""
import argparse
import json
import math
import heapq
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
import torch.nn.functional as F
from safetensors.torch import load_file
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset

from ehr_state.datasets.indexed_timeline import IndexedTimelineWindows
from ehr_state.datasets.longitudinal_timeline import LongitudinalTimelineSequences
from ehr_state.datasets.sharded_timeline import ShardedTimelineSequences, file_digest
from ehr_state.models.ehr_encoder.config import EHREncoderConfig
from ehr_state.models.precomputed_embedding_adapter import PrecomputedEmbeddingAdapter
from ehr_state.training.direct_cosine import exact_history, union_components, stratified_indices
from ehr_state.utils.checkpoint import save_model_safetensors


def shared_history_loss(logits, labels, sample_ids, batch_size, transition=None, transition_weights=None):
    losses = F.cross_entropy(logits.float(), labels.long(), reduction="none")
    if transition is not None:
        indices, before = transition
        scores = logits[indices].float()
        before_score = scores.gather(1, before[:, None]).squeeze(1)
        same_class = torch.arange(scores.shape[1], device=scores.device) == before[:, None]
        change_score = scores.masked_fill(same_class, -torch.inf).logsumexp(1) - before_score
        changed = labels[indices] != before
        unchanged_weight, changed_weight = transition_weights
        weights = torch.where(changed, changed_weight, unchanged_weight)
        auxiliary = F.binary_cross_entropy_with_logits(
            change_score, changed.float(), weight=weights, reduction="none"
        )
        losses = losses.index_add(0, indices, auxiliary)
    sums = losses.new_zeros(batch_size).scatter_add_(0, sample_ids, losses)
    counts = losses.new_zeros(batch_size).scatter_add_(0, sample_ids, torch.ones_like(losses))
    if (counts == 0).any():
        raise ValueError("Every supervised history requires at least one target")
    return (sums / counts).sum()


def initialize_supervised_stage(model, checkpoint):
    """Warm-start a new objective, preserving the learned shared projection."""
    checkpoint = Path(checkpoint)
    values = json.loads(checkpoint.with_name("resolved_config.json").read_text())["model"]
    for key in ("dim", "depth", "heads", "kv_heads", "position_encoding", "rope_base"):
        if values[key] != getattr(model.config, key):
            raise ValueError(f"Supervised initialization differs at {key}")
    state = load_file(str(checkpoint))
    projected = isinstance(model.state_projection, torch.nn.Linear)
    has_projection = {"state_projection.weight", "state_projection.bias"} <= state.keys()
    if projected != has_projection:
        raise ValueError("Supervised initialization changes projection architecture")
    # Task IDs and their fixed semantic vectors must retain their meaning.
    for key in ("task_prototypes", "prototype_mask"):
        expected = getattr(model, key).detach().cpu()
        if state[key].shape != expected.shape or not torch.equal(state[key], expected.to(state[key].dtype)):
            raise ValueError(f"Supervised initialization changes {key}")
    model.load_state_dict(state, strict=True)
    return dict(path=str(checkpoint), sha256=file_digest(checkpoint),
                projection_restored=projected, optimizer="fresh for the new supervised stage")


class SemanticSFT(PrecomputedEmbeddingAdapter):
    def __init__(self, config, embeddings, prototypes, mask, use_state_projection=True):
        super().__init__(config, embeddings)
        self.config.use_state_projection = bool(use_state_projection)
        if not use_state_projection and config.dim != prototypes.shape[-1]:
            raise ValueError("Direct semantic scoring requires equal state and label dimensions")
        self.state_projection = torch.nn.Linear(config.dim, prototypes.shape[-1]) if use_state_projection else torch.nn.Identity()
        if use_state_projection:
            with torch.no_grad():
                self.state_projection.weight.copy_(torch.eye(config.dim))
                self.state_projection.bias.zero_()
        self.register_buffer("task_prototypes", F.normalize(prototypes.float(), dim=-1))
        self.register_buffer("prototype_mask", mask)

    def forward(self, batch):
        # DeepSpeed controls its outer forward autocast context. Re-enter it
        # here so the FP32 numeric inputs can feed BF16 PLR projection weights.
        with torch.autocast(device_type=batch['times'].device.type,dtype=torch.bfloat16,enabled=batch['times'].is_cuda):
            return self._forward_supervised(batch)

    def _forward_supervised(self, batch):
        states = self.pooled(batch)
        projected = F.normalize(self.state_projection(states).float(), dim=-1)
        rows, tasks = batch["sample_ids"], batch["task_ids"]
        logits = torch.einsum("bd,bkd->bk", projected[rows], self.task_prototypes[tasks]) / 0.07
        logits = logits.masked_fill(~self.prototype_mask[tasks], -torch.inf)
        transition = None
        if "transition_rows" in batch:
            transition = batch["transition_rows"], batch["transition_pre_classes"]
        total = shared_history_loss(logits, batch["labels"], rows, len(states),
                                    transition, getattr(self, "transition_weights", None))
        return dict(loss_sum=total, logits=logits)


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
        base = root / "input/cache/timeline_mimic_iv_eicu/v5_diagnoses"
        source = LongitudinalTimelineSequences(base / "ntp_adapter_patient_mimic_hospital_eicu", split=None)
        self.full = source if validation is not None else None
        self.native = ShardedTimelineSequences(root / "input/cache/ehr_bench/patient/adapter_age_days", split=None)
        self.indexed = None
        self.native_indexed = None
        if validation is None:
            self.indexed = IndexedTimelineWindows(Path(os.environ.get('EHR_SFT_V5_INDEX',base / "vr_indexed_patient_mimic_hospital_eicu")), source_directory=source.directory, expected_identity=source.cache_identity)
            self.to_train = np.full(len(source), -1, dtype=np.int32)
            mask = source.index.split.eq("train").to_numpy()
            self.to_train[mask] = np.arange(mask.sum())
            self.native_index_path=Path(os.environ.get('EHR_SFT_NATIVE_INDEX',root / "input/cache/posttraining/native_indexed_200k"))
            if (self.native_index_path/'verified.json').exists():
                self.native_indexed=IndexedTimelineWindows(self.native_index_path,source_directory=self.native.directory,expected_identity=self.native.cache_identity)
            self.inputs = dict(np.load(cache / "inputs.npz"))
            self.labels = dict(np.load(cache / "labels.npz"))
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
            if source_id and backend is None:
                if (self.native_index_path/'verified.json').exists():
                    self.native_indexed=IndexedTimelineWindows(self.native_index_path,source_directory=self.native.directory,expected_identity=self.native.cache_identity)
                    backend=self.native_indexed
                else:
                    original=self.native[sequence]
                    if cutoff>len(original['event_ids']):raise ValueError('Native prefix exceeds patient history')
                    sample={key:np.asarray(original[key])[max(0,cutoff-self.max_events):cutoff] for key in ['event_ids','item_ids','unit_ids','value_text_ids','times','numeric_values','numeric_mask','type_ids']}
            if backend is not None:
                sample = backend.get_window(sequence,max(0,cutoff-self.max_events),cutoff)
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
    base = root / "input/cache/timeline_mimic_iv_eicu/v5_diagnoses/ntp_adapter_patient_mimic_hospital_eicu"
    index = pd.read_csv(base / "sequence_index.csv",dtype=str,keep_default_na=False)
    segments = pd.read_csv(base / "segments.csv",dtype=str,keep_default_na=False)
    parent = dict(zip(index.sequence_id,index.index))
    stays = {r.source_sequence_id.split(":")[-1]:(parent[r.sequence_id],float(r.base_days)) for r in segments.itertuples() if r.source_sequence_id.startswith("eicu:stay:") and index.iloc[parent[r.sequence_id]].split=="val"}
    rng = np.random.default_rng(42)
    result=[]
    for ds,cache_name in [("mimic_iv","ehr_bench"),("eicu","genhpf")]:
        payload=torch.load(root/"input/cache"/cache_name/"downstream_age_days.pt",map_location="cpu",weights_only=False)
        columns=payload["validation"]["columns"]
        index_path = root / "input/cache/timeline_mimic_iv_eicu/v5_diagnoses/legacy_eicu/sequence_index.csv"
        if not index_path.exists():
            index_path = root / "input/cache/timeline_mimic_iv_eicu/v2/ntp_adapter_age_days/sequence_index.csv"
        native_index = pd.read_csv(index_path, dtype=str, keep_default_na=False) if ds == "eicu" else None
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
                    entry=stays.get(native_index.iloc[old_seq].stay_id)
                    if entry is None:continue
                    row.update(sequence_index=entry[0],cutoff_age=entry[1]+float(columns["cutoff_hours"][i])/24)
                result.append(row)
    return result


def run(args):
    import deepspeed
    rank=int(os.environ.get("RANK",0));world=int(os.environ.get("WORLD_SIZE",1));local=int(os.environ.get("LOCAL_RANK",0))
    torch.cuda.set_device(local);dist.init_process_group("nccl");device=torch.device("cuda",local)
    torch.set_num_threads(2);torch.manual_seed(42)
    config=json.loads(args.config.read_text());root=Path(config["root"]);cache=Path(config.get("sampled_cache",root/"input/cache/posttraining/sampled_200k"));output=Path(config["output"])
    max_events=int(config.get("max_events",16384))
    output.mkdir(parents=True,exist_ok=True)
    state=load_file(config["pretrained_checkpoint"])
    source=torch.load(root/"input/cache/timeline_mimic_iv_eicu/v5_diagnoses/ntp_adapter_patient_mimic_hospital_eicu/adapter.pt",map_location="cpu",weights_only=False)
    native=torch.load(root/"input/cache/ehr_bench/patient/adapter_age_days/adapter.pt",map_location="cpu",weights_only=False)
    mapping,matrix,_=union_components(source["metadata"],native["metadata"],native["embedding_matrix"],state["component_embedding.weight"])
    specs=json.loads((cache/"task_specs.json").read_text());semantic=torch.load(cache/"semantic_embeddings.pt",map_location="cpu",weights_only=False)["embeddings"]
    width=max(len(s["prototype_keys"]) for s in specs);proto=torch.zeros(len(specs),width,768);mask=torch.zeros(len(specs),width,dtype=torch.bool)
    for i,s in enumerate(specs):
        for j,key in enumerate(s["prototype_keys"]):proto[i,j]=semantic[key];mask[i,j]=True
    values=json.loads(Path(config["pretrained_checkpoint"]).with_name("resolved_config.json").read_text())["model"]
    values.update(text_dim=768,numeric_feature_keys=source["metadata"]["numeric_feature_keys"],max_sequence_length=max_events)
    model=SemanticSFT(EHREncoderConfig(**values),matrix,proto,mask,
                      use_state_projection=bool(config.get("use_state_projection",True)))
    expected=model.state_dict();loaded={k:v for k,v in state.items() if k.startswith("encoder.")}
    if any(k not in loaded or loaded[k].shape!=v.shape for k,v in expected.items() if k.startswith("encoder.")):raise ValueError("Pretrained encoder mismatch")
    model.load_state_dict(loaded,strict=False)
    initialization = initialize_supervised_stage(model, config["initial_supervised_checkpoint"]) if config.get("initial_supervised_checkpoint") else None
    model.encoder.activation_checkpointing=bool(config.get("activation_checkpointing",True))
    if rank==0:
        frozen_heads={k:v for k,v in state.items() if k.startswith(("ntp.","value_ranking.","value_unit."))}
        save_model_safetensors(frozen_heads,output/"frozen_pretraining_heads.safetensors")
        (output/"generation_heads.json").write_text(json.dumps(dict(source=config["pretrained_checkpoint"],sha256=file_digest(output/"frozen_pretraining_heads.safetensors"),usage="Merge these frozen heads with the supervised encoder for trajectory generation"),indent=2))
    del state,source,native,matrix,loaded,expected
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
        wandb_dir=Path(config.get("wandb_dir",output));wandb_dir.mkdir(parents=True,exist_ok=True)
        run=wandb.init(project="ehr-training",entity="zackarywan-",name=config.get("run_name","100M-Post-training"),mode="online",dir=str(wandb_dir),config=dict(config,steps=total,epochs=1))
        (output/"resolved_config.json").write_text(json.dumps(dict(config,model=model.config.to_dict(),steps=total,epochs=1),indent=2))
        (output/"initialization_verified.json").write_text(json.dumps(dict(initialization_ready=True,world_size=world,steps=total,train_inputs=len(train),validation_records=len(val),wandb_url=run.url,supervised_initialization=initialization,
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
            (output/"launch_verified.json").write_text(json.dumps(dict(training_started=True,first_optimizer_step=1,world_size=world,steps=total,wandb_url=run.url),indent=2))
        meter+=torch.tensor([float(result["loss_sum"].detach()),n,len(batch["labels"]),batch["event_ids"].numel()],device=device)
        if step%10==0 or step==total:
            dist.all_reduce(meter);torch.cuda.synchronize();now=time.monotonic()
            memory=torch.tensor([torch.cuda.max_memory_allocated(),torch.cuda.max_memory_reserved()],device=device,dtype=torch.float64)
            dist.all_reduce(memory,op=dist.ReduceOp.MAX)
            if rank==0:
                record=dict(step=step,total_steps=total,loss=float(meter[0]/meter[1]),histories=int(meter[1]),labels=int(meter[2]),tokens=int(meter[3]),seconds_per_step=(now-last)/(10 if step%10==0 else step%10),learning_rate=optimizer.param_groups[0]['lr'],peak_allocated_gb=float(memory[0]/2**30),peak_reserved_gb=float(memory[1]/2**30))
                with (output/"train_losses.jsonl").open("a") as f:f.write(json.dumps(record)+"\n")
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
                with (output/"val_losses.jsonl").open("a") as f:f.write(json.dumps(record)+"\n")
                run.log({"trainer/step":step,"val/loss":record['val_loss'],"val/mean_auroc":record['mean_auroc'],**{"val/"+k:v for k,v in metrics.items()}})
                print(json.dumps(record),flush=True)
                if record['mean_auroc']>best_validation:
                    best_validation=record['mean_auroc']
                    torch.save(dict(model={k:v.detach().cpu() for k,v in engine.module.state_dict().items()},model_config=engine.module.config.to_dict(),step=step,validation=record),output/'checkpoint_best.pt')
            engine.save_checkpoint(str(output/"checkpoints"),tag=f"step_{step:09d}",client_state=dict(step=step,epochs=1,seed=42,rng_state=torch.get_rng_state(),cuda_rng_state=torch.cuda.get_rng_state(),sampled_cache_sha256=file_digest(cache/"complete.json")))
            if rank==0:save_model_safetensors(engine.module.state_dict(),output/"model.safetensors")
            engine.train();last=time.monotonic()
        if args.max_steps and step>=args.max_steps:break
    if rank==0:
        if not args.max_steps:(output/"complete.json").write_text(json.dumps(dict(steps=total,epochs=1,elapsed_seconds=time.monotonic()-started)))
        run.finish()
    dist.barrier();dist.destroy_process_group()


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',type=Path,required=True);p.add_argument('--max-steps',type=int,default=0);p.add_argument('--local_rank',type=int,default=0);run(p.parse_args())


if __name__=='__main__':main()
