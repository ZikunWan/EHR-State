"""Fixed held-out coverage of every SFT task, including both lab conditions."""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

from ehr_state.datasets.pretraining.ntp import collate_sequences
from ehr_state.models.ehr_encoder.config import EHREncoderConfig
from ehr_state.models.predictor import SemanticSFT
from ehr_state.preprocessing.build_lab_evaluation_cache import sample_rows
from ehr_state.training._runtime.frozen_model import (
    supervised_component_metadata,
    union_components,
)
from ehr_state.training._runtime.supervised import (
    Histories,
    collate,
    validation_records,
)
from ehr_state.utils import sha256_file as digest

BRANCHES=('clinical','action_response','state_transition')


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False))


def history_identity(row):
    return tuple((k,str(row[k])) for k in ['sequence_source','sequence_index','cutoff',
        'cutoff_age','cutoff_time_ns','input_idx_ranges','event_ranges'] if k in row)


def prepare(args):
    os.nice(10)
    root=args.root
    semantics=root/'input/cache/posttraining/joint_full'
    specs=json.loads((semantics/'task_specs.json').read_text())
    if len(specs)!=183:
        raise ValueError('Unexpected task panel')
    rows=[dict(r,branch=0,raw_label=-1) for r in validation_records(root,specs,limit=args.cap)]
    provenance={}
    counts=np.zeros((2,2,154,3),dtype=np.int64)
    pieces=[]
    for branch,name in enumerate(['medication','observation']):
        directory=root/'input/cache/lab_evaluation_full'/name
        path=directory/'downstream.pt'
        if digest(path)!=json.loads((directory/'complete.json').read_text())['sha256']:
            raise ValueError('Validation source cache checksum changed')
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
        provenance[name]=dict(path=str(path),sha256=digest(path),full_validation_records=len(frame))
    sampled=sample_rows(pd.concat(pieces,ignore_index=True),counts,args.cap,args.seed)
    for r in sampled.itertuples():
        rows.append(dict(sequence_source=0,sequence_index=int(r.sequence_index),cutoff=int(r.cutoff),
            task_id=29+int(r.target_id),label=int(r.label),raw_label=int(r.raw_label),branch=1+int(r.branch),
            anchor_time_ns=int(r.anchor_time_ns),target_time_ns=int(r.target_time_ns),
            target_record_id=int(r.target_record_id),hadm_id=int(r.hadm_id),source_record_uid=int(r.record_uid)))
    del sampled,pieces
    base=root/'input/cache/timeline_mimic_iv_eicu/v5_diagnoses/ntp_adapter_patient_mimic_hospital_eicu'
    source=torch.load(base/'adapter.pt',map_location='cpu',weights_only=False)
    native=torch.load(root/'input/cache/ehr_bench/patient/adapter_age_days/adapter.pt',map_location='cpu',weights_only=False)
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
                      task_specs_sha256=digest(semantics/'task_specs.json')))
    args.cache.mkdir(parents=True,exist_ok=True)
    torch.save(payload,args.cache/'validation.pt')
    report=dict(verified=True,task_count=183,condition_count=337,coverage=coverage,
        records=len(retained),unique_histories=len(groups),empty_histories_excluded=len(dropped),
        cap_per_task_per_condition=args.cap,full_validation_records=False,
        native_source_ranges_enforced=True,all_patients_in_validation=True,
        future_lab_targets_strictly_after_anchor=True,all_training_classes_covered_per_task=True,
        sha256=digest(args.cache/'validation.pt'),task_specs_sha256=payload['metadata']['task_specs_sha256'],
        selection='Equal-task mean AUROC over all 183 tasks; lab conditions pooled within each task; CE tie-break',
        source_cache=provenance,per_task=per_task)
    write(args.cache/'complete.json',report)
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
    saved=(load_file(str(args.checkpoint)) if args.checkpoint.suffix=='.safetensors'
           else torch.load(args.checkpoint,map_location='cpu',weights_only=False))
    state=saved.get('module',saved.get('model',saved))
    values=json.loads((args.weights/'resolved_config.json').read_text())['model']
    if values['dim']!=768 or values['depth']!=9 or values['position_encoding']!='age_rope':
        raise ValueError('Unexpected checkpoint architecture')
    values=dict(values,max_sequence_length=args.max_events)
    model=SemanticSFT(EHREncoderConfig(**values),state['component_embedding.weight'],
                      state['task_prototypes'],state['prototype_mask'],
                      use_state_projection='state_projection.weight' in state)
    model.load_state_dict(state,strict=True)
    model.requires_grad_(False);model.eval()
    source=torch.load(args.root/'input/cache/timeline_mimic_iv_eicu/v5_diagnoses/ntp_adapter_patient_mimic_hospital_eicu/adapter.pt',map_location='cpu',weights_only=False)
    native=torch.load(args.root/'input/cache/ehr_bench/patient/adapter_age_days/adapter.pt',map_location='cpu',weights_only=False)
    metadata=supervised_component_metadata(source['metadata'],native['metadata'],len(state['component_embedding.weight']))
    mapping,_,added=union_components(metadata,native['metadata'],native['embedding_matrix'],state['component_embedding.weight'])
    if added:
        raise ValueError('Validation changed the checkpoint input vocabulary')
    return model,mapping,int(saved.get('step',args.step))


def evaluate(args):
    started=time.monotonic()
    receipt=json.loads((args.cache/'complete.json').read_text())
    if digest(args.cache/'validation.pt')!=receipt['sha256']:
        raise ValueError('Validation cohort changed')
    payload=torch.load(args.cache/'validation.pt',map_location='cpu',weights_only=False)
    if args.max_events!=payload['metadata']['max_events']:
        raise ValueError('Validation history budget differs from the fixed cohort protocol')
    if digest(args.root/'input/cache/posttraining/joint_full/task_specs.json')!=receipt['task_specs_sha256']:
        raise ValueError('Training task meanings changed')
    model,mapping,step=load_model(args)
    model.to('cuda')
    dataset=Histories(args.root,args.root/'input/cache/posttraining/joint_full',mapping,args.max_events,validation=payload['rows'])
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
    summary.update(step=step,checkpoint=str(args.checkpoint),checkpoint_sha256=digest(args.checkpoint),
        validation_sha256=receipt['sha256'],split='validation',optimizer_steps=0,
        task_coverage=183,conditions=337,records=len(probabilities),unique_histories=len(dataset),
        state_projection_parameters=sum(p.numel() for p in model.state_projection.parameters()),
        packed_individual_parity_checked=checked,elapsed_seconds=time.monotonic()-started)
    args.output.mkdir(parents=True,exist_ok=True)
    np.savez(args.output/'predictions.npz',probabilities=probabilities,
        labels=np.array([r['label'] for r in payload['records']],dtype=np.int16),
        task_ids=np.array([r['task_id'] for r in payload['records']],dtype=np.int16),
        branches=np.array([r['branch'] for r in payload['records']],dtype=np.int8))
    write(args.output/'metrics.json',summary)
    print(json.dumps({k:v for k,v in summary.items() if k!='tasks'}),flush=True)


def main(argv: list[str] | None = None) -> None:
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=['prepare','evaluate'],required=True)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--weights',type=Path)
    p.add_argument('--checkpoint',type=Path)
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--output',type=Path)
    p.add_argument('--step',type=int,default=0)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--cap',type=int,default=128)
    p.add_argument('--max-events',type=int,default=32768)
    p.add_argument('--tokens-per-batch',type=int,default=131072)
    args = p.parse_args(argv)
    torch.set_num_threads(2)
    if args.output:
        args.output.mkdir(parents=True, exist_ok=True)
    try:
        {"prepare": prepare, "evaluate": evaluate}[args.mode](args)
    except Exception as error:
        if args.output:
            write(args.output / "status.json", dict(phase="failed", error=repr(error)))
        raise
