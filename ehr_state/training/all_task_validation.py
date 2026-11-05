"""Fixed held-out coverage of every SFT task, including both lab conditions."""
import argparse
import html
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

from ehr_state.models.ehr_encoder.config import EHREncoderConfig
from ehr_state.preprocessing.build_lab_evaluation_cache import sample_rows
from ehr_state.training.direct_cosine import digest, supervised_component_metadata, union_components
from ehr_state.training.ntp import collate_sequences
from ehr_state.training.supervised import Histories, SemanticSFT, collate, validation_records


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


def validation_log(value):
    result={'checkpoint/step':value['step'],'validation/mean_auroc':value['mean_auroc'],
            'validation/mean_task_loss':value['mean_task_loss']}
    for group,metrics in value['groups'].items():
        for name in ['mean_native_auroc','mean_normal_abnormal_auroc','mean_loss',
                     'defined_native_auroc_tasks','tasks']:
            if metrics.get(name) is not None:
                result[f'validation/{group}/{name}']=metrics[name]
    return result


def queue(args):
    source=json.loads((args.weights/'resolved_config.json').read_text())
    training=source['output']
    expected_hardware=subprocess.check_output(['nvidia-smi','--query-gpu=uuid','--format=csv,noheader'],text=True)
    write(args.output/'status.json',dict(phase='waiting_for_training_completion',all_tasks=183))
    while True:
        completed=(Path(training)/'complete.json').exists()
        apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).strip()
        if completed and not apps:break
        time.sleep(30)
    if subprocess.check_output(['nvidia-smi','--query-gpu=uuid','--format=csv,noheader'],text=True)!=expected_hardware:
        raise ValueError('Huawei GPU identity changed')
    checkpoints=sorted((args.weights/'checkpoints').glob('step_*/mp_rank_00_model_states.pt'))
    if not checkpoints:raise ValueError('No saved validation checkpoints')
    import wandb
    wandb_directory=Path('/tmp/ehrstate_all_task_validation')/args.weights.name
    wandb_directory.mkdir(parents=True,exist_ok=True)
    run=wandb.init(project='ehr-training',entity='zackarywan-',name=args.run_name,
        dir=str(wandb_directory),config=dict(tasks=183,conditions=337,validation=str(args.cache),
        weights=str(args.weights),selection='183-task mean AUROC; conditions pooled within lab tasks',
        cap_per_task_per_condition=json.loads((args.cache/'complete.json').read_text())['cap_per_task_per_condition']))
    run.define_metric('validation/*',step_metric='checkpoint/step')
    pending=list(checkpoints);running=[];results=[];ready_to_log={};published=0
    ordered_steps=[int(p.parent.name.split('_')[-1]) for p in checkpoints]
    while pending or running:
        used={w['gpu'] for w in running}
        for gpu in range(8):
            if gpu in used or not pending:continue
            checkpoint=pending.pop(0);step=int(checkpoint.parent.name.split('_')[-1])
            out=args.output/f'step_{step:09d}'
            command=[sys.executable,'-P','-u','-m','ehr_state.training.all_task_validation','--mode','evaluate',
                '--root',str(args.root),'--weights',str(args.weights),'--checkpoint',str(checkpoint),
                '--cache',str(args.cache),'--output',str(out),'--step',str(step)]
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),PYTHONSAFEPATH='1',PYTHONDONTWRITEBYTECODE='1')
            with (args.output/f'step_{step:09d}.log').open('w') as log:
                proc=subprocess.Popen(command,cwd=args.root/'code',env=env,stdout=log,stderr=subprocess.STDOUT)
            args.children.append(proc)
            running.append(dict(gpu=gpu,process=proc,step=step,output=out))
        for worker in running[:]:
            status=worker['process'].poll()
            if status is None:continue
            if status:raise RuntimeError(f'Full-task validation failed at {worker["step"]}')
            value=json.loads((worker['output']/'metrics.json').read_text())
            results.append(value);running.remove(worker);ready_to_log[value['step']]=value
        while published<len(ordered_steps) and ordered_steps[published] in ready_to_log:
            value=ready_to_log.pop(ordered_steps[published]);published+=1
            run.log(validation_log(value))
        write(args.output/'status.json',dict(phase='validating_all_checkpoints',completed=len(results),total=len(checkpoints)))
        time.sleep(5)
    results.sort(key=lambda v:v['step'])
    # Recompute every summary from saved probabilities before selecting a model.
    payload=torch.load(args.cache/'validation.pt',map_location='cpu',weights_only=False)
    for result in results:
        with np.load(args.output/f'step_{result["step"]:09d}'/'predictions.npz') as arrays:
            np.testing.assert_array_equal(arrays['labels'],[r['label'] for r in payload['records']])
            np.testing.assert_array_equal(arrays['task_ids'],[r['task_id'] for r in payload['records']])
            np.testing.assert_array_equal(arrays['branches'],[r['branch'] for r in payload['records']])
            recomputed=summarize(payload['records'],arrays['probabilities'],payload['task_specs'])
        if recomputed['mean_auroc']!=result['mean_auroc']:raise ValueError('Metric verification failed')
    best=max(results,key=lambda v:(v['mean_auroc'],-v['mean_task_loss']))
    archive=args.weights/'attempts/clinical_only_selection';archive.mkdir(parents=True,exist_ok=True)
    previous=args.weights/'checkpoint_best.pt'
    if previous.exists():
        shutil.copyfile(previous,archive/'checkpoint_best.pt')
        if digest(previous)!=digest(archive/'checkpoint_best.pt'):raise ValueError('Original best backup failed')
    state=torch.load(best['checkpoint'],map_location='cpu',weights_only=False)['module']
    torch.save(dict(model=state,model_config=source['model'],step=best['step'],validation=best,
                    selection='all 183 tasks on validation only'),previous)
    write(args.weights/'best_selection.json',dict(selection='all 183 tasks on validation only',
         validation_sha256=best['validation_sha256'],step=best['step'],mean_auroc=best['mean_auroc'],
         previous_clinical_only_best=str(archive/'checkpoint_best.pt')))
    write(args.output/'results.json',dict(checkpoints=results,best_step=best['step'],best_mean_auroc=best['mean_auroc']))
    def table(headers,rows):
        return '<table><tr>'+''.join('<th>'+html.escape(str(v))+'</th>' for v in headers)+'</tr>'+''.join('<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in row)+'</tr>' for row in rows)+'</table>'
    fmt=lambda v:f'{v:.4f}' if v is not None else '缺类别'
    curve=[[r['step'],fmt(r['mean_auroc']),fmt(r['mean_task_loss'])] for r in results]
    rows=[]
    for name,r in best['tasks'].items():
        rows.append([name,r['n'],fmt(r['auroc']),*[fmt(r['conditions'][b]['auroc']) if b in r['conditions'] else '—' for b in BRANCHES]])
    body='<!doctype html><meta charset="utf-8"><title>全任务验证</title><style>body{font:15px/1.6 system-ui;margin:24px;color:#223}table{border-collapse:collapse;margin:18px 0}td,th{padding:8px 12px;border:1px solid #ddd;text-align:left}th{background:#eef2f5}</style>'
    body+=f'<h1>全任务验证：183项、337个任务与条件组合</h1><p>Best：第{best["step"]}步，183项任务平均AUROC：{best["mean_auroc"]:.4f}。</p>'
    body+='<p>固定验证患者；每任务每条件最多128条，按类别比例与共享历史优先级抽样。未使用测试集选择模型。临床29项，action→state与state→state各154项；主指标在每个检验任务内合并两种条件，再对183项等权平均。多分类使用macro AUROC。单条件缺类别时明确标记，不删除任务。</p>'
    body+=table(['Checkpoint step','183项平均AUROC','任务平均交叉熵'],curve)
    body+='<h2>Best的全部任务</h2>'+table(['任务','记录','合并条件AUROC','临床条件','Action→state','State→state'],rows)
    (args.output/'全任务验证.html').write_text(body)
    write(args.output/'complete.json',dict(verified=True,checkpoints=len(results),task_count=183,
         conditions=337,best_step=best['step'],best_checkpoint_sha256=digest(previous),wandb_url=run.url))
    write(args.output/'status.json',dict(phase='complete',completed=True))
    run.finish()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=['prepare','evaluate','queue'],required=True)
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
    p.add_argument('--run-name',default='60M-AllTasks-Val')
    args=p.parse_args();args.children=[];torch.set_num_threads(2)
    if args.output:args.output.mkdir(parents=True,exist_ok=True)
    try:
        {'prepare':prepare,'evaluate':evaluate,'queue':queue}[args.mode](args)
    except Exception as error:
        for process in args.children:
            if process.poll() is None:process.terminate()
        if args.output:write(args.output/'status.json',dict(phase='failed',error=repr(error)))
        raise


if __name__=='__main__':main()
