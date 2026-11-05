"""Full-cohort task-specific semantic heads on a frozen source model."""
import argparse
import copy
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ehr_state.training.direct_cosine import digest, exact_history, frozen_bundle
from ehr_state.training.frozen_evaluate import classification_metrics, history_key
from ehr_state.training.ntp import collate_sequences
from ehr_state.training.supervised import collate


SPLITS = ('train', 'validation', 'test')


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False))


def split_patient_check(cache):
    patients = {}
    for split in SPLITS:
        ids = set(np.asarray(cache[split]['columns']['sequence_index'], dtype=int).tolist())
        if min(ids) < 0:
            raise ValueError('Unmatched patient sequence')
        patients[split] = {str(cache['sequences'][i]['subject_id']) for i in ids}
    for i, left in enumerate(SPLITS):
        for right in SPLITS[i+1:]:
            if patients[left] & patients[right]:
                raise ValueError(f'Patient leakage between {left} and {right}')
    return {s: len(p) for s, p in patients.items()}


def history_plan(columns, eligible_tasks, shard_id, shard_count):
    task = np.asarray(columns['task_id'], dtype=np.int64)
    seq = np.asarray(columns['sequence_index'], dtype=np.int64)
    indices = np.flatnonzero(np.isin(task, eligible_tasks) & (seq % shard_count == shard_id))
    keys, representatives = {}, []
    record_to_history = np.empty(len(indices), dtype=np.int64)
    for j, index in enumerate(indices):
        key = history_key(columns, index)
        if key not in keys:
            keys[key] = len(representatives)
            representatives.append(int(index))
        record_to_history[j] = keys[key]
    return indices, record_to_history, representatives


def finite_numeric_sample(sample):
    values=np.asarray(sample['numeric_values'],dtype=np.float64)
    invalid=(~np.isfinite(values)) | (np.abs(values)>np.finfo(np.float32).max)
    positions=np.flatnonzero(invalid)
    if len(positions):
        sample=dict(sample,numeric_values=values.copy(),numeric_mask=np.asarray(sample['numeric_mask']).copy())
        sample['numeric_values'][invalid]=0
        sample['numeric_mask'][invalid]=0
    return sample,positions


def encode(args):
    started = time.monotonic()
    cache, semantic, model, mapping, checkpoint, appended = frozen_bundle(
        args.root, args.weights, args.dataset, args.max_events, checkpoint_override=args.checkpoint)
    patient_counts = split_patient_check(cache)
    if not hasattr(model, 'state_projection'):
        raise ValueError('Expected existing source-trained projection')
    specs = cache['metadata']['task_specs']
    task_ids = [i for i,s in enumerate(specs) if s['type'] == 'classification']
    directory = args.run_directory / args.dataset / f'features_{args.shard_id}'
    directory.mkdir(parents=True, exist_ok=True)
    if (directory/'complete.json').exists():
        raise FileExistsError('Refusing to overwrite complete features')
    initial = {k: v.detach().float().cpu().clone() for k,v in model.state_projection.state_dict().items()}
    prototypes = {i: F.normalize(torch.stack([semantic[k] for k in specs[i]['prototype_keys']]).float(), dim=-1) for i in task_ids}
    torch.save(dict(projection=initial, prototypes=prototypes, specs=specs), directory/'heads.pt')
    report = dict(checkpoint=str(checkpoint), checkpoint_sha256=digest(checkpoint),
                  patient_counts=patient_counts, no_patient_overlap=True, full_cohort=True,
                  max_events=args.max_events, appended_text_vectors=appended, splits={})
    device = next(model.parameters()).device
    checked = False
    for split in SPLITS:
        columns = cache[split]['columns']
        indices, record_map, reps = history_plan(columns, task_ids, args.shard_id, args.shard_count)
        states = np.lib.format.open_memmap(directory/f'{split}_states.npy', mode='w+',
                                          dtype=np.float32, shape=(len(reps), model.config.dim))
        lengths = np.zeros(len(reps), dtype=np.int32)
        skipped, pending, pending_ids, tokens = [], [], [], 0
        numeric_overflow_histories=[]

        def flush():
            nonlocal pending, pending_ids, tokens, checked
            if not pending:
                return
            batch = {k:v.to(device) for k,v in collate([dict(s,task_ids=[0],labels=[0]) for s in pending]).items()}
            with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
                values = model.pooled(batch).float()
                if not checked:
                    alone = model.pooled({k:v.to(device) for k,v in collate_sequences([pending[0]]).items()}).float()
                    agreement = float(F.cosine_similarity(values[:1], alone).item())
                    if agreement < .999:
                        raise ValueError(f'Packed/individual mismatch: {agreement}')
                    report['packed_individual_cosine'] = agreement
                    checked = True
            if not torch.isfinite(values).all():
                raise ValueError('Nonfinite frozen features')
            states[pending_ids] = values.cpu().numpy()
            pending, pending_ids, tokens = [], [], 0

        order = sorted(range(len(reps)), key=lambda i:(int(columns['sequence_index'][reps[i]]), history_key(columns,reps[i])))
        split_started = time.monotonic()
        for position, history_id in enumerate(order):
            index = reps[history_id]
            record = {k:v[index] for k,v in columns.items()}
            try:
                sample = exact_history(cache['sequences'][int(record['sequence_index'])],record,args.max_events)
            except ValueError as error:
                if 'Empty history' not in str(error):
                    raise
                skipped.append(history_id)
                continue
            sample,invalid=finite_numeric_sample(sample)
            if len(invalid):
                numeric_overflow_histories.append(dict(history_id=history_id,representative_record=index,
                                                      positions=invalid.tolist()))
            for key in ('item_ids','unit_ids','value_text_ids'):
                sample[key] = mapping[np.asarray(sample[key],dtype=np.int64)]
            size = len(sample['event_ids'])
            if pending and (tokens+size > args.tokens_per_batch or len(pending) >= 256):
                flush()
            pending.append(sample)
            pending_ids.append(history_id)
            lengths[history_id] = size
            tokens += size
            if position and position % 2000 == 0:
                flush()
                print(json.dumps(dict(stage='encoding', dataset=args.dataset, shard=args.shard_id,
                                      split=split, histories=position,total=len(reps),
                                      seconds=time.monotonic()-split_started)),flush=True)
        flush()
        states.flush()
        valid = lengths[record_map] > 0
        np.savez(directory/f'{split}_records.npz', indices=indices, history_ids=record_map,
                 task_ids=np.asarray(columns['task_id'])[indices], labels=np.asarray(columns['label'])[indices],
                 valid=valid, lengths=lengths)
        report['splits'][split] = dict(requested_records=len(indices), eligible_records=int(valid.sum()),
                                      unique_histories=len(reps), encoded_histories=int((lengths>0).sum()),
                                      empty_history_ids=skipped,total_input_events=int(lengths.sum()),
                                      numeric_overflow_histories=numeric_overflow_histories,
                                      numeric_overflow_records=int(np.isin(record_map,[r['history_id'] for r in numeric_overflow_histories]).sum()),
                                      per_task={specs[i]['name']:int(((np.asarray(columns['task_id'])[indices]==i)&valid).sum()) for i in task_ids})
        print(json.dumps(dict(stage='split_complete',dataset=args.dataset,shard=args.shard_id,
                              split=split,**report['splits'][split])),flush=True)
        del states
    if any(p.requires_grad or p.grad is not None for p in model.parameters()):
        raise ValueError('Backbone must remain frozen')
    if any(not torch.equal(v.detach().cpu(),initial[k]) for k,v in model.state_projection.state_dict().items()):
        raise ValueError('Source projection changed during extraction')
    report['elapsed_seconds'] = time.monotonic()-started
    write_json(directory/'complete.json', report)


def score(head, states, labels, prototypes, batch_size=8192):
    probabilities, loss_sum = [], 0.
    device = next(head.parameters()).device
    with torch.no_grad():
        for start in range(0,len(states),batch_size):
            x=torch.as_tensor(states[start:start+batch_size],device=device)
            y=torch.as_tensor(labels[start:start+batch_size],device=device,dtype=torch.long)
            logits=F.normalize(head(x).float(),dim=-1)@prototypes.T/.07
            loss_sum += float(F.cross_entropy(logits,y,reduction='sum'))
            probabilities.append(logits.softmax(-1).cpu().numpy())
    probabilities=np.concatenate(probabilities)
    metrics,_=classification_metrics(labels, probabilities)
    metrics['loss']=loss_sum/len(labels)
    return metrics,probabilities


def validation_key(metrics):
    return (metrics['auroc'] if metrics['auroc'] is not None else -float('inf'), -metrics['loss'])


def fit(args):
    started=time.monotonic()
    sources=[args.run_directory/args.dataset/f'features_{i}' for i in range(args.shard_count)]
    receipts=[json.loads((p/'complete.json').read_text()) for p in sources]
    if len({r['checkpoint_sha256'] for r in receipts}) != 1:
        raise ValueError('Mixed source checkpoints')
    bundle=torch.load(sources[0]/'heads.pt',map_location='cpu',weights_only=False)
    tasks=[(i,s) for i,s in enumerate(bundle['specs']) if s['type']=='classification' and i%args.shard_count==args.shard_id]
    records={s:[np.load(p/f'{s}_records.npz') for p in sources] for s in SPLITS}
    arrays={s:[np.load(p/f'{s}_states.npy',mmap_mode='r') for p in sources] for s in SPLITS}
    for split in SPLITS:
        ids=np.concatenate([r['indices'] for r in records[split]])
        if len(np.unique(ids))!=len(ids):
            raise ValueError('Duplicate records across feature shards')
    wandb_run=None
    if args.wandb:
        import wandb
        wandb_run=wandb.init(project='ehr-training',name=f'100M-Head-{args.dataset.upper()}-{args.shard_id+1}',
                             group='100M-Head',config=dict(vars(args),root=str(args.root),weights=str(args.weights),
                             checkpoint=str(args.checkpoint),run_directory=str(args.run_directory)),
                             dir=str(args.run_directory))
    report={}
    for task_id,spec in tasks:
        torch.manual_seed(args.seed)
        task=spec['name']
        out=args.root/'outputs'/args.dataset/'EHR-State-Head'/str(args.seed)/task
        if (out/'complete.json').exists():
            raise FileExistsError(f'Refusing to overwrite complete task {task}')
        (out/'metrics').mkdir(parents=True,exist_ok=True)
        x,y,indices={}, {}, {}
        for split in SPLITS:
            chunks,truth,source_ids=[],[],[]
            for a,r in zip(arrays[split],records[split]):
                selected=(r['task_ids']==task_id)&r['valid']
                chunks.append(np.array(a[r['history_ids'][selected]],copy=True))
                truth.append(r['labels'][selected].astype(np.int64))
                source_ids.append(r['indices'][selected])
            x[split],y[split],indices[split]=np.concatenate(chunks),np.concatenate(truth),np.concatenate(source_ids)
            if not len(y[split]):
                raise ValueError(f'No valid records for {task}/{split}')
        head=torch.nn.Linear(768,768,device='cuda')
        head.load_state_dict(bundle['projection'],strict=True)
        prototypes=bundle['prototypes'][task_id].to('cuda')
        optimizer=torch.optim.AdamW(head.parameters(),lr=args.learning_rate,weight_decay=.01)
        history=[]
        best_key=(-float('inf'),-float('inf'))
        best_state=None
        stale=0
        for epoch in range(args.epochs+1):
            train_loss=0.
            if epoch:
                head.train()
                order=np.random.default_rng(args.seed+epoch).permutation(len(y['train']))
                for start in range(0,len(order),args.head_batch_size):
                    ids=order[start:start+args.head_batch_size]
                    features=torch.as_tensor(x['train'][ids],device='cuda')
                    labels=torch.as_tensor(y['train'][ids],device='cuda',dtype=torch.long)
                    logits=F.normalize(head(features).float(),dim=-1)@prototypes.T/.07
                    loss=F.cross_entropy(logits,labels)
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    optimizer.step()
                    train_loss += float(loss.detach())*len(ids)
            head.eval()
            val,_=score(head,x['validation'],y['validation'],prototypes)
            row=dict(epoch=epoch,training_loss=train_loss/len(y['train']) if epoch else None,**val)
            history.append(row)
            key=validation_key(val)
            if key>best_key:
                best_key=key
                best_state=copy.deepcopy({k:v.detach().cpu() for k,v in head.state_dict().items()})
                best_epoch=epoch
                stale=0
                torch.save(dict(projection=best_state,epoch=epoch,validation=row,
                                source_sha256=receipts[0]['checkpoint_sha256']),out/'checkpoint_best.pt')
            else:
                stale+=1
            write_json(out/'head_training.json',history)
            print(json.dumps(dict(stage='head_training',dataset=args.dataset,task=task,**row)),flush=True)
            if wandb_run:
                wandb_run.log({f'{task}/epoch':epoch,f'{task}/validation_auroc':val['auroc'],
                               f'{task}/validation_loss':val['loss'],f'{task}/training_loss':row['training_loss']})
            if epoch and stale>=args.patience:
                break
        # Test labels never participate in updates or checkpoint selection.
        head.load_state_dict(bundle['projection'])
        baseline,baseline_probs=score(head,x['test'],y['test'],prototypes)
        head.load_state_dict(best_state)
        fitted,probabilities=score(head,x['test'],y['test'],prototypes)
        result=dict(dataset=args.dataset,task=task,seed=args.seed,train_n=len(y['train']),
                    validation_n=len(y['validation']),test_n=len(y['test']),best_epoch=best_epoch,
                    baseline=baseline,projection=fitted,trainable_parameters=sum(p.numel() for p in head.parameters()),
                    encoder_trainable_parameters=0,label_vectors_frozen=True,full_cohort=True,
                    source_sha256=receipts[0]['checkpoint_sha256'],max_events=args.max_events,
                    initialization='copy of source-trained semantic projection',epochs_completed=len(history)-1,
                    learning_rate=args.learning_rate,weight_decay=.01,head_batch_size=args.head_batch_size,
                    selection='full validation AUROC, tie broken by validation cross entropy',
                    test_used_for_selection=False,unit_conversion=False,temperature=.07)
        order=np.argsort(indices['test'])
        np.savez(out/'predictions.npz',source_test_record_indices=indices['test'][order],labels=y['test'][order],
                 probabilities=probabilities[order],baseline_probabilities=baseline_probs[order])
        write_json(out/'metrics/metrics.json',result)
        write_json(out/'complete.json',dict(completed=True,**result))
        report[task]=result
        print(json.dumps(dict(stage='task_complete',**result)),flush=True)
        if wandb_run:
            wandb_run.log({f'{task}/test_auroc':fitted['auroc'],f'{task}/baseline_auroc':baseline['auroc']})
    write_json(args.run_directory/f'{args.dataset}_fit_{args.shard_id}.json',dict(results=report,elapsed_seconds=time.monotonic()-started))
    if wandb_run:
        wandb_run.finish()


def controller(args):
    started=time.monotonic()
    args.run_directory.mkdir(parents=True,exist_ok=True)
    write_json(args.run_directory/'protocol.json',dict(source=str(args.checkpoint),checkpoint_sha256=digest(args.checkpoint),
               full_cohort=True,seed=args.seed,max_events=args.max_events,epochs=args.epochs,patience=args.patience,
               learning_rate=args.learning_rate,head_batch_size=args.head_batch_size,shangtang_untouched=True,
               head='independent per-task 768-to-768 affine projection initialized from existing source projection'))
    common=['--root',str(args.root),'--weights',str(args.weights),'--checkpoint',str(args.checkpoint),
            '--run-directory',str(args.run_directory),'--max-events',str(args.max_events),
            '--tokens-per-batch',str(args.tokens_per_batch),'--epochs',str(args.epochs),'--patience',str(args.patience),
            '--learning-rate',str(args.learning_rate),'--head-batch-size',str(args.head_batch_size),
            '--seed',str(args.seed),'--shard-count',str(args.shard_count)]
    for phase in ('encode','fit'):
        workers=[]
        for ds_index,ds in enumerate(('ehrshot','renji')):
            for shard in range(args.shard_count):
                gpu=ds_index*args.shard_count+shard
                command=[sys.executable,'-P','-u','-m','ehr_state.training.full_projection_probe','--phase',phase,
                         '--dataset',ds,'--shard-id',str(shard),*common]
                if args.wandb and phase=='fit':
                    command.append('--wandb')
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),PYTHONDONTWRITEBYTECODE='1')
                log=args.run_directory/f'{ds}_{phase}_{shard}.log'
                with log.open('w') as stream:
                    proc=subprocess.Popen(command,env=env,stdout=stream,stderr=subprocess.STDOUT)
                workers.append(dict(dataset=ds,shard=shard,gpu=gpu,pid=proc.pid,command=command,process=proc))
        write_json(args.run_directory/f'{phase}_launch.json',[{k:v for k,v in w.items() if k!='process'} for w in workers])
        while any(w['process'].poll() is None for w in workers):
            failed=[w for w in workers if w['process'].poll() not in (None,0)]
            write_json(args.run_directory/'status.json',dict(phase=phase,workers=[dict(dataset=w['dataset'],shard=w['shard'],pid=w['pid'],returncode=w['process'].poll()) for w in workers]))
            if failed:
                for w in workers:
                    if w['process'].poll() is None:
                        w['process'].terminate()
                raise RuntimeError(f'{phase} worker failed: {failed[0]["dataset"]}/{failed[0]["shard"]}')
            time.sleep(10)
        if any(w['process'].returncode for w in workers):
            raise RuntimeError(f'{phase} failed')
    merged={ds:{} for ds in ('ehrshot','renji')}
    for ds in merged:
        for shard in range(args.shard_count):
            merged[ds].update(json.loads((args.run_directory/f'{ds}_fit_{shard}.json').read_text())['results'])
        for task,result in merged[ds].items():
            output=args.root/'outputs'/ds/'EHR-State-Head'/str(args.seed)/task
            with np.load(output/'predictions.npz') as predictions:
                if len(predictions['labels'])!=result['test_n']:
                    raise ValueError('Saved test cohort size mismatch')
                for field,array in [('projection','probabilities'),('baseline','baseline_probabilities')]:
                    verified,_=classification_metrics(predictions['labels'],predictions[array])
                    if verified['auroc']!=result[field]['auroc']:
                        raise ValueError('Saved prediction AUROC mismatch')
        for split in SPLITS:
            sources=[args.run_directory/ds/f'features_{i}' for i in range(args.shard_count)]
            eligible=sum(json.loads((p/'complete.json').read_text())['splits'][split]['eligible_records'] for p in sources)
            field={'train':'train_n','validation':'validation_n','test':'test_n'}[split]
            if sum(r[field] for r in merged[ds].values())!=eligible:
                raise ValueError(f'Incomplete {split} cohort evaluation')
    expected=json.loads((args.run_directory/'protocol.json').read_text())['checkpoint_sha256']
    if digest(args.checkpoint)!=expected:
        raise ValueError('Source checkpoint changed')
    write_json(args.run_directory/'results.json',merged)
    write_json(args.run_directory/'complete.json',dict(completed=True,tasks={ds:len(v) for ds,v in merged.items()},elapsed_seconds=time.monotonic()-started))
    write_json(args.run_directory/'status.json',dict(phase='complete',completed=True))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--phase',choices=['encode','fit','controller'],required=True)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--weights',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--run-directory',type=Path,required=True)
    p.add_argument('--dataset',choices=['ehrshot','renji'])
    p.add_argument('--shard-id',type=int,default=0)
    p.add_argument('--shard-count',type=int,default=4)
    p.add_argument('--max-events',type=int,default=32768)
    p.add_argument('--tokens-per-batch',type=int,default=131072)
    p.add_argument('--head-batch-size',type=int,default=256)
    p.add_argument('--epochs',type=int,default=20)
    p.add_argument('--patience',type=int,default=5)
    p.add_argument('--learning-rate',type=float,default=1e-3)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--wandb',action='store_true')
    args=p.parse_args()
    if not 0<=args.shard_id<args.shard_count or args.max_events>args.tokens_per_batch:
        p.error('Invalid shard or token budget')
    torch.set_num_threads(2)
    {'encode':encode,'fit':fit,'controller':controller}[args.phase](args)


if __name__=='__main__':
    main()
