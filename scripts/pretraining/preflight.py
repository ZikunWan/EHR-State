"""Verify a joint pretraining configuration without optimizer steps or W&B runs."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ehr_state.datasets.longitudinal_timeline import LongitudinalTimelineSequences
from ehr_state.datasets.sharded_timeline import file_digest
from ehr_state.training.pretrain import build_training_components, load_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--check-wandb',action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(4)
    config = load_config(args.config)
    assert config['training']['epochs']==5 and 'max_steps' not in config['training']
    assert config['training']['keep_all_checkpoints'] and config['validation']['enabled']
    assert config['objectives']['ntp']==1 and config['objectives']['mts']==0
    assert 'initialize_from' not in config['output'] and 'resume_from' not in config['output']
    assert config['pretraining']['ntp_time_loss_weight']==1
    assert config['training']['learning_rate_schedule']=='warmup_constant_decay'
    directory = Path(config['data']['sequence_cache'])
    source = LongitudinalTimelineSequences(directory,split='train',cached_shards=1)
    for name,signature in source.shard_signatures.items():
        stat=(source.layer2/name).stat()
        assert [stat.st_size,stat.st_mtime_ns]==signature,name
    for name,sha in source.cache_identity.items():assert file_digest(directory/name)==sha,name
    summary=[]
    split_hashes={}
    for split in ['train','val','test']:
        reader=LongitudinalTimelineSequences(directory,split=split,cached_shards=1)
        assert not reader.index.sequence_id.duplicated().any()
        for ds in ['mimic_iv','eicu']:
            selected=np.flatnonzero(reader.index.dataset.eq(ds))
            group=reader.index.iloc[selected]
            split_path=args.root/f'input/metadata/splits/{ds}/{split}.csv'
            fixed=pd.read_csv(split_path,dtype=str)
            split_hashes[f'{ds}/{split}']=file_digest(split_path)
            assert set(group.subject_id)<=set(fixed.patient_id)
            if ds=='eicu':assert not group.encounter_id.duplicated().any()
            lengths=group.row_count.to_numpy(dtype='int64')
            summary.append(dict(dataset=ds,split=split,patients=group.subject_id.nunique(),
                sequences=len(group),events=int(lengths.sum()),adjacent_targets=int((lengths-1).clip(0).sum())))
            for index in {int(selected[0]),int(selected[len(selected)//2]),int(selected[-1])}:
                sample=reader[index]
                assert (sample['times']>=0).all() and np.isfinite(sample['times']).all()
                assert (np.diff(sample['times'])>=0).all()
    config['training']['workers']=0
    model,loaders,_=build_training_components(config,rank=0,world_size=8)
    assert set(loaders)=={'ntp','val','value_ranking','value_unit'}
    assert loaders['value_unit'].dataset.finite and len(loaders['value_unit'].dataset)==21376
    assert model.ntp.event_head.out_features==source.metadata['event_vocab_size']
    assert tuple(model.ntp.time_head.weight.shape)==(1,768)
    assert model.config.depth==9 and model.config.position_encoding=='age_rope'
    device=torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    model.to(device).eval()
    losses={}
    with torch.inference_mode(),torch.autocast(device_type=device.type,dtype=torch.bfloat16,enabled=device.type=='cuda'):
        for name in ['ntp','val','value_ranking','value_unit']:
            batch=next(iter(loaders[name]))
            batch.pop('batch_plan',None)
            batch={k:v.to(device) if isinstance(v,torch.Tensor) else v for k,v in batch.items()}
            result=model('ntp' if name=='val' else name,batch)
            assert torch.isfinite(result['loss']),name
            losses[name]=float(result['loss'])
            del result,batch
    training=config['training']
    ntp=loaders['ntp'].dataset.dataset
    budget=dict(epoch_targets=int(ntp.lengths.sum()),total_targets=int(ntp.lengths.sum())*training['epochs'],
        windows=len(ntp),updates=loaders['ntp'].batch_sampler.updates_for_epochs(training['epochs']),
        warmup_fraction=training['learning_rate_warmup_fraction'],decay_fraction=training['learning_rate_decay_fraction'])
    tracking=dict(checked=False,enabled=config['wandb']['enabled'])
    if args.check_wandb:
        import wandb
        api=wandb.Api(timeout=20)
        assert api.api_key and api.viewer,'W&B online authentication failed'
        tracking.update(checked=True,authenticated=True)
        wandb.teardown()
    report=dict(verified=True,python=str(Path(__import__('sys').executable)),config_sha256=file_digest(args.config),
        statistics=summary,event_vocab_size=source.metadata['event_vocab_size'],budget=budget,
        split_sha256=split_hashes,
        native_forward_losses=losses,model=dict(dim=model.config.dim,depth=model.config.depth,
        position_encoding=model.config.position_encoding),source_cache_identity=source.cache_identity,
        wandb=tracking,optimizer_steps=0,training_started=False)
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
