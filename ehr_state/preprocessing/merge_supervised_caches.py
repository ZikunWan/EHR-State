"""Combine existing train-only SFT cohorts without changing their targets."""
import argparse
import filecmp
import json
import os
import shutil

import numpy as np
import torch

from ehr_state.utils import file_signature, matches_signature, read_text, write_text


def merge(sources, output):
    if os.path.exists(os.path.join(output, 'complete.json')):
        raise FileExistsError('Completed merged cache already exists')
    os.makedirs(output, exist_ok=True)
    all_inputs,all_labels=[],[]
    first_specs=None
    label_offset=0
    receipts=[]
    for group,source in enumerate(sources):
        complete=json.loads(read_text(os.path.join(source, 'complete.json')))
        if complete['split']!='train':
            raise ValueError('Only fixed training cohorts can be combined')
        for name in ['inputs.npz','labels.npz','task_specs.json','semantic_embeddings.pt']:
            if not matches_signature(os.path.join(source, name), complete.get("signature", {}).get(name)):
                raise ValueError(f'Source cache file signature mismatch: {os.path.join(source, name)}')
        specs=json.loads(read_text(os.path.join(source, 'task_specs.json')))
        identity=[{k:v for k,v in s.items() if k!='group'} for s in specs]
        if first_specs is None:
            first_specs=identity
        elif identity!=first_specs:
            raise ValueError('Source task identities or label meanings differ')
        if group and not filecmp.cmp(os.path.join(source, 'semantic_embeddings.pt'), os.path.join(sources[0], 'semantic_embeddings.pt'), shallow=False):
            raise ValueError('Frozen label vectors differ')
        inputs=dict(np.load(os.path.join(source, 'inputs.npz')));labels=dict(np.load(os.path.join(source, 'labels.npz')))
        n,m=len(inputs['cutoff']),len(labels['label'])
        if n!=complete['inputs'] or m!=complete['labels']:
            raise ValueError('Source counts differ from completed cache')
        starts=inputs['label_start'].astype(np.int64)
        counts=inputs['label_count'].astype(np.int64)
        if (counts<=0).any() or starts[0]!=0 or not np.array_equal(starts[1:],starts[:-1]+counts[:-1]) or starts[-1]+counts[-1]!=m:
            raise ValueError('Source target offsets are not an exact partition')
        if 'input_idx_ranges' in inputs:
            ranges=inputs['input_idx_ranges']
            if ranges.shape!=(n,2) or (ranges[:,0]!=0).any() or not np.array_equal(ranges[:,1],inputs['cutoff']):
                raise ValueError('This prefix reader cannot represent the source ranges')
        else:
            inputs['input_idx_ranges']=np.column_stack([np.zeros(n,dtype=np.int32),inputs['cutoff']])
        inputs['label_start']=starts+label_offset
        inputs['supervision_source']=np.full(n,group,dtype=np.uint8)
        all_inputs.append(inputs);all_labels.append(labels)
        receipts.append(dict(source=str(source),inputs=n,labels=m,label_offset=label_offset,
                             original_complete_signature=file_signature(os.path.join(source, 'complete.json'))))
        label_offset+=m
    if any(set(i)!=set(all_inputs[0]) for i in all_inputs) or any(set(i)!=set(all_labels[0]) for i in all_labels):
        raise ValueError('Incompatible cache fields')
    merged_inputs={k:np.concatenate([a[k] for a in all_inputs]) for k in all_inputs[0]}
    merged_labels={k:np.concatenate([a[k] for a in all_labels]) for k in all_labels[0]}
    np.savez(os.path.join(output, 'inputs.npz'),**merged_inputs)
    np.savez(os.path.join(output, 'labels.npz'),**merged_labels)
    write_text(os.path.join(output, 'task_specs.json'), json.dumps(first_specs,ensure_ascii=False,indent=2))
    for name in ['semantic_embeddings.pt','prototype_texts.json']:
        shutil.copyfile(os.path.join(sources[0], name),os.path.join(output, name))
    # Independently replay every source array against the written cache.
    written_inputs=np.load(os.path.join(output, 'inputs.npz'));written_labels=np.load(os.path.join(output, 'labels.npz'))
    start=0
    for source,receipt in zip(sources,receipts):
        stop=start+receipt['inputs']
        for k,v in dict(np.load(os.path.join(source, 'inputs.npz'))).items():
            actual=written_inputs[k][start:stop]
            np.testing.assert_array_equal(actual-receipt['label_offset'] if k=='label_start' else actual,v)
        a,b=receipt['label_offset'],receipt['label_offset']+receipt['labels']
        for k,v in dict(np.load(os.path.join(source, 'labels.npz'))).items():
            np.testing.assert_array_equal(written_labels[k][a:b],v)
        start=stop
    semantic=torch.load(os.path.join(output, 'semantic_embeddings.pt'),map_location='cpu',weights_only=False)['embeddings']
    for s in first_specs:
        if any(k not in semantic for k in s['prototype_keys']):
            raise ValueError('Missing fixed label vector')
    files=['inputs.npz','labels.npz','task_specs.json','semantic_embeddings.pt','prototype_texts.json']
    report=dict(format='ehr_state.supervised_histories.v1',split='train',inputs=start,labels=label_offset,
                tasks=len(first_specs),sources=receipts,verified_every_original_input_and_label=True,
                mixing='One global seeded shuffle in the trainer; no separate stages or oversampling',
                signature={name:file_signature(os.path.join(output, name)) for name in files})
    write_text(os.path.join(output, 'complete.json'), json.dumps(report,ensure_ascii=False,indent=2))
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--sources', nargs='+', required=True)
    p.add_argument('--output', required=True)
    a=p.parse_args();print(json.dumps(merge(a.sources,a.output),ensure_ascii=False),flush=True)


if __name__=='__main__':
    main()
