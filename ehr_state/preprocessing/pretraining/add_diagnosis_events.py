"""Append timed diagnoses to an immutable event cache without remapping old IDs.

MIMIC billing diagnoses use discharge as a conservative availability boundary,
not as disease onset. eICU uses diagnosisoffset and the existing code catalog.
Only existing admissions/stays are expanded; patient splits and non-diagnosis
events are preserved. Run the builder on the source cloud, then copy its output.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch

from ehr_state.utils import file_signature, is_within_directory, read_text, write_text


def write_json(path, value):
    write_text(os.fspath(path), json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def icd_code(code, version):
    code = code.strip().replace('.', '')
    split = 4 if str(version) == '9' and code.startswith('E') else 3
    dotted = code[:split] + ('.' + code[split:] if len(code) > split else '')
    return ('ICD9CM/' if str(version) == '9' else 'ICD10CM/') + dotted


def diagnoses(source, mimic, eicu, output):
    index = pd.read_csv(os.path.join(source, 'layer2/sequence_index.csv'), dtype=str, keep_default_na=False)
    assert not index.sequence_id.duplicated().any()
    meta = index.set_index('sequence_id').to_dict('index')
    audit = Counter()
    rows, descriptions = [], {}
    dictionary = pd.read_csv(os.path.join(mimic, 'hosp/d_icd_diagnoses.csv.gz'), dtype=str).fillna('')
    titles = {(r.icd_code, r.icd_version): r.long_title for r in dictionary.itertuples()}
    admissions = pd.read_csv(os.path.join(mimic, 'hosp/admissions.csv.gz'),
        usecols=['subject_id', 'hadm_id', 'admittime', 'dischtime'], dtype=str).fillna('')
    for part in pd.read_csv(os.path.join(mimic, 'hosp/diagnoses_icd.csv.gz'), dtype=str, chunksize=500000):
        part = part.fillna('').merge(admissions, on=['subject_id','hadm_id'], validate='many_to_one')
        for r in part.itertuples():
            seq = f'mimic_iv:admission:{r.hadm_id}'
            # Existing builders may use a different admission prefix; the key
            # is resolved from the authoritative source index below.
            if seq not in meta:
                seq = mimic_lookup.get((r.subject_id, r.hadm_id), '')
            if not seq:
                audit['mimic_excluded_outside_existing_segments'] += 1
                continue
            entry = meta[seq]
            if not r.dischtime or r.dischtime < r.admittime:
                audit['mimic_excluded_missing_or_invalid_discharge'] += 1
                continue
            title = titles.get((r.icd_code,r.icd_version))
            if not title:
                audit['mimic_excluded_missing_official_description'] += 1
                continue
            code = icd_code(r.icd_code,r.icd_version)
            descriptions.setdefault(code,title)
            rows.append(dict(sequence_id=seq, code=code, time=r.dischtime,
                offset=None, order=int(r.seq_num), split=entry['split']))
            audit['mimic_eligible_records'] += 1
    catalog = json.loads(read_text(os.path.join(source, 'input_catalog.json')))
    mapping = defaultdict(set)
    for row in catalog['eicu']:
        if row.get('domain') == 'condition_occurrence':
            mapping[' '.join(row['raw_description'].split()).casefold()].add(row['code'].strip())
            descriptions.setdefault(row['code'].strip(),row['raw_description'])
    patients = pd.read_csv(os.path.join(eicu, 'patient.csv.gz'), dtype=str,
        usecols=['patientunitstayid','unitdischargeoffset']).fillna('')
    ends = dict(zip(patients.patientunitstayid,patients.unitdischargeoffset))
    for part in pd.read_csv(os.path.join(eicu, 'diagnosis.csv.gz'), dtype=str, chunksize=300000):
        for r in part.fillna('').itertuples():
            seq = eicu_lookup.get(r.patientunitstayid, '')
            if not seq:
                audit['eicu_excluded_outside_existing_segments'] += 1
                continue
            codes = mapping.get(' '.join(r.diagnosisstring.split()).casefold(),set())
            if len(codes) != 1:
                audit['eicu_excluded_unmapped_or_ambiguous_description'] += 1
                continue
            try:
                offset, end = float(r.diagnosisoffset), float(ends[r.patientunitstayid])
            except (ValueError, KeyError):
                audit['eicu_excluded_invalid_offset'] += 1
                continue
            if not np.isfinite(offset) or not np.isfinite(end) or offset > end:
                audit['eicu_excluded_invalid_or_post_discharge_offset'] += 1
                continue
            code = next(iter(codes))
            # A catalog entry must identify one code, not a concatenated label.
            if len(code.split()) != 1:
                audit['eicu_excluded_multi_code_catalog_entry'] += 1
                continue
            rows.append(dict(sequence_id=seq,code=code,time=None,offset=offset,
                order=int(r.diagnosisid),split=meta[seq]['split']))
            audit['eicu_eligible_records'] += 1
    data = pd.DataFrame(rows)
    # Duplicate coding rows do not imply repeated clinical transitions.
    before = len(data)
    data = data.sort_values('order',kind='stable').drop_duplicates(
        ['sequence_id','code','time','offset'],keep='first')
    audit['duplicate_same_code_same_time_removed'] = before-len(data)
    pq.write_table(pa.Table.from_pandas(data,preserve_index=False),os.path.join(output, 'diagnosis_events.parquet'))
    write_json(os.path.join(output, 'diagnosis_audit.json'),dict(audit))
    return index, data, descriptions, audit


def initialize_worker(source, output, index, added, tokens):
    global SOURCE, OUTPUT, INDEX, ADDED, TOKENS
    torch.set_num_threads(1)
    pa.set_cpu_count(1)
    SOURCE, OUTPUT, INDEX, ADDED, TOKENS = source,output,index,added,tokens


def merge_shard(filename):
    table = pq.read_table(os.path.join(SOURCE, 'layer2', filename),use_threads=False)
    chunks, records, offset, added_count, unknown_count = [],[],0,0,0
    for original in INDEX[filename]:
        entry = dict(original)
        begin, count = int(entry['row_start']),int(entry['row_count'])
        old = table.slice(begin,count)
        new_rows = []
        first_time = old['time'][0].as_py()
        first_offset = float(old['time_offset_minutes'][0].as_py())
        max_order = int(pc.max(old['source_order']).as_py()) + 1
        for row in ADDED.get(entry['sequence_id'],[]):
            token = TOKENS.get(row['code'],1)
            unknown_count += token == 1
            timestamp = pd.Timestamp(row['time']).to_pydatetime() if pd.notna(row['time']) and row['time'] else None
            minutes = row['offset'] if timestamp is None else first_offset+(timestamp-first_time).total_seconds()/60
            new_rows.append(dict(dataset=entry['dataset'],subject_id=entry['subject_id'],
                encounter_id=entry['encounter_id'],stay_id=entry['stay_id'],sequence_id=entry['sequence_id'],
                split=entry['split'],time=timestamp,time_offset_minutes=minutes,token_id=token,
                numeric_value=None,category='condition_occurrence',source_order=max_order+row['order']))
        if new_rows:
            new = pa.Table.from_pylist(new_rows,schema=old.schema.remove_metadata())
            combined = pa.concat_tables([old.replace_schema_metadata(None),new])
            order = pc.sort_indices(combined,sort_keys=[('time_offset_minutes','ascending'),('source_order','ascending')])
            combined = combined.take(order)
            # Removing appended rows must recover every old column exactly.
            old_mask = pc.less(combined['source_order'],max_order)
            assert combined.filter(old_mask).equals(old.replace_schema_metadata(None))
        else:
            combined = old.replace_schema_metadata(None)
        entry.update(row_start=offset,row_count=len(combined))
        offset += len(combined)
        added_count += len(new_rows)
        chunks.append(combined)
        records.append(entry)
    assert sum(int(r['row_count']) for r in INDEX[filename]) == len(table)
    target = os.path.join(OUTPUT, 'layer2', filename)
    os.makedirs((os.path.dirname(target) or "."), exist_ok=True)
    result = pa.concat_tables(chunks).replace_schema_metadata(table.schema.metadata)
    pq.write_table(result,target,compression='zstd')
    return dict(file=filename,records=records,added=added_count,unknown=unknown_count,
        signature=[os.stat(target).st_size,os.stat(target).st_mtime_ns])


def prepare(args):
    global mimic_lookup,eicu_lookup
    source,output = os.path.realpath(args.source_cache),os.path.realpath(args.output_cache)
    if is_within_directory(output, source):
        raise ValueError('Output must be independent of immutable source')
    os.makedirs(output, exist_ok=True)
    if os.path.exists(os.path.join(output, 'ready.json')):
        raise FileExistsError('Completed output already exists')
    index = pd.read_csv(os.path.join(source, 'layer2/sequence_index.csv'),dtype=str,keep_default_na=False)
    mimic_lookup = {(r.subject_id,r.encounter_id):r.sequence_id for r in index.itertuples() if r.dataset=='mimic_iv'}
    eicu_lookup = {r.stay_id:r.sequence_id for r in index.itertuples() if r.dataset=='eicu'}
    index,data,descriptions,audit = diagnoses(source,args.mimic_raw,args.eicu_raw,output)
    dictionary = pd.read_csv(os.path.join(source, 'layer2/token_dictionary.csv'),dtype=str,keep_default_na=False)
    train_counts = Counter(data.loc[data.split.eq('train'),'code'])
    event_ids = {r.code:int(r.id) for r in dictionary.itertuples() if r.kind=='empty' and r.value_token=='[NONE]' and not r.unit}
    extra = []
    for code,count in sorted(train_counts.items()):
        if code not in event_ids:
            event_ids[code] = len(dictionary)+len(extra)
            extra.append(dict(id=event_ids[code],code=code,value_token='[NONE]',unit='',kind='empty',count=count))
        else:
            i = event_ids[code]
            dictionary.loc[i,'count'] = str(int(dictionary.loc[i,'count'])+count)
    dictionary = pd.concat([dictionary,pd.DataFrame(extra)],ignore_index=True)
    os.makedirs(os.path.join(output, 'layer2'), exist_ok=True)
    dictionary.to_csv(os.path.join(output, 'layer2/token_dictionary.csv'),index=False)
    shutil.copyfile(os.path.join(source, 'layer2/numeric_bins.json'),os.path.join(output, 'layer2/numeric_bins.json'))
    write_json(os.path.join(output, 'diagnosis_descriptions.json'),descriptions)
    old = os.path.join(source, 'ntp_adapter_patient_mimic_hospital_eicu')
    adapter = torch.load(os.path.join(old, 'adapter.pt'),map_location='cpu',weights_only=False)
    components = adapter['metadata']['component_vocab']
    new_codes = sorted(set(train_counts)-set(components))
    if new_codes:
        from ehr_state.preprocessing.embed_semantics import encode_texts
        embedding = torch.load(os.path.join(source, 'text_embeddings.pt'),map_location='cpu',weights_only=False,mmap=True)
        model = embedding['model_path']
        values = encode_texts([descriptions[c] for c in new_codes],model,
            device=torch.device('cuda:0' if torch.cuda.is_available() else 'cpu'),batch_size=128,max_length=128)
        assert values.shape[1] == adapter['embedding_matrix'].shape[1]
        for c in new_codes:
            components[c] = len(components)+2
        adapter['embedding_matrix'] = torch.cat([adapter['embedding_matrix'],values])
    lookup = np.zeros((len(dictionary),3),dtype=np.int64)
    prior = np.asarray(adapter['event_components'])
    lookup[:len(prior)] = prior
    for row in extra:
        lookup[row['id'],0] = components[row['code']]
    adapter['event_components'] = lookup
    adapter['metadata'].update(event_vocab_size=len(dictionary),component_vocab_size=len(adapter['embedding_matrix']),
        diagnosis_time_policy=dict(mimic_iv='discharge availability proxy, not onset',eicu='diagnosisoffset'))
    byfile = {name:g.to_dict('records') for name,g in index.groupby('file',sort=True)}
    added = {name:g.to_dict('records') for name,g in data.groupby('sequence_id',sort=False)}
    del data
    results = []
    with ProcessPoolExecutor(max_workers=args.workers,initializer=initialize_worker,
            initargs=(source,output,byfile,added,event_ids)) as pool:
        for i,result in enumerate(pool.map(merge_shard,sorted(byfile)),1):
            results.append(result)
            if i%500==0 or i==len(byfile):print('MERGED',i,'/',len(byfile),flush=True)
    flat = [r for result in results for r in result['records']]
    revised = pd.DataFrame(flat)
    revised.to_csv(os.path.join(output, 'layer2/sequence_index.csv'),index=False)
    fingerprint = file_signature(os.path.join(output, 'layer2/token_dictionary.csv'))
    counts = {f'events:{sp}':int(revised.loc[revised.split.eq(sp),'row_count'].sum()) for sp in ['train','val','test']}
    write_json(os.path.join(output, 'layer2/complete.json'),dict(fingerprint=fingerprint,sequences=len(revised),audit=counts))
    write_json(os.path.join(output, 'layer2/vocab_complete.json'),dict(fingerprint=fingerprint,vocabulary_size=len(dictionary),
        train_events=counts['events:train'],dictionary_signature=file_signature(os.path.join(output, 'layer2/token_dictionary.csv')),
        bins_signature=file_signature(os.path.join(output, 'layer2/numeric_bins.json'))))
    target = os.path.join(output, os.path.basename(old))
    os.makedirs(target, exist_ok=True)
    # Preserve age-anchor decimal strings verbatim: a float read/write cycle
    # can shift the old ages by an ULP and invalidate exact numeric histories.
    old_segments = pd.read_csv(os.path.join(old, 'segments.csv'),dtype=str,keep_default_na=False)
    segment_data = revised.set_index('sequence_id')
    old_segments['row_start'] = segment_data.loc[old_segments.source_sequence_id,'row_start'].to_numpy()
    old_segments['row_count'] = segment_data.loc[old_segments.source_sequence_id,'row_count'].to_numpy()
    old_segments.to_csv(os.path.join(target, 'segments.csv'),index=False)
    patient_index = pd.read_csv(os.path.join(old, 'sequence_index.csv'),dtype=str,keep_default_na=False)
    sizes = old_segments.groupby('sequence_id').row_count.sum()
    patient_index['row_count'] = sizes.loc[patient_index.sequence_id].to_numpy()
    patient_index.to_csv(os.path.join(target, 'sequence_index.csv'),index=False)
    adapter['shard_signatures'] = {r['file']:r['signature'] for r in results}
    adapter['dictionary_signature'] = file_signature(os.path.join(output, 'layer2/token_dictionary.csv'))
    adapter['layer2_dir'] = str(os.path.join(output, 'layer2'))
    torch.save(adapter,os.path.join(target, 'adapter.pt'))
    write_json(os.path.join(target, 'complete.json'),dict(format='ehr_state.sharded_ntp.v1',time_unit='days',
        sequence_granularity='mixed',sequence_granularity_by_dataset={'mimic_iv':'patient','eicu':'hospital_admission'},
        signature={f:file_signature(os.path.join(target, f)) for f in ['adapter.pt','sequence_index.csv','segments.csv']}))
    write_json(os.path.join(output, 'build_complete.json'),dict(source=str(source),vocab_size=len(dictionary),new_tokens=len(extra),
        added_diagnoses=sum(r['added'] for r in results),unknown_diagnoses=sum(r['unknown'] for r in results),
        preserved_events=int(index.row_count.astype('int64').sum()),audit=dict(audit),events_by_split=counts))
    print('DIAGNOSES_COMPLETE',flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ['source-cache','output-cache','mimic-raw','eicu-raw']:
        p.add_argument('--'+name, required=True)
    p.add_argument('--workers',type=int,default=16)
    prepare(p.parse_args())


if __name__ == '__main__':
    main()
