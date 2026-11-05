"""Index the exact native MIMIC prefixes needed by sampled supervised inputs."""
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pyarrow as pa
import torch

from ehr_state.datasets.mimic_iv.dataset import IndexedTimelineWindows, ParquetSequenceStore
from ehr_state.utils import file_signature, write_text


def initialize_worker(source_dir, output, events):
    global WORKER_SOURCE, WORKER_ARRAYS, WORKER_OFFSETS
    torch.set_num_threads(1)
    pa.set_cpu_count(1)
    WORKER_SOURCE=ParquetSequenceStore(source_dir,split=None,cached_shards=2)
    WORKER_OFFSETS=np.load(os.path.join(os.fspath(output), 'offsets.npy'),mmap_mode='r')
    WORKER_ARRAYS={key:np.memmap(os.path.join(os.fspath(output), f'{key}.bin'),mode='r+',dtype=dtype,shape=(events,)) for key,dtype in IndexedTimelineWindows.DTYPES.items()}


def write_prefixes(jobs):
    for index,n in jobs:
        sequence=WORKER_SOURCE[index]
        if n>len(sequence['event_ids']) or np.any(np.asarray(sequence['times'][:n])<0):
            raise ValueError('Invalid native history prefix')
        left=int(WORKER_OFFSETS[index])
        for key,array in WORKER_ARRAYS.items():array[left:left+n]=np.asarray(sequence[key])[:n]
    return len(jobs)


def prepare(root, cache, output, workers=8):
    os.makedirs(output, exist_ok=True)
    if os.path.exists(os.path.join(output, "complete.json")):
        print("Native prefix index already exists", flush=True)
        return
    source_dir = os.path.join(root, "input/cache/ehr_bench/patient/adapter_age_days")
    source = ParquetSequenceStore(source_dir, split=None, cached_shards=2)
    inputs = np.load(os.path.join(cache, "inputs.npz"))
    mask = inputs["sequence_source"] == 1
    lengths = np.zeros(len(source), dtype=np.int64)
    np.maximum.at(lengths, inputs["sequence_index"][mask], inputs["cutoff"][mask])
    offsets = np.r_[0, lengths.cumsum()]
    np.save(os.path.join(output, "offsets.npy"), offsets)
    arrays = {key: np.memmap(os.path.join(output, f"{key}.bin"), mode="w+", dtype=dtype,
                            shape=(int(offsets[-1]),)) for key, dtype in IndexedTimelineWindows.DTYPES.items()}
    order = source.index.loc[lengths > 0].sort_values(["file", "row_start"]).index
    jobs=[[(int(i),int(lengths[i])) for i in order[start:start+64]] for start in range(0,len(order),64)]
    done=0
    with ProcessPoolExecutor(max_workers=workers,initializer=initialize_worker,initargs=(source_dir,output,int(offsets[-1]))) as pool:
        for count in pool.map(write_prefixes,jobs,chunksize=1):
            done+=count
            if done%1024==0 or done==len(order):print(json.dumps(dict(patients=done,total=len(order))),flush=True)
    for array in arrays.values():
        array.flush()
    files = [os.path.join(output, "offsets.npy"), *[os.path.join(output, f"{key}.bin") for key in arrays]]
    marker = dict(source_cache_identity=source.cache_identity, patients=len(source), events=int(offsets[-1]),
        signatures={os.path.basename(p): [os.stat(p).st_size, os.stat(p).st_mtime_ns] for p in files},
        signature={os.path.basename(p): file_signature(p) for p in files}, sampled_cache_signature=file_signature(os.path.join(cache, "complete.json")))
    write_text(os.path.join(output, "complete.json"), json.dumps(marker, indent=2) + "\n")
    indexed = IndexedTimelineWindows(output, source_directory=source_dir, expected_identity=source.cache_identity)
    for index in np.random.default_rng(42).choice(order, min(16, len(order)), replace=False):
        old = source[int(index)]
        new = indexed[int(index)]
        for key in arrays:
            np.testing.assert_array_equal(new[key], np.asarray(old[key])[:len(new[key])])
    write_text(os.path.join(output, "verified.json"), json.dumps(dict(passed=True, checked_patients=min(16,len(order)))))
    print(json.dumps(dict(completed=True, events=int(offsets[-1]), patients=len(order))), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--cache", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    prepare(args.root, args.cache, args.output, args.workers)


if __name__ == "__main__":
    main()
