import argparse
import datetime
import json
import os

import numpy
import pandas as pd
import tqdm

from ehr_state.config import DATA_CONFIGS, load_paths

TIMELINE_FILES = {
    "hosp": {
        "patients",
        "admissions",
        "transfers",
        "labevents",
        "microbiologyevents",
        "omr",
        "emar",
        "procedures_icd",
        "diagnoses_icd",
    },
    "ed": {"edstays", "diagnosis", "medrecon", "pyxis", "triage", "vitalsign"},
    "icu": {
        "icustays",
        "chartevents",
        "inputevents",
        "outputevents",
        "procedureevents",
    },
}


class MyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, datetime.datetime):
            return obj.strftime("%Y-%m-%d %H:%M:%S")
        if isinstance(obj, bytes):
            return str(obj, encoding="utf-8")
        if isinstance(obj, int):
            return str(obj)
        if isinstance(obj, float):
            return str(obj)
        elif isinstance(obj, numpy.int64):
            return str(obj)
        else:
            return super().default(obj)


def save_item_whole(source, item, root_dir):
    if not os.path.exists(root_dir):
        os.makedirs(root_dir, exist_ok=True)

    print(f"Saving {source} data to jsonl...")
    for subject_id in tqdm.tqdm(list(item.keys())):
        patient_dir = os.path.join(root_dir, str(subject_id))

        os.makedirs(patient_dir, exist_ok=True)

        file_path = os.path.join(patient_dir, source + ".jsonl")
        with open(file_path, "w") as f:
            for ii in item[subject_id]:
                ii = json.dumps(ii, cls=MyEncoder)
                ii = ii.replace("\u00a0", " ")
                f.write(ii)
                f.write("\n")


def work(csv_path, source, file_name, current_subject_dict):
    chunksize = 1000000
    chunks = pd.read_csv(csv_path, chunksize=chunksize)

    for items in tqdm.tqdm(chunks, desc=f"Reading {file_name}"):
        if "subject_id" in items.columns:
            records = items.to_dict("records")

            for sample in records:
                sample["file_name"] = file_name
                subject_id = sample["subject_id"]

                subject_id = str(subject_id)

                if subject_id in current_subject_dict:
                    current_subject_dict[subject_id].append(sample)
                else:
                    current_subject_dict[subject_id] = [sample]
        else:
            print(f"Skipping {file_name}: No subject_id column found.")
            break


def select_source_files(file_names, required):
    """Select one CSV per required raw event, preferring compressed input."""
    selected = {}
    for csv_file in sorted(file_names):
        if not (csv_file.endswith(".csv") or csv_file.endswith(".csv.gz")):
            continue
        event_name = csv_file.split(".")[0]
        if event_name not in required:
            continue
        current = selected.get(event_name)
        if current is None or (csv_file.endswith(".csv.gz") and not current.endswith(".csv.gz")):
            selected[event_name] = csv_file
    missing = required - selected.keys()
    if missing:
        raise FileNotFoundError(f"Missing required raw event files: {sorted(missing)}")
    return selected


def parse_args():
    parser = argparse.ArgumentParser(description="Merge raw MIMIC-IV events by patient.")
    parser.add_argument("--raw-root")
    parser.add_argument("--output-root")
    parser.add_argument("--config", default=DATA_CONFIGS["mimic_iv"])
    args = parser.parse_args()
    if args.raw_root is None or args.output_root is None:
        paths = load_paths(args.config, "mimic_iv")
        args.raw_root = args.raw_root or paths["raw"]
        args.output_root = args.output_root or paths["work"]
    return args


def main():
    args = parse_args()
    root_path = args.raw_root
    tabular_root = args.output_root
    output_path = os.path.join(tabular_root, "patients")
    os.makedirs(output_path, exist_ok=True)

    directory_map = {
        "hosp": os.path.join(root_path, "hosp"),
        "icu": os.path.join(root_path, "icu"),
        "ed": os.path.join(root_path, "ed"),
    }

    for source in TIMELINE_FILES:
        print(f"========== Processing Source: {source} ==========")

        subject_dict = {}

        source_dir = directory_map[source]

        if not os.path.exists(source_dir):
            raise FileNotFoundError(f"Required MIMIC-IV source directory not found: {source_dir}")

        selected_files = select_source_files(os.listdir(source_dir), TIMELINE_FILES[source])
        for file_name_clean, csv_file in sorted(selected_files.items()):
            full_csv_path = os.path.join(source_dir, csv_file)

            print(f"Processing File: {file_name_clean} (Original: {csv_file})")

            work(
                csv_path=full_csv_path,
                source=source,
                file_name=file_name_clean,
                current_subject_dict=subject_dict,
            )
        save_item_whole(source=source, item=subject_dict, root_dir=output_path)

        del subject_dict


if __name__ == "__main__":
    main()
