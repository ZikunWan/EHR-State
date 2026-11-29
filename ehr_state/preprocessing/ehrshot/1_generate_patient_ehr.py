import argparse
import json
import os

import pandas as pd
from tqdm import tqdm

from ehr_state.config import DATA_CONFIGS, load_paths


def read_json(path):
    with open(path) as f:
        return json.load(f)


def load_code_descriptions(path):
    """Extend the base descriptions with the supplied ICD-O-3 dictionary."""
    mapping = read_json(path)
    auxiliary = os.path.join(os.path.dirname(path), "ICD03_code.json")
    if os.path.isfile(auxiliary):
        for code, description in read_json(auxiliary).items():
            mapping.setdefault(f"ICDO3/{code}", description)
    return mapping


def code_description(code, mapping):
    if str(code).startswith("CARE_SITE/"):
        return str(code)
    return mapping.get(code)


def generate_patient_ehr(raw_path: str, code_mapping: str, output_dir: str) -> None:
    if os.path.exists(output_dir):
        raise FileExistsError(output_dir)
    descriptions = load_code_descriptions(code_mapping)
    df = pd.read_csv(raw_path, low_memory=False)

    columns = ["omop_table", "code", "description", "start", "end", "value", "unit"]
    drop_columns = ["Unnamed: 0", "patient_id", "visit_id"]

    os.makedirs(output_dir)
    for patient_id, patient_df in tqdm(df.groupby("patient_id"), desc="patients"):
        patient_df = patient_df.drop(columns=drop_columns).copy()
        patient_df["description"] = patient_df["code"].apply(
            lambda code: code_description(code, descriptions) if pd.notna(code) else None
        )
        patient_df = patient_df[columns].sort_values("start")
        patient_df.to_csv(os.path.join(output_dir, f"{patient_id}.csv"), index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate EHRSHOT patient timelines")
    parser.add_argument("--config", default=DATA_CONFIGS["ehrshot"])
    parser.add_argument("--output-dir")
    args = parser.parse_args()
    paths = load_paths(args.config, "ehrshot")
    generate_patient_ehr(paths["raw"], paths["code_mapping"], args.output_dir or paths["timeline"])


if __name__ == "__main__":
    main()
