import argparse
import json
import os

import pandas as pd
from tqdm import tqdm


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


def load_dictionaries(clmbr_dir):
    token_2_code = read_json(os.path.join(clmbr_dir, "token_2_code.json"))
    token_2_description = read_json(os.path.join(clmbr_dir, "token_2_description.json"))

    main = {}
    for token, code in token_2_code.items():
        description = token_2_description[token]
        if description and description != code and description != "None":
            main[code] = description

    dictionaries = {
        "main": main,
        "cpt4": read_json(os.path.join(clmbr_dir, "cpt4_code.json")),
        "icd10pcs": read_json(os.path.join(clmbr_dir, "icd10pcs.json")),
        "icdo3": read_json(os.path.join(clmbr_dir, "ICD03_code.json")),
    }
    for namespace, name in (("CPT4", "cpt4"), ("ICD10PCS", "icd10pcs"), ("ICDO3", "icdo3")):
        for code, description in dictionaries[name].items():
            main.setdefault(f"{namespace}/{code}", description)
    return dictionaries


def get_description(code, dictionaries):
    if pd.isna(code):
        return ""

    code = str(code)
    if code.startswith("CARE_SITE/"):
        return code
    if code in dictionaries["main"]:
        return dictionaries["main"][code]
    if code.startswith("CPT4/"):
        return dictionaries["cpt4"].get(code.split("/", 1)[1], "")
    if code.startswith("ICD10PCS/"):
        return dictionaries["icd10pcs"].get(code.split("/", 1)[1], "")
    if code.startswith("ICDO3/"):
        return dictionaries["icdo3"].get(code.split("/", 1)[1], "")
    return ""


def generate_patient_ehr(args):
    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(args.output_utils_dir, exist_ok=True)

    dictionaries = load_dictionaries(args.clmbr_dir)
    df = pd.read_csv(args.ehrshot_csv, low_memory=False)
    for code in df["code"].dropna().astype(str).unique():
        if code.startswith("CARE_SITE/"):
            dictionaries["main"][code] = code
    with open(os.path.join(args.output_utils_dir, "code_2_description.json"), "w") as f:
        json.dump(dictionaries["main"], f)

    columns = ["omop_table", "code", "description", "start", "end", "value", "unit"]
    drop_columns = ["Unnamed: 0", "patient_id", "visit_id"]

    for patient_id, patient_df in tqdm(df.groupby("patient_id"), desc="patients"):
        patient_df = patient_df.drop(columns=drop_columns).copy()
        patient_df["description"] = patient_df["code"].apply(
            lambda code: get_description(code, dictionaries)
        )
        patient_df = patient_df[columns].sort_values("start")
        patient_df.to_csv(os.path.join(args.output_dir, f"{patient_id}.csv"), index=False)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ehrshot_csv", required=True)
    parser.add_argument("--clmbr_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--output_utils_dir", required=True)
    return parser.parse_args()


if __name__ == "__main__":
    generate_patient_ehr(parse_args())
