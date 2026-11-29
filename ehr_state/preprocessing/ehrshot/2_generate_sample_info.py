import argparse
import os

import pandas as pd
from tqdm import tqdm

from ehr_state.config import DATA_CONFIGS, load_paths
from ehr_state.datasets.ehrshot.task_info import get_task_info


def find_period_range(patient_df, prediction_time):
    patient_df = patient_df.copy()
    patient_df["start"] = pd.to_datetime(patient_df["start"])
    prediction_time = pd.to_datetime(prediction_time)

    non_person_df = patient_df[patient_df["omop_table"] != "person"]
    valid_records = non_person_df[non_person_df["start"] <= prediction_time]
    return non_person_df.index[0], valid_records.index[-1]


def load_task_labels(benchmark_dir, task_name):
    labeled_df = pd.read_csv(os.path.join(benchmark_dir, task_name, "labeled_patients.csv"))
    labeled_df = labeled_df.drop_duplicates(subset=["patient_id", "prediction_time", "value"])
    conflict_mask = labeled_df.duplicated(subset=["patient_id", "prediction_time"], keep=False)
    labeled_df = labeled_df[~conflict_mask].copy()
    labeled_df["task_name"] = task_name
    return labeled_df


def task_samples(task_df, split_dict, patient_dir):
    samples = []
    for patient_id, patient_task_df in tqdm(
        task_df.groupby("patient_id"), desc=task_df["task_name"].iloc[0]
    ):
        patient_df = pd.read_csv(os.path.join(patient_dir, f"{patient_id}.csv"))
        for _, row in patient_task_df.iterrows():
            period_begin, period_end = find_period_range(patient_df, row["prediction_time"])
            samples.append(
                {
                    "patient_id": patient_id,
                    "task_name": row["task_name"],
                    "prediction_time": row["prediction_time"],
                    "label": row["value"],
                    "period_begin": period_begin,
                    "period_end": period_end,
                    "split": split_dict[patient_id],
                }
            )
    return samples


def generate_sample_info(
    splits_dir: str, labels_dir: str, patient_dir: str, output_dir: str
) -> None:
    if os.path.exists(output_dir):
        raise FileExistsError(output_dir)
    task_names = tuple(get_task_info())
    splits = ("train", "val", "test")
    split_dict = {
        patient_id: split
        for split in splits
        for patient_id in pd.read_csv(os.path.join(splits_dir, f"{split}.csv"))["patient_id"]
    }
    samples = pd.DataFrame(
        sample
        for task_name in task_names
        for sample in task_samples(load_task_labels(labels_dir, task_name), split_dict, patient_dir)
    )

    os.makedirs(output_dir)
    for split in splits:
        split_dir = os.path.join(output_dir, split)
        os.mkdir(split_dir)
        for task_name in task_names:
            rows = samples[(samples["split"] == split) & (samples["task_name"] == task_name)]
            rows.to_csv(os.path.join(split_dir, f"{task_name}.csv"), index=False)
            print(f"{split}/{task_name}: wrote {len(rows)} samples")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate CSVs for the 14 original EHRSHOT tasks")
    parser.add_argument("--config", default=DATA_CONFIGS["ehrshot"])
    parser.add_argument("--benchmark-dir")
    parser.add_argument("--output-dir")
    args = parser.parse_args()
    paths = load_paths(args.config, "ehrshot")
    generate_sample_info(
        paths["splits"],
        args.benchmark_dir or paths["labels"],
        paths["timeline"],
        args.output_dir or paths["tasks"],
    )


if __name__ == "__main__":
    main()
