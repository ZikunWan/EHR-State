"""Formal PDS next-visit SAE tasks and their stable label descriptions."""

from copy import deepcopy

TRIALS = ("102", "103", "105", "118", "119", "121", "122", "127", "128")
SPLITS = {"train": "train", "validation": "val", "test": "test"}
SAE_TASK = "serious_adverse_event_next_visit"
SAE_PROTOCOL = "recorded_sae_onset_in_current_to_next_visit"

TASK_INFO = {
    SAE_TASK: {
        "metric": "auroc",
        "task_type": "binary_classification",
        "instruction": (
            "Given the patient's oncology clinical trial history through the current visit, "
            "predict whether at least one serious adverse event will begin after this visit "
            "and by the next visit."
        ),
        "candidate_prompts": {
            "no": "No serious adverse event will begin between the current visit and the next.",
            "yes": "At least one serious adverse event will begin between the current visit and the next.",
        },
    }
}


def get_task_info() -> dict:
    """Return the SAE task definition."""
    return deepcopy(TASK_INFO)
