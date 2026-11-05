"""Task metadata for PDS."""

from __future__ import annotations

from copy import deepcopy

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
    },
    "severe_outcome": {
        "metric": "auroc",
        "task_type": "binary_classification",
        "instruction": (
            "Given the patient's oncology clinical trial timeline, predict whether the "
            "patient will experience a severe outcome."
        ),
        "candidate_prompts": {
            "no": "The patient will not experience a severe outcome.",
            "yes": "The patient will experience a severe outcome.",
        },
    },
    "adverse_event_next_visit": {
        "metric": "auroc",
        "task_type": "binary_classification",
        "instruction": (
            "Given the patient's oncology clinical trial timeline up to the current visit, "
            "predict whether an adverse event will occur by the next visit."
        ),
        "candidate_prompts": {
            "no": "An adverse event will not occur by the next visit.",
            "yes": "An adverse event will occur by the next visit.",
        },
    },
}


def get_task_info():
    return deepcopy(TASK_INFO)


__all__ = ["SAE_PROTOCOL", "SAE_TASK", "TASK_INFO", "get_task_info"]
