"""Task metadata for eICU."""

from __future__ import annotations

from copy import deepcopy

TASK_INFO = {
    "mortality": {
        "metric": "auroc",
        "task_type": "binary_classification",
        "instruction": "Given the sequence of ICU events observed in the first 12 hours of the ICU stay, predict whether the patient will die during or shortly after ICU stay in the next 48 hours.",
        "candidate_prompts": {
            "no": "The patient will not die during or shortly after the ICU stay in the next 48 hours.",
            "yes": "The patient will die during or shortly after the ICU stay in the next 48 hours.",
        },
    },
    "long_term_mortality": {
        "metric": "auroc",
        "task_type": "binary_classification",
        "instruction": "Given the sequence of ICU events observed in the first 12 hours of the ICU stay, predict whether the patient will die within the next 14 days.",
        "candidate_prompts": {
            "no": "The patient will not die within the next 14 days.",
            "yes": "The patient will die within the next 14 days.",
        },
    },
    "readmission": {
        "metric": "auroc",
        "task_type": "binary_classification",
        "instruction": "Given the sequence of ICU events, predict whether the patient will be readmitted to ICU after discharge from the current stay.",
        "candidate_prompts": {
            "no": "The patient will not be readmitted to the ICU after discharge from the current stay.",
            "yes": "The patient will be readmitted to the ICU after discharge from the current stay.",
        },
    },
    "los_3day": {
        "metric": "auroc",
        "task_type": "binary_classification",
        "instruction": "Given the sequence of ICU events, predict whether the patient's total ICU length of stay will exceed 3 days.",
        "candidate_prompts": {
            "no": "The patient's total ICU length of stay will not exceed 3 days.",
            "yes": "The patient's total ICU length of stay will exceed 3 days.",
        },
    },
    "los_7day": {
        "metric": "auroc",
        "task_type": "binary_classification",
        "instruction": "Given the sequence of ICU events, predict whether the patient's total ICU length of stay will exceed 7 days.",
        "candidate_prompts": {
            "no": "The patient's total ICU length of stay will not exceed 7 days.",
            "yes": "The patient's total ICU length of stay will exceed 7 days.",
        },
    },
    "final_acuity": {
        "metric": "accuracy",
        "task_type": "multi_class_classification",
        "num_classes": 6,
        "candidate": [
            "Home",
            "Rehabilitation",
            "Skilled Nursing Facility",
            "Other",
            "IN_ICU_MORTALITY",
            "IN_HOSPITAL_MORTALITY",
        ],
        "instruction": "Given the sequence of ICU events, predict the patient's final acuity outcome (e.g., Home, Death, Skilled Nursing Facility, Rehabilitation, etc.).",
        "candidate_prompts": {
            "Home": "The patient's final acuity outcome will be discharge home.",
            "Rehabilitation": "The patient's final acuity outcome will be discharge to rehabilitation.",
            "Skilled Nursing Facility": "The patient's final acuity outcome will be discharge to a skilled nursing facility.",
            "Other": "The patient's final acuity outcome will be another disposition.",
            "IN_ICU_MORTALITY": "The patient's final acuity outcome will be mortality in the ICU.",
            "IN_HOSPITAL_MORTALITY": "The patient's final acuity outcome will be mortality in the hospital.",
        },
    },
    "imminent_discharge": {
        "metric": "accuracy",
        "task_type": "multi_class_classification",
        "num_classes": 6,
        "candidate": [
            "No discharge",
            "Death",
            "Home",
            "Rehabilitation",
            "Skilled Nursing Facility",
            "Other",
        ],
        "instruction": "Given the sequence of ICU events observed in the first 12 hours of the ICU stay, predict whether and where the patient will be discharged in the next 48 hours.",
        "candidate_prompts": {
            "No discharge": "The patient will not be discharged in the next 48 hours.",
            "Death": "The patient will die in the next 48 hours.",
            "Home": "The patient will be discharged home in the next 48 hours.",
            "Rehabilitation": "The patient will be discharged to rehabilitation in the next 48 hours.",
            "Skilled Nursing Facility": "The patient will be discharged to a skilled nursing facility in the next 48 hours.",
            "Other": "The patient will be discharged to another destination in the next 48 hours.",
        },
    },
}


def get_task_info():
    return deepcopy(TASK_INFO)


__all__ = ["TASK_INFO", "get_task_info"]
