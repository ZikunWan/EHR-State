"""Task metadata for MIMIC-IV."""

from __future__ import annotations

from copy import deepcopy

TASK_INFO = {
    "ED_Hospitalization": {
        "target_key": None,
        "event": "edstays",
        "metric": "auroc",
        "bid_event": [],
        "task_type": "binary_classification",
        "instruction": "Given the sequence of events that have occurred in a hospital, please predict whether the patient will be hospitalized after the emergency room visit.",
        "candidate_prompts": {
            "no": "The patient will not be hospitalized after the emergency room visit.",
            "yes": "The patient will be hospitalized after the emergency room visit.",
        },
    },
    "ED_Inpatient_Mortality": {
        "target_key": None,
        "event": "edstays",
        "metric": "auroc",
        "bid_event": [],
        "task_type": "binary_classification",
        "instruction": "Given the sequence of events that have occurred in a hospital, please predict whether the patient will die during hospitalization.",
        "candidate_prompts": {
            "no": "The patient will not die during hospitalization.",
            "yes": "The patient will die during hospitalization.",
        },
    },
    "ED_ICU_Tranfer_12hour": {
        "target_key": None,
        "event": "edstays",
        "metric": "auroc",
        "bid_event": [],
        "task_type": "binary_classification",
        "instruction": "Given the sequence of events that have occurred in a hospital, please predict whether the patient will be transferred to the ICU within 12 hours after the emergency room.",
        "candidate_prompts": {
            "no": "The patient will not be transferred to the ICU within 12 hours after the emergency room visit.",
            "yes": "The patient will be transferred to the ICU within 12 hours after the emergency room visit.",
        },
    },
    "ED_Reattendance_3day": {
        "target_key": None,
        "event": "edstays",
        "metric": "auroc",
        "bid_event": [],
        "task_type": "binary_classification",
        "instruction": "Given the sequence of events that have occurred in a hospital, please predict whether the patient will return to the emergency department within 72 hours after the emergency visit.",
        "candidate_prompts": {
            "no": "The patient will not return to the emergency department within 72 hours after the emergency visit.",
            "yes": "The patient will return to the emergency department within 72 hours after the emergency visit.",
        },
    },
    "ED_Critical_Outcomes": {
        "target_key": None,
        "event": "edstays",
        "metric": "auroc",
        "bid_event": [],
        "task_type": "binary_classification",
        "instruction": "Given the sequence of events that have occurred in a hospital, please predict whether the patient will die during hospitalization or will be transferred to the ICU within 12 hours after the emergency room.",
        "candidate_prompts": {
            "no": "The patient will not die during hospitalization and will not be transferred to the ICU within 12 hours after the emergency room visit.",
            "yes": "The patient will die during hospitalization or be transferred to the ICU within 12 hours after the emergency room visit.",
        },
    },
    "Readmission_30day": {
        "target_key": None,
        "event": "admissions",
        "metric": "auroc",
        "bid_event": [],
        "task_type": "binary_classification",
        "instruction": "Given the sequence of events that have occurred in a hospital, please predict whether the patient will be readmitted to the hospital within 30 days",
        "candidate_prompts": {
            "no": "The patient will not be readmitted to the hospital within 30 days.",
            "yes": "The patient will be readmitted to the hospital within 30 days.",
        },
    },
    "Readmission_60day": {
        "target_key": None,
        "event": "admissions",
        "metric": "auroc",
        "bid_event": [],
        "task_type": "binary_classification",
        "instruction": "Given the sequence of events that have occurred in a hospital, please predict whether the patient will be readmitted to the hospital within 60 days",
        "candidate_prompts": {
            "no": "The patient will not be readmitted to the hospital within 60 days.",
            "yes": "The patient will be readmitted to the hospital within 60 days.",
        },
    },
    "Inpatient_Mortality": {
        "target_key": None,
        "event": "admissions",
        "metric": "auroc",
        "bid_event": [],
        "task_type": "binary_classification",
        "instruction": "Given the sequence of events that have occurred in a hospital, please predict whether the patient will die during hospitalization.",
        "candidate_prompts": {
            "no": "The patient will not die during hospitalization.",
            "yes": "The patient will die during hospitalization.",
        },
    },
    "LengthOfStay_3day": {
        "target_key": None,
        "event": "admissions",
        "metric": "auroc",
        "bid_event": [],
        "task_type": "binary_classification",
        "instruction": "Given the sequence of events that have occurred in a hospital, please predict whether the patient's hospital stay will exceed 3 days.",
        "candidate_prompts": {
            "no": "The patient's hospital stay will not exceed 3 days.",
            "yes": "The patient's hospital stay will exceed 3 days.",
        },
    },
    "LengthOfStay_7day": {
        "target_key": None,
        "event": "admissions",
        "metric": "auroc",
        "bid_event": [],
        "task_type": "binary_classification",
        "instruction": "Given the sequence of events that have occurred in a hospital, please predict whether the patient's hospital stay will exceed 7 days",
        "candidate_prompts": {
            "no": "The patient's hospital stay will not exceed 7 days.",
            "yes": "The patient's hospital stay will exceed 7 days.",
        },
    },
    "ICU_Mortality_1day": {
        "target_key": None,
        "event": "icustays",
        "metric": "auroc",
        "bid_event": [],
        "task_type": "binary_classification",
        "instruction": "Given the sequence of events that have occurred in a hospital, please predict whether the patient will die within 1 day.",
        "candidate_prompts": {
            "no": "The patient will not die within 1 day.",
            "yes": "The patient will die within 1 day.",
        },
    },
    "ICU_Mortality_2day": {
        "target_key": None,
        "event": "icustays",
        "metric": "auroc",
        "bid_event": [],
        "task_type": "binary_classification",
        "instruction": "Given the sequence of events that have occurred in a hospital, please predict whether the patient will die within 2 day.",
        "candidate_prompts": {
            "no": "The patient will not die within 2 days.",
            "yes": "The patient will die within 2 days.",
        },
    },
    "ICU_Mortality_3day": {
        "target_key": None,
        "event": "icustays",
        "metric": "auroc",
        "bid_event": [],
        "task_type": "binary_classification",
        "instruction": "Given the sequence of events that have occurred in a hospital, please predict whether the patient will die within 3 day.",
        "candidate_prompts": {
            "no": "The patient will not die within 3 days.",
            "yes": "The patient will die within 3 days.",
        },
    },
    "ICU_Mortality_7day": {
        "target_key": None,
        "event": "icustays",
        "metric": "auroc",
        "bid_event": [],
        "task_type": "binary_classification",
        "instruction": "Given the sequence of events that have occurred in a hospital, please predict whether the patient will die within 7 day.",
        "candidate_prompts": {
            "no": "The patient will not die within 7 days.",
            "yes": "The patient will die within 7 days.",
        },
    },
    "ICU_Mortality_14day": {
        "target_key": None,
        "event": "icustays",
        "metric": "auroc",
        "bid_event": [],
        "task_type": "binary_classification",
        "instruction": "Given the sequence of events that have occurred in a hospital, please predict whether the patient will die within 14 day.",
        "candidate_prompts": {
            "no": "The patient will not die within 14 days.",
            "yes": "The patient will die within 14 days.",
        },
    },
    "ICU_Stay_7day": {
        "target_key": None,
        "event": "icustays",
        "metric": "auroc",
        "bid_event": [],
        "task_type": "binary_classification",
        "instruction": "Given the sequence of events that have occurred in a hospital, please predict whether the patient will stay in the ICU for more than 7 days.",
        "candidate_prompts": {
            "no": "The patient will not stay in the ICU for more than 7 days.",
            "yes": "The patient will stay in the ICU for more than 7 days.",
        },
    },
    "ICU_Stay_14day": {
        "target_key": None,
        "event": "icustays",
        "metric": "auroc",
        "bid_event": [],
        "task_type": "binary_classification",
        "instruction": "Given the sequence of events that have occurred in a hospital, please predict whether the patient will stay in the ICU for more than 14 days.",
        "candidate_prompts": {
            "no": "The patient will not stay in the ICU for more than 14 days.",
            "yes": "The patient will stay in the ICU for more than 14 days.",
        },
    },
    "ICU_Readmission": {
        "target_key": None,
        "event": "icustays",
        "metric": "auroc",
        "bid_event": [],
        "task_type": "binary_classification",
        "instruction": "Given the sequence of events that have occurred in a hospital, please predict whether the patient will be admitted to the ICU again during this hospitalization",
        "candidate_prompts": {
            "no": "The patient will not be admitted to the ICU again during this hospitalization.",
            "yes": "The patient will be admitted to the ICU again during this hospitalization.",
        },
    },
    "Time_to_Inpatient_Mortality_after_ED": {
        "target_key": None,
        "event": "edstays",
        "metric": "survival",
        "bid_event": [],
        "task_type": "time_to_event",
        "instruction": "Given the sequence of events available after the emergency department visit, estimate the time to inpatient mortality.",
    },
    "Time_to_ICU_Transfer_after_ED": {
        "target_key": None,
        "event": "edstays",
        "metric": "survival",
        "bid_event": [],
        "task_type": "time_to_event",
        "instruction": "Given the sequence of events available after the emergency department visit, estimate the time to ICU transfer.",
    },
    "Time_to_ED_Reattendance": {
        "target_key": None,
        "event": "edstays",
        "metric": "survival",
        "bid_event": [],
        "task_type": "time_to_event",
        "instruction": "Given the sequence of events available after the emergency department visit, estimate the time to the next emergency department visit.",
    },
    "Time_to_Hospital_Readmission": {
        "target_key": None,
        "event": "admissions",
        "metric": "survival",
        "bid_event": [],
        "task_type": "time_to_event",
        "instruction": "Given the sequence of events available at hospital discharge, estimate the time to hospital readmission.",
    },
    "Time_to_Inpatient_Mortality": {
        "target_key": None,
        "event": "admissions",
        "metric": "survival",
        "bid_event": [],
        "task_type": "time_to_event",
        "instruction": "Given the sequence of hospital events, estimate the time to inpatient mortality.",
    },
    "Time_to_Hospital_Discharge": {
        "target_key": None,
        "event": "admissions",
        "metric": "survival",
        "bid_event": [],
        "task_type": "time_to_event",
        "instruction": "Given the sequence of hospital events, estimate the time to hospital discharge.",
    },
    "Time_to_ICU_Mortality": {
        "target_key": None,
        "event": "icustays",
        "metric": "survival",
        "bid_event": [],
        "task_type": "time_to_event",
        "instruction": "Given the sequence of ICU events, estimate the time to ICU or in-hospital mortality.",
    },
    "Time_to_ICU_Discharge": {
        "target_key": None,
        "event": "icustays",
        "metric": "survival",
        "bid_event": [],
        "task_type": "time_to_event",
        "instruction": "Given the sequence of ICU events, estimate the time to ICU discharge.",
    },
    "Time_to_ICU_Readmission": {
        "target_key": None,
        "event": "icustays",
        "metric": "survival",
        "bid_event": [],
        "task_type": "time_to_event",
        "instruction": "Given the sequence of ICU events, estimate the time to ICU readmission.",
    },
}


def get_task_info():
    return deepcopy(TASK_INFO)


__all__ = ["TASK_INFO", "get_task_info"]
