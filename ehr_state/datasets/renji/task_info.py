"""Targets for per-test-date Renji classification in the first postoperative year."""

from __future__ import annotations

# Stable task ID to (source column, description), in cache task order.
RECORD_TARGETS = {
    "ALB": ("ALB", "albumin"),
    "ALP": ("ALP", "alkaline phosphatase"),
    "CR": ("CR", "creatinine"),
    "Glucose": ("血糖", "glucose"),
    "HB": ("HB", "hemoglobin"),
    "INR": ("INR", "international normalized ratio"),
    "N_Percent": ("N(%)", "neutrophil percentage"),
    "PLT": ("PLT", "platelet count"),
    "PT": ("PT", "prothrombin time"),
    "TP": ("TP", "total protein"),
    "Uric_Acid": ("尿酸", "uric acid"),
    "WBC": ("WBC", "white blood cell count"),
    "Tacrolimus_Conc": ("他克莫司浓度", "tacrolimus concentration"),
}
