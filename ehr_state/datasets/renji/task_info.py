"""Stable task order for the 19 Renji per-test-date predictions."""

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
    "ALT": ("ALT", "alanine aminotransferase"),
    "AST": ("AST", "aspartate aminotransferase"),
    "GGT": ("γ-GT", "gamma-glutamyl transferase"),
    "TB": ("TB", "total bilirubin"),
    "DB": ("DB", "direct bilirubin"),
    "Bile_Acid": ("胆汁酸", "bile acid"),
}

TASK_PROTOCOL = "record_year1_strict_before_target_date"


def task_specs() -> list[dict]:
    """Return binary task specifications in cache task ID order."""
    return [
        {
            "name": key,
            "type": "classification",
            "binary": True,
            "prototype_keys": [f"renji:record_year1:{key}:{label}" for label in (0, 1)],
            "label_texts": [
                f"The next {description} measurement is within the reference range.",
                f"The next {description} measurement is outside the reference range.",
            ],
            "label_values": [0, 1],
            "prediction_unit": "patient-test-date",
        }
        for key, (_, description) in RECORD_TARGETS.items()
    ]
