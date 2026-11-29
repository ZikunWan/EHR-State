"""Convert Renji patient information and follow-ups into dated clinical events."""

import argparse
import logging
import os
import re

import pandas as pd
from tqdm import tqdm

from ehr_state.config import DATA_CONFIGS, load_paths
from ehr_state.datasets.renji.dataset import read_split_membership

logger = logging.getLogger(__name__)


class PatientTimeline:
    STATIC_FEATURES = {
        "recipient_gender": "Recipient Gender",
        "recipient_weight": "Recipient Weight (kg)",
        "donor_liver_weight": "Donor Liver Weight (g)",
        "GRWR cl": "GRWR",
        "operation_type_code": "Operation Type",
        "recipient_blood_type": "Recipient Blood Type",
        "recipient_cyp3a5_genotype": "Recipient CYP3A5 Genotype",
        "donor_gender": "Donor Gender",
        "donor_age": "Donor Age",
        "donor_blood_type": "Donor Blood Type",
        "donor_cyp3a5_genotype": "Donor CYP3A5 Genotype",
        "ABO_compatibility": "ABO Compatibility",
    }

    def _init_configs(self):
        self.EXCLUDED_COLS = {
            "免疫抑制剂浓度",
            "HBsAg",
            "HBsAb",
            "HBeAg",
            "HBeAb",
            "HBcAb",
            "细菌真菌感染",
            "排斥",
            "CMV感染",
            "EBV感染",
            "HBV感染",
        }
        self.MED_COLS_ZH = {
            "他克莫司缓释胶囊",
            "他克莫司(赛福开)",
            "他克莫司(普乐可复)",
            "环孢素",
            "新山地明",
            "吗替麦考酚酯",
            "骁悉",
            "赛可平",
            "米芙",
            "雷帕鸣",
            "醋酸泼尼松",
            "甲泼尼龙片",
            "美卓乐",
        }
        self.ZH_TO_EN = {
            "他克莫司缓释胶囊": "Tacrolimus_ER",
            "他克莫司(赛福开)": "Tacrolimus_Saifukai",
            "他克莫司(普乐可复)": "Tacrolimus_Prograf",
            "环孢素": "Cyclosporine",
            "新山地明": "Sandimmun",
            "吗替麦考酚酯": "MMF",
            "骁悉": "CellCept",
            "赛可平": "Saikeping",
            "米芙": "Mifu",
            "雷帕鸣": "Rapamune",
            "醋酸泼尼松": "Prednisone",
            "甲泼尼龙片": "Methylprednisolone",
            "美卓乐": "Medrol",
            "身高": "Height",
            "体重": "Weight",
            "WBC": "WBC",
            "N(%)": "N_Percent",
            "淋巴细胞绝对值": "Lymphocyte_Abs",
            "嗜酸性粒细胞百分比": "Eosinophil_Percent",
            "HB": "HB",
            "PLT": "PLT",
            "TP": "TP",
            "ALB": "ALB",
            "ALT": "ALT",
            "AST": "AST",
            "ALP": "ALP",
            "γ-GT": "GGT",
            "DB": "DB",
            "TB": "TB",
            "胆汁酸": "Bile_Acid",
            "CR": "CR",
            "血糖": "Glucose",
            "甘油三脂": "Triglyceride",
            "总胆固醇": "Cholesterol",
            "尿酸": "Uric_Acid",
            "PT": "PT",
            "INR": "INR",
            "雷帕浓度": "Rapa_Conc",
            "血氨": "Blood_Ammonia",
            "他克莫司浓度": "Tacrolimus_Conc",
            "环孢素谷浓度": "CsA_Trough",
            "环孢素峰浓度": "CsA_Peak",
            "CMV-DNA": "CMV_DNA",
            "EBV-DNA": "EBV_DNA",
            "HBV-DNA": "HBV_DNA",
            "HBsAg": "HBsAg",
            "HBsAb": "HBsAb",
            "HBeAg": "HBeAg",
            "HBeAb": "HBeAb",
            "HBcAb": "HBcAb",
        }
        self.MED_META = {
            "Tacrolimus_ER": {
                "str": "24 HR tacrolimus 0.5 MG Extended Release Oral Capsule",
                "unit": "mg",
            },
            "Tacrolimus_Saifukai": {"str": "tacrolimus 0.5 MG Oral Capsule", "unit": "mg"},
            "Tacrolimus_Prograf": {"str": "tacrolimus 0.5 MG Oral Capsule", "unit": "mg"},
            "Tacrolimus": {"str": "tacrolimus 0.5 MG Oral Capsule", "unit": "mg"},
            "Cyclosporine": {"str": "cycloSPORINE 25 MG Oral Capsule", "unit": "mg"},
            "Sandimmun": {"str": "cycloSPORINE 25 MG Oral Capsule", "unit": "mg"},
            "Rapamune": {"str": "sirolimus 1 MG Oral Tablet", "unit": "mg"},
            "Prednisone": {"str": "predniSONE 5 MG Oral Tablet", "unit": "mg"},
            "Methylprednisolone": {"str": "methylPREDNISolone 4 MG Oral Tablet", "unit": "mg"},
            "Medrol": {"str": "methylPREDNISolone 4 MG Oral Tablet", "unit": "mg"},
            "Mifu": {"str": "mycophenolic acid 180 MG Delayed Release Oral Tablet", "unit": "mg"},
            "MMF": {"str": "mycophenolate mofetil 250 MG Oral Capsule", "unit": "g"},
            "CellCept": {"str": "mycophenolate mofetil 250 MG Oral Capsule", "unit": "g"},
            "Saikeping": {"str": "mycophenolate mofetil 250 MG Oral Capsule", "unit": "g"},
        }
        self.ZH_VALUE_MAP = {
            "男": "Male",
            "女": "Female",
            "活体": "Living Donor",
            "劈离": "Split Liver",
            "全肝": "Whole Liver",
            "不相容": "Incompatible",
            "相容": "Compatible",
            "相同": "Identical",
        }
        self.LAB_META = {
            "WBC": {"unit": "10^9/L", "LONIC": "Leukocytes [#/volume] in Blood by Automated count"},
            "N_Percent": {
                "unit": "%",
                "LONIC": "Neutrophils/Leukocytes in Blood by Automated count",
            },
            "Lymphocyte_Abs": {
                "unit": "10^9/L",
                "LONIC": "Lymphocytes [#/volume] in Blood by Automated count",
            },
            "Eosinophil_Percent": {
                "unit": "%",
                "LONIC": "Eosinophils/Leukocytes in Blood by Automated count",
            },
            "HB": {
                "unit": "g/L",
                "LONIC": "Hemoglobin [Mass/volume] in Central venous blood by calculation",
            },
            "PLT": {"unit": "10^9/L", "LONIC": "Platelets [#/volume] in Blood by Automated count"},
            "TP": {"unit": "g/L", "LONIC": "Protein [Mass/volume] in Serum or Plasma"},
            "ALB": {
                "unit": "g/L",
                "LONIC": "Albumin in serum - albumin in pleural fluid [Mass concentration difference]",
            },
            "ALT": {
                "unit": "U/L",
                "LONIC": "Alanine aminotransferase [Enzymatic activity/volume] in Serum or Plasma",
            },
            "AST": {
                "unit": "U/L",
                "LONIC": "Aspartate aminotransferase [Enzymatic activity/volume] in Serum or Plasma",
            },
            "ALP": {
                "unit": "U/L",
                "LONIC": "Alkaline phosphatase [Enzymatic activity/volume] in Serum or Plasma",
            },
            "GGT": {
                "unit": "U/L",
                "LONIC": "Gamma glutamyl transferase [Enzymatic activity/volume] in Serum or Plasma",
            },
            "DB": {"unit": "μmol/L", "LONIC": "Bilirubin.direct [Moles/volume] in Serum or Plasma"},
            "TB": {"unit": "μmol/L", "LONIC": "Bilirubin.total [Moles/volume] in Serum or Plasma"},
            "Bile_Acid": {"unit": "μmol/L", "LONIC": "Bile acid [Moles/volume] in Serum or Plasma"},
            "CR": {"unit": "μmol/L", "LONIC": "Creatinine [Moles/volume] in Blood"},
            "Glucose": {
                "unit": "mmol/L",
                "LONIC": "Glucose [Moles/volume] in Capillary blood by Glucometer",
            },
            "Triglyceride": {
                "unit": "mmol/L",
                "LONIC": "Triglyceride [Moles/volume] in Serum or Plasma",
            },
            "Cholesterol": {
                "unit": "mmol/L",
                "LONIC": "Cholesterol [Moles/volume] in Serum or Plasma",
            },
            "Uric_Acid": {"unit": "μmol/L", "LONIC": "Urate [Mass/volume] in Serum or Plasma"},
            "PT": {"unit": "s", "LONIC": "Prothrombin time (PT) in Blood by Coagulation assay"},
            "INR": {"unit": "", "LONIC": "INR in Blood by Coagulation assay"},
            "Blood_Ammonia": {"unit": "μmol/L", "LONIC": "Ammonia [Moles/volume] in Plasma"},
            "Tacrolimus_Conc": {
                "unit": "ng/mL",
                "LONIC": "Tacrolimus [Mass/volume] in Serum or Plasma",
            },
            "CsA_Trough": {"unit": "ng/mL", "LONIC": "cycloSPORINE [Mass/volume] in Blood"},
            "CsA_Peak": {
                "unit": "ng/mL",
                "LONIC": "cycloSPORINE [Mass/volume] in Blood --2 hours post dose",
            },
            "Rapa_Conc": {"unit": "ng/mL", "LONIC": "Sirolimus [Mass/volume] in Blood"},
            "CMV_DNA": {
                "unit": "copies/mL",
                "LONIC": "Cytomegalovirus DNA [#/volume] (viral load) in Blood by NAA with probe detection",
            },
            "EBV_DNA": {
                "unit": "copies/mL",
                "LONIC": "Epstein Barr virus DNA [#/volume] (viral load) in Specimen by NAA with probe detection",
            },
            "HBV_DNA": {
                "unit": "IU/mL",
                "LONIC": "Hepatitis B virus DNA [Units/volume] (viral load) in Serum or Plasma by NAA with probe detection",
            },
            "HBsAg": {
                "unit": "COI",
                "LONIC": "Hepatitis B virus surface Ag [Presence] in Serum or Plasma by Immunoassay",
            },
            "HBsAb": {
                "unit": "mIU/mL",
                "LONIC": "Hepatitis B virus surface Ab [Units/volume] in Serum or Plasma by Immunoassay",
            },
            "HBeAg": {
                "unit": "COI",
                "LONIC": "Hepatitis B virus e Ag [Presence] in Serum or Plasma by Immunoassay",
            },
            "HBeAb": {
                "unit": "COI",
                "LONIC": "Hepatitis B virus e Ab [Presence] in Serum or Plasma by Immunoassay",
            },
            "HBcAb": {
                "unit": "COI",
                "LONIC": "Hepatitis B virus core Ab [Presence] in Serum or Plasma by Immunoassay",
            },
        }
        self.med_cols_en = {self.ZH_TO_EN[name] for name in self.MED_COLS_ZH}

    def _get_static_features(self, fname_key):
        """Get static patient features as a dict with readable names."""
        row = self.patient_info_map[fname_key]
        features = {}
        for col_name, readable_name in self.STATIC_FEATURES.items():
            val = row.get(col_name)
            if pd.notna(val):
                features[readable_name] = val
        return features

    def _build_static_table(self, features, surgery_date=None):
        """Convert static features to DataFrame table."""
        if not features:
            return None
        time_val = surgery_date if surgery_date is not None else pd.NaT
        data = []
        for k, v in features.items():
            v_str = str(v).strip()
            if v_str in self.ZH_VALUE_MAP:
                v_str = self.ZH_VALUE_MAP[v_str]
            item_name = k
            unit = ""
            if "Weight (kg)" in item_name:
                item_name = item_name.replace(" (kg)", "")
                unit = "kg"
            elif "Weight (g)" in item_name:
                item_name = item_name.replace(" (g)", "")
                unit = "g"
            data.append(
                {
                    "Time": time_val,
                    "Item": item_name,
                    "Value": v_str,
                    "Unit": unit,
                    "Category": "person",
                }
            )
        return pd.DataFrame(data)

    def _split_multivalue_parts(self, value):
        """Split a value like '100-200' or '阴性-<400' into meaningful parts."""
        value_str = str(value).strip()
        if not value_str or "-" not in value_str:
            return [value_str]
        raw_parts = [part.strip() for part in value_str.split("-") if part.strip()]
        if len(raw_parts) < 2:
            return [value_str]

        def _is_meaningful_part(part):
            if part in {"阴性", "阳性"}:
                return True
            if "<" in part or ">" in part:
                return True
            return re.fullmatch("(?:\\d+(?:\\.\\d+)?|\\.\\d+)", part) is not None

        if all(_is_meaningful_part(part) for part in raw_parts):
            return raw_parts
        return [value_str]

    def _expand_multivalue_rows(self, df):
        """
        Split rows where Value contains multiple meaningful parts (e.g., '100-200' or '阴性-<400').
        Distribute them evenly across the day.
        """
        if df.empty or "Value" not in df.columns:
            return df
        new_rows = []
        has_changes = False
        for idx in range(len(df)):
            row = df.iloc[idx]
            parts = self._split_multivalue_parts(row["Value"])
            if len(parts) >= 2:
                has_changes = True
                base_time = pd.to_datetime(row["Time"])
                interval_hours = 24.0 / len(parts)
                for i, part in enumerate(parts):
                    new_row_dict = row.to_dict()
                    new_row_dict["Value"] = str(part).strip()
                    if pd.notna(base_time):
                        delta = pd.Timedelta(hours=i * interval_hours)
                        new_row_dict["Time"] = base_time + delta
                    else:
                        new_row_dict["Time"] = row["Time"]
                    new_rows.append(new_row_dict)
            else:
                new_rows.append(row.to_dict())
        if has_changes:
            return pd.DataFrame(new_rows)
        return df

    def structed_EHR_input_process(
        self, static_features: dict, df_followup: pd.DataFrame, surgery_date: pd.Timestamp
    ) -> pd.DataFrame:
        """Reuse the historical text mappings for static, medication and lab events."""
        columns = ["Time", "Item", "Value", "Unit", "Category"]
        parts = []
        static_table = self._build_static_table(static_features, surgery_date)
        if static_table is not None:
            parts.append(static_table)
        for category, names, mapping, item_key in (
            ("drug_exposure", self.med_cols_en, self.MED_META, "str"),
            ("measurement", self.LAB_META, self.LAB_META, "LONIC"),
        ):
            source = [name for name in df_followup.columns if name in names]
            if not source:
                continue
            table = (
                df_followup[["报告日期", *source]]
                .melt(id_vars=["报告日期"], var_name="Item", value_name="Value")
                .dropna(subset=["Value"])
            )
            if table.empty:
                continue
            table = self._expand_multivalue_rows(table.rename(columns={"报告日期": "Time"}))
            table["Category"] = category
            table["Unit"] = table["Item"].map(
                {name: meta["unit"] for name, meta in mapping.items()}
            )
            table["Item"] = table["Item"].map(
                {name: meta[item_key] for name, meta in mapping.items()}
            )
            if category == "measurement":
                values = table["Value"].astype(str).str.strip()
                aliases = {
                    "阴性": "Normal",
                    "negative": "Normal",
                    "阳性": "Abnormal",
                    "positive": "Abnormal",
                }
                translated = values.str.lower().map(aliases)
                table["Unit"] = table["Unit"].mask(translated.notna(), "")
                table["Value"] = translated.fillna(values)
            parts.append(table[columns])
        return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=columns)


def generate_timelines(raw: str, patient_info: str, splits: str, output: str) -> None:
    subjects = sorted(read_split_membership(splits))

    converter = PatientTimeline()
    converter._init_configs()
    info = pd.read_csv(patient_info, encoding="utf-8-sig")
    converter.patient_info_map = {
        os.path.splitext(os.path.basename(str(row["file_name"])))[0]: row
        for _, row in info.iterrows()
    }
    follow_ups = os.path.join(raw, "follow_ups")
    os.makedirs(output)
    no_birth_date = 0
    no_clinical_history = 0
    for subject in tqdm(subjects, desc="Renji timelines"):
        patient = converter.patient_info_map[subject]
        birth = pd.to_datetime(patient["date_of_birth"], errors="coerce")
        if pd.isna(birth):
            no_birth_date += 1
            continue
        frame = pd.read_csv(os.path.join(follow_ups, subject + ".csv"), encoding="utf-8-sig")
        frame["报告日期"] = pd.to_datetime(frame["报告日期"], format="mixed", errors="coerce")
        frame["术后天数"] = pd.to_numeric(frame["术后天数"], errors="coerce")
        frame = frame.loc[frame["报告日期"].ge(birth)].sort_values("报告日期", kind="stable")
        dated = frame.dropna(subset=["术后天数"])
        if dated.empty:
            no_clinical_history += 1
            continue
        first = dated.iloc[0]
        surgery = first["报告日期"] - pd.Timedelta(days=float(first["术后天数"]))
        followup_columns = {
            raw_name: name
            for raw_name, name in converter.ZH_TO_EN.items()
            if raw_name in frame and raw_name not in converter.EXCLUDED_COLS
        }
        frame = frame[["报告日期", "术后天数", *followup_columns]].rename(columns=followup_columns)
        events = converter.structed_EHR_input_process(
            converter._get_static_features(subject), frame, surgery
        )
        anchor = pd.DataFrame(
            [
                {
                    "Time": birth,
                    "Item": "SNOMEDCT/3950001",
                    "Value": "",
                    "Unit": "",
                    "Category": "person",
                }
            ]
        )
        events = pd.concat([anchor, events], ignore_index=True)
        events = events.loc[events["Time"].ge(birth)].sort_values("Time", kind="stable")
        if len(events) == 1:
            no_clinical_history += 1
            continue
        events["Value"] = events["Value"].astype("string")
        events.to_parquet(os.path.join(output, subject + ".parquet"), index=False)
    logger.info(
        "Written %d timelines. Missing birth date %d. No clinical history %d.",
        len(subjects) - no_birth_date - no_clinical_history,
        no_birth_date,
        no_clinical_history,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DATA_CONFIGS["renji"])
    parser.add_argument("--output-dir")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    paths = load_paths(args.config, "renji")
    generate_timelines(
        paths["raw"], paths["patient_info"], paths["splits"], args.output_dir or paths["timeline"]
    )


if __name__ == "__main__":
    main()
