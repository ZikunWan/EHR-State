import os
from functools import lru_cache

import pandas as pd


@lru_cache(maxsize=1)
def _load_rules():
    rules_path = os.path.join(os.path.dirname(__file__), "confirmed_domain_overrides.csv")
    rules = pd.read_csv(rules_path, dtype=str).fillna("")
    return {row["item"]: (row["code"], row["domain"]) for _, row in rules.iterrows()}


def apply_confirmed_domain_overrides(events_df):
    result = events_df.copy()
    if "Code" not in result.columns:
        result["Code"] = ""
    for item, (code, domain) in _load_rules().items():
        mask = result["Item"].astype(str).str.strip().eq(item)
        result.loc[mask, "Code"] = code
        result.loc[mask, "Category"] = domain
    return result
