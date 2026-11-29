import os
from functools import lru_cache

import pandas as pd


@lru_cache(maxsize=1)
def _load_item_dictionary():
    path = os.path.join(os.path.dirname(__file__), "item_dictionary.csv")
    dictionary = pd.read_csv(path, dtype=str).fillna("")
    return {
        row["item"].strip(): (row["code"].strip() or row["item"].strip(), row["domain"].strip())
        for _, row in dictionary.iterrows()
    }


def apply_item_dictionary(events_df):
    """Apply the item dictionary while retaining explicit cross-domain overrides.

    A non-empty existing code paired with a category different from the dictionary
    domain is treated as a deliberate source/domain-specific override. All other
    matched rows are overwritten by the dictionary. Unresolved dictionary entries
    use their original Item string as Code.
    """
    result = events_df.copy()
    if "Code" not in result.columns:
        result["Code"] = ""
    if "Description" not in result.columns:
        result["Description"] = ""
    result["Code"] = result["Code"].fillna("").astype(str)
    result["Description"] = result["Description"].fillna("").astype(str)

    for item, (dictionary_code, dictionary_domain) in _load_item_dictionary().items():
        item_mask = result["Item"].astype(str).str.strip().eq(item)
        if not item_mask.any():
            continue
        existing_code = result["Code"].astype(str).str.strip()
        explicit_cross_domain = (
            item_mask
            & existing_code.ne("")
            & result["Category"].astype(str).str.strip().ne(dictionary_domain)
        )
        overwrite_mask = item_mask & ~explicit_cross_domain
        result.loc[overwrite_mask, "Code"] = dictionary_code
        result.loc[overwrite_mask, "Category"] = dictionary_domain

        # A local code is the verbatim item itself, so the item is its description.
        if dictionary_code == item:
            local_description_mask = overwrite_mask & result["Description"].astype(
                str
            ).str.strip().eq("")
            result.loc[local_description_mask, "Description"] = item

    return result
