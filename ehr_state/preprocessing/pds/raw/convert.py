"""Run the packaged PDS SAS converters on the trial source directories."""

import json
import os

from ehr_state.datasets.pds.task_info import TRIALS


def sas_trial_directory(raw: str, trial: str) -> str:
    """Locate a trial's source tables under its ID or original package name."""
    if trial not in TRIALS:
        raise ValueError(f"Unknown PDS trial {trial}")
    folder = os.path.join(raw, trial)
    package = f"AllProvidedFiles_{trial}"
    for candidate in (os.path.join(folder, package), os.path.join(raw, package), folder):
        if os.path.isdir(candidate):
            return candidate
    raise FileNotFoundError(f"PDS trial {trial} directory is missing under {raw}")


def convert_trial(raw: str, trial: str, trial_output: str) -> None:
    """Convert one trial's source SAS tables into normalized patient and label CSVs."""
    trial_source = sas_trial_directory(raw, trial)
    notebook_path = os.path.join(os.path.dirname(__file__), f"process_{trial}.ipynb")
    with open(notebook_path, encoding="utf-8") as stream:
        notebook = json.load(stream)
    os.makedirs(os.path.join(trial_output, "labels"))
    scope = {"__name__": "__main__", "trial_source": trial_source, "trial_output": trial_output}
    for index, cell in enumerate(notebook["cells"], 1):
        if cell["cell_type"] == "code":
            code = compile("".join(cell["source"]), f"{notebook_path}:cell{index}", "exec")
            exec(code, scope)
