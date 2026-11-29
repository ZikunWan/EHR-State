"""Read YAML settings and resolve paths from the file that defines them."""

import os

import yaml

DATA_CONFIGS = {
    "mimic_iv": os.path.join("configs", "mimic.yaml"),
    "eicu": os.path.join("configs", "eicu.yaml"),
    "ehrshot": os.path.join("configs", "ehrshot.yaml"),
    "renji": os.path.join("configs", "renji.yaml"),
    "pds": os.path.join("configs", "pds.yaml"),
}
TRAIN_CONFIG = os.path.join("configs", "train.yaml")
EVAL_CONFIG = os.path.join("configs", "eval.yaml")


def load_yaml(path: str | os.PathLike[str]) -> dict:
    """Read a YAML configuration file."""
    with open(path, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def resolve_paths(config_path: str, paths: dict[str, str]) -> dict[str, str]:
    """Resolve paths relative to the selected configuration file."""
    config_dir = os.path.dirname(os.path.abspath(config_path))
    return {
        name: os.path.normpath(os.path.join(config_dir, path)) for name, path in paths.items()
    }


def load_paths(config_path: str, section: str) -> dict[str, str]:
    """Read and resolve a path section from a YAML configuration."""
    return resolve_paths(config_path, load_yaml(config_path)[section])
