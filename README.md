# EHR-State

[![License: CC BY-SA 4.0](https://img.shields.io/badge/License-CC%20BY--SA%204.0-yellow.svg)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-blue.svg)](pyproject.toml)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Model-yellow.svg)](https://huggingface.co/ZikunWan/EHR-State)

**EHR-State is a clinical world model** that learns how patient states evolve from longitudinal, structured electronic health records. It represents each event with patient age, a clinical concept, a value, a unit, and an event category.

Pre-training on MIMIC-IV and eICU teaches the model to predict the next event and when it occurs, rank future measurements across patients, and recognize equivalent measurements in compatible units. Supervised post-training aligns patient states with future clinical outcomes and laboratory states, including after recorded medication administrations. We evaluate the frozen encoder with linear probes on MIMIC-IV, eICU, EHRSHOT, and nine oncology trials from Project Data Sphere.

## Requirements

Python 3.12+. Training requires Linux and a CUDA-capable GPU.

## Installation

From the repository root, install PyTorch and FlashAttention for your CUDA version. This example uses PyTorch 2.8 and CUDA 12.8. [PyTorch wheels](https://pytorch.org/get-started/previous-versions/#v280) · [FlashAttention installation](https://github.com/Dao-AILab/flash-attention#installation-and-features)

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install 'torch==2.8.0' --index-url https://download.pytorch.org/whl/cu128
python -m pip install 'setuptools>=69' wheel packaging psutil ninja
python -m pip install --no-build-isolation 'flash-attn>=2.8.3,<3'
python -m pip install -e .
```

## Data Format

This example shows two events before encoding. Each position across the five aligned sequences refers to the same event. Preprocessing encodes items, units, and categories as IDs for the model.

```python
{
    "Age (days)": [21864.33, 21864.38],
    "Item": [
        "Glucose [Mass/volume] in Serum or Plasma",
        "Potassium [Moles/volume] in Serum or Plasma",
    ],
    "Value": [105.0, 4.2],
    "Unit": ["mg/dL", "mmol/L"],
    "Category": ["measurement", "measurement"],
}
```

## Preprocess

```bash
# Configure dataset paths and fixed splits
vi configs/mimic.yaml configs/eicu.yaml configs/ehrshot.yaml configs/pds.yaml

# MIMIC-IV and eICU timelines
bash scripts/preprocess.sh mimic_iv
bash scripts/preprocess.sh eicu

# Joint adapter
bash scripts/preprocess.sh joint

# Clinical and laboratory caches
bash scripts/preprocess.sh mimic_iv_clinical
bash scripts/preprocess.sh eicu_clinical
bash scripts/preprocess.sh laboratory

# BioLORD and EHRSHOT
bash scripts/preprocess.sh biolord
bash scripts/preprocess.sh ehrshot

# PDS from SAS tables
python -m pip install -e '.[pds]'
bash scripts/preprocess.sh pds --from-sas
```

## Train

### Pretraining

```bash
python -m pip install -e '.[train]'
vi configs/train.yaml
bash scripts/train.sh prepare-pretraining
bash scripts/train.sh pretraining
```

### Post-training

```bash
vi configs/train.yaml
bash scripts/train.sh prepare-post-training
bash scripts/train.sh post-training
```

## Evaluation

### MIMIC-IV ED hospitalization

The example fits a linear head on the fixed training split, selects its regularization on validation, and reports AUROC and AUPRC on test.

**Required files**

Place the two encoder files together and prepare the MIMIC-IV clinical cache. Use the training configuration and source adapters to build the local BioLORD input assets.

```text
outputs/ehr_state/encoder/
  model.safetensors
  config.json

input/cache/training/joint/
  encoder_assets.pt

input/cache/training/mimic_iv/clinical/
  task_samples.pt
  adapter/
    adapter.pt
    complete.json
    sequence_index.csv
  tokens/events/*.parquet
```

After preparing the joint and MIMIC-IV clinical adapters and obtaining the resources listed in [`train.yaml`](configs/train.yaml), build any missing standard-code caches and assemble the encoder assets.

```bash
python -m ehr_state.training.prepare_cache joint-standard-codes
python -m ehr_state.training.prepare_cache mimic-standard-codes
bash scripts/train.sh prepare-encoder-assets
```

**Run from the repository root**

```bash
bash scripts/evaluation.sh --dataset mimic_iv --task ED_Hospitalization
```

**Results**

With the default seed, the run writes to `outputs/mimic_iv/EHR-State-LinearProbe/42/ED_Hospitalization/`.

- `metrics/metrics.json` contains test AUROC, AUPRC, and class counts.
- `predictions.npz` contains test labels and predicted probabilities.
- `checkpoint_best.pt` contains the fitted linear head.

For a repeat run, choose a fresh directory with `--output`.

## License

The source code is licensed under [Creative Commons Attribution-ShareAlike 4.0 International](LICENSE).

## Cite us

Paper citation pending.
