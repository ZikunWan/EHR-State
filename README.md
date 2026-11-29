# EHR-State

[![License: CC BY-SA 4.0](https://img.shields.io/badge/License-CC%20BY--SA%204.0-yellow.svg)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-blue.svg)](pyproject.toml)

EHR-State learns patient representations from longitudinal, structured electronic health records. It uses patient age as the time axis and represents clinical concepts alongside their numeric values and units. On MIMIC-IV and eICU, the encoder learns to predict the next event and its timing, rank future measurements across patients, and align equivalent measurements reported in compatible units.

Supervised post-training aligns patient representations with fixed embeddings of clinical outcomes and laboratory labels. We evaluate the frozen encoder with linear probes on MIMIC-IV, eICU, EHRSHOT, and nine oncology trials from Project Data Sphere.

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

Place the checkpoint and clinical cache at the following default paths. Obtain the matching checkpoint files together, or export them through post-training. You can generate the clinical cache with the `mimic_iv_clinical` preprocessing target. The repository keeps `input/` and `outputs/` outside Git.

```text
outputs/ehr_state/
  model.safetensors
  config.json
  component_metadata.json

input/cache/training/mimic_iv/clinical/
  task_samples.pt
  adapter/
    adapter.pt
    complete.json
    sequence_index.csv
  tokens/events/*.parquet
```

Keep the adapter and its shards together, including their relative paths and modification times. If your files are elsewhere, update [`eval.yaml`](configs/eval.yaml) and [`mimic.yaml`](configs/mimic.yaml).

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
