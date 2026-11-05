# EHR-State

EHR-State is a Python package for longitudinal structured EHR pretraining and downstream clinical prediction. The repository contains reusable model, data preparation, training, and evaluation code. Patient data, caches, model weights, run outputs, and machine-specific experiment configurations are kept outside Git.

## Install

Use Python 3.12 and install the package in each server's own environment:

```bash
git clone git@github.com:ZikunWan/EHR-State.git
cd EHR-State
python -m pip install -e '.[train]'
```

Each server needs GitHub access for the SSH clone. To update an existing checkout, run `git pull --ff-only`. The machine needs the CUDA, PyTorch, FlashAttention, and DeepSpeed versions appropriate for its GPUs. Keep data and outputs on the server's storage; cloning the repository does not move them.

## Configure and run

Each training and evaluation command takes a run configuration through `--config`. Set cache and output paths in that YAML. Relative paths in the YAML resolve from its directory. For pretraining, supply an architecture YAML through `model_config` or `--model-config`. Publish each released checkpoint with its `resolved_config.json`.

Run NTP pretraining with the configuration for your experiment. DeepSpeed uses the GPUs visible to the launcher.

```bash
deepspeed --no_local_rank --module ehr_state.training.pretrain \
  --config /path/to/pretrain_ntp.yaml --model-config /path/to/model.yaml
```

`training.epochs` determines the available sampler updates. The optional `training.max_steps` stops a run at an exact update count within those epochs. For a capped run, use `learning_rate_schedule_unit: steps` and set `learning_rate_warmup_steps` explicitly. ZeRO checkpoints are saved at `training.checkpoint_every`; rerunning the same command resumes from the latest complete checkpoint.

For joint second-stage pretraining, set `output.initialize_from` to the completed NTP weights for the **same model size and positional encoding**. Its MTS, ranking, and value-unit caches must match the selected sequence data. Pass the second-stage configuration to the same module.

For downstream tasks, provide separate configurations for fine-tuning and evaluation.

```bash
deepspeed --include localhost:0 --no_local_rank --module ehr_state.training.finetune \
  --config /path/to/finetune.yaml
deepspeed --include localhost:0 --no_local_rank --module ehr_state.training.evaluate \
  --config /path/to/evaluate.yaml
```

Preprocessing entry points live under `ehr_state.preprocessing`; run a module with `--help` for its input and output arguments. The packaged eICU CCS/GEM mapping tables live under `ehr_state/resources/eicu/`.

## Read an encoded task sample

Each data source's Dataset class exposes `from_cache()` for prepared downstream caches. Index the dataset to get one encoded history and its cached target fields.

```python
from ehr_state.datasets.pds.dataset import PDSDataset

dataset = PDSDataset.from_cache("/path/to/downstream.pt", split="test")
sample = dataset[0]
```

Pass `sequences="/path/to/adapter"` when the cache references a separate timeline adapter. By default, the sample includes all events permitted by its prediction boundary. Set `max_events` to apply a context limit.

## Repository boundaries

Do not commit clinical records, patient identifiers, derived data caches, checkpoint files, W&B runs, credentials, or server-specific launch scripts. Use a private repository and follow the data-use rules of each source dataset. Each server may clone or pull this code independently; its own environment and local config remain separate.
