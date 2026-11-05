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

The YAML files in `configs/` are editable run templates. For pretraining, supply a local architecture YAML through `model_config` or `--model-config`. Set cache and output paths in a local copy of the training YAML. Paths set in the YAML resolve from its directory. Keep machine-specific copies out of Git using the ignored `*_local.yaml` suffix. Publish each released checkpoint with its `resolved_config.json`.

For NTP pretraining:

```bash
cp configs/pretrain_ntp.yaml configs/pretrain_ntp_local.yaml
# Edit data.sequence_cache, training, and output.run_dir.
GPU_IDS=0,1,2,3,4,5,6,7 bash scripts/pretraining/pretrain.sh \
  configs/pretrain_ntp_local.yaml --model-config /path/to/model.yaml
```

`training.epochs` determines the available sampler updates. The optional `training.max_steps` stops a run at an exact update count within those epochs. For a capped run, use `learning_rate_schedule_unit: steps` and set `learning_rate_warmup_steps` explicitly. ZeRO checkpoints are saved at `training.checkpoint_every`; rerunning the same command resumes from the latest complete checkpoint.

For joint second-stage pretraining, use `configs/pretrain.yaml` as a template and set `output.initialize_from` to the completed NTP weights for the **same model size and positional encoding**. Its MTS, ranking, and value-unit caches must match the selected sequence data. The same pretraining launcher runs both configurations.

For downstream tasks, adapt `configs/finetune.yaml` and `configs/evaluate.yaml` to the dataset and checkpoint, then run:

```bash
GPU_IDS=0 bash scripts/finetune.sh configs/finetune_local.yaml
GPU_IDS=0 bash scripts/evaluate.sh configs/evaluate_local.yaml
```

Preprocessing entry points live under `ehr_state.preprocessing`; run a module with `--help` for its input and output arguments. The packaged eICU CCS/GEM mapping tables live under `ehr_state/resources/eicu/`.

## Repository boundaries

Do not commit clinical records, patient identifiers, derived data caches, checkpoint files, W&B runs, credentials, or server-specific launch scripts. Use a private repository and follow the data-use rules of each source dataset. Each server may clone or pull this code independently; its own environment and local config remain separate.
