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

The training entry points are `ehr_state.training.pretraining` and `ehr_state.training.post_training`. For pretraining, supply the run YAML through `--config` and the architecture through `model_config` or `--model-config`. Relative paths in the run YAML resolve from its directory. Supervised post-training takes its experiment JSON through `--config`. Publish each released checkpoint with its `resolved_config.json`.

Pretraining combines next-token cross-entropy, next-event interval loss, value ranking, and value-unit equivalence. Configure the train/validation sequence cache under `data.sequence_cache` and the auxiliary training caches under `data.ranking_cache` and `data.value_unit_cache`.

```bash
deepspeed --no_local_rank --module ehr_state.training.pretraining \
  --config /path/to/pretraining.yaml --model-config /path/to/model.yaml
```

At the end of each epoch the trainer evaluates held-out token and time losses. Set `data.ranking_validation_cache` and `data.value_unit_validation_cache` to include independent auxiliary validation sets in checkpoint selection. The `checkpoints/latest` and `checkpoints/best` selectors refer to the latest epoch and the lowest validation loss. Each retained epoch directory also contains `generation_heads.safetensors` with the next-token and time heads. Use `--resume` to continue from the latest completed epoch. For supervised post-training, set `pretrained_checkpoint` to the best selector or to an existing checkpoint file.

Run supervised post-training with its prepared histories, then evaluate a checkpoint on a downstream cache.

```bash
torchrun --nproc-per-node=4 --module ehr_state.training.post_training \
  --config /path/to/post_training.json
python -m ehr_state.evaluation.frozen evaluate \
  --root /path/to/project --weights /path/to/run --checkpoint /path/to/checkpoint_best.pt \
  --dataset ehrshot --output /path/to/results --model-name EHR-State
```

Use `python -m ehr_state.evaluation.post_training_validation --help` to prepare or score the fixed validation cohort. Use `python -m ehr_state.evaluation.frozen merge-labs --help` to merge frozen lab evaluation shards. For PDS, pass the trial-specific SAE cache directory to `evaluate`.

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
