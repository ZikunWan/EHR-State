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

The `ehr_state.training.pretraining` and `ehr_state.training.post_training` entry points use Hugging Face Trainer with DeepSpeed and BF16. ZeRO-2 is the default. Set `training.zero_stage: 3` in the pretraining YAML or `"zero_stage": 3` in the post-training JSON to use ZeRO-3.

Supply the pretraining run YAML through `--config` and the architecture through `model_config` or `--model-config`. Relative paths in the run YAML resolve from its directory. Each released checkpoint includes its model `config.json`.

- Pretraining `training` specifies `epochs`, `learning_rate`, `weight_decay`, `seed`, `max_tokens_per_gpu`, `max_samples_per_gpu`, `gradient_accumulation_steps`, `shuffle_block_size`, `workers`, `activation_checkpointing`, and `ranking_microbatch_samples`. Enabled auxiliary objectives use `auxiliary_workers` and their respective `ranking_groups_per_batch` or `value_unit_groups_per_batch` settings. Set `ntp`, `value_ranking`, and `value_unit` in `objectives`, and `context_events` and `ntp_time_loss_weight` in `pretraining`. Value ranking also uses `ranking_context_events`.
- Supervised post-training takes a JSON file through `--config`. Specify `root`, `output`, `pretrained_checkpoint`, `sampled_cache`, `validation_cache`, `max_events`, `tokens_per_gpu`, `samples_per_gpu`, `seed`, `workers`, `report_to`, `use_state_projection`, and `activation_checkpointing`.

Pretraining combines next-token cross-entropy, next-event interval loss, value ranking, and value-unit equivalence. Configure the train/validation sequence cache under `data.sequence_cache` and the auxiliary training caches under `data.ranking_cache` and `data.value_unit_cache`.

```bash
torchrun --nproc-per-node=4 --module ehr_state.training.pretraining \
  --config /path/to/pretraining.yaml --model-config /path/to/model.yaml
```

At the end of each epoch the trainer evaluates held-out token and time losses. Set `data.ranking_validation_cache` and `data.value_unit_validation_cache` to include independent auxiliary validation sets in checkpoint selection. The `checkpoints/latest` and `checkpoints/best` selectors refer to the latest epoch and the lowest validation loss. Each retained checkpoint also contains `generation_heads.safetensors` with the next-token and time heads. Use `--resume` with a Trainer checkpoint. Start a new run with `output.initialize_from` to reuse weights from a legacy checkpoint. For supervised post-training, set `pretrained_checkpoint` to the best selector or to an existing checkpoint file.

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

Each dataset directory numbers its executable preprocessing modules in run order. For example, `python -m ehr_state.preprocessing.mimic_iv.1_merge_patient_events --help` shows the first MIMIC-IV step.

- **MIMIC-IV** steps 1–3 build patient timelines. Steps 4–5 build and split task indexes. Step 6 can run after step 3. Step 7 also needs the shared sequence adapter.
- **eICU** step 2 labels the cohort from step 1. Step 3 builds event tables independently. Step 4 needs both labels and event tables. Step 5 can run after step 3. Step 6 also needs the existing eICU adapter. Step 7 reproduces historical time-to-event indexes.
- **EHRSHOT** steps 1–2 prepare patient events and sample indexes. Step 3 builds text embeddings from these inputs. Step 4 builds the downstream cache using the shared adapter and component inventory. Step 5 converts the hours cache to age days.
- **Renji** step 1 builds the current per-test-day benchmark from the existing age-day cache and fixed splits. Steps 2–6 reproduce historical labels, splits, indexes, and embeddings.
- **PDS** steps 1–2 prepare age-day events and event-text embeddings. Step 3 builds SAE labels independently. Step 4 attaches them to an existing encoded age-day cache. Step 5 is the historical split generator. The current SAE benchmark uses fixed splits.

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
