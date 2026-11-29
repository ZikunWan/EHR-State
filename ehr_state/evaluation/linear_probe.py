"""Fit and evaluate a regularized linear head on frozen patient states."""

import argparse
import hashlib
import json
import os
from collections.abc import Callable

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ehr_state.config import DATA_CONFIGS, EVAL_CONFIG, load_paths
from ehr_state.datasets.ehrshot.dataset import EHRSHOTDataset
from ehr_state.datasets.eicu.dataset import EICUDataset
from ehr_state.datasets.mimic_iv.dataset import EncodedTaskDataset, MimicIVDataset
from ehr_state.datasets.pds.dataset import PDSDataset
from ehr_state.datasets.pds.task_info import TRIALS
from ehr_state.datasets.renji.dataset import RenjiDataset
from ehr_state.evaluation.features import extract_features, load_encoder
from ehr_state.evaluation.metrics import classification_metrics
from ehr_state.utils.checkpoint import load_model_config

PENALTIES = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)


def fit_head(train_x, train_y, val_x, val_y, classes):
    mean = train_x.mean(0)
    scale = train_x.std(0, correction=0)
    scale = torch.where(scale > 1e-6, scale, 1)
    train_x = (train_x - mean) / scale
    val_x = (val_x - mean) / scale
    if torch.unique(train_y).numel() != classes:
        raise ValueError("Training split does not cover all configured classes")

    best, trials = None, []
    truth = val_y.cpu().numpy()
    for penalty in PENALTIES:
        head = nn.Linear(train_x.shape[1], classes, device=train_x.device)
        with torch.no_grad():
            head.weight.zero_()
            head.bias.zero_()
        optimizer = torch.optim.LBFGS(
            head.parameters(), max_iter=100, history_size=10, line_search_fn="strong_wolfe"
        )

        def closure(head=head, optimizer=optimizer, penalty=penalty) -> torch.Tensor:
            optimizer.zero_grad(set_to_none=True)
            loss = (
                F.cross_entropy(head(train_x), train_y) + penalty * head.weight.square().sum() / 2
            )
            loss.backward()
            return loss

        optimizer.step(closure)
        with torch.no_grad():
            logits = head(val_x)
            loss = float(F.cross_entropy(logits, val_y))
            probs = logits.softmax(-1).cpu().numpy()
        metrics = classification_metrics(truth, probs)
        trials.append(dict(l2=penalty, val_auroc=metrics["auroc"], val_loss=loss))
        if not np.isfinite(loss):
            raise ValueError("Non-finite validation loss")
        selection = (metrics["auroc"] if metrics["auroc"] is not None else -loss, -loss)
        if best is None or selection > best[0]:
            best = (selection, head, penalty)
    return best[1], mean, scale, best[2], trials


DATASETS = {
    "mimic_iv": MimicIVDataset,
    "eicu": EICUDataset,
    "ehrshot": EHRSHOTDataset,
    "renji": RenjiDataset,
    "pds": PDSDataset,
}


def _sha256(path: str) -> str:
    with open(path, "rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _task(dataset: EncodedTaskDataset, name: str) -> tuple[int, dict]:
    if dataset.time_unit != "days":
        raise ValueError("Age-RoPE evaluation requires Dataset times in age days")
    for index, task in enumerate(dataset.metadata["task_specs"]):
        if task["name"] == name:
            return index, task
    raise ValueError(f"Task {name!r} is missing from the {dataset.split} Dataset")


def evaluate_task(
    *,
    args: argparse.Namespace,
    dataset_for: Callable[[str], EncodedTaskDataset],
    output: str,
) -> dict:
    """Fit on train/val or reuse a fitted head, then score test histories."""
    if os.path.exists(output):
        raise FileExistsError(f"Evaluation output already exists at {output}")
    paths = load_paths(args.config, "evaluation")
    checkpoint = load_paths(args.config, "model")["checkpoint"]
    assets = paths.get("checkpoint_assets")
    if assets is None:
        with open(paths["checkpoint_components"], encoding="utf-8") as handle:
            source = json.load(handle)
    else:
        source = torch.load(assets, map_location="cpu", weights_only=True)

    def open_split(split: str) -> EncodedTaskDataset:
        dataset = dataset_for(split)
        if dataset.split != split:
            raise ValueError(f"Requested {split} Dataset, got {dataset.split}")
        return dataset

    initial_split = "test" if args.head else "train"
    initial = open_split(initial_split)
    _, task = _task(initial, args.task)
    target = initial.metadata
    label_values = list(task["label_values"])
    classes = len(label_values)
    if task["type"] != "classification" or classes < 2:
        raise ValueError("Expected a classification task with at least two classes")
    device = torch.device(args.device)
    bank = None
    if args.component_bank:
        payload = torch.load(args.component_bank, map_location="cpu", weights_only=True)
        if payload["component_vocab"] != target["component_vocab"]:
            raise ValueError("Component embedding bank vocabulary differs from the Dataset")
        bank = payload["embedding_matrix"]

    model, mapping = load_encoder(checkpoint, source, target, bank, device, paths=args.config)
    del bank

    provenance = {
        "dataset": args.dataset,
        "task": args.task,
        "group": args.group,
        "trial": args.trial,
        "label_values": label_values,
        "readout": model.config.dim,
        "max_events": args.max_events,
        "checkpoint_sha256": _sha256(checkpoint),
        **(
            {"checkpoint_assets_sha256": _sha256(assets)}
            if assets is not None
            else {"checkpoint_components_sha256": _sha256(paths["checkpoint_components"])}
        ),
        "component_bank_sha256": _sha256(args.component_bank) if args.component_bank else None,
    }

    def features(dataset: EncodedTaskDataset) -> tuple[torch.Tensor, torch.Tensor, np.ndarray]:
        task_id, specification = _task(dataset, args.task)
        if list(specification["label_values"]) != label_values:
            raise ValueError(f"Class order differs in the {dataset.split} Dataset")
        if (
            dataset.metadata["component_vocab"] != target["component_vocab"]
            or dataset.metadata["component_vocab_size"] != target["component_vocab_size"]
        ):
            raise ValueError(f"Component vocabulary differs in the {dataset.split} Dataset")
        indices = dataset.task_indices(task_id)
        vectors, labels = extract_features(
            model,
            dataset,
            indices,
            mapping,
            token_budget=args.token_budget,
            device=device,
        )
        if torch.any((labels < 0) | (labels >= classes)):
            raise ValueError(f"Invalid class index in the {dataset.split} Dataset")
        return vectors, labels, indices

    if args.head:
        saved = torch.load(args.head, map_location=device, weights_only=True)
        if saved["provenance"] != provenance:
            raise ValueError("Linear head does not match this task, checkpoint or readout")
        head = nn.Linear(model.config.dim, classes, device=device)
        head.load_state_dict(saved["head"], strict=True)
        mean, scale, l2 = saved["mean"], saved["scale"], saved["l2"]
        trials = saved["validation"]
    else:
        validation = open_split("val")
        train_x, train_y, _ = features(initial)
        val_x, val_y, _ = features(validation)
        if not len(train_y) or not len(val_y):
            raise ValueError("Linear Probe fitting requires nonempty train and validation splits")
        head, mean, scale, l2, trials = fit_head(
            train_x.to(device), train_y.to(device), val_x.to(device), val_y.to(device), classes
        )
        del train_x, train_y, val_x, val_y
        del validation, initial

    test = initial if args.head else open_split("test")
    test_x, test_y, indices = features(test)
    with torch.inference_mode():
        probabilities = head((test_x.to(device) - mean) / scale).softmax(-1).cpu().numpy()
    scores = classification_metrics(test_y.numpy(), probabilities)
    result = {**provenance, **scores, "seed": args.seed, "l2": l2, "validation": trials}

    os.makedirs(os.path.join(output, "metrics"), exist_ok=False)
    if not args.head:
        torch.save(
            {
                "provenance": provenance,
                "head": {key: value.detach().cpu() for key, value in head.state_dict().items()},
                "mean": mean.detach().cpu(),
                "scale": scale.detach().cpu(),
                "l2": l2,
                "validation": trials,
            },
            os.path.join(output, "checkpoint_best.pt"),
        )
    np.savez(
        os.path.join(output, "predictions.npz"),
        record_index=indices,
        labels=test_y.numpy(),
        probabilities=probabilities,
    )
    with open(os.path.join(output, "metrics", "metrics.json"), "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
        handle.write("\n")
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=EVAL_CONFIG)
    parser.add_argument("--data-config", help="Dataset YAML for the selected benchmark")
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--group", choices=("medication", "observation"))
    parser.add_argument("--trial", choices=TRIALS)
    parser.add_argument("--cache", help="Encoded Dataset source, using its public split contract")
    parser.add_argument("--train-cache", help="Optional separate encoded Dataset source for train")
    parser.add_argument("--sequences", help="Optional sequence store for a detached Dataset")
    parser.add_argument("--component-bank", help="Tensor bank with matching component vocabulary")
    parser.add_argument("--output", help="Override the default result directory")
    parser.add_argument("--head", help="Score with a fitted linear head using only the test split")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--max-events", type=int, default=8192)
    parser.add_argument("--token-budget", type=int, default=8192)
    args = parser.parse_args(argv)
    if (args.dataset == "pds") != bool(args.trial):
        parser.error("--trial is required for PDS and applies only to PDS")
    if args.group and (args.dataset != "mimic_iv" or not args.cache):
        parser.error("--group requires a MIMIC-IV Laboratory Dataset source in --cache")
    if not 0 < args.max_events <= args.token_budget:
        parser.error("Require 0 < --max-events <= --token-budget")
    base = load_paths(args.config, "model")["checkpoint"]
    maximum = load_model_config(base)["max_sequence_length"]
    if args.max_events > maximum:
        parser.error(f"The checkpoint supports at most {maximum} events per history")
    if not args.task or args.task in {".", ".."} or os.path.basename(args.task) != args.task:
        parser.error("Task name must be a single directory component")

    data_config = args.data_config or DATA_CONFIGS[args.dataset]
    sequences = args.sequences
    if args.group and sequences is None:
        sequences = load_paths(data_config, "mimic_iv")["ntp_adapter"]

    def dataset_for(split: str) -> EncodedTaskDataset:
        cache = (args.train_cache or args.cache) if split == "train" else args.cache
        options = {"split": split, "paths": data_config, "max_events": args.max_events}
        if sequences is not None:
            options["sequences"] = sequences
        if args.trial:
            options["trial"] = args.trial
        return DATASETS[args.dataset].from_cache(cache, **options)

    tag = args.group or args.trial
    name = f"{tag}_{args.task}" if tag else args.task
    output = os.path.join(
        load_paths(args.config, "evaluation")["output"],
        args.dataset,
        "EHR-State-LinearProbe",
        str(args.seed),
        name,
    )
    torch.manual_seed(args.seed)
    evaluate_task(args=args, dataset_for=dataset_for, output=args.output or output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
