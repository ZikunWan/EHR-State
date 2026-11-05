"""One-token clinical answers over immutable, range-checked patient histories."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import Dataset


class GenerativeDataset(Dataset):
    def __init__(self, directory, *, split, max_events=4095, balanced=False, seed=42):
        self.directory = Path(directory)
        self.metadata = json.loads((self.directory / "complete.json").read_text())
        if split not in {"train", "val", "test"}:
            raise ValueError("Unknown generative split")
        records = np.load(self.directory / f"records_{split}.npz")
        self.records = {key: records[key] for key in records.files}
        self.offsets = np.load(self.directory / "offsets.npy", mmap_mode="r")
        self.arrays = {key: np.load(self.directory / f"{key}.npy", mmap_mode="r")
                       for key in ("embedding_ids", "native_ids", "times", "numeric_values",
                                   "numeric_mask", "type_ids", "query_times")}
        self.tasks = self.metadata["catalog"]["tasks"]
        self.max_events, self.balanced, self.seed, self.epoch = max_events, balanced, seed, 0
        self.groups = [np.flatnonzero(self.records["task_ids"] == i) for i in range(len(self.tasks))]
        if balanced and any(not len(group) for group in self.groups):
            raise ValueError("Every classification task needs training labels")

    def __len__(self):
        return len(self.records["labels"])

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def __getitem__(self, index):
        if self.balanced:
            group = self.groups[index % len(self.groups)]
            rng = np.random.default_rng([self.seed, self.epoch, index])
            index = int(group[rng.integers(len(group))])
        context = int(self.records["context_ids"][index])
        begin, end = map(int, self.offsets[context:context + 2])
        begin = max(begin, end - self.max_events)
        if end <= begin:
            raise ValueError("Empty legal classification history")
        sample = {key: value[begin:end].copy() for key, value in self.arrays.items()
                  if key != "query_times"}
        task = int(self.records["task_ids"][index])
        spec = self.tasks[task]
        sample.update(task_id=task, label=int(self.records["labels"][index]),
                      record_id=int(index), query_time=float(self.arrays["query_times"][context]),
                      answer_ids=spec["answer_token_ids"])
        return sample


class GenerativeCollator:
    def __init__(self, directory):
        self.path = Path(directory) / "embeddings.npy"
        self.embeddings = None

    def __call__(self, samples):
        if self.embeddings is None:
            self.embeddings = np.load(self.path, mmap_mode="r")
        lengths = np.asarray([len(s["times"]) + 1 for s in samples], dtype=np.int32)
        ends = lengths.cumsum()
        embedding_ids = np.concatenate([
            np.concatenate((s["embedding_ids"], np.zeros((1, 3), dtype=np.int32))) for s in samples
        ])
        native_ids = np.concatenate([
            np.concatenate((s["native_ids"], np.zeros((1, 3), dtype=np.int32))) for s in samples
        ])
        batch = {key: torch.as_tensor(native_ids[:, i].copy(), dtype=torch.long).unsqueeze(0)
                 for i, key in enumerate(("item_ids", "unit_ids", "value_text_ids"))}
        for i, key in enumerate(("item_emb", "unit_emb", "value_emb")):
            batch[key] = torch.from_numpy(self.embeddings[embedding_ids[:, i]].copy()).unsqueeze(0)
        for key in ("times", "numeric_values", "numeric_mask", "type_ids"):
            fill = [s["query_time"] if key == "times" else 0 for s in samples]
            values = np.concatenate([np.r_[s[key], value] for s, value in zip(samples, fill, strict=True)])
            batch[key] = torch.as_tensor(values, dtype=torch.long if key == "type_ids" else torch.float32).unsqueeze(0)
        batch.update(event_ids=torch.ones((1, int(ends[-1])), dtype=torch.long),
                     seq_mask=torch.ones((1, int(ends[-1])), dtype=torch.bool),
                     cu_seqlens=torch.tensor(np.r_[np.int32(0), ends], dtype=torch.int32),
                     packed_max_seqlen=torch.tensor(int(lengths.max()), dtype=torch.int32),
                     packed_query_positions=torch.tensor(ends - 1, dtype=torch.long),
                     task_ids=torch.tensor([s["task_id"] for s in samples]),
                     labels=torch.tensor([s["label"] for s in samples]),
                     record_ids=torch.tensor([s["record_id"] for s in samples]))
        width = max(len(s["answer_ids"]) for s in samples)
        ids = torch.zeros(len(samples), width, dtype=torch.long)
        mask = torch.zeros_like(ids, dtype=torch.bool)
        for i, sample in enumerate(samples):
            n = len(sample["answer_ids"])
            ids[i, :n] = torch.tensor(sample["answer_ids"])
            mask[i, :n] = True
        batch.update(answer_token_ids=ids, answer_mask=mask)
        return batch


@torch.no_grad()
def evaluate_generative(engine, loader):
    """All ranks run equal numbers of forwards; deduplicate sampler padding."""
    from sklearn.metrics import average_precision_score, roc_auc_score

    rows = []
    for batch in loader:
        batch = {key: value.to(engine.device, non_blocking=True) for key, value in batch.items()}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            # Labels are scoring data and never enter the prediction call.
            result = engine("generative", {k: v for k, v in batch.items() if k != "labels"})
        probabilities = result["logits"].softmax(-1).cpu().tolist()
        rows.extend(zip(batch["record_ids"].cpu().tolist(), batch["task_ids"].cpu().tolist(),
                        batch["labels"].cpu().tolist(), probabilities, strict=True))
    gathered = [None] * dist.get_world_size()
    dist.all_gather_object(gathered, rows)
    unique = {row[0]: row for rank_rows in gathered for row in rank_rows}
    tasks, all_losses, all_correct = {}, [], []
    for task_id, spec in enumerate(loader.dataset.tasks):
        selected = [row for row in unique.values() if row[1] == task_id]
        if not selected:
            continue
        n = len(spec["labels"])
        labels = np.asarray([row[2] for row in selected])
        probs = np.asarray([row[3][:n] for row in selected])
        loss = -np.log(probs[np.arange(len(labels)), labels].clip(1e-12))
        correct = probs.argmax(-1) == labels
        all_losses.extend(loss.tolist())
        all_correct.extend(correct.tolist())
        one_hot = np.eye(n)[labels]
        aucs, aps = [], []
        columns = [1] if n == 2 else list(range(n))
        for k in columns:
            y = labels == k
            if y.any() and (~y).any():
                aucs.append(float(roc_auc_score(y, probs[:, k])))
                aps.append(float(average_precision_score(y, probs[:, k])))
        tasks[f"{spec['dataset']}/{spec['task']}"] = dict(
            samples=len(labels), loss=float(loss.mean()), accuracy=float(correct.mean()),
            auroc=float(np.mean(aucs)) if aucs else None,
            auprc=float(np.mean(aps)) if aps else None,
            brier=float(((probs - one_hot) ** 2).sum(-1).mean()),
        )
    aucs = [t["auroc"] for t in tasks.values() if t["auroc"] is not None]
    return dict(generative_loss=float(np.mean(all_losses)),
                generative_accuracy=float(np.mean(all_correct)),
                generative_macro_auroc=float(np.mean(aucs)) if aucs else None,
                generative_samples=len(unique), generative_tasks=tasks)
