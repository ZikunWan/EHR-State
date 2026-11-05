"""Small frozen-backbone probe with an independent semantic projection per task."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, roc_auc_score

from ehr_state.training.direct_cosine import digest, exact_history, frozen_bundle, stratified_indices
from ehr_state.training.ntp import collate_sequences


def metrics(features, labels, prototypes, projection=None):
    with torch.no_grad():
        values = features if projection is None else projection(features)
        cosine = F.normalize(values.float(), dim=-1) @ prototypes.T
        probabilities = F.softmax(cosine / 0.07, dim=-1).cpu().numpy()
    y = labels.cpu().numpy()
    auc = None
    if len(np.unique(y)) == probabilities.shape[1]:
        auc = float(roc_auc_score(y, probabilities[:, 1])) if probabilities.shape[1] == 2 else float(roc_auc_score(y, probabilities, multi_class="ovr", average="macro"))
    return {"auroc": auc, "accuracy": float(accuracy_score(y, probabilities.argmax(-1)))}, probabilities


def run(args):
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    cache, semantic, model, mapping, checkpoint, appended = frozen_bundle(args.root, args.weights, args.dataset, args.max_events)
    device = next(model.parameters()).device
    rng = np.random.default_rng(args.seed)
    report = dict(dataset=args.dataset, seed=args.seed, pretrained_sha256=digest(checkpoint),
        encoder_frozen=True, label_vectors_frozen=True, trainable="independent 768-to-768 affine projection per task",
        initialization="identity weight and zero bias", learning_rate=args.learning_rate, epochs=args.epochs,
        selection="Best validation AUROC, then validation CE; test used once after selection",
        max_events=args.max_events, full_benchmark=False, results={})
    for name in args.tasks:
        task_id = next(i for i, spec in enumerate(cache["metadata"]["task_specs"]) if spec["name"] == name)
        spec = cache["metadata"]["task_specs"][task_id]
        prototypes = F.normalize(torch.stack([semantic[k] for k in spec["prototype_keys"]]).to(device).float(), dim=-1)
        previous = args.root / "outputs" / args.dataset / "EHR-State-100M-ZeroShot" / str(args.seed) / name / "predictions.npz"
        reference = np.load(previous)
        out = args.root / "outputs" / args.dataset / "EHR-State-100M-Projection" / str(args.seed) / name
        out.mkdir(parents=True, exist_ok=True)
        features = {}
        for split, limit in [("train", args.train_samples), ("validation", args.val_samples), ("test", len(reference["labels"]))]:
            columns = cache[split]["columns"]
            y = np.asarray(columns["label"], dtype=np.int64)
            selected = reference["source_test_record_indices"] if split == "test" else stratified_indices(np.flatnonzero(np.asarray(columns["task_id"]) == task_id), y, limit, rng)
            chunks, kept = [], []
            for start in range(0, len(selected), args.batch_size):
                samples, ids = [], []
                for index in selected[start:start + args.batch_size]:
                    record = {k: v[int(index)] for k, v in columns.items()}
                    try:
                        sample = exact_history(cache["sequences"][int(record["sequence_index"])], record, args.max_events)
                    except ValueError as error:
                        if "Empty history" not in str(error) or split == "test":
                            raise
                        continue
                    for key in ["item_ids", "unit_ids", "value_text_ids"]:
                        sample[key] = mapping[np.asarray(sample[key], dtype=np.int64)]
                    samples.append(sample)
                    ids.append(int(index))
                if not samples:
                    continue
                batch = {k: v.to(device) for k, v in collate_sequences(samples).items()}
                with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                    pooled = model.pooled(batch)
                chunks.append(pooled.float().cpu())
                kept.extend(ids)
            features[split] = dict(states=torch.cat(chunks), labels=torch.tensor(y[kept]), indices=np.asarray(kept))
            print(json.dumps(dict(task=name, stage="frozen_features", split=split, n=len(kept))), flush=True)
        torch.save(features, out / "features.pt")
        # Features are detached ordinary tensors; no encoder graph is retained.
        train_x = features["train"]["states"].to(device)
        train_y = features["train"]["labels"].to(device)
        val_x = features["validation"]["states"].to(device)
        val_y = features["validation"]["labels"].to(device)
        projection = torch.nn.Linear(768, 768, device=device)
        with torch.no_grad():
            projection.weight.copy_(torch.eye(768, device=device))
            projection.bias.zero_()
        optimizer = torch.optim.AdamW(projection.parameters(), lr=args.learning_rate, weight_decay=0.01)
        best_key = (-float("inf"), -float("inf"))
        history = []
        for epoch in range(args.epochs + 1):
            if epoch:
                projection.train()
                order = torch.randperm(len(train_x), device=device)
                for ids in order.split(64):
                    logits = F.normalize(projection(train_x[ids]).float(), dim=-1) @ prototypes.T / 0.07
                    loss = F.cross_entropy(logits, train_y[ids])
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    optimizer.step()
            projection.eval()
            val_metrics, _ = metrics(val_x, val_y, prototypes, projection)
            with torch.no_grad():
                val_logits = F.normalize(projection(val_x).float(), dim=-1) @ prototypes.T / 0.07
                val_loss = float(F.cross_entropy(val_logits, val_y))
            key = (val_metrics["auroc"] if val_metrics["auroc"] is not None else -float("inf"), -val_loss)
            history.append(dict(epoch=epoch, val_loss=val_loss, **val_metrics))
            if key > best_key:
                best_key = key
                torch.save(dict(projection=projection.state_dict(), epoch=epoch, validation=history[-1], pretrained_sha256=report["pretrained_sha256"]), out / "checkpoint_best.pt")
        saved = torch.load(out / "checkpoint_best.pt", map_location=device, weights_only=False)
        projection.load_state_dict(saved["projection"])
        test_x = features["test"]["states"].to(device)
        test_y = features["test"]["labels"].to(device)
        baseline, baseline_probs = metrics(test_x, test_y, prototypes)
        if not np.array_equal(features["test"]["indices"], reference["source_test_record_indices"]) or not np.allclose(baseline_probs, reference["probabilities"], atol=1e-6):
            raise ValueError("Frozen inputs or baseline scores changed from the direct-cosine run")
        fitted, probabilities = metrics(test_x, test_y, prototypes, projection)
        result = dict(train_n=len(train_x), validation_n=len(val_x), test_n=len(test_x), best_epoch=saved["epoch"],
            baseline_auroc=baseline["auroc"], projection_auroc=fitted["auroc"], accuracy=fitted["accuracy"],
            trainable_parameters=sum(p.numel() for p in projection.parameters()),
            encoder_trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
            same_test_records=True, baseline_reproduced=True, metric="AUROC" if spec.get("binary") else "macro AUROC")
        (out / "metrics").mkdir(exist_ok=True)
        (out / "metrics/metrics.json").write_text(json.dumps(result, indent=2))
        (out / "head_training.json").write_text(json.dumps(history, indent=2))
        np.savez(out / "predictions.npz", source_test_record_indices=features["test"]["indices"], labels=test_y.cpu().numpy(), probabilities=probabilities)
        report["results"][name] = result
        print(json.dumps(dict(task=name, **result)), flush=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--dataset", required=True, choices=["ehrshot", "renji"])
    p.add_argument("--tasks", nargs="+", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-events", type=int, default=16384)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--train-samples", type=int, default=512)
    p.add_argument("--val-samples", type=int, default=128)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--learning-rate", type=float, default=1e-3)
    run(p.parse_args())


if __name__ == "__main__":
    main()
