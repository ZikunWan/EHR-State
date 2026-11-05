"""Wait for external evaluation, measure ZeRO-2 capacity, then pretrain from scratch."""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import time

import yaml


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2) + "\n")


def alive(pid):
    try:
        # A detached child can briefly remain as a zombie after completing.
        return Path(f"/proc/{pid}/stat").read_text().split(") ", 1)[1][0] != "Z"
    except FileNotFoundError:
        return False


def evaluation_state(folder, launch):
    missing = [w for w in launch["workers"] if not (folder / f"gpu{w['gpu']}.complete.json").exists()]
    if any(not alive(w["pid"]) for w in missing):
        raise RuntimeError("An evaluation worker ended without its completion receipt")
    return not missing


def safe_capacity(record, limit=75.0):
    return (record["exit_code"] == 0 and record["steps"] >= 6
            and record["finite_losses"] and 0 < record["peak_reserved_gib"] <= limit)


def run_logged(command, log, environment, cwd, timeout=None):
    with Path(log).open("wb") as handle:
        child = subprocess.Popen(command, cwd=cwd, env=environment, stdout=handle,
                                 stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                 start_new_session=True)
    try:
        return child.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        os.killpg(child.pid, signal.SIGTERM)
        try:
            child.wait(timeout=30)
        except subprocess.TimeoutExpired:
            os.killpg(child.pid, signal.SIGKILL)
            child.wait()
        return 124


def probe(config):
    # Use the production optimizer and all four losses; skip only profiling I/O.
    import ehr_state.training.zero_ntp as zero
    from ehr_state.training.pretrain import main
    zero._export_model = lambda *args, **kwargs: None
    zero.ZeroNTPTrainer.save_checkpoint = lambda self: None
    return main(["--config", str(config)])


def verify_evaluation(folder, launch, root):
    import numpy as np
    import torch
    from sklearn.metrics import roc_auc_score
    cache_names = {"ehrshot": "downstream_code_age_days_units_v2_icdo3_care_site", "renji": "downstream_age_days"}
    summary = {}
    for dataset, cache_name in cache_names.items():
        cache = torch.load(root / "input/cache" / dataset / cache_name / "downstream.pt", map_location="cpu", weights_only=False)
        columns, specs = cache["test"]["columns"], cache["metadata"]["task_specs"]
        task_ids, labels = np.asarray(columns["task_id"]), np.asarray(columns["label"])
        tasks = [t for worker in launch["workers"] for t in worker["tasks"] if t["dataset"] == dataset]
        summary[dataset] = {}
        for task in tasks:
            directory = root / "outputs" / dataset / "EHR-State-Post-ZeroShot/42" / task["task"]
            result = json.loads((directory / "metrics/metrics.json").read_text())
            protocol = result["protocol"]
            if protocol["pretrained_sha256"] != launch["weight_sha256"] or protocol["optimizer_steps"] != 0 or not protocol["projection"]:
                raise ValueError("Evaluation used the wrong checkpoint or adaptation protocol")
            task_id = next(i for i, s in enumerate(specs) if s["name"] == task["task"])
            with np.load(directory / "predictions.npz") as arrays:
                indices, y, p = [arrays[k] for k in ["source_test_record_indices", "labels", "probabilities"]]
            if len(np.unique(indices)) != len(indices) or not np.all(task_ids[indices] == task_id) or not np.array_equal(y, labels[indices]):
                raise ValueError("Prediction record IDs or labels do not match the fixed test cache")
            if result["requested"] != task["test_records"] or result["n"] + result["empty_histories_skipped"] != task["test_records"]:
                raise ValueError("Full test coverage is incomplete")
            if not np.isfinite(p).all() or not np.allclose(p.sum(1), 1, atol=1e-5):
                raise ValueError("Invalid probabilities")
            auc = None
            if len(np.unique(y)) == p.shape[1]:
                auc = float(roc_auc_score(y, p[:, 1])) if p.shape[1] == 2 else float(roc_auc_score(y, p, average="macro", multi_class="ovr"))
            if (auc is None) != (result["auroc"] is None) or (auc is not None and abs(auc-result["auroc"]) > 1e-10):
                raise ValueError("Saved AUROC does not reproduce")
            summary[dataset][task["task"]] = {k: result[k] for k in ["n", "empty_histories_skipped", "metric", "auroc", "accuracy"]}
        del cache
    write_json(folder / "verified_results.json", dict(weight_sha256=launch["weight_sha256"], tasks=sum(map(len, summary.values())), results=summary))
    return summary


def wait_for_idle():
    while True:
        rows = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"], text=True)
        if not rows.strip():
            return
        time.sleep(15)


def queue(plan_path):
    plan = json.loads(plan_path.read_text())
    root, folder = Path(plan["root"]), plan_path.parent
    if (folder / "paused_by_user.json").exists():
        write_json(folder / "status.json", dict(status="paused_by_user", reason="Explicit resume required"))
        return 0
    dependency = plan.get("preprocessing_dependency")
    if dependency:
        write_json(folder / "status.json", dict(status="waiting_for_preprocessing", completion=dependency["completion"]))
        while not Path(dependency["completion"]).exists():
            if not alive(dependency["pid"]):
                raise RuntimeError("Preprocessing ended without its completion receipt")
            time.sleep(15)
    evaluation = Path(plan["evaluation_folder"])
    launch = json.loads((evaluation / "launch.json").read_text())
    write_json(folder / "status.json", dict(status="waiting_for_evaluation", evaluation_tasks=launch["tasks"]))
    while not evaluation_state(evaluation, launch):
        time.sleep(30)
    verify_evaluation(evaluation, launch, root)
    wait_for_idle()
    environment = os.environ.copy()
    environment.update(plan["environment"])
    environment.pop("CUDA_VISIBLE_DEVICES", None)
    training = yaml.safe_load(Path(plan["training_config"]).read_text())
    results, lower, upper, tokens = [], 0, None, 32768
    while True:
        configuration = json.loads(json.dumps(training))
        configuration["training"].update(max_tokens_per_gpu=tokens, max_steps=6, log_every=1,
                                         checkpoint_every=1000000000, spread_finite_auxiliary=False)
        configuration["validation"]["enabled"] = False
        configuration["wandb"]["enabled"] = False
        output = folder / f"probe_{tokens}"
        configuration["output"]["run_dir"] = str(output)
        path = folder / f"probe_{tokens}.yaml"
        path.write_text(yaml.safe_dump(configuration, sort_keys=False))
        command = [plan["deepspeed"], "--master_port", str(29680+len(results)), "--include", "localhost:0,1,2,3,4,5,6,7", "--no_local_rank", str(Path(__file__).resolve()), "--probe-config", str(path)]
        write_json(folder / "status.json", dict(status="profiling", tokens_per_gpu=tokens))
        code = run_logged(command, folder / f"probe_{tokens}.log", environment, root / "code", timeout=1800)
        records = []
        if (output / "train_losses.jsonl").exists():
            records = [json.loads(line) for line in (output / "train_losses.jsonl").read_text().splitlines()]
        result = dict(tokens_per_gpu=tokens, exit_code=code, steps=len(records),
            finite_losses=bool(records) and all(math.isfinite(x["loss"]) for x in records),
            peak_reserved_gib=max((x.get("peak_reserved_gib", 0.) for x in records), default=0.),
            peak_allocated_gib=max((x.get("peak_allocated_gib", 0.) for x in records), default=0.))
        results.append(result)
        write_json(folder / "capacity.json", dict(results=results, safe_reserved_limit_gib=75.0))
        wait_for_idle()
        if safe_capacity(result):
            lower = tokens
            if result["peak_reserved_gib"] >= 70 or tokens >= 131072:
                break
        else:
            # Non-OOM failures are implementation/data failures, not a capacity result.
            log = (folder / f"probe_{tokens}.log").read_text(errors="replace").lower()
            if code and not any(x in log for x in ("out of memory", "outofmemoryerror")):
                raise RuntimeError(f"Capacity test failed for a reason other than OOM: {tokens}")
            upper = tokens
            if tokens <= int(configuration["pretraining"]["context_events"]):
                break
        if upper is None:
            tokens += 16384
        elif upper-lower > 8192:
            tokens = ((lower+upper)//2)//8192*8192
        else:
            break
    candidates = [r for r in results if safe_capacity(r)]
    if not candidates:
        raise RuntimeError("No safe token budget passed the real multi-objective check")
    selected = max(candidates, key=lambda x: x["tokens_per_gpu"])
    training["training"]["max_tokens_per_gpu"] = selected["tokens_per_gpu"]
    Path(plan["training_config"]).write_text(yaml.safe_dump(training, sort_keys=False))
    # Formal training starts afresh; capacity-test optimization is never resumed.
    write_json(folder / "status.json", dict(status="pretraining", selected_capacity=selected, model=plan["model_parameters"], epochs=5))
    command = [plan["deepspeed"], "--master_port", "29701", "--include", "localhost:0,1,2,3,4,5,6,7", "--no_local_rank", plan["pretraining_entrypoint"], "--config", plan["training_config"]]
    code = run_logged(command, folder / "train.log", environment, root / "code")
    done = Path(training["output"]["run_dir"]) / "complete.json"
    write_json(folder / "status.json", dict(status="complete" if code == 0 and done.exists() else "failed", exit_code=code, selected_capacity=selected))
    return code


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--plan", type=Path)
    group.add_argument("--probe-config", type=Path)
    arguments = parser.parse_args()
    if arguments.probe_config:
        raise SystemExit(probe(arguments.probe_config))
    try:
        raise SystemExit(queue(arguments.plan))
    except Exception as error:
        write_json(arguments.plan.parent / "status.json", dict(status="failed", error=str(error)))
        raise
