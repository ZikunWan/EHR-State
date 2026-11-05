"""Short real multi-objective runs with separate NTP/auxiliary wall timings."""
import argparse
import time

import torch

from ehr_state.training.joint import JointTrainer
from ehr_state.training.pretrain import main
from ehr_state.training import zero_ntp
from ehr_state.training import pretrain


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--stress-vr-history", type=int, default=0,
                        help="Capacity test only: expand every VR history to this length")
    args = parser.parse_args()
    if args.stress_vr_history:
        original_collate = pretrain.collate_packed_ranking

        def maximum_context_collate(groups):
            expanded = []
            for group in groups:
                samples = []
                for sample in group["samples"]:
                    indices = torch.linspace(0, len(sample["event_ids"])-1,
                                             args.stress_vr_history).long()
                    result = dict(sample)
                    for field in ("event_ids", "item_ids", "unit_ids", "value_text_ids",
                                  "type_ids", "times", "numeric_values", "numeric_mask"):
                        result[field] = torch.as_tensor(sample[field])[indices]
                    samples.append(result)
                expanded.append(dict(group, samples=samples))
            return original_collate(expanded)

        pretrain.collate_packed_ranking = maximum_context_collate
    timings = {}
    original_auxiliary = JointTrainer._deepspeed_objective_step
    original_log = zero_ntp.ZeroNTPTrainer._log_record

    def measured_auxiliary(self, *args, **kwargs):
        torch.cuda.synchronize()
        started = time.perf_counter()
        result = original_auxiliary(self, *args, **kwargs)
        torch.cuda.synchronize()
        timings["auxiliary_seconds"] = time.perf_counter() - started
        return result

    def measured_log(self, prefix, record):
        if prefix == "train":
            record.update(timings)
            record["ntp_and_synchronization_seconds"] = record["elapsed_seconds"] - timings.get("auxiliary_seconds", 0.)
        return original_log(self, prefix, record)

    JointTrainer._deepspeed_objective_step = measured_auxiliary
    zero_ntp.ZeroNTPTrainer._log_record = measured_log
    zero_ntp.ZeroNTPTrainer.save_checkpoint = lambda self: None
    zero_ntp._export_model = lambda *args, **kwargs: None
    raise SystemExit(main(["--config", args.config]))
