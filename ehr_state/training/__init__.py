"""Training entry points."""


def deepspeed_config(zero_stage: int) -> dict:
    if zero_stage not in (2, 3):
        raise ValueError("zero_stage must be 2 or 3")
    return {
        "bf16": {"enabled": True},
        "train_micro_batch_size_per_gpu": "auto",
        "train_batch_size": "auto",
        "gradient_accumulation_steps": "auto",
        "gradient_clipping": "auto",
        "zero_optimization": {
            "stage": zero_stage,
            "stage3_gather_16bit_weights_on_model_save": zero_stage == 3,
        },
    }
