"""Model presets for SAMSum fine-tuning. Runtime device and rank come from torchrun."""

from dataclasses import dataclass


QWEN_2_5_0_5B = "Qwen/Qwen2.5-0.5B-Instruct"
QWEN_3_30B_A3B = "Qwen/Qwen3-30B-A3B-Instruct-2507"


@dataclass(frozen=True)
class TrainingConfig:
    model_name: str
    per_gpu_batch_size: int
    grad_accumulation_steps: int
    max_seq_len: int = 1280
    num_epochs: int = 3
    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    warmup_fraction: float = 0.05
    eval_interval: int = 50  # Optimizer updates within each epoch.
    generation_batch_size: int = 2
    gradient_checkpointing: bool = False
    attn_implementation: str | None = None

    def effective_batch_size(self, world_size: int) -> int:
        return self.per_gpu_batch_size * world_size * self.grad_accumulation_steps


QWEN_2_5_TRAINING_CONFIG = TrainingConfig(
    model_name=QWEN_2_5_0_5B,
    per_gpu_batch_size=16,
    grad_accumulation_steps=2,
    num_epochs=5,
    generation_batch_size=16,
)

QWEN_3_TRAINING_CONFIG = TrainingConfig(
    model_name=QWEN_3_30B_A3B,
    per_gpu_batch_size=2,
    grad_accumulation_steps=16,
    num_epochs=3,
    generation_batch_size=2,
    gradient_checkpointing=True,
    attn_implementation="sdpa",
)
