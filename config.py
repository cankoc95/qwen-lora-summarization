"""Model presets for SAMSum fine-tuning. Runtime device and rank come from torchrun."""

import argparse
from dataclasses import dataclass

from peft import LoraConfig as PeftLoraConfig, TaskType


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


ATTENTION_MODULES = ("q_proj", "k_proj", "v_proj", "o_proj")
MLP_MODULES = ("gate_proj", "up_proj", "down_proj")


@dataclass(frozen=True)
class LoRAConfig:
    target_modules: tuple[str, ...]
    r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    bias: str = "none"

    @property
    def scaling(self) -> float:
        return self.lora_alpha / self.r

    def to_peft_config(self) -> PeftLoraConfig:
        return PeftLoraConfig(
            r=self.r,
            lora_alpha=self.lora_alpha,
            lora_dropout=self.lora_dropout,
            bias=self.bias,
            task_type=TaskType.CAUSAL_LM,
            target_modules=list(self.target_modules),
        )


QWEN_2_5_LORA_CONFIG = LoRAConfig(target_modules=ATTENTION_MODULES + MLP_MODULES)
# On Qwen3 the MLP names match all 128 experts in each of 48 layers.
QWEN_3_LORA_CONFIG = LoRAConfig(target_modules=ATTENTION_MODULES)


MODEL_CONFIGS = {
    QWEN_2_5_0_5B: (QWEN_2_5_TRAINING_CONFIG, QWEN_2_5_LORA_CONFIG),
    QWEN_3_30B_A3B: (QWEN_3_TRAINING_CONFIG, QWEN_3_LORA_CONFIG),
}


def get_model_configs(model_name: str) -> tuple[TrainingConfig, LoRAConfig]:
    try:
        return MODEL_CONFIGS[model_name]
    except KeyError:
        raise ValueError(
            f"Unsupported model: {model_name}. Choose from: {', '.join(MODEL_CONFIGS)}"
        ) from None


def parse_configs(argv=None) -> tuple[TrainingConfig, LoRAConfig]:
    parser = argparse.ArgumentParser(description="Train a Qwen LoRA adapter on SAMSum.")
    parser.add_argument(
        "--model", choices=tuple(MODEL_CONFIGS), default=QWEN_2_5_0_5B,
        help="Hugging Face model ID selecting both presets (default: %(default)s)",
    )
    return get_model_configs(parser.parse_args(argv).model)
