# Dialogue summarization with Qwen and LoRA

Fine-tune [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)
or [Qwen3-30B-A3B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-30B-A3B-Instruct-2507)
on [SAMSum](https://huggingface.co/datasets/knkarthick/samsum) using Hugging Face
PEFT and a handwritten PyTorch training loop. The adapter learns to turn a chat
into a short, third-person summary while the original model weights stay frozen.

On Qwen2.5, training **8.8 million parameters (1.75% of the model)** raised ROUGE-L from
**23.33 to 37.51** on 818 validation dialogues with the current prompt.
The average summary shrank from 52 words to 20, close to the human references.

[Results](#results) · [Quick start](#quick-start) · [Use the adapter](#use-the-adapter) · [Training mechanics](#training-mechanics) · [Experiment tracking](#experiment-tracking)

## Results

These results cover Qwen2.5 only. We trained two adapters with the same hyperparameters and different prompts.
Each row compares a model with the human reference summaries. The base model
and its corresponding adapter received the same prompt at inference.

| Prompt | Model | Validation loss ↓ | ROUGE-1 ↑ | ROUGE-2 ↑ | ROUGE-L ↑ | Words per summary |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Original | Base | 1.8241 | 34.76 | 11.47 | 25.90 | 43.30 |
| Original | LoRA, epoch 2 | 1.3281 | 47.15 | 20.92 | 37.56 | 19.89 |
| Minimal (current) | Base | 1.7968 | 31.95 | 9.91 | 23.33 | 52.10 |
| Minimal (current) | LoRA, epoch 2 | 1.3282 | 47.42 | 20.52 | 37.51 | 19.69 |

The original prompt included a system instruction asking for brief, clear summaries.
The current prompt leaves the system message empty and puts the instruction
`Summarize the following conversation:` before the dialogue in the user message.

**What changed?** The shorter prompt reduced the base model's ROUGE scores, but
the two trained adapters finished within 0.41 points of each other on all three
metrics. Paired 95% bootstrap intervals included zero for all three differences
(10,000 resamples). Both runs reached their lowest validation loss at epoch 2,
then validation loss rose through epoch 5.

**How to read the scores:** These are validation results, averaged per dialogue
using stemmed ROUGE F1 × 100, greedy decoding and a 100-token generation limit.
The same validation split selected the checkpoints. The 819-example test split
remains unused. ROUGE measures text overlap; inspect the generated summaries
for errors such as assigning an action to the wrong speaker.

Training curves: [Original prompt](https://forge.coreweave.com/wandb/cankoc/qwen-lora-summarization/runs/iece6gdm) · [Minimal prompt](https://forge.coreweave.com/wandb/cankoc/qwen-lora-summarization/runs/xomw5h9h)

## Quick start

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and use
Python 3.11 or newer. Run these commands from the repository root:

```bash
uv sync --locked
uv run python -m unittest
uv run python prepare_data.py
```

The CPU tests cover both presets, tiny local models, adapter reloads and gradient accumulation with unequal target lengths and a
partial final batch. `prepare_data.py` downloads SAMSum into `data/`. The first
training run also downloads Qwen from Hugging Face.

Choose **one** launch command. The reference runs used two NVIDIA H100 80 GB
GPUs with BF16 and NCCL:

```bash
uv run torchrun --standalone --nproc_per_node=2 train_ddp.py --model Qwen/Qwen2.5-0.5B-Instruct
# Or:
uv run torchrun --standalone --nproc_per_node=2 train_ddp.py --model Qwen/Qwen3-30B-A3B-Instruct-2507
```

Omitting `--model` selects Qwen2.5. See the [Lambda runbook](docs/RUNBOOK.md)
for isolated runs and preflight checks.

For a single device, the script selects CUDA, Apple MPS or CPU automatically:

```bash
uv run python train_ddp.py
```

The default settings target the H100s. On some Macs, MPS generation can exceed
Metal's 4 GiB limit for a single array. The inference example below uses CPU on
Macs. For local training experiments, start with `per_gpu_batch_size = 1` in
the Qwen2.5 preset in [`config.py`](config.py). You can also pass `subset_size` to both
`SamSumDataset` constructors to run a small experiment.

> **Before repeating a run:** Move the existing `checkpoints/` directory or
> change `checkpoint_dir` in `train_ddp.py`. The script reuses epoch filenames.
> A new W&B run name alone won't protect previous checkpoints.

## Use the adapter

Training saves an adapter and tokenizer after each epoch. `checkpoints/best.txt`
contains the directory name of the checkpoint with the lowest end-of-epoch
validation loss. The adapter needs the original Qwen weights. The repository
doesn't bundle trained weights or optimizer state.

After training, run this example from the repository root in the project environment:

```python
from pathlib import Path

import torch
from peft import PeftConfig, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from inference_utils import summarize

root = Path("checkpoints")
best = root / (root / "best.txt").read_text().strip()
device = "cuda" if torch.cuda.is_available() else "cpu"

tokenizer = AutoTokenizer.from_pretrained(best)
base = AutoModelForCausalLM.from_pretrained(
    PeftConfig.from_pretrained(str(best)).base_model_name_or_path,
    dtype="auto" if device == "cuda" else torch.float32, device_map={"": device},
)
model = PeftModel.from_pretrained(base, best).to(device).eval()

dialogue = "Ada: Can we meet at noon?\nMax: Yes, see you then."
with model.disable_adapter():
    print("Base:", summarize(model, tokenizer, dialogue, device))
print("LoRA:", summarize(model, tokenizer, dialogue, device))
```

For the full comparison, open these files in the selected checkpoint directory:

- `metrics.json` — ROUGE F1 on a 0–1 scale, empty output rate and mean word count.
- `validation.jsonl` — one dialogue per line with `reference`, `base` and `adapter` summaries.

## Training mechanics

[`config.py`](config.py) pairs immutable `TrainingConfig` and `LoRAConfig` presets
by model ID. Each epoch directory includes `training_config.json` with both presets
and runtime settings. Both use rank 16 and 64 examples per full two-GPU update.

| Model | Batch/GPU × accumulation | Epochs | Generation batch | Targets | Trainable |
| --- | --- | --- | --- | --- | --- |
| Qwen2.5 | 16 × 2 | 5 | 16 | Attention + MLP | 8,798,208 |
| Qwen3 Instruct 2507 | 2 × 16 | 3 | 2 | Attention only | 13,369,344 |

Qwen3 routes each token to 8 of 128 experts per layer. Each DDP rank holds
all 30.53B base parameters (56.87 GiB in BF16). Adapting Q/K/V/O across
48 layers leaves experts and routers frozen. SDPA and non-reentrant gradient
checkpointing help limit activation memory. Peak usage on H100 remains unverified.
This non-thinking checkpoint uses the existing prompt without thinking flags.

The reference settings and update counts below describe Qwen2.5.

| Setting | Reference run |
| --- | --- |
| LoRA | Rank 16, alpha 32, dropout 0.05, no trainable biases |
| Target projections | Attention: `q_proj`, `k_proj`, `v_proj`, `o_proj`; MLP: `gate_proj`, `up_proj`, `down_proj` |
| Optimizer | AdamW, peak LR `1e-4`, weight decay `0.01`, gradient norm limit `1.0` |
| Schedule | 5% linear warmup, then cosine decay over 5 epochs |
| Context | Up to 1,280 tokens, dynamically padded per batch |
| Full update | 16 dialogues per GPU × 2 GPUs × 2 microbatches = 64 dialogues |

Follow one example through the code:

1. **Build the prompt.** [`SamSumDataset.get_example()`](dataset.py) supplies
   the same messages to training, [inference](inference_utils.py) and
   [evaluation](compare_summaries.py). An explicit empty system message keeps
   Qwen's template from inserting its default instructions.
2. **Mask the labels.** `__getitem__()` sets the prompt labels to `-100`.
   `collate_fn()` does the same for padding. The model can attend to the
   conversation while only the assistant response contributes to the loss.
3. **Accumulate by token.** `train_one_epoch()` multiplies each mean loss by
   its supervised token count before backpropagation. DDP synchronizes on the
   last microbatch of each window. Since DDP averages gradients across workers,
   multiplying by `world_size / global_target_tokens` gives every target token
   equal weight. The loop then clips gradients and updates the adapter.
4. **Count optimizer updates.** With 14,731 training examples, the distributed
   sampler assigns 7,366 examples to each GPU, repeating one example. Each rank
   processes 461 microbatches. The last partial window still produces an update:
   `ceil(461 / 2) × 5 = 1,155` optimizer and scheduler steps.
5. **Select and compare.** `evaluate()` measures token-weighted validation loss
   before training, every 50 updates within each epoch and at epoch end.
   After training, [`compare_summaries.py`](compare_summaries.py) generates
   paired summaries with the selected adapter disabled and enabled.

## Experiment tracking

Weights & Biases runs **offline by default** in `wandb/`. For live charts, log
in and launch training with online tracking:

```bash
uv run wandb login
WANDB_MODE=online WANDB_NAME=minimal-r16 \
  uv run torchrun --standalone --nproc_per_node=2 train_ddp.py
```

Rank 0 logs one run for the whole job. The x-axis counts optimizer updates.
`train/loss` covers the latest accumulation window; `eval/loss` covers the
validation split. Both have corresponding perplexity curves. `train/grad_norm`
is measured before clipping, and `train/learning_rate` records the rate used
for that update. `train/tokens_per_second` counts global supervised tokens
over the accumulation window (`train/step_time_seconds`), excluding validation.
`gpu/peak_allocated_gib` and `gpu/peak_reserved_gib` are cumulative PyTorch
peaks on rank zero sampled at updates. Monitor both devices separately for
total GPU usage, including NCCL and generation.

Set `WANDB_PROJECT` or `WANDB_ENTITY` to choose a destination, or use
`WANDB_MODE=disabled` to skip tracking. To upload an offline run later, run
`uv run wandb sync wandb/offline-run-<timestamp>-<id>` with its actual path.

## License

MIT
