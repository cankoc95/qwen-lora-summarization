# qwen-lora-summarization

A minimal example project for fine-tuning a Qwen LoRA adapter for text summarization.

## Training with Weights & Biases

Run `uv sync` to install the locked dependencies. Training defaults to offline
tracking in `wandb/`. For live charts on a two-GPU machine:

```bash
uv run wandb login
WANDB_MODE=online uv run torchrun --standalone --nproc_per_node=2 train_ddp.py
```

Open the run URL printed by rank 0. The default project is
`qwen-lora-summarization`. Set `WANDB_PROJECT`, `WANDB_ENTITY` or `WANDB_NAME`
to customize the project, workspace or run name. Use `WANDB_MODE=disabled`
to skip tracking. To upload an offline run later, use
`uv run wandb sync wandb/offline-run-<timestamp>-<id>` before deleting the instance.

The x-axis counts optimizer updates across epochs. Each update logs
`train/loss`, `train/perplexity`, `train/learning_rate` and the gradient norm
before clipping (`train/grad_norm`). Every 50 updates within an epoch and at
epoch end, the full validation split supplies `eval/loss` and `eval/perplexity`.
Both losses average over supervised tokens across all workers. Training loss
covers the latest accumulation window. For a direct comparison, select
`train/loss` and `eval/loss` in the same W&B line panel.

The default experiment uses five epochs, a peak learning rate of `1e-4`
and two accumulation steps (64 dialogues per full update on two GPUs).
Validation at step zero measures the untrained adapter. `checkpoints/best.txt`
identifies the epoch checkpoint with the lowest end-of-epoch validation loss.
After training, both GPUs compare the original model and that adapter using
greedy decoding on the validation set. The selected checkpoint directory
contains `metrics.json` (mean ROUGE F1, empty rate and length) and
`validation.jsonl` for manual factual review. The test split stays untouched.

## License
MIT
