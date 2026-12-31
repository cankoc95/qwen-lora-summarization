# Two-GPU Lambda training

Use a two-H100 80 GB instance with persistent storage attached. Check the
current SSH address, available space and GPU processes before launching.
Allow at least 65 GB free for the Qwen3 weights alone, plus room for the
environment, data and logs. Each process loads one full replica.

From the local branch worktree, deploy the committed revision to a fresh
directory. Replace the host and mount with the actual instance values:

```bash
host=ubuntu@YOUR_INSTANCE_IP
run=/lambda/nfs/us-south-2-fs/qwen-lora-summarization/runs/$(git rev-parse --short HEAD)-$(date +%Y%m%d-%H%M%S)
ssh "$host" "nvidia-smi && df -h && mkdir -p $(dirname "$run") && mkdir '$run'" &&
  git archive HEAD | ssh "$host" "tar -x -C '$run'" &&
  ssh -t "$host" "cd '$run' && tmux new -s qwen-training"
```

Stop on any error. Inside tmux, with `uv` available, choose one preset:

```bash
export MODEL=Qwen/Qwen3-30B-A3B-Instruct-2507
# Alternative: export MODEL=Qwen/Qwen2.5-0.5B-Instruct
uv sync --locked --no-dev
QWEN_INTEGRATION=1 .venv/bin/python -m unittest -v
.venv/bin/python prepare_data.py
.venv/bin/python -c 'import torch; assert torch.cuda.device_count() == 2 and torch.cuda.is_bf16_supported()'
.venv/bin/python -c 'import os; from huggingface_hub import snapshot_download; snapshot_download(os.environ["MODEL"], allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja"])'
```

The integration tests use both published configs and tokenizers. The final
command caches the selected weights. Confirm all checks passed before starting
the full run. W&B defaults to offline; for live charts run `.venv/bin/wandb login`
and `export WANDB_MODE=online` first.

```bash
set -o pipefail
.venv/bin/torchrun --standalone --nproc_per_node=2 train_ddp.py --model "$MODEL" 2>&1 | tee train.log
```

Detach with Ctrl-B then D. Reattach with `tmux attach -t qwen-training`.
Monitor both GPUs with `watch -n 2 nvidia-smi`. For Qwen3 expect 13,369,344
trainable parameters. Check memory during backward, the first AdamW update
and paired generation. If training runs out of memory, try batch 1 and
accumulation 32 in the Qwen3 preset in a fresh run. For generation alone,
reduce `generation_batch_size`. Checkpoints contain adapters, not resume state.

After completion, read `checkpoints/best.txt` and verify `metrics.json` and
`validation.jsonl` in the selected epoch directory. From the original local shell:

```bash
best=$(ssh "$host" "cat '$run/checkpoints/best.txt'")
mkdir -p "results/$(basename "$run")"
scp -r "$host:$run/checkpoints/$best" "results/$(basename "$run")/"
```

Confirm the adapter and `training_config.json` are present locally and the
run is on persistent storage before terminating the instance.
