"""Fine-tune a Qwen LoRA adapter on SAMSum with optional PyTorch DDP."""

import json
import math
import os
from contextlib import nullcontext
from dataclasses import asdict
from functools import partial
from pathlib import Path
from time import perf_counter

import torch
import torch.distributed as dist
from peft import get_peft_model
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader, DistributedSampler
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

from compare_summaries import generate_pairs, save_comparison
from config import LoRAConfig, TrainingConfig, parse_configs
from dataset import SamSumDataset, collate_fn


script_dir = Path(__file__).parent.resolve()
data_dir = script_dir / "data"
checkpoint_dir = script_dir / "checkpoints"


def setup_device():
    # torchrun assigns one process per GPU. Select it before initializing NCCL.
    if "RANK" in os.environ:
        device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
        torch.cuda.set_device(device)
        dist.init_process_group(backend="nccl")
    elif torch.cuda.is_available():
        device = torch.device("cuda", 0)
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    dtype = torch.float32
    if device.type == "cuda":
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return device, dtype


def experiment_config(config, lora_config, dtype, world_size):
    return {
        **asdict(config), "lora": asdict(lora_config),
        "world_size": world_size, "dtype": str(dtype).removeprefix("torch."),
        "effective_batch_size": config.effective_batch_size(world_size),
    }


def checkpoint_path(config, epoch):
    slug = config.model_name.split("/")[-1].lower()
    return checkpoint_dir / f"{slug}-samsum-lora-ddp-epoch{epoch}"


def tracking_run(config, lora_config, dtype, world_size):
    # All ranks participate in metric reduction, but only rank zero writes to W&B.
    if (dist.is_initialized() and dist.get_rank() != 0) or os.getenv("WANDB_MODE") == "disabled":
        return nullcontext()

    import wandb
    return wandb.init(
        project=os.getenv("WANDB_PROJECT", "qwen-lora-summarization"),
        mode=os.getenv("WANDB_MODE", "offline"),
        config={
            **experiment_config(config, lora_config, dtype, world_size),
            # Keep the original dashboard fields for comparisons with earlier runs.
            "model": config.model_name, "dataset": "knkarthick/samsum",
            "epochs": config.num_epochs, "scheduler": "cosine",
            "lora_rank": lora_config.r, "lora_alpha": lora_config.lora_alpha,
            "lora_dropout": lora_config.lora_dropout, "target_modules": sorted(lora_config.target_modules),
        },
    )


def record_loss(totals, loss, labels):
    # Qwen averages over supervised tokens after shifting labels. Undo that mean
    # for reporting so short summaries don't get more weight per token.
    tokens = (labels[:, 1:] != -100).sum()
    totals[0] += loss.detach().float() * tokens
    totals[1] += tokens
    return tokens


def global_loss(totals):
    if dist.is_initialized():
        dist.all_reduce(totals, op=dist.ReduceOp.SUM)
    return (totals[0] / totals[1]).item()


@torch.no_grad()
def evaluate(model, val_data_loader, device):
    """Measure token-weighted validation loss across all ranks."""
    model.eval()
    totals = torch.zeros(2, device=device)
    for batch in val_data_loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        record_loss(totals, model(**batch).loss, batch["labels"])

    model.train()
    return global_loss(totals)


def get_scheduler(config: TrainingConfig, training_data_loader, optimizer):
    updates_per_epoch = math.ceil(len(training_data_loader) / config.grad_accumulation_steps)
    num_training_steps = updates_per_epoch * config.num_epochs
    num_warmup_steps = int(config.warmup_fraction * num_training_steps)
    return get_cosine_schedule_with_warmup(optimizer, num_warmup_steps, num_training_steps)


def train_one_epoch(model, optimizer, scheduler, train_data_loader, val_data_loader,
                    device, epoch, config: TrainingConfig, run=None):
    ddp = dist.is_initialized()
    master_process = not ddp or dist.get_rank() == 0
    world_size = dist.get_world_size() if ddp else 1
    grad_acc_steps = config.grad_accumulation_steps
    model.train()
    totals = torch.zeros(2, device=device)
    num_batches = len(train_data_loader)
    updates_per_epoch = math.ceil(num_batches / grad_acc_steps)
    optimizer.zero_grad()

    window_start = perf_counter()
    for step, batch in enumerate(train_data_loader):
        batch = {k: v.to(device) for k, v in batch.items()}
        # Synchronize on the last backward pass of each window, including a short
        # final window. DDP requires the forward pass inside no_sync() as well.
        should_update = (step + 1) % grad_acc_steps == 0 or step + 1 == num_batches
        with model.no_sync() if ddp and not should_update else nullcontext():
            loss = model(**batch).loss
            tokens = record_loss(totals, loss, batch["labels"])
            # Accumulate token sums: microbatches can have very different target lengths.
            (loss * tokens).backward()

        if not should_update:
            continue

        # global_loss also sums the token count across ranks. DDP averaged the
        # gradients, so undo that average before dividing by the global token count.
        train_loss = global_loss(totals)
        scale = world_size / totals[1]
        for param in model.parameters():
            if param.grad is not None:
                param.grad.mul_(scale)

        # Record the pre-clipping norm and the LR actually used for this update.
        grad_norm = clip_grad_norm_(model.parameters(), config.max_grad_norm, error_if_nonfinite=True)
        lr = optimizer.param_groups[0]["lr"]
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()

        update = step // grad_acc_steps + 1
        global_step = (epoch - 1) * updates_per_epoch + update
        metrics = {"epoch": epoch, "train/loss": train_loss, "train/learning_rate": lr}
        if run is not None:
            if totals.is_cuda:
                torch.cuda.synchronize(device)
                metrics["gpu/peak_allocated_gib"] = torch.cuda.max_memory_allocated(device) / 2**30
                metrics["gpu/peak_reserved_gib"] = torch.cuda.max_memory_reserved(device) / 2**30
            elapsed = perf_counter() - window_start
            metrics["train/step_time_seconds"] = elapsed
            # Global supervised tokens per update, excluding validation and logging.
            metrics["train/tokens_per_second"] = totals[1].item() / elapsed
        totals.zero_()
        if update % config.eval_interval == 0 or update == updates_per_epoch:
            val_loss = evaluate(model, val_data_loader, device)
            metrics["eval/loss"] = val_loss
            if master_process:
                print(f"Epoch {epoch}, optimizer step {global_step}, train loss {train_loss:.4f}, val loss {val_loss:.4f}")
        elif master_process and (global_step == 1 or global_step % 10 == 0):
            print(f"Epoch {epoch}, optimizer step {global_step}, train loss {train_loss:.4f}, lr {lr:.3g}")

        if run is not None:
            metrics["train/grad_norm"] = grad_norm.item()
            metrics["train/perplexity"] = math.exp(train_loss)
            if "eval/loss" in metrics:
                metrics["eval/perplexity"] = math.exp(val_loss)
            run.log(metrics, step=global_step, commit=True)
        window_start = perf_counter()
    return val_loss


def load_model(config: TrainingConfig, lora_config: LoRAConfig, device, dtype):
    # Each rank loads a complete replica directly onto its assigned device.
    model = AutoModelForCausalLM.from_pretrained(
        config.model_name, dtype=dtype, device_map={"": device},
        attn_implementation=config.attn_implementation,
    )
    model.config.use_cache = False
    model = get_peft_model(model, lora_config.to_peft_config())
    if config.gradient_checkpointing:
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    return model


def train(config: TrainingConfig, lora_config: LoRAConfig, device, dtype):
    ddp = dist.is_initialized()
    rank = dist.get_rank() if ddp else 0
    world_size = dist.get_world_size() if ddp else 1
    master_process = rank == 0
    torch.manual_seed(1719 + rank)
    print(f"Model {config.model_name}, device {device}, dtype {dtype}, world size {world_size}")

    tokenizer = AutoTokenizer.from_pretrained(config.model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_ds = SamSumDataset("train", tokenizer, config.max_seq_len, data_dir=data_dir)
    val_ds = SamSumDataset("validation", tokenizer, config.max_seq_len, data_dir=data_dir)
    collate = partial(collate_fn, pad_token_id=tokenizer.pad_token_id)
    train_sampler = DistributedSampler(train_ds, shuffle=True) if ddp else None
    val_sampler = DistributedSampler(val_ds, shuffle=False) if ddp else None
    train_dl = DataLoader(train_ds, batch_size=config.per_gpu_batch_size, sampler=train_sampler,
                          shuffle=not ddp, collate_fn=collate)
    val_dl = DataLoader(val_ds, batch_size=config.per_gpu_batch_size, sampler=val_sampler,
                        collate_fn=collate)
    print(f"Training batches: {len(train_dl)}, validation batches: {len(val_dl)}")

    model = load_model(config, lora_config, device, dtype)
    model.print_trainable_parameters()
    if ddp:
        model = DDP(model, device_ids=[device.index])

    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    scheduler = get_scheduler(config, train_dl, optimizer)

    print("Starting training...")
    with tracking_run(config, lora_config, dtype, world_size) as run:
        # Before the first update the freshly initialized LoRA contribution is zero.
        baseline = evaluate(model, val_dl, device)
        if master_process:
            print(f"Base validation loss: {baseline:.4f}")
        if run is not None:
            trainable, total = (model.module if ddp else model).get_nb_trainable_parameters()
            run.log({"epoch": 0, "eval/loss": baseline, "eval/perplexity": math.exp(baseline),
                     "train/trainable_parameters": trainable,
                     "train/trainable_percentage": 100 * trainable / total},
                    step=0, commit=True)
        best_loss = math.inf
        for epoch in range(1, config.num_epochs + 1):
            if ddp:
                train_sampler.set_epoch(epoch)
            val_loss = train_one_epoch(model, optimizer, scheduler, train_dl, val_dl, device,
                                       epoch, config, run=run)

            if master_process:
                save_dir = checkpoint_path(config, epoch)
                adapter = model.module if ddp else model
                adapter.save_pretrained(save_dir)
                tokenizer.save_pretrained(save_dir)
                settings = experiment_config(config, lora_config, dtype, world_size)
                (save_dir / "training_config.json").write_text(json.dumps(settings, indent=2) + "\n")
                print(f"Saved model and tokenizer to {save_dir}")
                if val_loss < best_loss:
                    best_loss = val_loss
                    (checkpoint_dir / "best.txt").write_text(save_dir.name + "\n")
                    print(f"Best epoch so far: {epoch} (validation loss {best_loss:.4f})")
                    if run is not None:
                        run.summary.update({"best_epoch": epoch, "best_eval_loss": best_loss})

        # Wait for rank zero to finish writing the selected epoch checkpoint.
        if ddp:
            dist.barrier(device_ids=[device.index])
        adapter = model.module if ddp else model
        best_dir = checkpoint_dir / (checkpoint_dir / "best.txt").read_text().strip()
        adapter.load_adapter(str(best_dir), adapter_name="best")
        adapter.set_adapter("best")
        examples = list(val_ds.data.select(range(rank, len(val_ds), world_size)))
        rows = generate_pairs(adapter, tokenizer, examples, batch_size=config.generation_batch_size)
        if ddp:
            shards = [None] * world_size
            dist.all_gather_object(shards, rows)
            rows = [row for shard in shards for row in shard]
        if master_process:
            metrics = save_comparison(rows, best_dir)
            if run is not None:
                run.summary.update(metrics)


def main():
    config, lora_config = parse_configs()
    device, dtype = setup_device()
    try:
        train(config, lora_config, device, dtype)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
