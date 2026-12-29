# DDP training setup for training a Qwen - LoRa adapter on SamSum dataset.
#

from dataset import SamSumDataset, collate_fn
from compare_summaries import generate_pairs, save_comparison

import os
import pathlib
import math
from contextlib import nullcontext
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup
from peft import LoraConfig, get_peft_model, TaskType
from torch.utils.data import DataLoader, DistributedSampler
from torch.nn.utils import clip_grad_norm_
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

# Hyperparameters
per_gpu_batch_size = 16 # Use 1 for debugging on mac
grad_accumulation_steps = 8  # Set to 1 to disable it. Helps simulate a larger global batch = (per_gpu_batch * world_size * grad_accumulation_step)
max_seq_len = 1280  # Use 512 for debugging on mac
num_epochs = 20
learning_rate = 1e-5
weight_decay = 0.01
max_grad_norm = 1
warmup_fraction = 0.05
eval_interval = 100  # Optimizer updates within each epoch.

# Inits
model_name = "Qwen/Qwen2.5-0.5B-Instruct"
script_dir = pathlib.Path(__file__).parent.resolve()
data_dir = script_dir / "data"
checkpoint_dir = script_dir / "checkpoints"

# DDP settings
backend = 'nccl' # 'nccl', 'gloo', etc.
# System settings
device = 'cuda' # examples: 'cpu', 'cuda', 'cuda:0', 'cuda:1' etc., or try 'mps' on macbooks
if torch.cuda.is_available():
    device = 'cuda'
    dtype = 'bfloat16' if torch.cuda.is_bf16_supported() else 'float16'
elif torch.backends.mps.is_available():
    device = 'mps'
    dtype = 'float32' # or float16
else:
    device = 'cpu'
    dtype = 'float32'
ptdtype = {'float32': torch.float32, 'bfloat16': torch.bfloat16, 'float16': torch.float16}[dtype]

ddp = int(os.environ.get("RANK", -1)) != -1 # Are we using ddp?
if ddp:
    # Example 1: Single node, 8 gpus
    # rank between [0, 7]
    # world size 8
    # local rank between [0, 7]
    #
    # Example 2: 2 nodes, 4 gpus each
    # rank between [0, 7]
    # world size 8
    # local rank between [0, 3]
    dist.init_process_group(backend=backend)
    rank = int(os.environ["RANK"])  # Global index of the process [0, world_size - 1]
    world_size = int(os.environ["WORLD_SIZE"]) # Total number of processes/GPUs (N)
    local_rank = int(os.environ["LOCAL_RANK"]) # GPU index local to the node [0, n-1]
    device = f'cuda:{local_rank}'
    torch.cuda.set_device(device)
    master_process = rank == 0 # this process will do logging, checkpointing etc.
    seed_offset = rank # each process gets a different seed
else:
    rank = 0
    world_size = 1
    master_process = True
    seed_offset = 0

torch.manual_seed(1719 + seed_offset)

def tracking_run(lora_config):
    # All ranks participate in metric reduction, but only rank zero writes to W&B.
    if not master_process or os.getenv("WANDB_MODE") == "disabled":
        return nullcontext()

    import wandb
    return wandb.init(
        project=os.getenv("WANDB_PROJECT", "qwen-lora-summarization"),
        mode=os.getenv("WANDB_MODE", "offline"),
        config={
            "model": model_name, "dataset": "knkarthick/samsum", "dtype": dtype,
            "epochs": num_epochs, "max_seq_len": max_seq_len, "world_size": world_size,
            "per_gpu_batch_size": per_gpu_batch_size, "grad_accumulation_steps": grad_accumulation_steps,
            "effective_batch_size": per_gpu_batch_size * world_size * grad_accumulation_steps,
            "learning_rate": learning_rate, "weight_decay": weight_decay, "max_grad_norm": max_grad_norm,
            "eval_interval": eval_interval, "scheduler": "cosine", "warmup_fraction": warmup_fraction,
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
    if ddp:
        dist.all_reduce(totals, op=dist.ReduceOp.SUM)
    return (totals[0] / totals[1]).item()


@torch.no_grad()
def evaluate(model, val_data_loader, device):
    """ Eval function to evaluate model on the validation dataset"""
    model.eval()
    totals = torch.zeros(2, device=device)
    for batch in val_data_loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        record_loss(totals, model(**batch).loss, batch["labels"])

    model.train()
    return global_loss(totals)

def get_scheduler(num_epochs, training_data_loader, optimizer, grad_acc_steps,):
    updates_per_epoch = math.ceil(len(training_data_loader) / grad_acc_steps)
    num_training_steps = updates_per_epoch * num_epochs
    num_warmup_steps = int(warmup_fraction * num_training_steps)
    return get_cosine_schedule_with_warmup(optimizer=optimizer, num_warmup_steps=num_warmup_steps, num_training_steps=num_training_steps)

def train_one_epoch(model, optimizer, scheduler, train_data_loader, val_data_loader, device, epoch, grad_acc_steps, run=None):
    # Put model to training mode
    model.train()
    totals = torch.zeros(2, device=device)
    num_batches = len(train_data_loader)
    updates_per_epoch = math.ceil(num_batches / grad_acc_steps)
    # backward() adds to existing gradients, so start each epoch with a clean slate.
    optimizer.zero_grad()

    for step, batch in enumerate(train_data_loader):
        # Transfer data to device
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
        totals.zero_()

        # Record the pre-clipping norm and the LR actually used for this update.
        grad_norm = clip_grad_norm_(model.parameters(), max_grad_norm, error_if_nonfinite=True)
        lr = optimizer.param_groups[0]["lr"]
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()

        update = step // grad_acc_steps + 1
        global_step = (epoch - 1) * updates_per_epoch + update
        metrics = {"epoch": epoch, "train/loss": train_loss, "train/learning_rate": lr}
        if update % eval_interval == 0 or update == updates_per_epoch:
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
    return val_loss

def main():
    print(f"Model name {model_name}, device {device} and dtype {ptdtype}")
    print(f"Using ddp: {ddp}")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_ds = SamSumDataset(split="train", tokenizer=tokenizer, max_seq_len=max_seq_len, data_dir=data_dir)
    val_ds = SamSumDataset(split="validation", tokenizer=tokenizer, max_seq_len=max_seq_len, data_dir=data_dir)

    pad_token_id = tokenizer.pad_token_id

    if ddp:
        train_sampler = DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True)
        val_sampler = DistributedSampler(val_ds, num_replicas=world_size, rank=rank, shuffle=False)

        # Load base model. For DDP, set HF device_map to None
        model = AutoModelForCausalLM.from_pretrained(model_name, dtype=ptdtype, device_map=None)

        train_dl = DataLoader(train_ds, batch_size=per_gpu_batch_size, sampler=train_sampler, collate_fn=lambda b : collate_fn(b, pad_token_id))
        val_dl = DataLoader(val_ds, batch_size=per_gpu_batch_size, sampler=val_sampler, collate_fn=lambda b: collate_fn(b, pad_token_id))
    else:
        train_dl = DataLoader(train_ds, batch_size=per_gpu_batch_size, shuffle=True, collate_fn=lambda b : collate_fn(b, pad_token_id))
        val_dl = DataLoader(val_ds, batch_size=per_gpu_batch_size, shuffle=False, collate_fn=lambda b: collate_fn(b, pad_token_id))

        # Load base model
        model = AutoModelForCausalLM.from_pretrained(model_name, dtype=ptdtype, device_map={"": device})

    print(f"Size of data in training data loader {len(train_dl)}, validation data loader {len(val_dl)}")

    model.config.use_cache = False

    # Setup model with LoRA config
    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
    )

    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # Transfer model to device
    model.to(device)

    if ddp:
        model = DDP(model, device_ids=[local_rank])

    # Optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)

    # Scheduler
    scheduler = get_scheduler(num_epochs=num_epochs, training_data_loader=train_dl, optimizer=optimizer,
                              grad_acc_steps=grad_accumulation_steps)

    print("Starting training...")
    with tracking_run(lora_config) as run:
        # Before the first update the freshly initialized LoRA contribution is zero.
        baseline = evaluate(model, val_dl, device)
        if master_process:
            print(f"Base validation loss: {baseline:.4f}")
        if run is not None:
            run.log({"epoch": 0, "eval/loss": baseline, "eval/perplexity": math.exp(baseline)},
                    step=0, commit=True)
        best_loss = math.inf
        for epoch in range(1, num_epochs + 1):
            if ddp:
                train_sampler.set_epoch(epoch)
            val_loss = train_one_epoch(model, optimizer, scheduler, train_dl, val_dl, device,
                                       epoch, grad_accumulation_steps, run=run)

            if master_process:
                save_dir = f"{checkpoint_dir}/qwen2.5-0.5b-samsum-lora-ddp-epoch{epoch}"
                adapter = model.module if ddp else model
                adapter.save_pretrained(save_dir)
                tokenizer.save_pretrained(save_dir)
                print(f"Saved model and tokenizer to {save_dir}")
                if val_loss < best_loss:
                    best_loss = val_loss
                    (checkpoint_dir / "best.txt").write_text(pathlib.Path(save_dir).name + "\n")
                    print(f"Best epoch so far: {epoch} (validation loss {best_loss:.4f})")
                    if run is not None:
                        run.summary.update({"best_epoch": epoch, "best_eval_loss": best_loss})

        # Wait for rank zero to finish writing the selected epoch checkpoint.
        if ddp:
            dist.barrier(device_ids=[local_rank])
        adapter = model.module if ddp else model
        best_dir = checkpoint_dir / (checkpoint_dir / "best.txt").read_text().strip()
        adapter.load_adapter(str(best_dir), adapter_name="best")
        adapter.set_adapter("best")
        examples = list(val_ds.data.select(range(rank, len(val_ds), world_size)))
        rows = generate_pairs(adapter, tokenizer, examples)
        if ddp:
            shards = [None] * world_size
            dist.all_gather_object(shards, rows)
            rows = [row for shard in shards for row in shard]
        if master_process:
            metrics = save_comparison(rows, best_dir)
            if run is not None:
                run.summary.update(metrics)

    if ddp:
        dist.destroy_process_group()

if __name__ == "__main__":
    main()
