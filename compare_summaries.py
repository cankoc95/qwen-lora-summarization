"""Compare the frozen base model and selected adapter on the same validation dialogues."""

import json
from pathlib import Path

import torch
from rouge_score.rouge_scorer import RougeScorer
from dataset import SamSumDataset


@torch.inference_mode()
def generate_pairs(model, tokenizer, examples, batch_size=16):
    # Left padding keeps the last token of every prompt at the generation boundary.
    tokenizer.padding_side = "left"
    model.eval()
    rows = []
    for start in range(0, len(examples), batch_size):
        batch = examples[start:start + batch_size]
        prompts = [SamSumDataset.get_example(row["dialogue"])[0] for row in batch]
        inputs = tokenizer.apply_chat_template(
            prompts, add_generation_prompt=True, padding=True, return_dict=True, return_tensors="pt"
        ).to(model.device)

        def decode():
            ids = model.generate(**inputs, do_sample=False, max_new_tokens=100, use_cache=True,
                                 temperature=None, top_p=None, top_k=None)
            return tokenizer.batch_decode(ids[:, inputs.input_ids.size(1):], skip_special_tokens=True)

        with model.disable_adapter():
            base = decode()
        adapted = decode()
        for row, before, after in zip(batch, base, adapted):
            rows.append({"dialogue": row["dialogue"], "reference": row["summary"],
                         "base": before, "adapter": after})
    return rows


def score_pairs(rows):
    scorer = RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    metrics = {}
    for name in ("base", "adapter"):
        scores = [scorer.score(row["reference"], row[name]) for row in rows]
        for metric in scorer.rouge_types:
            metrics[f"{name}/{metric}"] = sum(s[metric].fmeasure for s in scores) / len(rows)
        metrics[f"{name}/empty_rate"] = sum(not row[name].strip() for row in rows) / len(rows)
        metrics[f"{name}/mean_words"] = sum(len(row[name].split()) for row in rows) / len(rows)
    return metrics


def save_comparison(rows, directory: Path):
    metrics = score_pairs(rows)
    (directory / "metrics.json").write_text(json.dumps(metrics, indent=2))
    with (directory / "validation.jsonl").open("w") as out:
        for row in rows:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps(metrics, indent=2))
    return metrics
