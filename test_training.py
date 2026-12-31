"""Run with `uv run python -m unittest test_training` on CPU."""

import unittest
from dataclasses import replace
from types import SimpleNamespace

import torch

from train_ddp import evaluate, get_scheduler, train_one_epoch
from config import QWEN_2_5_TRAINING_CONFIG


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(0.1))

    def forward(self, labels):
        targets = labels[:, 1:]
        valid = targets[targets != -100]
        return SimpleNamespace(loss=(self.weight * valid).square().mean())


class TrainingTest(unittest.TestCase):
    def test_token_weighting_and_short_final_window(self):
        batches = [{"labels": torch.tensor([row])} for row in [
            [-100, 1, -100, -100], [-100, 2, 2, 2], [-100, 1, 1, -100],
        ]]
        combined = torch.cat([batch["labels"] for batch in batches])
        model, reference = TinyModel(), TinyModel()
        self.assertAlmostEqual(evaluate(model, batches, "cpu"), reference(combined).loss.item())

        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        config = replace(QWEN_2_5_TRAINING_CONFIG, num_epochs=1, grad_accumulation_steps=2)
        scheduler = get_scheduler(config, batches, optimizer)
        train_one_epoch(model, optimizer, scheduler, batches, batches, "cpu", 1, config)

        # Two ordinary SGD steps on the concatenated examples, using the same LR schedule.
        for labels, lr in [(combined[:2], 0.01), (combined[2:], 0.005)]:
            opt = torch.optim.SGD(reference.parameters(), lr=lr)
            opt.zero_grad()
            reference(labels).loss.backward()
            opt.step()
        torch.testing.assert_close(model.weight, reference.weight)
        self.assertEqual(scheduler.last_epoch, 2)


if __name__ == "__main__":
    unittest.main()
