"""CPU tests. Set QWEN_INTEGRATION=1 to also check the published model metadata."""

import json
import os
import tempfile
import unittest
from dataclasses import FrozenInstanceError, replace
from pathlib import Path

import torch
from peft import TaskType, get_peft_model
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, Qwen2Config, Qwen3MoeConfig

from config import QWEN_2_5_0_5B, QWEN_3_30B_A3B, get_model_configs, parse_configs
from dataset import SamSumDataset
from train_ddp import checkpoint_path, experiment_config, load_model


class ConfigTest(unittest.TestCase):
    def test_selection(self):
        self.assertEqual(parse_configs([]), get_model_configs(QWEN_2_5_0_5B))
        with self.assertRaises(ValueError):
            get_model_configs("unknown")
        for name, expected in [(QWEN_2_5_0_5B, (16, 2, 5, 16, False, None)),
                               (QWEN_3_30B_A3B, (2, 16, 3, 2, True, "sdpa"))]:
            config, lora = parse_configs(["--model", name])
            self.assertEqual(config.model_name, name)
            self.assertEqual((config.per_gpu_batch_size, config.grad_accumulation_steps,
                              config.num_epochs, config.generation_batch_size,
                              config.gradient_checkpointing, config.attn_implementation), expected)
            self.assertEqual(config.effective_batch_size(2), 64)
            targets = {"q_proj", "k_proj", "v_proj", "o_proj"}
            if name == QWEN_2_5_0_5B:
                targets.update(("gate_proj", "up_proj", "down_proj"))
            peft = lora.to_peft_config()
            self.assertEqual(peft.target_modules, targets)
            self.assertEqual(peft.task_type, TaskType.CAUSAL_LM)
            self.assertEqual((peft.r, peft.lora_alpha, peft.lora_dropout, peft.bias, lora.scaling),
                             (16, 32, 0.05, "none", 2))
            self.assertEqual(checkpoint_path(config, 2).name,
                             name.split("/")[-1].lower() + "-samsum-lora-ddp-epoch2")
            saved = json.loads(json.dumps(experiment_config(config, lora, torch.bfloat16, 2)))
            self.assertEqual(saved["model_name"], name)
            self.assertEqual(saved["effective_batch_size"], 64)
            self.assertEqual(set(saved["lora"]["target_modules"]), targets)

    def test_validation(self):
        config, lora = parse_configs([])
        with self.assertRaises(FrozenInstanceError):
            config.num_epochs = 1
        for field in ("per_gpu_batch_size", "grad_accumulation_steps", "max_seq_len",
                      "num_epochs", "eval_interval", "generation_batch_size"):
            with self.assertRaises(ValueError):
                replace(config, **{field: 0})
        with self.assertRaises(ValueError):
            replace(config, warmup_fraction=1.2)
        for kwargs in (dict(r=0), dict(lora_dropout=-1), dict(target_modules=())):
            with self.assertRaises(ValueError):
                replace(lora, **kwargs)

    def test_tiny_models(self):
        for name, architecture in [(QWEN_2_5_0_5B, Qwen2Config), (QWEN_3_30B_A3B, Qwen3MoeConfig)]:
            with self.subTest(name=name), tempfile.TemporaryDirectory() as directory:
                config, lora = get_model_configs(name)
                tiny = architecture(vocab_size=64, hidden_size=32, num_hidden_layers=2,
                                    intermediate_size=48, num_attention_heads=4, num_key_value_heads=2,
                                    head_dim=8, num_experts=4, num_experts_per_tok=2,
                                    moe_intermediate_size=16)
                AutoModelForCausalLM.from_config(tiny).save_pretrained(directory)
                model = load_model(replace(config, model_name=directory), lora,
                                   torch.device("cpu"), torch.float32)
                self.assertEqual(model.is_gradient_checkpointing, config.gradient_checkpointing)
                self.assertFalse(model.config.use_cache)
                model.train()
                ids = torch.tensor([[1, 2, 3, 4]])
                model(input_ids=ids, labels=ids).loss.backward()
                params = [p for p in model.parameters() if p.requires_grad]
                self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() for p in params))
                self.assertTrue(any(p.grad.any() for p in params))
                torch.optim.AdamW(params).step()
                model.eval()
                expected = model(input_ids=ids).logits.detach()
                path = Path(directory) / "adapter"
                model.save_pretrained(path)
                model.load_adapter(str(path), adapter_name="best")
                model.set_adapter("best")
                model.eval()
                torch.testing.assert_close(model(input_ids=ids).logits, expected)
                with model.disable_adapter():
                    self.assertFalse(torch.equal(model(input_ids=ids).logits, expected))

    @unittest.skipUnless(os.getenv("QWEN_INTEGRATION") == "1", "requires Hugging Face metadata")
    def test_published_models(self):
        for name, count in [(QWEN_2_5_0_5B, 8_798_208), (QWEN_3_30B_A3B, 13_369_344)]:
            config, lora = get_model_configs(name)
            tokenizer = AutoTokenizer.from_pretrained(name)
            prefix, full = SamSumDataset.get_example("Ada: Lunch?", "Ada asks about lunch.")
            prompt = tokenizer.apply_chat_template(prefix, add_generation_prompt=True)
            ids = tokenizer.apply_chat_template(full, add_generation_prompt=False)
            self.assertEqual(ids[:len(prompt)], prompt)
            self.assertLess(len(prompt), min(len(ids), config.max_seq_len))
            architecture = AutoConfig.from_pretrained(name)
            with torch.device("meta"):
                model = get_peft_model(AutoModelForCausalLM.from_config(architecture),
                                       lora.to_peft_config())
            params = {k: p for k, p in model.named_parameters() if p.requires_grad}
            self.assertEqual(sum(p.numel() for p in params.values()), count)
            if name == QWEN_3_30B_A3B:
                self.assertTrue(all(".self_attn." in k for k in params))


if __name__ == "__main__":
    unittest.main()
