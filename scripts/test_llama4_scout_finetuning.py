"""Protocol and expert-backpropagation regression checks without a large model."""

import importlib.util
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

spec = importlib.util.spec_from_file_location("scout_ft", Path(__file__).with_name("11_llama4_scout_finetuning_smoke.py"))
scout = importlib.util.module_from_spec(spec)
spec.loader.exec_module(scout)


class ProtocolTests(unittest.TestCase):
    def test_conservative_loss_scaling_configuration(self):
        from types import SimpleNamespace
        from unittest.mock import Mock

        state = {"scale": 65536.0, "growth_factor": 2.0, "backoff_factor": 0.5,
                 "growth_interval": 2000, "_growth_tracker": 0}
        scaler = Mock()
        scaler.is_enabled.return_value = True
        scaler.state_dict.side_effect = lambda: dict(state)
        scaler.load_state_dict.side_effect = lambda updated: state.update(updated)
        trainer = SimpleNamespace(args=SimpleNamespace(fp16=True), optimizer=None,
                                  state=SimpleNamespace(global_step=0), accelerator=SimpleNamespace(scaler=scaler))
        result = scout.configure_scout_loss_scaling(trainer, 128.0)
        self.assertEqual(result["before"]["scale"], 65536.0)
        self.assertEqual(state["scale"], 128.0)
        self.assertGreater(state["growth_interval"], scout.PROTOCOL["expected_full_optimizer_steps"])
        for invalid in (0, -1, float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                scout.configure_scout_loss_scaling(trainer, invalid)
        trainer.state.global_step = 1
        with self.assertRaises(RuntimeError):
            scout.configure_scout_loss_scaling(trainer, 128.0)

    def test_reduced_scaling_prevents_fp16_overflow_without_skipping_batches(self):
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch is not installed locally")
        from types import SimpleNamespace
        device = "cuda" if torch.cuda.is_available() else "cpu"

        for accumulation in (8, 7):
            for conservative in (False, True):
                with self.subTest(accumulation=accumulation, conservative=conservative):
                    model = torch.nn.Linear(1, 1, bias=False, device=device)
                    with torch.no_grad():
                        model.weight.fill_(1.0)
                    scaler = torch.amp.GradScaler(device)
                    if conservative:
                        fake_trainer = SimpleNamespace(args=SimpleNamespace(fp16=True), optimizer=None,
                            state=SimpleNamespace(global_step=0), accelerator=SimpleNamespace(scaler=scaler))
                        scout.configure_scout_loss_scaling(fake_trainer, 128.0)
                    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=0)
                    for microbatch in range(accumulation):
                        with torch.autocast(device, dtype=torch.float16):
                            prediction = model(torch.full((1, 1), 4.0, device=device))
                            loss = prediction.float().square().mean() / accumulation
                        scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    self.assertEqual(bool(torch.isfinite(model.weight.grad).all()), conservative)
                    if conservative:
                        torch.testing.assert_close(model.weight.grad, torch.full_like(model.weight.grad, 32.0), rtol=1e-3, atol=1e-3)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                    if conservative:
                        self.assertEqual(scaler.get_scale(), 128.0)
                        torch.testing.assert_close(model.weight, torch.full_like(model.weight, 1.0 - 2e-4))
                        self.assertEqual(optimizer.state[model.weight]["step"].item(), 1)
                    else:
                        self.assertEqual(model.weight.item(), 1.0)
                        self.assertLess(scaler.get_scale(), 65536.0)

    def test_publication_requires_complete_verified_results(self):
        import csv
        import hashlib
        from publish_scout_finetuning import publish

        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder) / "run"
            run.mkdir()
            output = Path(folder) / "published"
            source = run / "llama4scout_finetuned_emotion.csv"
            with source.open("w", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(["TRUE_LABEL", "PREDICTION"])
                writer.writerows([["Anger", "Anger"]] * 309)
            audit = {"status": "completed", "stage": "evaluate", "task": "emotion",
                     "rows_completed": 309, "csv_sha256": hashlib.sha256(source.read_bytes()).hexdigest()}
            audit_path = run / "evaluate_audit.json"
            audit_path.write_text(json.dumps(dict(audit, status="failed")))
            source.with_suffix(".csv.metadata.json").write_text(json.dumps(audit))
            with self.assertRaises(ValueError):
                publish(run, output, "emotion")
            audit_path.write_text(json.dumps(audit))
            publish(run, output, "emotion")
            self.assertEqual((output / source.name).read_bytes(), source.read_bytes())
            publish(run, output, "emotion")
            (output / source.name).unlink()
            (output / source.name).write_text("existing result")
            with self.assertRaises(FileExistsError):
                publish(run, output, "emotion")

    def test_full_selection_preserves_all_rows(self):
        for split, count in (("train", 1455), ("val", 313)):
            encoded = [{"input_ids": [3] * (index % 32 + 1)} for index in range(count)]
            self.assertEqual(scout.select_training_examples(encoded, split, True), list(enumerate(encoded)))
            smoke = scout.select_training_examples(encoded, split, False)
            self.assertEqual(len(smoke), 16 if split == "train" else 2)
            self.assertTrue(all(len(row["input_ids"]) == 32 for index, row in smoke))
        with self.assertRaises(ValueError):
            scout.select_training_examples([], "test", True)

    def test_full_config_preserves_protocol(self):
        from types import SimpleNamespace
        with patch.dict(sys.modules, {"trl": SimpleNamespace(SFTConfig=lambda **kwargs: kwargs)}):
            smoke = scout.make_training_config("scratch", "EOS")
            full = scout.make_training_config("scratch", "EOS", full_run=True)
        differences = {key for key in smoke if smoke[key] != full[key]}
        self.assertEqual(differences, {"num_train_epochs", "save_strategy", "logging_steps"})
        self.assertEqual(full["num_train_epochs"], 3)
        self.assertEqual(full["save_strategy"], "epoch")
        self.assertFalse(full["load_best_model_at_end"])

    def test_smoke_gate_rejects_failed_or_different_runs(self):
        source_hashes = {name: scout.digest(Path(__file__).with_name(name))
                         for name in ("07_llama4_scout_smoke.py", "llama4_quantized_experts.py")}
        training = {"status": "completed", "stage": "smoke", "protocol": scout.PROTOCOL,
                    "datasets": {}, "source_sha256": source_hashes, "slurm_job_id": "23803",
                    "completed_optimizer_steps": 2, "peak_allocated_gib": [19.1] * 4,
                    "updated_lora_B_nonzero_by_group": {group: 1 for group in
                        ("self_attn", "experts.linears", "shared_expert")}}
        reloaded = dict(training, stage="verify-smoke", reload_max_absolute_error=0.0)
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder)
            (directory / "smoke_audit.json").write_text(json.dumps(training))
            reload_path = directory / "verify-smoke_audit.json"
            reload_path.write_text(json.dumps(reloaded))
            self.assertEqual(scout.validate_smoke_gate(directory, {})["job_id"], "23803")
            with self.assertRaises(RuntimeError):
                scout.validate_smoke_gate(directory, {"changed": True})
            for changes in ({"status": "failed"}, {"slurm_job_id": "different"},
                            {"reload_max_absolute_error": float("nan")}):
                reload_path.write_text(json.dumps(dict(reloaded, **changes)))
                with self.assertRaises(RuntimeError):
                    scout.validate_smoke_gate(directory, {})

    def tearDown(self):
        if "accelerate.state" in sys.modules:
            from accelerate.state import AcceleratorState
            AcceleratorState._reset_state(reset_partial_state=True)

    def test_only_language_projections_targeted(self):
        for name in (
            "language_model.model.layers.0.self_attn.q_proj",
            "language_model.model.layers.2.feed_forward.experts.linears.15.gate_up_proj",
            "language_model.model.layers.2.feed_forward.shared_expert.down_proj",
        ):
            self.assertIsNotNone(re.fullmatch(scout.LORA_TARGETS, name))
        for name in ("vision_model.layers.0.self_attn.q_proj", "language_model.lm_head",
                     "language_model.model.layers.0.feed_forward.router"):
            self.assertIsNone(re.fullmatch(scout.LORA_TARGETS, name))

    def test_full_budget(self):
        self.assertEqual(scout.PROTOCOL["effective_batch_size"], 8)
        self.assertEqual(scout.PROTOCOL["expected_full_optimizer_steps"], ((1455 + 7) // 8) * 3)
        self.assertEqual(scout.PROTOCOL["router_aux_loss_coef"], 0.0)

    def test_training_memory_layout_and_unchanged_budget(self):
        mapping = scout.training_device_map()
        counts = [0] * 4
        for layer in range(48):
            counts[mapping[f"language_model.model.layers.{layer}"]] += 1
        self.assertEqual(counts, [10, 14, 14, 10])
        self.assertEqual(mapping["language_model.model.embed_tokens"], 0)
        self.assertEqual(mapping["language_model.lm_head"], 3)
        self.assertEqual(set(mapping.values()), {0, 1, 2, 3})
        self.assertTrue(scout.PROTOCOL["gradient_checkpointing"])
        self.assertEqual(scout.PROTOCOL["gradient_checkpointing_kwargs"],
                         {"use_reentrant": False, "preserve_rng_state": True})
        self.assertEqual(scout.PROTOCOL["max_length"], 512)
        self.assertEqual(scout.PROTOCOL["lora_r"], 16)
        self.assertEqual(scout.PROTOCOL["learning_rate"], 2e-4)

    def tiny_training_components(self):
        try:
            import torch
            from datasets import Dataset
            from peft import LoraConfig, get_peft_model
            from tokenizers import Tokenizer
            from tokenizers.models import WordLevel
            from transformers import Llama4Config, Llama4ForConditionalGeneration, PreTrainedTokenizerFast
        except ImportError:
            self.skipTest("GPU-runtime packages are not installed locally")

        torch.manual_seed(42)
        tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=Tokenizer(WordLevel({"[PAD]": 0, "[UNK]": 1, "[EOS]": 2, "text": 3}, unk_token="[UNK]")),
            pad_token="[PAD]", unk_token="[UNK]", eos_token="[EOS]",
        )
        config = Llama4Config(
            text_config={"vocab_size": 16, "hidden_size": 8, "intermediate_size": 12,
                         "intermediate_size_mlp": 16, "num_hidden_layers": 1,
                         "num_attention_heads": 2, "num_key_value_heads": 2, "head_dim": 4,
                         "num_local_experts": 16, "num_experts_per_tok": 1, "use_cache": False,
                         "output_router_logits": True},
            vision_config={"hidden_size": 8, "intermediate_size": 16, "num_hidden_layers": 1,
                           "num_attention_heads": 2, "image_size": 8, "patch_size": 4,
                           "vision_output_dim": 8, "projector_input_dim": 8, "projector_output_dim": 8},
            image_token_index=15,
        )
        model = Llama4ForConditionalGeneration(config)
        model = get_peft_model(model, LoraConfig(r=2, lora_alpha=4, lora_dropout=0.0,
                                               target_modules=scout.LORA_TARGETS, task_type="CAUSAL_LM"))
        dataset = Dataset.from_list([{"input_ids": [3, 3, 2], "attention_mask": [1, 1, 1]}])
        return model, tokenizer, dataset

    def test_trainer_uses_causal_nll_without_aux_loss(self):
        model, tokenizer, dataset = self.tiny_training_components()
        import torch

        with tempfile.TemporaryDirectory() as output_dir:
            args = scout.make_training_config(output_dir, tokenizer.eos_token, use_cpu=True)
            trainer, precision = scout.build_scout_trainer(model, args=args, train_dataset=dataset,
                                                          eval_dataset=dataset, processing_class=tokenizer)
            self.assertEqual(precision["final_trainable_dtypes"], ["torch.float32"])
            loss_configuration = scout.configure_scout_loss(trainer)
            self.assertFalse(loss_configuration["model_accepts_loss_kwargs"])
            self.assertEqual(args.router_aux_loss_coef, 0.0)
            self.assertFalse(trainer.aux_loss_enabled)
            self.assertFalse(model.config.text_config.output_router_logits)
            tokens = torch.tensor([[3, 3, 2]])
            model.eval()
            loss, outputs = trainer.compute_loss(
                model, {"input_ids": tokens, "attention_mask": torch.ones_like(tokens), "labels": tokens.clone()},
                return_outputs=True, num_items_in_batch=torch.tensor((tokens.numel() - 1) * 8),
            )
            self.assertFalse(hasattr(outputs, "aux_loss"))
            direct = torch.nn.functional.cross_entropy(
                outputs.logits[:, :-1].reshape(-1, outputs.logits.shape[-1]), tokens[:, 1:].reshape(-1),
            )
            torch.testing.assert_close(loss, direct)
            loss.backward()
            gradients = [parameter.grad for parameter in model.parameters() if parameter.grad is not None]
            self.assertTrue(gradients)
            self.assertTrue(all(torch.isfinite(gradient).all().item() for gradient in gradients))
            self.assertTrue(any(torch.count_nonzero(gradient).item() for gradient in gradients))

            trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
            for accumulation_steps in (8, 3):
                with self.subTest(accumulation_steps=accumulation_steps):
                    model.train()
                    model.zero_grad(set_to_none=True)
                    batches = []
                    reference_loss = 0.0
                    reference_gradients = [torch.zeros_like(parameter) for parameter in trainable]
                    for index in range(accumulation_steps):
                        batch_tokens = torch.tensor([[3] * (2 + index % 3) + [2]])
                        batch = {"input_ids": batch_tokens, "attention_mask": torch.ones_like(batch_tokens),
                                 "labels": batch_tokens.clone()}
                        batches.append(batch)
                        logits = model(**batch, use_cache=False).logits
                        mean_nll = torch.nn.functional.cross_entropy(
                            logits[:, :-1].reshape(-1, logits.shape[-1]), batch_tokens[:, 1:].reshape(-1),
                        )
                        reference_loss += mean_nll.detach().item() / accumulation_steps
                        gradients = torch.autograd.grad(mean_nll / accumulation_steps, trainable, allow_unused=True)
                        for expected_gradient, gradient in zip(reference_gradients, gradients):
                            if gradient is not None:
                                expected_gradient.add_(gradient)
                    trainer.current_gradient_accumulation_steps = accumulation_steps
                    actual_loss = 0.0
                    for batch in batches:
                        actual_loss += trainer.training_step(model, dict(batch), num_items_in_batch=None).item()
                    self.assertAlmostEqual(actual_loss, reference_loss, places=5)
                    for parameter, expected_gradient in zip(trainable, reference_gradients):
                        actual_gradient = parameter.grad if parameter.grad is not None else torch.zeros_like(parameter)
                        torch.testing.assert_close(actual_gradient, expected_gradient, atol=1e-6, rtol=1e-4)

    def test_qlora_initializer_preserves_fp32_and_gpu_optimizer_step(self):
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch is not installed locally")
        if not torch.cuda.is_available():
            self.skipTest("CUDA is required for the FP16 GradScaler regression")
        model, tokenizer, dataset = self.tiny_training_components()
        model = model.to("cuda:0")
        original = {name: parameter.detach().clone() for name, parameter in model.named_parameters()}
        with tempfile.TemporaryDirectory() as output_dir:
            args = scout.make_training_config(output_dir, tokenizer.eos_token)
            args._n_gpu = 1
            with patch.object(model, "is_loaded_in_4bit", True, create=True):
                trainer, precision = scout.build_scout_trainer(
                    model, args=args, train_dataset=dataset.select([0] * 8),
                    eval_dataset=dataset, processing_class=tokenizer,
                )
            self.assertEqual(precision["trainer_initializer_dtypes"], ["torch.bfloat16"])
            self.assertGreater(precision["restored_parameter_tensors"], 0)
            self.assertEqual(precision["final_trainable_dtypes"], ["torch.float32"])
            for name, parameter in model.named_parameters():
                self.assertTrue(torch.equal(parameter, original[name]), name)
            scout.configure_scout_loss(trainer)
            self.assertIsNotNone(trainer.accelerator.scaler)
            scout.configure_scout_loss_scaling(trainer, 128.0)
            trainer.train()
            self.assertTrue(model.is_gradient_checkpointing)
            self.assertEqual(trainer.state.global_step, 1)
            self.assertFalse(trainer.accelerator.optimizer_step_was_skipped)
            self.assertEqual(trainer.accelerator.scaler.get_scale(), 128.0)
            changed = []
            for name, parameter in model.named_parameters():
                if parameter.requires_grad:
                    self.assertEqual(parameter.dtype, torch.float32)
                    self.assertTrue(torch.isfinite(parameter).all().item())
                    changed.append(not torch.equal(parameter, original[name]))
                else:
                    self.assertTrue(torch.equal(parameter, original[name]), name)
            self.assertTrue(any(changed))

    def test_checkpointing_preserves_loss_and_lora_gradients(self):
        model, tokenizer, dataset = self.tiny_training_components()
        import torch

        for module in model.modules():
            if isinstance(module, torch.nn.Dropout):
                module.p = scout.PROTOCOL["lora_dropout"]
        model.train()
        tokens = torch.tensor([[3, 3, 3, 2]])
        parameters = {name: parameter for name, parameter in model.named_parameters() if parameter.requires_grad}
        results = []
        for enabled in (False, True):
            model.zero_grad(set_to_none=True)
            if enabled:
                model.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs=dict(scout.PROTOCOL["gradient_checkpointing_kwargs"]),
                )
            else:
                model.gradient_checkpointing_disable()
            torch.manual_seed(42)
            loss = model(input_ids=tokens, attention_mask=torch.ones_like(tokens), labels=tokens, use_cache=False).loss
            loss.backward()
            gradients = {name: parameter.grad.detach().clone() if parameter.grad is not None
                         else torch.zeros_like(parameter) for name, parameter in parameters.items()}
            results.append((loss.detach(), gradients))
        torch.testing.assert_close(results[0][0], results[1][0])
        for name in parameters:
            torch.testing.assert_close(results[0][1][name], results[1][1][name], atol=1e-6, rtol=1e-4)

    def test_expert_outputs_and_input_gradients(self):
        try:
            import torch
            from transformers.models.llama4 import modeling_llama4
            from transformers import Llama4TextConfig
        except ImportError:
            self.skipTest("GPU-runtime packages are not installed locally")
        from llama4_quantized_experts import install_quantizable_experts
        torch.manual_seed(42)
        config = Llama4TextConfig(hidden_size=8, intermediate_size=12, intermediate_size_mlp=16,
                                  num_local_experts=16, num_experts_per_tok=1,
                                  num_attention_heads=2, num_key_value_heads=2, head_dim=4)
        original = modeling_llama4.Llama4TextMoe(config).double()
        for parameter in original.parameters():
            torch.nn.init.normal_(parameter, std=0.1)
        install_quantizable_experts()
        replacement = modeling_llama4.Llama4TextMoe(config).double()
        replacement.router.load_state_dict(original.router.state_dict())
        replacement.shared_expert.load_state_dict(original.shared_expert.state_dict())
        with torch.no_grad():
            for index, expert in enumerate(replacement.experts.linears):
                expert.gate_up_proj.weight.copy_(original.experts.gate_up_proj[index].T)
                expert.down_proj.weight.copy_(original.experts.down_proj[index].T)
        hidden = torch.randn(1, 5, 8, dtype=torch.float64, requires_grad=True)
        expected = original(hidden)[0]
        actual = replacement(hidden)[0]
        torch.testing.assert_close(actual, expected)
        expected_gradient = torch.autograd.grad(expected.square().sum(), hidden)[0]
        actual_gradient = torch.autograd.grad(actual.square().sum(), hidden)[0]
        torch.testing.assert_close(actual_gradient, expected_gradient)


if __name__ == "__main__":
    unittest.main()
