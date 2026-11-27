# Experiment Configuration

`configs/experiments.json` contains 72 conditions (12 models × 3 regimes × 2 tasks), with concrete commands for each condition. It is a reproduction catalog derived from the code and launchers, not a claim that all 72 conditions were completed. It contains no predictions or results.

Both tasks use 1,455/313/309 training/validation/test examples. One-shot prompting selects training example 1309 (zero-based index) with seed 42. The example-selection seed is not an API sampling seed; the GPT code does not send `seed` for generation.

## Profiles

| Profile | Configuration |
|---|---|
| GPT-ICL | Zero/one-shot, temperature 0, maximum 20 tokens; no explicit API sampling seed. |
| OPEN-ICL | Zero/one-shot, greedy decoding, maximum 20 tokens, no quantization in the reproduction commands. |
| SCOUT-ICL | Zero/one-shot, greedy decoding, 20 tokens, NF4, 3 GPUs; requires a prior inference smoke test. |
| OSS-ICL | Zero/one-shot, greedy decoding, 2048 total tokens, low reasoning effort, complete final channel only; MXFP4 dequantized to FP16, 2 GPUs. |
| GPT-SFT | 3 epochs, batch size 8, learning-rate multiplier 2, seed 42; zero-shot evaluation after the API training job completes. |
| OPEN-SFT | 3 epochs, learning rate 2e-4, LoRA r=16/alpha=32/dropout=.05, sequence length 512, no packing, seed 42, 4-bit QLoRA; effective batch size 8 with one process on one GPU. |
| SCOUT-SFT | 3 epochs, 546 steps, microbatch size 1/gradient accumulation 8, learning rate 2e-4, r=16/alpha=32/dropout=.05, sequence length 512, NF4/FP16 with FP32 adapters, 4 GPUs, gradient checkpointing; auxiliary-loss coefficient 0. |
| OSS-SFT | 3 epochs, 546 steps, microbatch size 1/gradient accumulation 8, learning rate 2e-4, r=16/alpha=32/dropout=.05, sequence length 512, FP16 base with FP32 adapters, 4 GPUs, no gradient checkpointing; auxiliary-loss coefficient .001. |

In OPEN-SFT, dense Gemma, Llama 3.1, Qwen3, and Mistral use microbatch size 4 with gradient accumulation 2. Gemma MoE, Qwen3.5, and Ministral3 use microbatch size 1 with gradient accumulation 8. The `--batch_size 4` argument does not mean an effective batch size of 4. When using multiple devices, check the actual batch size in the audit rather than assuming that the effective batch size is preserved.

The Scout emotion protocol includes `--fp16_initial_scale 128`, documented in the recovery launch on November 9. This configuration does not certify that the run completed. The full Scout and GPT-OSS protocols are available in `configs/*_training_protocol.json`.

## Model Identifiers and Revisions

| Alias | Identifier | Recorded revision |
|---|---|---|
| `gpt-4.1` | `gpt-4.1-2025-04-14` | Dated snapshot in the API identifier |
| `gpt-4.1-mini` | `gpt-4.1-mini-2025-04-14` | Dated snapshot in the API identifier |
| `gpt-4o-mini` | `gpt-4o-mini-2024-07-18` | Dated snapshot in the API identifier |
| `gemma4` | `google/gemma-4-12B-it` | `707f0a3b8a3c7ad586ed01e27eafbad8a27dd0f7` |
| `llama3` | `meta-llama/Llama-3.1-8B-Instruct` | Not recorded in the exported evidence |
| `qwen` | `Qwen/Qwen3-8B` | Not recorded in the exported evidence |
| `mistral` | `mistralai/Mistral-7B-Instruct-v0.3` | Not recorded in the exported evidence |
| `qwen35` | `Qwen/Qwen3.5-9B` | Not recorded in the exported evidence |
| `ministral3` | `mistralai/Ministral-3-8B-Instruct-2512-BF16` | Not recorded in the exported evidence |
| `gemma4moe` | `google/gemma-4-26B-A4B-it` | Not recorded in the exported evidence |
| `gptoss20b` | `openai/gpt-oss-20b` | `6cee5e81ee83917806bbde320786a8fb61efebee` |
| `llama4scout` | `meta-llama/Llama-4-Scout-17B-16E-Instruct` | `92f3b1597a195b523d8d9e5700e57e4fbb8f20d3` |

The Gemma revision comes from the two controlled-training audits. The generic loader does not pin it through a `revision` argument: use a local copy of that snapshot with `--model_id /path/to/snapshot` to reproduce it. Scout and GPT-OSS validate their revisions in their dedicated loaders. No revisions have been invented for the other model families.

## Conditions

Commands for each condition are listed in the `commands` field of `configs/experiments.json`. Run them from the package root with the environment activated, data verified, and model weights downloaded. The dedicated Scout/GPT-OSS runners require the specified GPUs and load models from local caches. Each prompting evaluator covers all four conditions: do not run it separately for each table row. Smoke tests and their verification precede training; do not bypass their checks. Use new run directories.

| Condition | Profile | Training / example-selection seed |
|---|---|---|
| `gpt-4.1_zero_shot_emotion` | GPT-ICL | Not applicable to example selection; greedy decoding or temperature 0 |
| `gpt-4.1_zero_shot_polarity` | GPT-ICL | Not applicable to example selection; greedy decoding or temperature 0 |
| `gpt-4.1_one_shot_emotion` | GPT-ICL | 42 |
| `gpt-4.1_one_shot_polarity` | GPT-ICL | 42 |
| `gpt-4.1_fine_tuning_emotion` | GPT-SFT | 42 |
| `gpt-4.1_fine_tuning_polarity` | GPT-SFT | 42 |
| `gpt-4.1-mini_zero_shot_emotion` | GPT-ICL | Not applicable to example selection; greedy decoding or temperature 0 |
| `gpt-4.1-mini_zero_shot_polarity` | GPT-ICL | Not applicable to example selection; greedy decoding or temperature 0 |
| `gpt-4.1-mini_one_shot_emotion` | GPT-ICL | 42 |
| `gpt-4.1-mini_one_shot_polarity` | GPT-ICL | 42 |
| `gpt-4.1-mini_fine_tuning_emotion` | GPT-SFT | 42 |
| `gpt-4.1-mini_fine_tuning_polarity` | GPT-SFT | 42 |
| `gpt-4o-mini_zero_shot_emotion` | GPT-ICL | Not applicable to example selection; greedy decoding or temperature 0 |
| `gpt-4o-mini_zero_shot_polarity` | GPT-ICL | Not applicable to example selection; greedy decoding or temperature 0 |
| `gpt-4o-mini_one_shot_emotion` | GPT-ICL | 42 |
| `gpt-4o-mini_one_shot_polarity` | GPT-ICL | 42 |
| `gpt-4o-mini_fine_tuning_emotion` | GPT-SFT | 42 |
| `gpt-4o-mini_fine_tuning_polarity` | GPT-SFT | 42 |
| `gemma4_zero_shot_emotion` | OPEN-ICL | Not applicable to example selection; greedy decoding or temperature 0 |
| `gemma4_zero_shot_polarity` | OPEN-ICL | Not applicable to example selection; greedy decoding or temperature 0 |
| `gemma4_one_shot_emotion` | OPEN-ICL | 42 |
| `gemma4_one_shot_polarity` | OPEN-ICL | 42 |
| `gemma4_fine_tuning_emotion` | OPEN-SFT | 42 |
| `gemma4_fine_tuning_polarity` | OPEN-SFT | 42 |
| `llama3_zero_shot_emotion` | OPEN-ICL | Not applicable to example selection; greedy decoding or temperature 0 |
| `llama3_zero_shot_polarity` | OPEN-ICL | Not applicable to example selection; greedy decoding or temperature 0 |
| `llama3_one_shot_emotion` | OPEN-ICL | 42 |
| `llama3_one_shot_polarity` | OPEN-ICL | 42 |
| `llama3_fine_tuning_emotion` | OPEN-SFT | 42 |
| `llama3_fine_tuning_polarity` | OPEN-SFT | 42 |
| `qwen_zero_shot_emotion` | OPEN-ICL | Not applicable to example selection; greedy decoding or temperature 0 |
| `qwen_zero_shot_polarity` | OPEN-ICL | Not applicable to example selection; greedy decoding or temperature 0 |
| `qwen_one_shot_emotion` | OPEN-ICL | 42 |
| `qwen_one_shot_polarity` | OPEN-ICL | 42 |
| `qwen_fine_tuning_emotion` | OPEN-SFT | 42 |
| `qwen_fine_tuning_polarity` | OPEN-SFT | 42 |
| `mistral_zero_shot_emotion` | OPEN-ICL | Not applicable to example selection; greedy decoding or temperature 0 |
| `mistral_zero_shot_polarity` | OPEN-ICL | Not applicable to example selection; greedy decoding or temperature 0 |
| `mistral_one_shot_emotion` | OPEN-ICL | 42 |
| `mistral_one_shot_polarity` | OPEN-ICL | 42 |
| `mistral_fine_tuning_emotion` | OPEN-SFT | 42 |
| `mistral_fine_tuning_polarity` | OPEN-SFT | 42 |
| `qwen35_zero_shot_emotion` | OPEN-ICL | Not applicable to example selection; greedy decoding or temperature 0 |
| `qwen35_zero_shot_polarity` | OPEN-ICL | Not applicable to example selection; greedy decoding or temperature 0 |
| `qwen35_one_shot_emotion` | OPEN-ICL | 42 |
| `qwen35_one_shot_polarity` | OPEN-ICL | 42 |
| `qwen35_fine_tuning_emotion` | OPEN-SFT | 42 |
| `qwen35_fine_tuning_polarity` | OPEN-SFT | 42 |
| `ministral3_zero_shot_emotion` | OPEN-ICL | Not applicable to example selection; greedy decoding or temperature 0 |
| `ministral3_zero_shot_polarity` | OPEN-ICL | Not applicable to example selection; greedy decoding or temperature 0 |
| `ministral3_one_shot_emotion` | OPEN-ICL | 42 |
| `ministral3_one_shot_polarity` | OPEN-ICL | 42 |
| `ministral3_fine_tuning_emotion` | OPEN-SFT | 42 |
| `ministral3_fine_tuning_polarity` | OPEN-SFT | 42 |
| `gemma4moe_zero_shot_emotion` | OPEN-ICL | Not applicable to example selection; greedy decoding or temperature 0 |
| `gemma4moe_zero_shot_polarity` | OPEN-ICL | Not applicable to example selection; greedy decoding or temperature 0 |
| `gemma4moe_one_shot_emotion` | OPEN-ICL | 42 |
| `gemma4moe_one_shot_polarity` | OPEN-ICL | 42 |
| `gemma4moe_fine_tuning_emotion` | OPEN-SFT | 42 |
| `gemma4moe_fine_tuning_polarity` | OPEN-SFT | 42 |
| `gptoss20b_zero_shot_emotion` | OSS-ICL | Not applicable to example selection; greedy decoding or temperature 0 |
| `gptoss20b_zero_shot_polarity` | OSS-ICL | Not applicable to example selection; greedy decoding or temperature 0 |
| `gptoss20b_one_shot_emotion` | OSS-ICL | 42 |
| `gptoss20b_one_shot_polarity` | OSS-ICL | 42 |
| `gptoss20b_fine_tuning_emotion` | OSS-SFT | 42 |
| `gptoss20b_fine_tuning_polarity` | OSS-SFT | 42 |
| `llama4scout_zero_shot_emotion` | SCOUT-ICL | Not applicable to example selection; greedy decoding or temperature 0 |
| `llama4scout_zero_shot_polarity` | SCOUT-ICL | Not applicable to example selection; greedy decoding or temperature 0 |
| `llama4scout_one_shot_emotion` | SCOUT-ICL | 42 |
| `llama4scout_one_shot_polarity` | SCOUT-ICL | 42 |
| `llama4scout_fine_tuning_emotion` | SCOUT-SFT | 42 |
| `llama4scout_fine_tuning_polarity` | SCOUT-SFT | 42 |
