"""Auditable GPT-OSS inference on V100; score completed final messages only."""

import hashlib
import importlib.metadata
import json
import re
import time
from pathlib import Path

MODEL_ID = "openai/gpt-oss-20b"
REVISION = "6cee5e81ee83917806bbde320786a8fb61efebee"
MAX_NEW_TOKENS = 2048
REASONING_EFFORT = "low"
FINAL_HEADER = re.compile(
    r"(?:<\|start\|>assistant|<\|im_start\|>assistant)?"
    r"(?:<\|channel\|>|<\|meta_sep\|>)final(?:<\|message\|>|<\|im_sep\|>)"
)
TURN_END = re.compile(r"<\|return\|>|<\|fim_suffix\|>")


def extract_final(decoded):
    """Never fall back to reasoning, partial answers, or tool handoffs."""
    headers = list(FINAL_HEADER.finditer(decoded))
    if not headers:
        return "", "missing_final"
    if len(headers) != 1:
        return "", "multiple_final_messages"
    rest = decoded[headers[0].end():]
    end = TURN_END.search(rest)
    if end is None:
        return "", "incomplete_final"
    answer = rest[:end.start()].strip()
    if "<|" in answer or "|>" in answer:
        return "", "unexpected_control_token"
    if rest[end.end():].strip():
        return "", "trailing_output"
    return (answer, "complete") if answer else ("", "empty_final")


def terminal_token_id(tokenizer):
    for spelling in ("<|return|>", "<|fim_suffix|>"):
        ids = tokenizer.encode(spelling, add_special_tokens=False)
        if len(ids) == 1 and tokenizer.decode(ids, skip_special_tokens=False) == spelling:
            return ids[0]
    raise ValueError("Cannot identify the native assistant turn-end token")


def format_messages(tokenizer, messages):
    if not tokenizer.chat_template:
        raise ValueError("GPT-OSS requires its native chat template")
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True,
        reasoning_effort=REASONING_EFFORT,
    )
    if "Reasoning: low" not in prompt:
        raise ValueError("Native template did not apply the fixed reasoning effort")
    return prompt


def load_model(local_files_only=True):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, Mxfp4Config
    from huggingface_hub import hf_hub_download

    if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        raise RuntimeError("This FP16 configuration requires at least two 32 GiB CUDA GPUs")
    # The cached inference snapshot need not include README/license/original
    # distribution extras; validate the actual configuration and weight shards.
    config_path = hf_hub_download(MODEL_ID, "config.json", revision=REVISION,
                                  local_files_only=local_files_only)
    snapshot_path = Path(config_path).parent
    if snapshot_path.name != REVISION:
        raise ValueError("Resolved checkpoint revision differs from the pinned commit")
    index_path = snapshot_path / "model.safetensors.index.json"
    index = json.loads(index_path.read_text())
    required = {"config.json", "generation_config.json", "tokenizer_config.json",
                "tokenizer.json", "chat_template.jinja", *index["weight_map"].values()}
    if missing := sorted(name for name in required if not (snapshot_path / name).is_file()):
        raise FileNotFoundError(f"Missing inference artifacts in pinned snapshot: {missing}")
    snapshot = str(snapshot_path)
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    end_id = terminal_token_id(tokenizer)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = end_id
    model = AutoModelForCausalLM.from_pretrained(
        snapshot, local_files_only=True, dtype=torch.float16, device_map="balanced",
        max_memory={i: "28GiB" for i in range(torch.cuda.device_count())},
        quantization_config=Mxfp4Config(dequantize=True), low_cpu_mem_usage=True,
    )
    # Dequantized expert weights may otherwise remain BF16 in Transformers.
    model.half()
    model.eval()
    dtypes = sorted({str(p.dtype) for p in model.parameters() if p.is_floating_point()})
    if dtypes != ["torch.float16"]:
        raise RuntimeError(f"Mixed floating parameter types after loading: {dtypes}")
    if any(p.device.type != "cuda" for p in model.parameters()):
        raise RuntimeError("This run requires all weights on GPUs, without CPU/disk offload")
    metadata = {
        "model_id": MODEL_ID, "revision": REVISION, "snapshot_path": snapshot,
        "weight_format": "mxfp4-dequantized-to-fp16", "parameter_dtypes": dtypes,
        "device_map": {k: str(v) for k, v in model.hf_device_map.items()},
        "libraries": {name: importlib.metadata.version(name)
                      for name in ("torch", "transformers", "accelerate", "huggingface-hub")},
        "cuda_devices": [{"name": torch.cuda.get_device_name(i),
                          "memory_gib": torch.cuda.get_device_properties(i).total_memory / 1024**3}
                         for i in range(torch.cuda.device_count())],
        "chat_template_sha256": hashlib.sha256(tokenizer.chat_template.encode()).hexdigest(),
        "snapshot_file_sha256": {name: hashlib.sha256((Path(snapshot) / name).read_bytes()).hexdigest()
                                 for name in ("config.json", "generation_config.json", "tokenizer_config.json", "model.safetensors.index.json")},
        "eos_token_id": end_id,
    }
    return model, tokenizer, metadata


def generate(model, tokenizer, messages, max_new_tokens=MAX_NEW_TOKENS):
    import torch

    prompt = format_messages(tokenizer, messages)
    inputs = tokenizer(prompt, add_special_tokens=False, return_tensors="pt")
    inputs = {k: v.to(model.get_input_embeddings().weight.device) for k, v in inputs.items()}
    started = time.monotonic()
    with torch.inference_mode():
        output = model.generate(
            **inputs, max_new_tokens=max_new_tokens, do_sample=False,
            disable_compile=True, use_cache=True,
            # A message-end token may end analysis, NOT the assistant turn.
            eos_token_id=terminal_token_id(tokenizer), pad_token_id=tokenizer.pad_token_id,
        )
    ids = output[0, inputs["input_ids"].shape[-1]:].tolist()
    decoded = tokenizer.decode(ids, skip_special_tokens=False)
    final, status = extract_final(decoded)
    return {
        "final": final, "final_status": status, "generated_text": decoded,
        "generated_token_ids": ids, "input_tokens": inputs["input_ids"].shape[-1],
        "generated_tokens": len(ids), "max_new_tokens": max_new_tokens,
        "hit_token_limit": len(ids) >= max_new_tokens and status != "complete",
        "elapsed_seconds": time.monotonic() - started,
        "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
        "prompt": prompt,
    }


def smoke_check(model, tokenizer):
    result = generate(model, tokenizer, [{"role": "user", "content": "Respond with exactly the word OK."}])
    if result["final_status"] != "complete" or result["final"] != "OK":
        raise RuntimeError(f"GPT-OSS smoke failed: status={result['final_status']}, final={result['final']!r}")
    return result
