"""Shared vllm batch inference helper for data construction."""
import json, os
from typing import List, Optional
from vllm import LLM, SamplingParams


def batch_generate(
    model_path: str,
    prompts: List[str],
    max_tokens: int = 1024,
    temperature: float = 0.0,
    batch_size: int = 512,
    gpu_ids: str = "0,1",
) -> List[Optional[str]]:
    """Run offline vllm batch inference. Returns list of generated strings (None on failure)."""
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu_ids

    max_model_len = 8192
    llm = LLM(
        model=model_path,
        tensor_parallel_size=len(gpu_ids.split(",")),
        dtype="bfloat16",
        gpu_memory_utilization=0.90,
        max_model_len=max_model_len,
    )
    params = SamplingParams(temperature=temperature, max_tokens=max_tokens, truncate_prompt_tokens=max_model_len - max_tokens)

    results = []
    for i in range(0, len(prompts), batch_size):
        chunk = prompts[i : i + batch_size]
        outputs = llm.generate(chunk, params)
        for o in outputs:
            results.append(o.outputs[0].text.strip() if o.outputs else None)
        print(f"  [{i + len(chunk)}/{len(prompts)}] done")

    del llm
    return results


def chat_batch_generate(
    model_path: str,
    message_batches: List[List[dict]],
    max_tokens: int = 2048,
    temperature: float = 0.0,
    batch_size: int = 256,
    gpu_ids: str = "0,1",
) -> List[Optional[str]]:
    """vllm batch inference using chat template."""
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True)
    prompts = [
        tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        for msgs in message_batches
    ]
    return batch_generate(
        model_path=model_path,
        prompts=prompts,
        max_tokens=max_tokens,
        temperature=temperature,
        batch_size=batch_size,
        gpu_ids=gpu_ids,
    )
