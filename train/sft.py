import json
import math
from collections import Counter, defaultdict

import torch
from peft import LoraConfig, get_peft_model

from shared.model import completion_logprobs


def add_lora(model):
    return get_peft_model(model, LoraConfig(
        r=8,
        lora_alpha=32,
        target_modules=["q_proj", "v_proj"],
        task_type="CAUSAL_LM",
        lora_dropout=0.0,
    ))


def mtw(rows, selected, tokenizer):
    counts = defaultdict(Counter)
    for index in selected:
        row = rows[index]
        counts[row["modality"]].update(tokenizer.encode(row["cot"], add_special_tokens=False))
    total = sum(counts.values(), Counter())
    all_count = total.total()
    weights = {}
    eps = 1e-10
    for modality, numbers in counts.items():
        count = numbers.total()
        values = {}
        for token, frequency in numbers.items():
            p = frequency / count
            q = (total[token] - frequency) / max(1, all_count - count)
            values[token] = math.log(max(eps, p * math.log(p / max(q, eps))))
        low, high = min(values.values()), max(values.values())
        weights[modality] = {
            token: 0.05 + 0.95 * (value - low) / (high - low + eps)
            for token, value in values.items()
        }
    return weights


def sft_target(row, reasoning):
    modality = f"<modality>{row['modality']}</modality>\n" if row["unknown"] else ""
    answer = f"<answer>{json.dumps(row['groundtruth'][2:], allow_nan=False)}</answer>"
    if reasoning:
        return modality + "<think>", row["cot"], "</think>\n" + answer
    return modality + answer, "", ""


def sft_supervision(row, reasoning, tokenizer, weights):
    prefix, body, suffix = [
        tokenizer.encode(part, add_special_tokens=False) for part in sft_target(row, reasoning)
    ]
    ids = prefix + body + suffix + [tokenizer.eos_token_id]
    token_weights = (
        [1.0] * len(prefix)
        + [weights.get(token, 0.05) for token in body]
        + [1.0] * (len(suffix) + 1)
    )
    return ids, token_weights


def sft_loss(policy, inputs, row, reasoning, tokenizer, weights):
    tokens, token_weights = sft_supervision(row, reasoning, tokenizer, weights)
    ids = torch.tensor([tokens], device=inputs.input_ids.device)
    weight = torch.tensor(token_weights, device=ids.device)
    return -(completion_logprobs(policy, inputs, ids) * weight).sum()
