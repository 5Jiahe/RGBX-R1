import math
from contextlib import nullcontext

import torch
from peft import PeftModel

from shared.boxes import iou, positive_box, valid_box
from shared.model import completion_logprobs
from shared.prompts import parse_response


def load_adapters(model, adapter):
    model = PeftModel.from_pretrained(model, adapter, is_trainable=True)
    model.load_adapter(adapter, adapter_name="reference", is_trainable=False)
    model.set_adapter("default")
    return model


class Similarity:
    def __init__(self, bert_model):
        self.bert_model = bert_model
        self.bert = None
        self.rouge = None

    def __call__(self, text, target):
        if self.bert is None:
            from bert_score import BERTScorer
            from rouge_score.rouge_scorer import RougeScorer

            self.bert = BERTScorer(model_type=self.bert_model, num_layers=9, device="cpu")
            self.rouge = RougeScorer(["rougeL"], use_stemmer=False)
        return (
            self.rouge.score(target, text)["rougeL"].fmeasure
            + self.bert.score([text], [target])[2].item()
        )


def normalized_center_distance(box, reference):
    x, y, w, h = box
    u, v, s, t = reference
    distance = math.hypot((x - u) + (w - s) / 2, (y - v) + (h - t) / 2)
    return distance / max(1.0, math.sqrt(s) * math.sqrt(t))


def spatial_score(box, target, template):
    if not positive_box(box) or not positive_box(target):
        return 0.0
    score = iou(box, target) + 0.25 / (1 + normalized_center_distance(box, target))
    if (
        positive_box(template)
        and normalized_center_distance(target, template) >= 0.5
        and iou(template, target) < 0.3
    ):
        distance = normalized_center_distance(box, template)
        score -= 0.10 * max(0.0, 1 - distance / 0.25)
    return max(0.0, score)


def reward(text, row, similarity, reasoning):
    dt = row["dt"]
    output = parse_response(text, unknown=row["unknown"], reasoning=reasoning, num_boxes=len(dt))
    groundtruth = row["groundtruth"]
    rst = 0.0
    min_dt = min(dt)
    for index, (time, box, target) in enumerate(zip(dt, output.boxes, groundtruth[2:])):
        if valid_box(box):
            rst += (
                0.5 * math.log10(time - min_dt + 5)
                * spatial_score(box, target, groundtruth[index % 2])
            )
    rmu = 0.0
    if row["unknown"] and reasoning and output.modality == row["modality"] and output.reasoning:
        rmu = similarity(output.reasoning, row["cot"])
    return rst, rmu, float(output.format_ok)


@torch.no_grad()
def rollout(model, inputs, row, reasoning, similarity, tokenizer, group, tokens):
    samples, old_logprobs, rewards = [], [], []
    for _ in range(group):
        ids = model.generate(
            **inputs, do_sample=True, temperature=1.0, top_p=1.0, top_k=0,
            repetition_penalty=1.0, max_new_tokens=tokens,
        )[:, inputs.input_ids.shape[1]:]
        samples.append(ids)
        answer = tokenizer.decode(ids[0], skip_special_tokens=True)
        rewards.append(reward(answer, row, similarity, reasoning))
        old_logprobs.append(completion_logprobs(model, inputs, ids))
    model.set_adapter("reference")
    try:
        reference_logprobs = [completion_logprobs(model, inputs, ids) for ids in samples]
    finally:
        model.set_adapter("default")
    return samples, old_logprobs, reference_logprobs, rewards


def grpo_backward(policy, inputs, rollout_result, *, last_prompt, prompts_per_step):
    samples, old_logprobs, reference_logprobs, rewards = rollout_result
    totals = torch.tensor(rewards, device=inputs.input_ids.device).sum(1)
    advantages = (totals - totals.mean()) / (totals.std() + 1e-4)
    for index, (ids, old, reference, advantage) in enumerate(
        zip(samples, old_logprobs, reference_logprobs, advantages, strict=True)
    ):
        sync = last_prompt and index == len(samples) - 1
        context = nullcontext() if sync else getattr(policy, "no_sync", nullcontext)()
        with context:
            current = completion_logprobs(policy, inputs, ids)
            ratio = (current - old).exp()
            gap = reference - current
            kl = gap.exp() - gap - 1
            clipped = torch.minimum(ratio * advantage, ratio.clamp(0.8, 1.2) * advantage)
            loss = (0.05 * kl - clipped).mean() / len(samples)
            (loss / prompts_per_step).backward()
