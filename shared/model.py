import torch
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration


def load_model(base, pixels, device):
    processor = AutoProcessor.from_pretrained(base, min_pixels=4 * 28**2, max_pixels=pixels * 28**2)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        base, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to(device)
    return model, processor


def completion_logprobs(model, inputs, ids):
    tokens = torch.cat([inputs.input_ids, ids], dim=1)
    args = dict(inputs, input_ids=tokens, attention_mask=torch.ones_like(tokens))
    logits = model(**args, use_cache=False, logits_to_keep=ids.shape[1] + 1).logits[:, :-1].float()
    return logits.log_softmax(-1).gather(-1, ids.unsqueeze(-1)).squeeze(-1)
