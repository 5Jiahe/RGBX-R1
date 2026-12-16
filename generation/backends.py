import base64
from io import BytesIO

from PIL import Image


def call_api(messages, *, max_tokens, temperature) -> tuple[str, bool]:
    raise NotImplementedError("Implement call_api in generation/backends.py to return (text, truncated).")


def load_local_model(model_path):
    import torch
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    processor = AutoProcessor.from_pretrained(model_path)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_path, torch_dtype="auto", device_map="auto"
    ).eval()
    eos_ids = model.generation_config.eos_token_id
    if isinstance(eos_ids, int):
        eos_ids = [eos_ids]

    def call_local(messages, *, max_tokens, temperature) -> tuple[str, bool]:
        images = []
        conversation = []
        for message in messages:
            content = []
            for part in message["content"]:
                if part["type"] == "image_url":
                    data_url = part["image_url"]["url"]
                    with Image.open(BytesIO(base64.b64decode(data_url.split(",", 1)[1]))) as image:
                        images.append(image.convert("RGB"))
                    content.append({"type": "image"})
                else:
                    content.append(part)
            conversation.append({"role": message["role"], "content": content})

        prompt = processor.apply_chat_template(
            conversation, tokenize=False, add_generation_prompt=True
        )
        inputs = processor(text=[prompt], images=images or None, return_tensors="pt")
        inputs = inputs.to(model.device)
        options = {"max_new_tokens": max_tokens, "do_sample": temperature > 0}
        if temperature > 0:
            options["temperature"] = temperature
        with torch.inference_mode():
            output_ids = model.generate(**inputs, **options)
        tokens = output_ids[0, inputs.input_ids.shape[-1]:]
        reached_limit = (
            len(tokens) == max_tokens and int(tokens[-1]) not in (eos_ids or [])
        )
        text = processor.decode(
            tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        return text, reached_limit

    return call_local
