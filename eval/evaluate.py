import argparse
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist
from peft import PeftModel

from shared.boxes import iou
from shared.data import load_eval_rows
from shared.model import load_model
from shared.prompts import chat_prompt, model_images, parse_response


MODES = {
    "m_k": (False, True),
    "m_k_wo_cot": (False, False),
    "m_u": (True, True),
    "m_u_wo_cot": (True, False),
}


def hits_for_response(text, row, unknown, reasoning):
    targets = row["groundtruth"][2:]
    output = parse_response(text, unknown=unknown, reasoning=reasoning, num_boxes=len(targets))
    hits = sum(
        box is not None and iou(box, target) >= 0.5
        for box, target in zip(output.boxes, targets)
    )
    return int(output.format_ok), hits, len(targets)


def summarize(counts):
    passed, samples, hits, frames = counts
    return {"format_rate": passed / samples, "iou@0.5": hits / frames}


@torch.no_grad()
def evaluate(args, suites, device, rank, world_size):
    unknown, reasoning = MODES[args.mode]
    model, processor = load_model(args.base, args.pixels, device)
    if args.adapter:
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()
    processor.tokenizer.padding_side = "left"
    if rank == 0:
        args.output.mkdir(parents=True)
    if world_size > 1:
        dist.barrier()

    summary = {"datasets": {}}
    total = [0, 0, 0, 0]
    for path, rows in suites:
        local = rows[rank::world_size]
        passed = hits = frames = 0
        for start in range(0, len(local), args.batch_size):
            batch = local[start:start + args.batch_size]
            prompts = [chat_prompt(processor, row, unknown, reasoning=reasoning) for row in batch]
            images = [image for row in batch for image in model_images(row)]
            inputs = processor(text=prompts, images=images, padding=True, return_tensors="pt").to(device)
            generated = model.generate(**inputs, max_new_tokens=args.tokens, do_sample=False)
            responses = processor.batch_decode(
                generated[:, inputs.input_ids.shape[1]:], skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )
            for row, text in zip(batch, responses, strict=True):
                valid, match, expected = hits_for_response(text, row, unknown, reasoning)
                passed += valid
                hits += match
                frames += expected

        counts = torch.tensor([passed, len(local), hits, frames], dtype=torch.int64, device=device)
        if world_size > 1:
            dist.reduce(counts, dst=0)
        if rank == 0:
            counts = counts.tolist()
            result = summarize(counts)
            summary["datasets"][path.stem] = result
            total = [a + b for a, b in zip(total, counts, strict=True)]
            summary["overall"] = summarize(total)
            temporary = args.output / "summary.json.tmp"
            temporary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
            temporary.replace(args.output / "summary.json")
            print(path.stem, json.dumps(result), flush=True)
    if rank == 0:
        print("overall", json.dumps(summary["overall"]), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="models/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--adapter")
    parser.add_argument("--eval-data", type=Path, default=Path("data/eval"))
    parser.add_argument("--image-root", type=Path, default=Path("data/images"))
    parser.add_argument("--lasher-root", type=Path)
    parser.add_argument("--mode", choices=MODES, default="m_k_wo_cot")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--pixels", type=int, default=96)
    parser.add_argument("--tokens", type=int, default=1024)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    if not args.check_only and args.output is None:
        parser.error("--output is required for evaluation")
    if min(args.batch_size, args.pixels, args.tokens) < 1 or (args.limit is not None and args.limit < 1):
        parser.error("Batch size, pixels, tokens, and limit must be positive")
    paths = [args.eval_data] if args.eval_data.is_file() else sorted(args.eval_data.glob("*.json"))
    if not paths:
        parser.error(f"No annotations found at {args.eval_data}")
    suites = [(path, load_eval_rows(path, args.image_root, args.limit, args.lasher_root)) for path in paths]
    if args.check_only:
        for path, rows in suites:
            print(f"{path.stem}: {len(rows)} samples", flush=True)
        return

    world_size = int(os.getenv("WORLD_SIZE", "1"))
    rank = int(os.getenv("RANK", "0"))
    device = torch.device("cuda", int(os.getenv("LOCAL_RANK", "0")))
    torch.cuda.set_device(device)
    if world_size > 1:
        dist.init_process_group("nccl", device_id=device)
    try:
        evaluate(args, suites, device, rank, world_size)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
