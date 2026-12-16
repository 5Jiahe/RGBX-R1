import argparse
from datetime import timedelta
import hashlib
import json
import math
import os
import random
from pathlib import Path
from time import perf_counter

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from shared.data import DIRECT_ANSWER_FRACTION, load_training_rows, training_examples
from shared.model import load_model
from shared.prompts import PROMPT_VERSION, chat_prompt, model_images
from train.grpo import Similarity, grpo_backward, load_adapters, rollout
from train.sft import add_lora, mtw, sft_loss


GRPO_STEPS = 2500


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, default=str) + "\n", encoding="utf-8")
    temporary.replace(path)


def validate_sft_split(adapter, sft_data, grpo_split):
    directory = Path(adapter).parent
    manifest = directory / "split.json"
    if sft_data is None:
        if manifest.is_file() and json.loads(manifest.read_bytes()) != grpo_split:
            raise ValueError("Specify --sft-data when the two stages use different annotations")
        return
    saved_run = json.loads((directory / "run.json").read_bytes())
    if saved_run.get("stage") != "sft" or saved_run.get("prompt_version") != PROMPT_VERSION:
        raise ValueError("Expected a matching SFT run configuration next to the adapter")
    digest = hashlib.sha256(Path(sft_data).read_bytes()).hexdigest()
    if json.loads(manifest.read_bytes()).get("data_sha256") != digest:
        raise ValueError("The SFT annotation does not match the adapter's training split")


def train(args, device, rank, world_size):
    torch.manual_seed(args.seed + rank)
    rng = random.Random(args.seed + 1)
    rows, split = load_training_rows(args.data, args.image_root, args.seed, args.cot_limit)
    is_sft = args.stage == "sft"
    selected = split["sft_indices"]
    examples = training_examples(
        rows, selected, stage=args.stage, seed=args.seed, direct_fraction=args.direct_answer_fraction
    )
    if not examples:
        raise ValueError("No training examples with valid template boxes")
    if not is_sft:
        validate_sft_split(args.adapter, args.sft_data, split)
    epoch_steps = math.ceil(len(examples) / world_size)
    steps = args.steps or (3 * epoch_steps if is_sft else GRPO_STEPS)
    batch = 1 if is_sft else args.prompts_per_step
    output = Path(args.output)
    recovery_path = output / "recovery.pt"
    restarting = args.resume or (
        not is_sft and int(os.getenv("TORCHELASTIC_RESTART_COUNT", "0")) > 0
    )
    recovery = None
    sampling_config = (
        PROMPT_VERSION, split["data_sha256"], args.seed, args.direct_answer_fraction, world_size, batch
    )
    if args.resume or (restarting and recovery_path.is_file()):
        recovery = torch.load(recovery_path, map_location="cpu", weights_only=True)
        if recovery["sampling_config"] != sampling_config or recovery["step"] > steps:
            raise ValueError("Recovery state does not match the current data or training parameters")

    model, processor = load_model(args.base, args.pixels, device)
    tokenizer = processor.tokenizer
    if is_sft:
        model = add_lora(model)
        weights = mtw(rows, selected, tokenizer)
    else:
        model = load_adapters(model, args.adapter)
        similarity = Similarity(args.bert_model)
    model.peft_config["default"].base_model_name_or_path = str(args.base)
    checkpointing = model.config.text_config.hidden_size >= 3500
    if checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        for layer in model.modules():
            if isinstance(layer, torch.nn.Dropout):
                layer.p = 0.0

    if world_size > 1:
        dist.init_process_group(
            "nccl", device_id=device, timeout=timedelta(seconds=args.ddp_timeout_seconds)
        )
    policy = (
        DistributedDataParallel(model, device_ids=[device.index], broadcast_buffers=False)
        if world_size > 1 else model
    )
    policy.train(checkpointing)
    trainable = {name: param for name, param in model.named_parameters() if param.requires_grad}
    optimizer = torch.optim.AdamW(trainable.values(), lr=args.lr, weight_decay=0.0)
    completed = 0
    if recovery is not None:
        completed = recovery["step"]
        with torch.no_grad():
            for name, param in trainable.items():
                param.copy_(recovery["parameters"][name])
        optimizer.load_state_dict(recovery["optimizer"])
        examples = recovery["examples"]
        rng.setstate(recovery["sampler_rng"])
        cpu_rng, cuda_rng = recovery["rank_rng"][rank]
        torch.set_rng_state(cpu_rng)
        if cuda_rng is not None:
            torch.cuda.set_rng_state(cuda_rng, device)
        del recovery

    if rank == 0:
        output.mkdir(parents=True, exist_ok=restarting)
        write_json(output / "split.json", split)
        write_json(output / "run.json", dict(
            vars(args), prompt_version=PROMPT_VERSION, world_size=world_size,
            examples_per_epoch=len(examples), optimizer_steps=steps,
        ))
        if restarting:
            print(f"[grpo recovery] resuming after step {completed}", flush=True)
    if world_size > 1:
        dist.barrier()

    optimizer.zero_grad()
    rewards = []
    for microstep in range(completed * batch, steps * batch):
        step = microstep // batch + 1
        last_prompt = (microstep + 1) % batch == 0
        if microstep % batch == 0:
            started = perf_counter()
        position = microstep % epoch_steps
        if position == 0:
            rng.shuffle(examples)
        index, reasoning = examples[(position * world_size + rank) % len(examples)]
        row = rows[index]
        prefix = chat_prompt(processor, row, row["unknown"], reasoning=reasoning)
        inputs = processor(text=[prefix], images=model_images(row), return_tensors="pt").to(device)
        if is_sft:
            loss = sft_loss(policy, inputs, row, reasoning, tokenizer, weights[row["modality"]])
            loss.backward()
            metrics = {"loss": loss.item()}
        else:
            model.eval()
            result = rollout(model, inputs, row, reasoning, similarity, tokenizer, args.group, args.tokens)
            model.train(checkpointing)
            grpo_backward(policy, inputs, result, last_prompt=last_prompt, prompts_per_step=batch)
            rewards.append(result[3])
            metrics = {"rewards": rewards}
        if not last_prompt:
            continue

        norm = torch.nn.utils.clip_grad_norm_(trainable.values(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        optimizer.zero_grad()
        save_recovery = not is_sft and (step == 1 or step % args.recovery_every == 0 or step == steps)
        if save_recovery:
            metrics["rank_rng"] = (
                torch.get_rng_state(),
                torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
            )
        gathered = [metrics]
        if world_size > 1:
            gathered = [None] * world_size if rank == 0 else None
            dist.gather_object(metrics, gathered, dst=0)
        if rank == 0:
            if step % 100 == 0 or step == steps:
                model.save_pretrained(output / f"step-{step}", selected_adapters=["default"])
            if save_recovery:
                temporary = recovery_path.with_suffix(".tmp")
                torch.save({
                    "step": step,
                    "sampling_config": sampling_config,
                    "parameters": {name: param.detach().cpu() for name, param in trainable.items()},
                    "optimizer": optimizer.state_dict(),
                    "examples": examples,
                    "sampler_rng": rng.getstate(),
                    "rank_rng": [record["rank_rng"] for record in gathered],
                }, temporary)
                temporary.replace(recovery_path)
            report = {"step": step, "grad_norm": float(norm), "step_wall_s": round(perf_counter() - started, 3)}
            if is_sft:
                report["loss"] = sum(record["loss"] for record in gathered) / world_size
            else:
                report["rewards"] = [group for record in gathered for group in record["rewards"]]
            print(json.dumps(report), flush=True)
        rewards = []
    if world_size > 1:
        dist.barrier()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("sft", "grpo"))
    parser.add_argument("--base", default="models/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--data")
    parser.add_argument("--image-root", default="data/images")
    parser.add_argument("--bert-model", default="models/bert-base-uncased")
    parser.add_argument("--sft-data")
    parser.add_argument("--adapter")
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--steps", type=int, help=f"Optimizer steps (default: 3 SFT epochs or {GRPO_STEPS} GRPO steps)"
    )
    parser.add_argument("--cot-limit", type=int)
    parser.add_argument("--direct-answer-fraction", type=float, default=DIRECT_ANSWER_FRACTION)
    parser.add_argument("--pixels", type=int)
    parser.add_argument("--tokens", type=int, default=1024)
    parser.add_argument("--group", type=int, default=8)
    parser.add_argument("--prompts-per-step", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-6)
    parser.add_argument("--ddp-timeout-seconds", type=int, default=900)
    parser.add_argument("--recovery-every", type=int, default=10)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.resume:
        if args.stage != "grpo":
            parser.error("--resume requires GRPO")
        previous = json.loads((Path(args.output) / "run.json").read_bytes())
        if previous.get("stage") != "grpo" or previous.get("prompt_version") != PROMPT_VERSION:
            parser.error("The output directory must contain a GRPO run from this release")
        for key in vars(args).keys() - {"stage", "output", "resume"}:
            if key in previous:
                setattr(args, key, previous[key])
        args.steps = previous.get("optimizer_steps", args.steps)
    if args.stage == "grpo" and not args.adapter:
        parser.error("GRPO requires an SFT adapter")
    if args.stage == "sft" and (args.adapter or args.sft_data):
        parser.error("--adapter and --sft-data are GRPO options")
    if args.data is None:
        args.data = "data/sft_4190.json" if args.stage == "sft" else "data/grpo.json"
    if args.pixels is None:
        args.pixels = 256 if args.stage == "sft" else 96
    if args.stage == "grpo" and args.cot_limit is None:
        args.cot_limit = 4100
    if not 0 <= args.direct_answer_fraction <= 1 or args.group < 2 or min(
        args.pixels, args.tokens, args.prompts_per_step, args.recovery_every, args.ddp_timeout_seconds
    ) < 1 or (args.steps is not None and args.steps < 1) or (args.cot_limit is not None and args.cot_limit < 1):
        parser.error("Invalid training parameters")
    for key in ("base", "data", "image_root", "sft_data", "adapter", "output"):
        if getattr(args, key) is not None:
            setattr(args, key, str(Path(getattr(args, key)).resolve()))
    if Path(args.bert_model).exists():
        args.bert_model = str(Path(args.bert_model).resolve())
    world_size = int(os.getenv("WORLD_SIZE", "1"))
    rank = int(os.getenv("RANK", "0"))
    device = torch.device("cuda", int(os.getenv("LOCAL_RANK", "0")))
    torch.cuda.set_device(device)
    try:
        train(args, device, rank, world_size)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
