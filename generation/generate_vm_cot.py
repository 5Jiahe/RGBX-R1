import argparse
import base64
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import fcntl
import hashlib
import io
import json
import math
from pathlib import Path
import re
import sqlite3
import sys
from tempfile import NamedTemporaryFile

import numpy as np
from PIL import Image, ImageDraw

from generation.backends import call_api, load_local_model
from shared.boxes import positive_box
from shared.data import training_frames

TEMPLATE = Path(__file__).resolve().with_name("vm_cot_prompt.txt")
PROMPT_DIR = TEMPLATE.parent / "prompts"
STAGES = ("understand", "associate", "validate")
STAGED_PLAN = (
    ("understand", 1, ("understand",)),
    ("associate", 2, ("associate",)),
    ("validate", None, ("validate",)),
    ("summarize", 0, STAGES),
)
DEFAULT_LENGTH_GUIDANCE = (
    "Aim for roughly 250–450 English words across the three sections, and adjust the length "
    "to the evidence in the images. A clear sample with one search pair can be shorter. "
    "Exceed 450 words when ambiguity or meaningful changes between modalities warrant more explanation."
)
GUIDANCE = {
    "depth": (
        "Gray level encodes distance from the camera. Among valid pixels, darker means closer "
        "and lighter means farther. Pure black can also mark missing depth. A gray-level boundary "
        "can separate a foreground object from its background and reveal its outline even when "
        "their RGB colors are similar. Use RGB color, texture and scene context to distinguish "
        "candidates at similar depth or fill in where depth is sparse."
    ),
    "thermal": (
        "In these white-hot thermal images, warmer visible surfaces generally appear brighter "
        "and cooler ones darker. A person, animal or hot object may stand out against a cooler "
        "background. The brightness pattern can reveal an outline and which parts appear warmer, "
        "especially when RGB is dark or low contrast. Use RGB appearance and scene context to "
        "tell apart similarly bright objects. Gray levels describe relative thermal contrast "
        "within the image."
    ),
    "event": (
        "Red points mark brightness increases above the event threshold and blue points mark "
        "decreases. A white region has no displayed event in the accumulation window. The red "
        "and blue points tend to trace changing edges, often preserving a moving object's outline "
        "when RGB is blurred. Use RGB color, texture and landmarks to identify whose edges they are "
        "and locate the target when events are sparse. Camera motion can also create event edges."
    ),
}


def encode_image(image, image_format):
    buffer = io.BytesIO()
    if image_format == "jpeg":
        image.save(buffer, format="JPEG", quality=90)
    else:
        image.save(buffer, format="PNG")
    data = base64.b64encode(buffer.getvalue()).decode("ascii")
    return {
        "type": "image_url",
        "image_url": {"url": f"data:image/{image_format};base64,{data}"},
    }


def draw_reference(image, box, original_size):
    if len(box) != 4 or not all(math.isfinite(value) for value in box):
        raise ValueError("template box must contain four finite xywh coordinates")
    x, y, w, h = box
    width, height = original_size
    if (
        w <= 0
        or h <= 0
        or min(width, x + w) <= max(0, x)
        or min(height, y + h) <= max(0, y)
    ):
        raise ValueError("template box has no visible area")
    sx, sy = image.width / width, image.height / height
    left, top = max(0, round(x * sx)), max(0, round(y * sy))
    right = min(image.width - 1, round((x + w) * sx))
    bottom = min(image.height - 1, round((y + h) * sy))
    left, top = min(left, right), min(top, bottom)
    ImageDraw.Draw(image).rectangle(
        (left, top, right, bottom),
        outline=(0, 255, 0),
        width=max(1, min(image.size) // 180),
    )


def build_image_parts(row, max_side, image_root, image_count):
    modality = row["modality"]
    paths = [image_root / path for path in row["path"]]
    if len(paths) not in (4, 6, 8) or len(paths) != len(row["groundtruth"]):
        raise ValueError("expected 4, 6 or 8 paired images and one box per image")
    images, original_sizes, depth_arrays = [], [], {}
    for i, path in enumerate(paths[:image_count]):
        with Image.open(path) as image:
            original_sizes.append(image.size)
            if (
                modality == "depth"
                and i % 2
                and (image.mode.startswith("I") or image.mode == "F")
            ):
                depth_arrays[i] = np.asarray(image, dtype=np.float32)
                images.append(None)
            else:
                images.append(image.convert("RGB"))

    if depth_arrays:
        values = np.concatenate([frame.ravel() for frame in depth_arrays.values()])
        valid = values[np.isfinite(values) & (values > 0)]
        upper = np.percentile(valid, 99) if valid.size else 1.0
        for i, frame in depth_arrays.items():
            pixels = np.zeros(frame.shape, dtype=np.uint8)
            mask = np.isfinite(frame) & (frame > 0)
            pixels[mask] = 1 + np.rint(254 * np.minimum(frame[mask] / upper, 1)).astype(
                np.uint8
            )
            images[i] = Image.fromarray(pixels).convert("RGB")

    content = []
    for i, image in enumerate(images):
        image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        label = modality if i % 2 else "RGB"
        if i < 2:
            box = row["groundtruth"][i]
            width, height = original_sizes[i]
            draw_reference(image, box, original_sizes[i])
            description = (
                f"Pair 0, {label}, template. Original image {width} × {height} pixels. "
                f"Green target box (original xywh) = {json.dumps(box)}."
            )
        else:
            description = f"Pair {i // 2}, {label}, search."
        content.append({"type": "text", "text": description})
        content.append(encode_image(image, "png" if i % 2 or i < 2 else "jpeg"))
    return content


def parse_sections(content, expected):
    if not isinstance(content, str):
        raise ValueError("assistant content is not text")
    content = content.strip()
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", content, flags=re.I | re.S)
    try:
        sections = json.loads(fenced[1] if fenced else content)
    except json.JSONDecodeError:
        raise ValueError("assistant content is not a JSON object") from None
    if not isinstance(sections, dict) or set(sections) != set(expected):
        raise ValueError(f"expected these JSON keys: {', '.join(expected)}")
    for stage in expected:
        paragraph = sections[stage]
        if not isinstance(paragraph, str):
            raise ValueError(f"{stage} is not text")
        if not paragraph.strip() or re.search(
            r"<\s*/?\s*(think|answer|modality)\b", paragraph, re.I
        ):
            raise ValueError(f"{stage} is empty or contains training tags")
        sections[stage] = " ".join(paragraph.split())
    return sections


def format_sections(sections):
    return "\n\n".join(
        f"{stage.title()}: {sections[stage]}" for stage in STAGES if stage in sections
    )


def generate_process(row, templates, args, backend):
    modality = row["modality"]
    observations = {}
    plan = STAGED_PLAN if args.mode == "staged" else (("single", None, STAGES),)
    for step, image_count, expected in plan:
        prompt = templates[step].format(
            modality=modality,
            guidance=GUIDANCE[modality],
            search_pairs=len(row["path"]) // 2 - 1,
            length_guidance=DEFAULT_LENGTH_GUIDANCE,
            previous=json.dumps(observations, ensure_ascii=False, indent=2),
        )
        image_parts = build_image_parts(row, args.max_side, args.image_root, image_count)
        images_in_call = len(image_parts) // 2
        content = [{"type": "text", "text": prompt}, *image_parts]
        if args.dry_run:
            print(f"{step.title()} ({images_in_call} images)")
            print("\n".join(part["text"] for part in content if part["type"] == "text"))
            if step in STAGES:
                observations[step] = f"[{step.title()} output]"
            continue

        max_tokens = args.max_tokens
        if args.max_tokens_8_images is not None and images_in_call == 8:
            max_tokens = args.max_tokens_8_images
        text, incomplete = backend(
            [{"role": "user", "content": content}],
            max_tokens=max_tokens,
            temperature=args.temperature,
        )
        if incomplete:
            prefix = format_sections(observations)
            if prefix and text:
                return f"{prefix}\n\n{step.title()} fragment: {text}", True
            return prefix or text, True
        sections = parse_sections(text, expected)
        if step in ("single", "summarize"):
            return format_sections(sections), False
        observations.update(sections)
    return "", False


def generate_one(row, templates, args, backend):
    try:
        process, incomplete = generate_process(row, templates, args, backend)
        return process, incomplete, None
    except (OSError, KeyError, TypeError, ValueError) as exc:
        return "", None, f"{type(exc).__name__}: {exc}"


def run_pending(db, pending, rows, templates, args, backend, save_snapshot):
    indices = iter(pending)
    done_count = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        active = {}
        for _ in range(min(args.workers, len(pending))):
            i = next(indices)
            active[pool.submit(generate_one, rows[i], templates, args, backend)] = i
        while active:
            finished, _ = wait(active, return_when=FIRST_COMPLETED)
            for job in finished:
                i = active.pop(job)
                process, incomplete, error = job.result()
                with db:
                    db.execute(
                        "INSERT OR REPLACE INTO results (row_id, process, error, incomplete) "
                        "VALUES (?, ?, ?, ?)",
                        (i, process, error, incomplete),
                    )
                done_count += 1
                message = error if error else "OK"
                if incomplete:
                    message = "TRUNCATED (token limit)"
                print(
                    f"[{done_count}/{len(pending)}] sample {i + 1} {rows[i]['name']}: {message}",
                    flush=True,
                )
                if args.save_every and done_count % args.save_every == 0:
                    save_snapshot()
            for _ in finished:
                next_index = next(indices, None)
                if next_index is None:
                    break
                active[
                    pool.submit(generate_one, rows[next_index], templates, args, backend)
                ] = next_index


def write_training_json(output, db, rows, row_ids):
    completed = {
        i: (process, bool(incomplete))
        for i, process, incomplete in db.execute(
            "SELECT row_id, process, incomplete FROM results WHERE error IS NULL"
        )
    }
    with NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        prefix=f".{output.name}.",
        suffix=".tmp",
        dir=output.parent,
        delete=False,
    ) as tmp:
        temporary = Path(tmp.name)
        try:
            exported = []
            for i in row_ids:
                if i not in completed or completed[i][1]:
                    continue
                row = rows[i].copy()
                row.pop("vm_cot_quality", None)
                row["process"], row["vm_cot_incomplete"] = completed[i]
                if row_ids.step > 1:
                    row["vm_cot_source_row"] = i + 1
                exported.append(row)
            json.dump(exported, tmp, ensure_ascii=False, indent=2)
            tmp.write("\n")
            tmp.close()
            temporary.replace(output)
        finally:
            temporary.unlink(missing_ok=True)
    truncated = sum(incomplete for _, incomplete in completed.values())
    return len(completed) - truncated, truncated


def run(args, source, rows, templates, selected, row_ids):
    output = args.output.resolve()
    if output == args.input.resolve():
        raise ValueError("output must differ from the source JSON")
    output.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = output.with_suffix(output.suffix + ".sqlite3")
    lock = output.with_suffix(output.suffix + ".lock")
    with lock.open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError(f"another process is writing {output}") from None
        if output.exists() and not checkpoint.is_file():
            raise ValueError(
                f"{output} already exists without its generation checkpoint"
            )
        with sqlite3.connect(checkpoint) as db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS run (id INTEGER PRIMARY KEY, signature TEXT)"
            )
            token_limits = args.max_tokens
            if args.max_tokens_8_images is not None:
                token_limits = {"default": args.max_tokens, "8_images": args.max_tokens_8_images}
            settings = {
                "source": hashlib.sha256(source).hexdigest(),
                "image_root": str(args.image_root),
                "prompts": {
                    step: hashlib.sha256(template.encode()).hexdigest()
                    for step, template in templates.items()
                },
                "guidance": GUIDANCE,
                "response_stages": STAGES,
                "generation": {
                    "backend": args.backend,
                    "mode": args.mode,
                    "local_model": args.local_model if args.backend == "local" else None,
                    "temperature": args.temperature,
                    "token_limits": token_limits,
                    "max_side": args.max_side,
                },
            }
            if args.num_shards > 1:
                settings["shard"] = [args.shard, args.num_shards]
            signature = json.dumps(settings)
            previous = db.execute("SELECT signature FROM run WHERE id=1").fetchone()
            if previous and previous[0] != signature:
                previous_settings = json.loads(previous[0])
                if previous_settings.get("api") is None:
                    previous_settings.pop("api", None)
                if args.resume_with_new_token_limits and isinstance(
                    previous_settings.get("generation"), dict
                ):
                    previous_settings["generation"]["token_limits"] = token_limits
                if previous_settings != json.loads(signature):
                    raise ValueError(
                        "source JSON, prompt, shard or generation settings changed; choose a new output"
                    )
            db.execute(
                "CREATE TABLE IF NOT EXISTS results (row_id INTEGER PRIMARY KEY, "
                "process TEXT, error TEXT, incomplete INTEGER)"
            )
            db.execute("INSERT OR REPLACE INTO run VALUES (1, ?)", (signature,))
            db.commit()
            completed = {
                i
                for (i,) in db.execute(
                    "SELECT row_id FROM results WHERE error IS NULL AND incomplete = 0"
                )
            }
            pending = [i for i in selected if i not in completed][: args.limit]

            def save_snapshot():
                complete, truncated = write_training_json(output, db, rows, row_ids)
                print(
                    f"Exported {complete} complete VM-CoTs to {output}. "
                    f"Truncated samples pending retry: {truncated}",
                    flush=True,
                )

            try:
                if pending:
                    backend = (
                        call_api
                        if args.backend == "api"
                        else load_local_model(args.local_model)
                    )
                    run_pending(db, pending, rows, templates, args, backend, save_snapshot)
            finally:
                if db.execute("SELECT 1 FROM results LIMIT 1").fetchone():
                    save_snapshot()
            failures = {
                i
                for (i,) in db.execute(
                    "SELECT row_id FROM results WHERE error IS NOT NULL"
                )
            }
            return bool(failures.intersection(pending))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path, help="input sample JSON")
    parser.add_argument(
        "--image-root",
        type=Path,
        help="base directory for relative image paths (default: the input JSON's directory)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="new training JSON, also used to locate its resume state",
    )
    parser.add_argument("--prompt-file", type=Path, default=TEMPLATE, help="single-call prompt")
    parser.add_argument("--backend", choices=("api", "local"), default="local")
    parser.add_argument("--mode", choices=("single", "staged"), default="staged")
    parser.add_argument("--local-model", default="Qwen/Qwen2.5-VL-32B-Instruct")
    parser.add_argument("--modality", choices=sorted(GUIDANCE))
    parser.add_argument(
        "--limit", type=int, help="maximum pending rows to process this run"
    )
    parser.add_argument("--num-shards", type=int, default=1, help="number of round-robin shards")
    parser.add_argument("--shard", type=int, default=1, help="one-based shard number")
    parser.add_argument(
        "--save-every",
        type=int,
        default=0,
        help="export JSON after this many processed samples (0 exports at the end only)",
    )
    parser.add_argument("--workers", type=int)
    parser.add_argument("--temperature", type=float, default=0.25)
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=2400,
        help="output token limit (default: %(default)s)",
    )
    parser.add_argument(
        "--max-tokens-8-images",
        type=int,
        help="override the output token limit for eight-image samples",
    )
    parser.add_argument(
        "--resume-with-new-token-limits",
        action="store_true",
        help="allow changing only token limits when resuming an existing checkpoint",
    )
    parser.add_argument("--max-side", type=int, default=1024)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="encode one sample by default without posting it",
    )
    args = parser.parse_args()
    if args.workers is None:
        args.workers = 1 if args.backend == "local" else 2
    if min(args.workers, args.max_tokens, args.max_side) < 1:
        parser.error("workers and token/image limits must be positive")
    if args.backend == "local" and args.workers != 1:
        parser.error("local inference requires one worker per model instance")
    if args.limit is not None and args.limit < 1:
        parser.error("limit must be positive")
    if args.max_tokens_8_images is not None and args.max_tokens_8_images < 1:
        parser.error("max-tokens-8-images must be positive")
    if not 1 <= args.shard <= args.num_shards:
        parser.error("shard must be between 1 and num-shards")
    if args.save_every < 0:
        parser.error("save-every must be nonnegative")
    if not args.dry_run and args.output is None:
        parser.error("--output is required for generation")
    args.image_root = (args.image_root or args.input.parent).resolve()
    try:
        source = args.input.read_bytes()
        rows = json.loads(source)
        if not isinstance(rows, list) or not all(
            isinstance(row, dict) and isinstance(row.get("name"), str) for row in rows
        ):
            raise ValueError("input JSON must be an array of sample objects with string names")
        for row in rows:
            paths, _ = training_frames(row, args.image_root)
            row["path"] = [path.as_posix() for path in paths]
        prompt_paths = (
            {"single": args.prompt_file}
            if args.mode == "single"
            else {step: PROMPT_DIR / f"{step}.txt" for step, _, _ in STAGED_PLAN}
        )
        templates = {step: path.read_text(encoding="utf-8") for step, path in prompt_paths.items()}
        row_ids = range(args.shard - 1, len(rows), args.num_shards)
        selected = [
            i
            for i in row_ids
            if all(map(positive_box, rows[i]["groundtruth"][:2]))
            and (not args.modality or rows[i]["modality"] == args.modality)
        ]
        if not selected:
            raise ValueError("no samples match the requested selection")
        if args.dry_run:
            for i in selected[: args.limit or 1]:
                print(f"Sample {i + 1} {rows[i]['name']}")
                generate_process(rows[i], templates, args, backend=None)
            return 0
        return int(run(args, source, rows, templates, selected, row_ids))
    except (ImportError, OSError, RuntimeError, ValueError, KeyError, TypeError, sqlite3.Error) as exc:
        print(f"VM-CoT generation: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
