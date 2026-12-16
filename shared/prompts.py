import errno
import json
import re
import sys
from dataclasses import dataclass
from time import sleep

from PIL import Image, ImageDraw

from shared.boxes import valid_box


PROMPT_VERSION = "rgbx_visual_template_v2"
MODALITY_BLOCK = r"<modality>\s*(thermal|depth|event)\s*</modality>"
STRUCTURE_TAG = re.compile(r"</?(modality|think|answer)>")
NUMBER = r"[-+]?(?:\d+(?:\.\d+)?|\.\d+)"
COORDINATE_QUAD = re.compile(
    r"(?<![\d.])" + r"\s*[,，]\s*".join([f"({NUMBER})"] * 4) + r"(?![\d.])"
)


def response_tags(unknown, reasoning):
    return (
        (("modality",) if unknown else ())
        + (("think",) if reasoning else ())
        + ("answer",)
    )


def prompt(row, unknown, *, reasoning=True):
    n = len(row["groundtruth"]) - 2
    modality = "unknown" if unknown else row["modality"]
    placeholders = {"modality": "LABEL", "think": "REASONING", "answer": "BOXES"}
    layout = "\n".join(
        f"<{tag}>{placeholders[tag]}</{tag}>" for tag in response_tags(unknown, reasoning)
    )
    instructions = [
        f"The {n + 2} images alternate RGB and X. The X modality is {modality}. "
        "The outlined regions in images 1 and 2 identify the same target. Use them to learn "
        "its appearance. Locate the target from the visual content of each search image and "
        "estimate a tight box around its current position and extent. Do not copy, shift or "
        "resize a reference or earlier box as a substitute for looking at the search image. "
        "Only reuse a box when the target visibly occupies the same region."
        " Base each box on visual evidence in that search image and your reasoning about "
        "the target's location. Do not guess from its initial position.",
        "Return exactly the following blocks, in this order, with no Markdown or text outside them:",
        layout,
    ]
    if unknown:
        instructions.append(
            "Identify X from the images. LABEL must be exactly one of: thermal, depth, event."
        )
    if reasoning:
        instructions.append(
            "In <think>, use the target's appearance, landmarks and position changes in the "
            "search images to justify the boxes. Keep template coordinates out of the reasoning."
        )
    instructions.append(
        f"Replace BOXES with a JSON array of exactly {n} boxes, one per search image in input "
        "order. Each box is an array [x, y, width, height] of finite numbers, with the top-left "
        "corner as x and y, measured in original-image pixels. Keep both the RGB and X search "
        "images in the output order, even when their boxes are identical."
    )
    return "\n".join(instructions)


def chat_prompt(processor, row, unknown, *, reasoning=True):
    return processor.apply_chat_template(
        [{
            "role": "user",
            "content": [{"type": "image"} for _ in row["images"]]
            + [{"type": "text", "text": prompt(row, unknown, reasoning=reasoning)}],
        }],
        tokenize=False,
        add_generation_prompt=True,
    )


def read_image(path):
    retryable = {errno.EIO, errno.ESTALE, errno.ETIMEDOUT, errno.EAGAIN}
    for delay in (1, 3, 8, 0):
        try:
            with Image.open(path) as image:
                return image.convert("RGB")
        except OSError as error:
            if not delay or error.errno not in retryable:
                raise
            print(f"[image I/O] {error}; retrying in {delay}s", file=sys.stderr, flush=True)
            sleep(delay)


def model_images(row):
    images = [read_image(path) for path in row["images"]]
    for image, (x, y, w, h) in zip(images[:2], row["groundtruth"][:2], strict=True):
        left, top = round(x), round(y)
        rectangle = (left, top, max(left, round(x + w) - 1), max(top, round(y + h) - 1))
        thickness = max(2, round(min(image.size) / 160))
        draw = ImageDraw.Draw(image)
        draw.rectangle(rectangle, outline="black", width=thickness + 2)
        draw.rectangle(rectangle, outline="#32ff32", width=thickness)
    return images


def remove_template_coordinates(row):
    templates = tuple(map(tuple, row["groundtruth"][:2]))

    def replace(match):
        values = tuple(map(float, match.groups()))
        return "the marked reference region" if values in templates else match[0]

    return COORDINATE_QUAD.sub(replace, row["cot"])


@dataclass
class ParsedResponse:
    boxes: list
    modality: str | None
    reasoning: str | None
    format_ok: bool


def parse_response(text, *, unknown, reasoning, num_boxes):
    think = re.search(r"<think>(.*?)</think>", text, re.S)
    answer = re.search(r"<answer>(.*?)</answer>", text, re.S)
    thought = think[1].strip() if think else None
    predicted = None
    if unknown:
        label = re.match(r"\s*" + MODALITY_BLOCK, text)
        if label and text.count("<modality>") == text.count("</modality>") == 1:
            predicted = label[1]
    boxes = []
    if answer:
        try:
            value = json.loads(answer[1])
            if isinstance(value, list):
                boxes = [box if valid_box(box) else None for box in value]
        except ValueError:
            pass

    tags = response_tags(unknown, reasoning)
    expected = [marker for tag in tags for marker in (f"<{tag}>", f"</{tag}>")]
    pattern = r"\s*".join(f"<{tag}>.*?</{tag}>" for tag in tags)
    format_ok = bool(
        re.fullmatch(r"\s*" + pattern + r"\s*", text, re.S)
        and [match[0] for match in STRUCTURE_TAG.finditer(text)] == expected
        and (not unknown or predicted is not None)
        and (not reasoning or thought)
        and len(boxes) == num_boxes
        and all(box is not None for box in boxes)
    )
    return ParsedResponse(boxes, predicted, thought, format_ok)
