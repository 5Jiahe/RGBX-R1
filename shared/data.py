import hashlib
import json
import random
import re
from pathlib import Path

from shared.boxes import positive_box, valid_box
from shared.prompts import remove_template_coordinates


DIRECT_ANSWER_FRACTION = 0.25
MODALITIES = {
    "lasher": "thermal",
    "rgbt234": "thermal",
    "visevent": "event",
    "rgbd2022": "depth",
    "depthtrack": "depth",
}


def image_relative_path(value, image_root):
    path = Path(value.split("Multiple_Pictures_Object_Tracking/")[-1])
    if path.is_absolute() and path.is_relative_to(image_root):
        path = path.relative_to(image_root)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"Expected an image path relative to the image root: {value}")
    return path


def frame_number(path):
    numbers = re.findall(r"\d+", path.stem)
    if not numbers:
        raise ValueError(f"Expected a frame number in {path}")
    return int(numbers[-1])


def check_row(row, paths):
    if (
        len(paths) not in (4, 6, 8)
        or len(paths) != len(row["groundtruth"])
        or not all(map(valid_box, row["groundtruth"]))
    ):
        raise ValueError(f"Inconsistent image paths or boxes: {row.get('name', 'unnamed sample')}")
    source = str(row.get("data_source", "")).lower()
    modality = str(row.get("modality") or MODALITIES.get(source, "")).lower()
    if modality not in MODALITIES.values() or MODALITIES.get(source, modality) != modality:
        raise ValueError(f"Invalid modality for {row.get('name')}: {modality}")
    row["modality"] = modality


def training_frames(row, image_root):
    paths = [image_relative_path(value, image_root) for value in row["path"]]
    check_row(row, paths)
    frame_ids = list(map(frame_number, paths))
    offsets = [value - frame_ids[j % 2] for j, value in enumerate(frame_ids[2:])]
    if min(offsets) <= 0:
        raise ValueError(f"Search frames must follow the template: {row['name']}")
    return paths, offsets


def load_training_rows(dataset, image_root, seed, cot_limit=None):
    content = Path(dataset).read_bytes()
    rows = json.loads(content)
    image_root = Path(image_root).resolve()
    eligible = []
    for index, row in enumerate(rows):
        paths, row["dt"] = training_frames(row, image_root)
        row["images"] = [image_root / path for path in paths]
        row["cot"] = (
            (row.get("process") or "").strip().removeprefix("<think>").removesuffix("</think>").strip()
        )
        if row.get("vm_cot_incomplete"):
            row["cot"] = ""
        if row["cot"]:
            eligible.append(index)
            row["cot"] = remove_template_coordinates(row)

    rng = random.Random(seed)
    if cot_limit is not None and cot_limit < len(eligible):
        eligible = sorted(rng.sample(eligible, cot_limit))
    unknown = set(rng.sample(eligible, round(len(eligible) / 4)))
    for index, row in enumerate(rows):
        row["unknown"] = index in unknown
    split = {
        "data_sha256": hashlib.sha256(content).hexdigest(),
        "sft_indices": eligible,
        "unknown_indices": sorted(unknown),
    }
    return rows, split


def training_examples(rows, selected, *, stage, seed, direct_fraction):
    indices = selected if stage == "sft" else range(len(rows))
    indices = [index for index in indices if all(map(positive_box, rows[index]["groundtruth"][:2]))]
    rng = random.Random(seed + 2)
    known = [index for index in indices if not rows[index]["unknown"]]
    direct = rng.sample(known, round(len(known) * direct_fraction))
    if stage == "sft":
        unknown = [index for index in indices if rows[index]["unknown"]]
        direct += rng.sample(unknown, round(len(unknown) * direct_fraction))
        return [(index, True) for index in indices] + [(index, False) for index in sorted(direct)]
    direct = set(direct)
    return [(index, index not in direct) for index in indices]


def restore_lasher(row, paths, root):
    if len(paths) < 2 or len(paths) % 2 or len(row["groundtruth"]) != len(paths) + 2:
        raise ValueError(f"Invalid LaSHeR frame layout: {row['name']}")
    sequence = root / paths[0].parent.parent
    pairs = sorted(zip(paths[::2], paths[1::2]), key=lambda pair: frame_number(pair[0]))
    pair_ids = [tuple(map(frame_number, pair)) for pair in pairs]
    if any(rgb.parent != paths[0].parent or x.parent != paths[1].parent for rgb, x in pairs):
        raise ValueError(f"Mixed LaSHeR sequences: {row['name']}")
    templates = []
    for stream in ("rgb", "x"):
        matches = list((sequence / stream).glob("z_*ref.*"))
        if len(matches) != 1 or not matches[0].is_file():
            raise ValueError(f"Expected one template under {sequence / stream}")
        templates.append(matches[0])
    rgb_template, x_template = map(frame_number, templates)
    ids = [rgb for rgb, _ in pair_ids]
    if rgb_template != x_template or rgb_template >= ids[0] or len(set(ids)) != len(ids) or any(
        rgb != x for rgb, x in pair_ids
    ):
        raise ValueError(f"Unaligned LaSHeR frames: {row['name']}")
    for stream, name in enumerate(("groundtruth.txt", "infrared.txt")):
        boxes = [
            list(map(float, line.split(",")))
            for line in (sequence / name).read_text().splitlines() if line.strip()
        ]
        if boxes != row["groundtruth"][stream::2]:
            raise ValueError(f"LaSHeR ground truth mismatch: {row['name']}")
    return [*templates, *(path for pair in pairs for path in pair)]


def load_eval_rows(annotation, image_root, limit=None, lasher_root=None):
    rows = json.loads(Path(annotation).read_bytes())[:limit]
    if not rows:
        raise ValueError(f"No records in {annotation}")
    image_root = Path(image_root).resolve()
    lasher_root = Path(lasher_root).resolve() if lasher_root else image_root
    for row in rows:
        paths = [image_relative_path(value, image_root) for value in row["path"]]
        if row["data_source"].lower() == "lasher" and len(paths) != len(row["groundtruth"]):
            paths = restore_lasher(row, paths, lasher_root)
        check_row(row, paths)
        if not all(map(positive_box, row["groundtruth"][:2])):
            raise ValueError(f"Invalid template box: {row['name']}")
        row["images"] = [image_root / path for path in paths]
        missing = next((path for path in row["images"] if not path.is_file()), None)
        if missing:
            raise FileNotFoundError(missing)
    return rows
