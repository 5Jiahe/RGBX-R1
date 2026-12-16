import math


def valid_box(box):
    if not isinstance(box, list) or len(box) != 4:
        return False
    try:
        return all(type(value) in (int, float) and math.isfinite(value) for value in box)
    except OverflowError:
        return False


def positive_box(box):
    return valid_box(box) and min(box[2:]) > 0


def iou(box, target):
    x, y, w, h = box
    u, v, s, t = target
    intersection = max(0, min(x + w, u + s) - max(x, u)) * max(
        0, min(y + h, v + t) - max(y, v)
    )
    union = max(0, w) * max(0, h) + s * t - intersection
    return intersection / union if union > 0 and math.isfinite(union) else 0.0
