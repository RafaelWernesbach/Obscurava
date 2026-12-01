"""Geometria e conversão de coordenadas de caixas (x, y, largura, altura)."""

from .settings import PADDING


def clamp_box(box, frame_width, frame_height):
    x, y, w, h = box

    x = max(0.0, float(x))
    y = max(0.0, float(y))

    w = min(float(w), frame_width - x)
    h = min(float(h), frame_height - y)

    if w <= 1 or h <= 1:
        return None

    return x, y, w, h


def expand_box(x, y, w, h, frame_width, frame_height):
    pad_x = int(w * PADDING)
    pad_y = int(h * PADDING)

    x1 = max(0, int(x - pad_x))
    y1 = max(0, int(y - pad_y))

    x2 = min(frame_width, int(x + w + pad_x))
    y2 = min(frame_height, int(y + h + pad_y))

    return x1, y1, x2, y2


def original_box_to_small(box, scale, frame_width, frame_height):
    x, y, w, h = box

    return clamp_box(
        (
            x * scale,
            y * scale,
            w * scale,
            h * scale
        ),
        frame_width,
        frame_height
    )


def small_box_to_original(
    box,
    scale,
    original_width,
    original_height
):
    """
    Converte uma bounding box da imagem reduzida
    para as coordenadas do vídeo original.
    """

    x, y, w, h = box

    x = x / scale
    y = y / scale
    w = w / scale
    h = h / scale

    return expand_box(
        x,
        y,
        w,
        h,
        original_width,
        original_height
    )


def box_iou(first_box, second_box):
    ax, ay, aw, ah = first_box
    bx, by, bw, bh = second_box

    left = max(ax, bx)
    top = max(ay, by)
    right = min(ax + aw, bx + bw)
    bottom = min(ay + ah, by + bh)

    if right <= left or bottom <= top:
        return 0.0

    intersection = (right - left) * (bottom - top)
    first_area = aw * ah
    second_area = bw * bh
    union = first_area + second_area - intersection

    if union <= 0:
        return 0.0

    return intersection / union


def center_distance(first_box, second_box):
    ax, ay, aw, ah = first_box
    bx, by, bw, bh = second_box

    acx = ax + aw / 2
    acy = ay + ah / 2
    bcx = bx + bw / 2
    bcy = by + bh / 2

    return ((acx - bcx) ** 2 + (acy - bcy) ** 2) ** 0.5


def choose_matching_box(reference_box, boxes):
    if reference_box is None or len(boxes) == 0:
        return None

    best_box = None
    best_iou = 0.0
    best_distance = None

    for box in boxes:
        iou = box_iou(reference_box, box)
        distance = center_distance(reference_box, box)

        if (
            best_box is None
            or iou > best_iou
            or (
                iou == best_iou
                and distance < best_distance
            )
        ):
            best_box = box
            best_iou = iou
            best_distance = distance

    _, _, reference_width, reference_height = reference_box
    max_reference_side = max(reference_width, reference_height, 1)

    if best_iou >= 0.05:
        return best_box

    if best_distance <= max_reference_side * 0.9:
        return best_box

    return None
