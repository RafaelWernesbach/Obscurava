"""Métricas para comparar a região original com a região processada."""

import cv2

from ..geometry import box_iou, clamp_box


def padded_box(box, frame_width, frame_height, padding):
    x, y, w, h = box
    pad_x = w * padding
    pad_y = h * padding

    return clamp_box(
        (
            x - pad_x,
            y - pad_y,
            w + pad_x * 2,
            h + pad_y * 2
        ),
        frame_width,
        frame_height
    )


def scale_box(box, x_scale, y_scale, frame_width, frame_height):
    x, y, w, h = box

    return clamp_box(
        (
            x * x_scale,
            y * y_scale,
            w * x_scale,
            h * y_scale
        ),
        frame_width,
        frame_height
    )


def crop(frame, box):
    x, y, w, h = box
    x1 = max(0, int(round(x)))
    y1 = max(0, int(round(y)))
    x2 = min(frame.shape[1], int(round(x + w)))
    y2 = min(frame.shape[0], int(round(y + h)))

    if x2 <= x1 or y2 <= y1:
        return frame[0:1, 0:1].copy()

    return frame[y1:y2, x1:x2].copy()


def sharpness(image):
    if image.size == 0:
        return 0.0

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def mean_abs_difference(first_image, second_image):
    if first_image.size == 0 or second_image.size == 0:
        return 255.0

    if first_image.shape[:2] != second_image.shape[:2]:
        second_image = cv2.resize(
            second_image,
            (first_image.shape[1], first_image.shape[0]),
            interpolation=cv2.INTER_LINEAR
        )

    return float(cv2.absdiff(first_image, second_image).mean())


def best_overlap(box, boxes):
    if len(boxes) == 0:
        return 0.0

    return max(box_iou(box, candidate) for candidate in boxes)


def classify_finding(
    original_sharpness,
    processed_sharpness,
    sharpness_ratio,
    difference,
    processed_overlap,
    args
):
    reasons = []

    if processed_overlap >= args.overlap_threshold:
        reasons.append("rosto detectado no processado")

    if (
        original_sharpness >= args.min_original_sharpness
        and processed_sharpness >= args.min_processed_sharpness
        and sharpness_ratio >= args.sharpness_ratio
    ):
        reasons.append("regiao processada ainda nitida")

    if difference <= args.diff_threshold:
        reasons.append("original e processado muito parecidos")

    if len(reasons) == 0:
        return None, []

    if (
        processed_overlap >= args.overlap_threshold
        or (
            sharpness_ratio >= args.sharpness_ratio
            and difference <= args.diff_threshold
        )
    ):
        return "alta", reasons

    return "media", reasons
