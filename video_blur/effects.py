"""Efeitos aplicados aos pixels na resolução original."""

import cv2

from .settings import BLUR_DOWNSCALE


def blur_face(frame, x1, y1, x2, y2):
    face = frame[y1:y2, x1:x2]

    if face.size == 0:
        return

    h, w = face.shape[:2]

    if h < 2 or w < 2:
        return

    small_width = max(8, w // BLUR_DOWNSCALE)
    small_height = max(8, h // BLUR_DOWNSCALE)

    small_face = cv2.resize(
        face,
        (small_width, small_height),
        interpolation=cv2.INTER_AREA
    )

    min_side = min(small_width, small_height)
    kernel = max(3, min_side // 2)

    if kernel % 2 == 0:
        kernel += 1

    max_kernel = min_side

    if max_kernel % 2 == 0:
        max_kernel -= 1

    kernel = min(kernel, max_kernel)

    small_face = cv2.GaussianBlur(
        small_face,
        (kernel, kernel),
        0
    )

    blurred = cv2.resize(
        small_face,
        (w, h),
        interpolation=cv2.INTER_LINEAR
    )

    frame[y1:y2, x1:x2] = blurred
