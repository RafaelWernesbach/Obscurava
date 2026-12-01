"""Renderização de imagens e rótulos para Tkinter."""

import tkinter as tk

import cv2

from ..timeline import format_seconds

THUMB_MAX_WIDTH = 150
THUMB_MAX_HEIGHT = 120
PREVIEW_MAX_WIDTH = 560
PREVIEW_MAX_HEIGHT = 315


def photo_from_bgr(image, max_width=THUMB_MAX_WIDTH, max_height=THUMB_MAX_HEIGHT):
    height, width = image.shape[:2]

    if width <= 0 or height <= 0:
        image = image[0:1, 0:1]
        height, width = image.shape[:2]

    scale = min(
        1.0,
        max_width / width,
        max_height / height
    )

    if scale != 1.0:
        width = max(1, int(width * scale))
        height = max(1, int(height * scale))
        image = cv2.resize(
            image,
            (width, height),
            interpolation=cv2.INTER_AREA
        )

    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    photo = tk.PhotoImage(width=width, height=height)
    rows = []

    for row in rgb:
        colors = [
            f"#{int(red):02x}{int(green):02x}{int(blue):02x}"
            for red, green, blue in row
        ]
        rows.append("{" + " ".join(colors) + "}")

    photo.put(" ".join(rows))

    return photo


def format_candidate_time(candidate):
    if candidate.end_seconds is None:
        return format_seconds(candidate.seconds)

    return (
        f"{format_seconds(candidate.seconds)}-"
        f"{format_seconds(candidate.end_seconds)}"
    )
