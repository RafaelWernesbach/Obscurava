"""Descritores faciais SFace, descritor alternativo e comparação."""

import cv2
import numpy as np

from .geometry import clamp_box
from .settings import FACE_DESCRIPTOR_SIZE, FACE_RECOGNITION_MODEL


def clamp_similarity(similarity):
    return min(
        0.99,
        max(0.05, float(similarity))
    )


def normalize_descriptor(values):
    if values is None:
        return None

    descriptor = np.asarray(values, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(descriptor))

    if norm <= 1e-6:
        return None

    return descriptor / norm


def create_face_recognizer():
    if FACE_RECOGNITION_MODEL is None:
        return None

    if not hasattr(cv2, "FaceRecognizerSF"):
        return None

    try:
        return cv2.FaceRecognizerSF.create(
            FACE_RECOGNITION_MODEL,
            ""
        )

    except cv2.error:
        return None


def create_sface_descriptor(frame, face, recognizer):
    if recognizer is None or face is None:
        return None

    try:
        aligned_face = recognizer.alignCrop(
            frame,
            np.asarray(face, dtype=np.float32)
        )
        descriptor = recognizer.feature(aligned_face)

    except cv2.error:
        return None

    return normalize_descriptor(descriptor)


def crop_box_region(frame, box, padding=0.25):
    height, width = frame.shape[:2]
    clamped_box = clamp_box(box, width, height)

    if clamped_box is None:
        return None

    x, y, w, h = clamped_box
    pad_x = w * padding
    pad_y = h * padding

    x1 = max(0, int(round(x - pad_x)))
    y1 = max(0, int(round(y - pad_y)))
    x2 = min(width, int(round(x + w + pad_x)))
    y2 = min(height, int(round(y + h + pad_y)))

    if x2 <= x1 or y2 <= y1:
        return None

    crop = frame[y1:y2, x1:x2]

    if crop.size == 0:
        return None

    return crop.copy()


def create_face_descriptor(frame, box, face=None, recognizer=None):
    descriptor = create_sface_descriptor(
        frame,
        face,
        recognizer
    )

    if descriptor is not None:
        return descriptor

    crop = crop_box_region(frame, box)

    if crop is None:
        return None

    face = cv2.resize(
        crop,
        (FACE_DESCRIPTOR_SIZE, FACE_DESCRIPTOR_SIZE),
        interpolation=cv2.INTER_AREA
    )

    gray = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)
    gray_float = gray.astype(np.float32) / 255.0

    coarse = cv2.resize(
        gray_float,
        (16, 16),
        interpolation=cv2.INTER_AREA
    )
    coarse = coarse.reshape(-1)
    coarse = coarse - float(np.mean(coarse))
    coarse = normalize_descriptor(coarse)

    dct = cv2.dct(
        cv2.resize(
            gray_float,
            (32, 32),
            interpolation=cv2.INTER_AREA
        )
    )
    texture = dct[:10, :10].reshape(-1)[1:]
    texture = normalize_descriptor(texture)

    hsv = cv2.cvtColor(face, cv2.COLOR_BGR2HSV)
    color = cv2.calcHist(
        [hsv],
        [0, 1],
        None,
        [12, 6],
        [0, 180, 0, 256]
    ).reshape(-1)
    color = np.sqrt(color.astype(np.float32))
    color = normalize_descriptor(color)

    parts = []

    if coarse is not None:
        parts.append(coarse * 0.65)

    if texture is not None:
        parts.append(texture * 0.75)

    if color is not None:
        parts.append(color * 0.35)

    if len(parts) == 0:
        return None

    return normalize_descriptor(
        np.concatenate(parts)
    )


def descriptor_similarity(first_descriptor, second_descriptor):
    first_descriptor = normalize_descriptor(first_descriptor)
    second_descriptor = normalize_descriptor(second_descriptor)

    if first_descriptor is None or second_descriptor is None:
        return 0.0

    if first_descriptor.size != second_descriptor.size:
        return 0.0

    return float(
        np.dot(first_descriptor, second_descriptor)
    )


def prepare_identity_descriptors(identity_descriptors):
    if identity_descriptors is None:
        return None

    prepared = []

    for descriptor in identity_descriptors:
        descriptor = normalize_descriptor(descriptor)

        if descriptor is not None:
            prepared.append(descriptor)

    return prepared


def face_matches_identity(descriptor, identity_descriptors, threshold):
    if descriptor is None or len(identity_descriptors) == 0:
        return False

    threshold = clamp_similarity(threshold)

    for identity_descriptor in identity_descriptors:
        if descriptor_similarity(descriptor, identity_descriptor) >= threshold:
            return True

    return False
