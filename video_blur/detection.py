"""Detecção YuNet e preparação dos frames."""

import cv2
import numpy as np

from .geometry import clamp_box
from .settings import MODEL


def clamp_confidence(confidence):
    return min(
        0.99,
        max(0.01, float(confidence))
    )


def scale_face_detection(face, scale):
    if face is None:
        return None

    scaled_face = np.asarray(face, dtype=np.float32).reshape(-1).copy()

    if scale <= 0:
        return scaled_face

    coordinate_count = min(14, scaled_face.size)
    scaled_face[:coordinate_count] = scaled_face[:coordinate_count] / scale

    return scaled_face


def detection_dimensions(width, height, max_side):
    scale = min(1.0, max_side / max(width, height))
    return scale, max(1, int(width * scale)), max(1, int(height * scale))


def resize_for_detection(frame, max_side):
    height, width = frame.shape[:2]
    scale, detect_width, detect_height = detection_dimensions(width, height, max_side)

    if scale == 1.0:
        return frame, scale, detect_width, detect_height

    small_frame = cv2.resize(
        frame,
        (detect_width, detect_height),
        interpolation=cv2.INTER_LINEAR
    )

    return small_frame, scale, detect_width, detect_height


def create_detector(width, height, confidence):
    input_size = (width, height)
    detector = cv2.FaceDetectorYN.create(MODEL, "", input_size, confidence, 0.3, 5000)
    detector.setInputSize(input_size)
    return detector


class FaceDetector:
    def __init__(self, frame, max_side, confidence):
        self.max_side = max(64, int(max_side))
        self.confidence = clamp_confidence(confidence)
        _small, _scale, width, height = resize_for_detection(
            frame,
            self.max_side
        )
        self.input_size = (width, height)
        self.detector = create_detector(width, height, self.confidence)

    def detect(self, frame):
        small_frame, scale, width, height = resize_for_detection(
            frame,
            self.max_side
        )

        if self.input_size != (width, height):
            self.input_size = (width, height)
            self.detector.setInputSize(self.input_size)

        _ok, faces = self.detector.detect(small_frame)
        boxes = []

        if faces is None:
            return boxes

        frame_height, frame_width = frame.shape[:2]

        for face in faces:
            small_box = clamp_box(
                face[:4],
                width,
                height
            )

            if small_box is None:
                continue

            x, y, w, h = small_box
            box = clamp_box(
                (
                    x / scale,
                    y / scale,
                    w / scale,
                    h / scale
                ),
                frame_width,
                frame_height
            )

            if box is not None:
                boxes.append(box)

        return boxes
