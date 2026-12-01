"""Amostragem e agrupamento de rostos candidatos ao blur seletivo."""

from dataclasses import dataclass

import cv2

from .detection import (
    clamp_confidence,
    create_detector,
    detection_dimensions,
    resize_for_detection,
    scale_face_detection,
)
from .geometry import clamp_box
from .identity import (
    clamp_similarity,
    create_face_descriptor,
    create_face_recognizer,
    descriptor_similarity,
)
from .timeline import unique_sample_frames


@dataclass
class FaceCandidate:
    frame: int
    seconds: float
    box: tuple
    thumbnail: object
    source: str
    end_frame: int = None
    end_seconds: float = None
    selected: bool = False
    descriptor: object = None
    descriptors: object = None
    thumbnails: object = None
    occurrences: int = 1
    group_id: int = None
    occurrence_frames: object = None
    occurrence_seconds: object = None
    occurrence_sample_indexes: object = None


def crop_thumbnail(frame, box):
    frame_height, frame_width = frame.shape[:2]
    x, y, w, h = box

    pad_x = w * 0.8
    pad_y = h * 0.8

    x1 = max(0, int(x - pad_x))
    y1 = max(0, int(y - pad_y))
    x2 = min(frame_width, int(x + w + pad_x))
    y2 = min(frame_height, int(y + h + pad_y))

    crop = frame[y1:y2, x1:x2]

    if crop.size == 0:
        return frame[0:1, 0:1].copy()

    return crop.copy()


def candidate_area(candidate):
    _x, _y, width, height = candidate.box

    return width * height


def candidate_group_similarity(candidate, group):
    if candidate.descriptor is None or len(group["descriptors"]) == 0:
        return 0.0

    best_similarity = 0.0

    for descriptor in group["descriptors"]:
        similarity = descriptor_similarity(
            candidate.descriptor,
            descriptor
        )

        if similarity > best_similarity:
            best_similarity = similarity

    return best_similarity


def group_face_candidates(candidates, similarity_threshold):
    similarity_threshold = clamp_similarity(similarity_threshold)
    groups = []

    for candidate in candidates:
        best_group = None
        best_similarity = 0.0

        for group in groups:
            similarity = candidate_group_similarity(
                candidate,
                group
            )

            if similarity > best_similarity:
                best_similarity = similarity
                best_group = group

        if (
            best_group is not None
            and best_similarity >= similarity_threshold
        ):
            best_group["items"].append(candidate)

            if candidate.descriptor is not None:
                best_group["descriptors"].append(candidate.descriptor)

        else:
            descriptors = []

            if candidate.descriptor is not None:
                descriptors.append(candidate.descriptor)

            groups.append(
                {
                    "items": [candidate],
                    "descriptors": descriptors
                }
            )

    grouped_candidates = []

    for group_index, group in enumerate(groups, start=1):
        items = sorted(
            group["items"],
            key=candidate_area,
            reverse=True
        )
        representative = items[0]
        timeline_items = sorted(
            group["items"],
            key=lambda item: item.seconds
        )
        occurrence_sample_indexes = []

        for item in timeline_items:
            item_indexes = item.occurrence_sample_indexes or []
            occurrence_sample_indexes.extend(item_indexes)

        grouped_candidates.append(
            FaceCandidate(
                frame=representative.frame,
                seconds=representative.seconds,
                box=representative.box,
                thumbnail=representative.thumbnail,
                source="pessoa",
                selected=True,
                descriptor=representative.descriptor,
                descriptors=group["descriptors"],
                thumbnails=[
                    item.thumbnail
                    for item in timeline_items[:4]
                ],
                occurrences=len(group["items"]),
                group_id=group_index,
                occurrence_frames=[
                    item.frame
                    for item in timeline_items
                ],
                occurrence_seconds=[
                    item.seconds
                    for item in timeline_items
                ],
                occurrence_sample_indexes=sorted(
                    set(occurrence_sample_indexes)
                )
            )
        )

    return grouped_candidates


def scan_video_faces(
    input_file,
    sample_count,
    detect_max_side,
    confidence,
    similarity_threshold,
    max_candidates,
    progress_callback,
    return_scan_info=False
):
    video = cv2.VideoCapture(input_file)

    if not video.isOpened():
        raise RuntimeError(f"Nao foi possivel abrir: {input_file}")

    width = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = video.get(cv2.CAP_PROP_FPS) or 0
    total_frames = int(video.get(cv2.CAP_PROP_FRAME_COUNT))

    detect_max_side = max(64, int(detect_max_side))
    confidence = clamp_confidence(confidence)
    scale, detect_width, detect_height = detection_dimensions(
        width, height, detect_max_side
    )
    detector = create_detector(detect_width, detect_height, confidence)
    face_recognizer = create_face_recognizer()

    frame_numbers = unique_sample_frames(
        total_frames,
        sample_count
    )

    candidates = []

    def finish_scan(scan_completed):
        grouped_candidates = group_face_candidates(
            candidates,
            similarity_threshold
        )

        if return_scan_info:
            return grouped_candidates, frame_numbers, scan_completed

        return grouped_candidates

    try:
        for sample_index, frame_number in enumerate(frame_numbers):
            progress_index = sample_index + 1
            video.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
            ret, frame = video.read()

            if not ret:
                progress_callback(progress_index, len(frame_numbers))
                continue

            small_frame, _, _, _ = resize_for_detection(
                frame,
                detect_max_side
            )

            _, faces = detector.detect(small_frame)

            if faces is not None:
                for face in faces:
                    box = clamp_box(
                        face[:4],
                        detect_width,
                        detect_height
                    )

                    if box is None:
                        continue

                    x, y, w, h = box
                    original_box = (
                        x / scale,
                        y / scale,
                        w / scale,
                        h / scale
                    )
                    original_face = scale_face_detection(
                        face,
                        scale
                    )
                    seconds = frame_number / fps if fps else 0

                    candidates.append(
                        FaceCandidate(
                            frame=frame_number,
                            seconds=seconds,
                            box=original_box,
                            thumbnail=crop_thumbnail(frame, original_box),
                            source="auto",
                            descriptor=create_face_descriptor(
                                frame,
                                original_box,
                                original_face,
                                face_recognizer
                            ),
                            occurrence_frames=[frame_number],
                            occurrence_seconds=[seconds],
                            occurrence_sample_indexes=[sample_index]
                        )
                    )

                    if len(candidates) >= max_candidates:
                        return finish_scan(False)

            progress_callback(progress_index, len(frame_numbers))

    finally:
        video.release()

    return finish_scan(True)
