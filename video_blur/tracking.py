"""Rastreamento, seleção manual e retenção de caixas."""

import cv2

from .geometry import choose_matching_box, clamp_box, original_box_to_small
from .media import read_frame
from .settings import MANUAL_HOLD_FRAMES, SELECT_MAX_SIDE


def create_tracker(preferred_trackers=("kcf", "mosse")):
    """
    Cria um tracker funcionando em versões novas e antigas do OpenCV.
    """

    for tracker_name in preferred_trackers:
        factory_name = f"Tracker{tracker_name.upper()}_create"

        if hasattr(cv2, factory_name):
            return getattr(cv2, factory_name)()

        if (
            hasattr(cv2, "legacy")
            and hasattr(cv2.legacy, factory_name)
        ):
            return getattr(cv2.legacy, factory_name)()

    raise RuntimeError(
        "Nenhum tracker compativel esta disponivel.\n"
        "Instale opencv-contrib-python:\n"
        "pip uninstall opencv-python -y\n"
        "pip install opencv-contrib-python"
    )


def update_trackers(trackers, frame):
    """
    Atualiza todos os trackers e devolve:
    - trackers que continuam válidos
    - bounding boxes atuais
    """

    valid_trackers = []
    boxes = []

    for tracker in trackers:
        success, box = tracker.update(frame)

        if not success:
            continue

        x, y, w, h = box

        if w <= 0 or h <= 0:
            continue

        valid_trackers.append(tracker)

        boxes.append(
            (
                float(x),
                float(y),
                float(w),
                float(h)
            )
        )

    return valid_trackers, boxes


def tracker_box(box):
    x, y, w, h = box

    return (
        int(round(x)),
        int(round(y)),
        max(1, int(round(w))),
        max(1, int(round(h)))
    )


def initialize_tracker(tracker_type, frame, box):
    tracker = create_tracker(
        (
            tracker_type,
            "csrt",
            "kcf",
            "mosse"
        )
    )

    tracker.init(
        frame,
        tracker_box(box)
    )

    return tracker


def update_held_blur_boxes(current_boxes, held_boxes, max_hold_frames):
    boxes_to_blur = list(current_boxes)
    next_held_boxes = [
        {
            "box": box,
            "hold_count": 0
        }
        for box in current_boxes
    ]

    if max_hold_frames <= 0:
        return boxes_to_blur, next_held_boxes

    for held in held_boxes:
        held_box = held.get("box")

        if held_box is None:
            continue

        if choose_matching_box(held_box, current_boxes) is not None:
            continue

        hold_count = int(held.get("hold_count", 0))

        if hold_count >= max_hold_frames:
            continue

        boxes_to_blur.append(held_box)
        next_held_boxes.append(
            {
                "box": held_box,
                "hold_count": hold_count + 1
            }
        )

    return boxes_to_blur, next_held_boxes


def build_manual_targets(
    manual_box=None,
    manual_frame=0,
    manual_tracker_type="csrt",
    manual_hold_frames=MANUAL_HOLD_FRAMES,
    manual_targets=None
):
    targets = []

    def add_target(box, frame, tracker_type, hold_frames, end_frame=None):
        if box is None:
            return

        start_frame = max(0, int(frame))

        if end_frame is not None:
            end_frame = max(start_frame, int(end_frame))

        targets.append(
            {
                "box": tuple(box),
                "frame": start_frame,
                "end_frame": end_frame,
                "tracker_type": tracker_type,
                "hold_frames": max(0, int(hold_frames)),
                "tracker": None,
                "last_box": None,
                "hold_count": 0,
                "started": False
            }
        )

    if manual_targets is not None:
        for target in manual_targets:
            add_target(
                target.get("box"),
                target.get("frame", 0),
                target.get("tracker_type", manual_tracker_type),
                target.get("hold_frames", manual_hold_frames),
                target.get("end_frame")
            )

    add_target(
        manual_box,
        manual_frame,
        manual_tracker_type,
        manual_hold_frames
    )

    return targets


def update_manual_target(
    target,
    frame_number,
    small_frame,
    tracked_boxes,
    should_detect,
    scale,
    detect_width,
    detect_height
):
    if (
        target["end_frame"] is not None
        and frame_number > target["end_frame"]
    ):
        target["tracker"] = None
        target["last_box"] = None

        return None

    if frame_number < target["frame"]:
        return None

    if not target["started"]:
        target["last_box"] = original_box_to_small(
            target["box"],
            scale,
            detect_width,
            detect_height
        )

        target["started"] = True

        if target["last_box"] is None:
            return None

        target["tracker"] = initialize_tracker(
            target["tracker_type"],
            small_frame,
            target["last_box"]
        )
        target["hold_count"] = 0

        return target["last_box"]

    if target["last_box"] is None:
        return None

    matched_box = None

    if should_detect and len(tracked_boxes) > 0:
        matched_box = choose_matching_box(
            target["last_box"],
            tracked_boxes
        )

    if matched_box is not None:
        target["last_box"] = matched_box
        target["tracker"] = initialize_tracker(
            target["tracker_type"],
            small_frame,
            target["last_box"]
        )
        target["hold_count"] = 0

        return target["last_box"]

    if target["tracker"] is not None:
        success, updated_box = target["tracker"].update(
            small_frame
        )

        updated_box = clamp_box(
            updated_box,
            detect_width,
            detect_height
        )

        if success and updated_box is not None:
            target["last_box"] = updated_box
            target["hold_count"] = 0

            return target["last_box"]

        target["tracker"] = None

    if target["hold_count"] < target["hold_frames"]:
        target["hold_count"] += 1

        return target["last_box"]

    return None


def select_person_box(input_file, frame_number):
    frame, _fps = read_frame(input_file, frame_number)

    height, width = frame.shape[:2]

    display_scale = min(
        1.0,
        SELECT_MAX_SIDE / max(width, height)
    )

    if display_scale != 1.0:
        display_frame = cv2.resize(
            frame,
            (
                int(width * display_scale),
                int(height * display_scale)
            ),
            interpolation=cv2.INTER_AREA
        )

    else:
        display_frame = frame

    window_name = "Selecione a pessoa para blur"
    x, y, w, h = cv2.selectROI(
        window_name,
        display_frame,
        False,
        False
    )

    cv2.destroyWindow(window_name)

    if w <= 0 or h <= 0:
        return None

    return (
        x / display_scale,
        y / display_scale,
        w / display_scale,
        h / display_scale
    )
