"""Processamento de vídeo da câmera em tempo real."""

import time
from contextlib import ExitStack

import cv2

from .detection import create_detector, resize_for_detection
from .effects import blur_face
from .geometry import choose_matching_box, clamp_box, small_box_to_original
from .settings import CONFIDENCE
from .tracking import create_tracker, initialize_tracker

WINDOW_NAME = "Blur em tempo real"


def build_detector(width, height):
    return create_detector(width, height, CONFIDENCE)


def detect_boxes(detector, frame, width, height):
    _, faces = detector.detect(frame)
    boxes = []

    if faces is None:
        return boxes

    for face in faces:
        x, y, w, h = face[:4]

        box = clamp_box(
            (x, y, w, h),
            width,
            height,
        )

        if box is not None:
            boxes.append(box)

    return boxes


def make_trackers(frame, boxes, tracker_type):
    trackers = []

    for box in boxes:
        tracker = create_tracker((tracker_type, "kcf", "mosse"))
        tracker.init(
            frame,
            (
                int(box[0]),
                int(box[1]),
                int(box[2]),
                int(box[3]),
            ),
        )
        trackers.append(tracker)

    return trackers


def update_trackers(trackers, frame, width, height):
    valid_trackers = []
    boxes = []

    for tracker in trackers:
        success, box = tracker.update(frame)
        box = clamp_box(box, width, height)

        if not success or box is None:
            continue

        valid_trackers.append(tracker)
        boxes.append(box)

    return valid_trackers, boxes


def select_manual_box(frame, scale, detect_width, detect_height):
    selected = cv2.selectROI(
        WINDOW_NAME,
        frame,
        False,
        False,
    )

    x, y, w, h = selected

    if w <= 0 or h <= 0:
        return None

    return clamp_box(
        (
            x * scale,
            y * scale,
            w * scale,
            h * scale,
        ),
        detect_width,
        detect_height,
    )


def open_capture(camera_index, width, height):
    capture = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
    try:
        if not capture.isOpened():
            capture.release()
            capture = None
            capture = cv2.VideoCapture(camera_index)

        if not capture.isOpened():
            raise RuntimeError(f"Não foi possível abrir a câmera {camera_index}.")

        if width:
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        if height:
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return capture
    except BaseException:
        if capture is not None:
            capture.release()
        raise


def open_writer(output_file, fps, width, height):
    if output_file is None:
        return None

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(
        output_file,
        fourcc,
        fps,
        (width, height),
    )

    try:
        if not writer.isOpened():
            raise RuntimeError(f"Não foi possível gravar em {output_file}.")
    except BaseException:
        writer.release()
        raise

    return writer


def run_realtime(args):
    _run_realtime(args)


def _run_realtime(args, view=None):
    """Executa o mesmo processamento com uma janela OpenCV ou uma saída externa."""
    args.detect_max_side = max(64, args.detect_max_side)
    args.detect_every = max(1, args.detect_every)
    args.hold = max(0, args.hold)
    args.person_hold = max(0, args.person_hold)

    def stopped():
        return view is not None and view.stop_requested()

    with ExitStack() as resources:
        if stopped():
            return
        capture = open_capture(args.camera, args.width, args.height)
        resources.callback(capture.release)
        if stopped():
            return

        ok, frame = capture.read()
        if not ok or frame is None:
            raise RuntimeError("Não foi possível ler o primeiro frame da câmera.")
        if stopped():
            return

        small_frame, scale, detect_width, detect_height = resize_for_detection(
            frame, args.detect_max_side,
        )
        if stopped():
            return
        detector = build_detector(detect_width, detect_height)
        if stopped():
            return
        writer = open_writer(args.output, args.fps, frame.shape[1], frame.shape[0])
        if writer is not None:
            def finalize_writer():
                try:
                    writer.release()
                except Exception as error:
                    if view is None:
                        raise
                    view.writer_finalized(error)
                else:
                    if view is not None:
                        view.writer_finalized(None)

            resources.callback(finalize_writer)
            if view is not None:
                view.writer_started()
        if stopped():
            return
        if view is not None:
            view.initialized()

        trackers = []
        tracked_boxes = []
        last_blur_boxes = []
        hold_frames = 0

        manual_tracker = None
        manual_last_box = None
        manual_hold_count = 0

        frame_number = 0
        last_tick = time.perf_counter()

        try:
            while True:
                if stopped():
                    break
                ok, frame = capture.read()

                if not ok or frame is None:
                    raise RuntimeError("Falha ao ler frame da câmera durante a captura.")
                if stopped():
                    break

                small_frame, scale, detect_width, detect_height = (
                    resize_for_detection(
                        frame,
                        args.detect_max_side,
                    )
                )

                should_detect = (
                    frame_number % args.detect_every == 0
                    or len(trackers) == 0
                )

                if should_detect:
                    detected_boxes = detect_boxes(
                        detector,
                        small_frame,
                        detect_width,
                        detect_height,
                    )

                    if len(detected_boxes) > 0:
                        tracked_boxes = detected_boxes
                        trackers = make_trackers(
                            small_frame,
                            tracked_boxes,
                            args.auto_tracker,
                        )

                    elif len(trackers) > 0:
                        trackers, tracked_boxes = update_trackers(
                            trackers,
                            small_frame,
                            detect_width,
                            detect_height,
                        )

                    else:
                        tracked_boxes = []

                else:
                    trackers, tracked_boxes = update_trackers(
                        trackers,
                        small_frame,
                        detect_width,
                        detect_height,
                    )

                manual_box_for_frame = None

                if manual_last_box is not None:
                    matched_box = None

                    if should_detect and len(tracked_boxes) > 0:
                        matched_box = choose_matching_box(
                            manual_last_box,
                            tracked_boxes,
                        )

                    if matched_box is not None:
                        manual_last_box = matched_box
                        manual_tracker = initialize_tracker(
                            args.person_tracker,
                            small_frame,
                            manual_last_box,
                        )
                        manual_hold_count = 0
                        manual_box_for_frame = manual_last_box

                    elif manual_tracker is not None:
                        success, updated_box = manual_tracker.update(small_frame)
                        updated_box = clamp_box(
                            updated_box,
                            detect_width,
                            detect_height,
                        )

                        if success and updated_box is not None:
                            manual_last_box = updated_box
                            manual_hold_count = 0
                            manual_box_for_frame = manual_last_box
                        else:
                            manual_tracker = None

                    if (
                        manual_box_for_frame is None
                        and manual_hold_count < args.person_hold
                    ):
                        manual_box_for_frame = manual_last_box
                        manual_hold_count += 1

                if len(tracked_boxes) > 0:
                    boxes_to_blur = list(tracked_boxes)
                    last_blur_boxes = list(tracked_boxes)
                    hold_frames = 0

                elif (
                    len(last_blur_boxes) > 0
                    and hold_frames < args.hold
                ):
                    boxes_to_blur = list(last_blur_boxes)
                    hold_frames += 1

                else:
                    boxes_to_blur = []
                    last_blur_boxes = []
                    hold_frames = 0

                if manual_box_for_frame is not None:
                    boxes_to_blur.append(manual_box_for_frame)

                for box in boxes_to_blur:
                    x1, y1, x2, y2 = small_box_to_original(
                        box,
                        scale,
                        frame.shape[1],
                        frame.shape[0],
                    )
                    blur_face(frame, x1, y1, x2, y2)

                if args.show_fps:
                    now = time.perf_counter()
                    fps = 1.0 / max(now - last_tick, 0.001)
                    last_tick = now

                    cv2.putText(
                        frame,
                        f"{fps:.1f} FPS",
                        (16, 32),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (255, 255, 255),
                        2,
                        cv2.LINE_AA,
                    )

                if stopped():
                    break
                if view is None:
                    cv2.imshow(WINDOW_NAME, frame)
                else:
                    view.show(frame)

                if stopped():
                    break
                if writer is not None:
                    writer.write(frame)
                    if view is not None:
                        view.frame_written()

                key = cv2.waitKey(1) & 0xFF if view is None else view.key()

                if key == ord("q"):
                    break

                if key == ord("c"):
                    manual_tracker = None
                    manual_last_box = None
                    manual_hold_count = 0

                if key == ord("s"):
                    select_box = select_manual_box if view is None else view.select_box
                    selected_box = select_box(
                        frame,
                        scale,
                        detect_width,
                        detect_height,
                    )

                    if selected_box is not None:
                        manual_last_box = selected_box
                        manual_tracker = initialize_tracker(
                            args.person_tracker,
                            small_frame,
                            manual_last_box,
                        )
                        manual_hold_count = 0

                frame_number += 1

        finally:
            if view is None:
                cv2.destroyAllWindows()
