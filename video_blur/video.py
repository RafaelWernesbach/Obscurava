"""Processamento sequencial de vídeo com desfoque facial."""

import cv2
from tqdm import tqdm

from .detection import clamp_confidence, create_detector, detection_dimensions, scale_face_detection
from .effects import blur_face
from .encoding import open_video_encoder
from .errors import ProcessingCancelled
from .geometry import small_box_to_original
from .identity import (
    clamp_similarity,
    create_face_descriptor,
    create_face_recognizer,
    face_matches_identity,
    prepare_identity_descriptors,
)
from .settings import (
    CONFIDENCE,
    DETECT_EVERY,
    DETECTION_MAX_SIDE,
    FACE_MATCH_THRESHOLD,
    HOLD_LAST_BOX_FRAMES,
    MANUAL_HOLD_FRAMES,
)
from .timeline import normalize_frame_windows
from .tracking import (
    build_manual_targets,
    create_tracker,
    update_held_blur_boxes,
    update_manual_target,
    update_trackers,
)

try:
    cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_SILENT)
except AttributeError:
    pass


def _frame_bounds(start_frame, end_frame, write_start_frame, total_frames):
    """Resolve o intervalo lido e o primeiro frame gravado, com fim inclusivo."""
    start_frame = max(0, int(start_frame))
    if end_frame is None:
        end_frame = total_frames - 1
    else:
        end_frame = min(total_frames - 1, int(end_frame))

    if write_start_frame is None:
        write_start_frame = start_frame
    else:
        write_start_frame = max(start_frame, int(write_start_frame))

    write_start_frame = min(write_start_frame, end_frame)
    return start_frame, end_frame, write_start_frame


def process_video(
    input_file,
    output_file,
    manual_box=None,
    manual_frame=0,
    manual_tracker_type="csrt",
    manual_hold_frames=MANUAL_HOLD_FRAMES,
    manual_targets=None,
    detect_every=DETECT_EVERY,
    auto_hold_frames=HOLD_LAST_BOX_FRAMES,
    use_tqdm=True,
    progress_callback=None,
    cancel_callback=None,
    auto_detect=True,
    auto_tracking=True,
    identity_descriptors=None,
    identity_threshold=FACE_MATCH_THRESHOLD,
    confidence=CONFIDENCE,
    detection_max_side=DETECTION_MAX_SIDE,
    encoder="libx264",
    encoder_preset="veryfast",
    crf=18,
    start_frame=0,
    end_frame=None,
    write_start_frame=None,
    include_audio=True,
    active_frame_windows=None,
    ffmpeg_pid_callback=None
):
    """Processa o intervalo de um vídeo e escreve a saída com FFmpeg.

    O intervalo de leitura é inclusivo. Antes de `write_start_frame`, o loop
    atualiza o rastreamento sem gravar os frames. Com janelas ativas, cada frame
    fora delas passa sem desfoque e o estado automático é reiniciado.
    """
    manual_frame = max(0, manual_frame)
    detect_every = max(1, int(detect_every))
    auto_hold_frames = max(0, int(auto_hold_frames))
    auto_detect = bool(auto_detect)
    auto_tracking = bool(auto_tracking)
    identity_filter_enabled = identity_descriptors is not None
    identity_descriptors = prepare_identity_descriptors(
        identity_descriptors
    )
    identity_threshold = clamp_similarity(identity_threshold)
    confidence = clamp_confidence(confidence)
    detection_max_side = max(64, int(detection_max_side))
    crf = max(0, min(51, int(crf)))

    manual_target_states = build_manual_targets(
        manual_box=manual_box,
        manual_frame=manual_frame,
        manual_tracker_type=manual_tracker_type,
        manual_hold_frames=manual_hold_frames,
        manual_targets=manual_targets
    )

    video = cv2.VideoCapture(str(input_file))

    if not video.isOpened():
        raise RuntimeError(
            f"Não foi possível abrir: {input_file}"
        )

    width = int(
        video.get(cv2.CAP_PROP_FRAME_WIDTH)
    )

    height = int(
        video.get(cv2.CAP_PROP_FRAME_HEIGHT)
    )

    fps = video.get(cv2.CAP_PROP_FPS)

    total_frames = int(
        video.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    start_frame, end_frame, write_start_frame = _frame_bounds(
        start_frame, end_frame, write_start_frame, total_frames
    )
    output_frames = max(0, end_frame - write_start_frame + 1)
    active_frame_windows = normalize_frame_windows(
        active_frame_windows,
        total_frames
    )

    if output_frames <= 0:
        video.release()
        raise RuntimeError("Nenhum frame para processar.")

    if start_frame > 0:
        video.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    scale, detect_width, detect_height = detection_dimensions(
        width, height, detection_max_side
    )
    detector = (
        create_detector(detect_width, detect_height, confidence)
        if auto_detect else None
    )

    face_recognizer = None

    if identity_filter_enabled:
        face_recognizer = create_face_recognizer()

    ffmpeg = open_video_encoder(
        input_file, output_file, width, height, fps,
        encoder, encoder_preset, crf, include_audio,
    )

    if ffmpeg_pid_callback is not None:
        ffmpeg_pid_callback(ffmpeg.pid)

    trackers = []

    # Bounding boxes na resolução pequena
    tracked_boxes = []
    held_auto_boxes = []

    frame_number = start_frame
    written_frames = 0
    active_window_index = 0

    progress = None

    if use_tqdm:
        progress = tqdm(
            total=output_frames,
            bar_format="{percentage:3.0f}%",
            mininterval=1.0,
            leave=False
        )

    def write_output_frame(frame):
        nonlocal written_frames

        try:
            ffmpeg.stdin.write(
                frame.tobytes()
            )

        except BrokenPipeError:
            raise RuntimeError(
                "O FFmpeg encerrou antes do esperado."
            )

        written_frames += 1

        if progress is not None:
            progress.update(1)

        if progress_callback is not None:
            progress_callback(written_frames, output_frames)

    try:

        while frame_number <= end_frame:

            if (
                cancel_callback is not None
                and cancel_callback()
            ):
                raise ProcessingCancelled("Processamento interrompido.")

            ret, frame = video.read()

            if not ret:
                break

            current_active_window_start = start_frame

            if active_frame_windows is not None:
                while (
                    active_window_index < len(active_frame_windows)
                    and frame_number
                    > active_frame_windows[active_window_index][1]
                ):
                    active_window_index += 1
                    trackers = []
                    tracked_boxes = []
                    held_auto_boxes = []

                auto_window_active = (
                    active_window_index < len(active_frame_windows)
                    and active_frame_windows[active_window_index][0]
                    <= frame_number
                    and frame_number
                    <= active_frame_windows[active_window_index][1]
                )

                if auto_window_active:
                    current_active_window_start = (
                        active_frame_windows[active_window_index][0]
                    )

                else:
                    trackers = []
                    tracked_boxes = []
                    held_auto_boxes = []

                    if frame_number >= write_start_frame:
                        write_output_frame(frame)

                    frame_number += 1
                    continue

            if scale != 1.0:

                small_frame = cv2.resize(
                    frame,
                    (
                        detect_width,
                        detect_height
                    ),
                    interpolation=cv2.INTER_LINEAR
                )

            else:

                small_frame = frame

            if auto_detect:
                should_detect = (
                    frame_number == start_frame
                    or frame_number == current_active_window_start
                    or frame_number % detect_every == 0
                    or (
                        auto_tracking
                        and len(trackers) == 0
                    )
                )

            else:
                should_detect = False
                trackers = []
                tracked_boxes = []

            if auto_detect and should_detect:

                _, faces = detector.detect(
                    small_frame
                )

                new_trackers = []
                new_boxes = []

                if faces is not None:

                    for face in faces:

                        x, y, w, h = face[:4]

                        x = max(0, float(x))
                        y = max(0, float(y))

                        w = min(
                            float(w),
                            detect_width - x
                        )

                        h = min(
                            float(h),
                            detect_height - y
                        )

                        if w <= 1 or h <= 1:
                            continue

                        box = (
                            x,
                            y,
                            w,
                            h
                        )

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

                        if identity_filter_enabled:
                            descriptor = create_face_descriptor(
                                frame,
                                original_box,
                                original_face,
                                face_recognizer
                            )

                            if not face_matches_identity(
                                descriptor,
                                identity_descriptors,
                                identity_threshold
                            ):
                                continue

                        if auto_tracking:

                            tracker = create_tracker()

                            tracker.init(
                                small_frame,
                                (
                                    int(x),
                                    int(y),
                                    int(w),
                                    int(h)
                                )
                            )

                            new_trackers.append(
                                tracker
                            )

                        new_boxes.append(
                            box
                        )

                if len(new_boxes) > 0:

                    if auto_tracking:
                        trackers = new_trackers
                    else:
                        trackers = []

                    tracked_boxes = new_boxes

                elif auto_tracking and len(trackers) > 0:

                    trackers, tracked_boxes = (
                        update_trackers(
                            trackers,
                            small_frame
                        )
                    )

                else:

                    trackers = []
                    tracked_boxes = []

            else:

                if auto_tracking:

                    trackers, tracked_boxes = (
                        update_trackers(
                            trackers,
                            small_frame
                        )
                    )

                else:

                    trackers = []
                    tracked_boxes = []

            manual_boxes_for_frame = []

            for target in manual_target_states:
                manual_box_for_frame = update_manual_target(
                    target,
                    frame_number,
                    small_frame,
                    tracked_boxes,
                    should_detect,
                    scale,
                    detect_width,
                    detect_height
                )

                if manual_box_for_frame is not None:
                    manual_boxes_for_frame.append(manual_box_for_frame)

            if auto_detect:
                boxes_to_blur, held_auto_boxes = update_held_blur_boxes(
                    tracked_boxes,
                    held_auto_boxes,
                    auto_hold_frames
                )

            else:
                boxes_to_blur = []
                held_auto_boxes = []

            if len(manual_boxes_for_frame) > 0:
                boxes_to_blur = [
                    *boxes_to_blur,
                    *manual_boxes_for_frame
                ]

            for box in boxes_to_blur:

                x1, y1, x2, y2 = (
                    small_box_to_original(
                        box,
                        scale,
                        width,
                        height
                    )
                )

                blur_face(
                    frame,
                    x1,
                    y1,
                    x2,
                    y2
                )

            if frame_number >= write_start_frame:
                write_output_frame(frame)

            frame_number += 1

    finally:

        if progress is not None:
            progress.close()

        video.release()

        if ffmpeg.stdin:

            try:
                ffmpeg.stdin.close()

            except BrokenPipeError:
                pass

        ffmpeg.wait()

    if ffmpeg.returncode != 0:

        raise RuntimeError(
            f"FFmpeg terminou com código "
            f"{ffmpeg.returncode}"
        )
