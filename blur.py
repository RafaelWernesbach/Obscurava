import cv2
import subprocess
import argparse
import numpy as np
from pathlib import Path
from tqdm import tqdm

try:
    cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_SILENT)
except AttributeError:
    pass


BASE_DIR = Path(__file__).resolve().parent
MODEL = str(BASE_DIR / "face_detection_yunet_2026may.onnx")
FACE_RECOGNITION_MODEL_NAMES = (
    "face_recognition_sface_2021dec.onnx",
    "face_recognition_sface_2021dec_int8.onnx",
    "face_recognition_sface_2021dec_int8bq.onnx"
)
FACE_RECOGNITION_MODEL = next(
    (
        str(BASE_DIR / model_name)
        for model_name in FACE_RECOGNITION_MODEL_NAMES
        if (BASE_DIR / model_name).exists()
    ),
    None
)

# Maior dimensão da imagem usada pela IA/tracking.
# Seu 1080x1920 vira aproximadamente 360x640.
DETECTION_MAX_SIDE = 640

# Roda YuNet novamente a cada N frames.
# 10 em ~30 FPS = cerca de 3 detecções por segundo.
DETECT_EVERY = 10

# Quanto menor, mais agressivo o detector.
CONFIDENCE = 0.55

# Quanto aumentar a região borrada ao redor do rosto.
PADDING = 0.45

# Reduz a região do rosto antes de borrar; é muito mais rápido
# do que aplicar GaussianBlur grande direto no frame original.
BLUR_DOWNSCALE = 12

# Evita piscadas de um frame quando detector/tracker perdem o rosto
# por pose, olhos fechados ou movimento rapido.
HOLD_LAST_BOX_FRAMES = 8

# Para uma pessoa dificil: segura a ultima mascara manual por mais tempo.
MANUAL_HOLD_FRAMES = 45
SELECT_MAX_SIDE = 960

# Similaridade usada para identificar a mesma pessoa.
# SFace usa uma escala diferente do fallback visual.
SFACE_GROUP_THRESHOLD = 0.40
SFACE_MATCH_THRESHOLD = 0.36
FALLBACK_FACE_GROUP_THRESHOLD = 0.62
FALLBACK_FACE_MATCH_THRESHOLD = 0.58
FACE_GROUP_THRESHOLD = (
    SFACE_GROUP_THRESHOLD
    if FACE_RECOGNITION_MODEL is not None
    else FALLBACK_FACE_GROUP_THRESHOLD
)
FACE_MATCH_THRESHOLD = (
    SFACE_MATCH_THRESHOLD
    if FACE_RECOGNITION_MODEL is not None
    else FALLBACK_FACE_MATCH_THRESHOLD
)
FACE_DESCRIPTOR_SIZE = 64


class ProcessingCancelled(RuntimeError):
    pass


# =========================================================
# UTILITÁRIOS
# =========================================================

def expand_box(x, y, w, h, frame_width, frame_height):
    pad_x = int(w * PADDING)
    pad_y = int(h * PADDING)

    x1 = max(0, int(x - pad_x))
    y1 = max(0, int(y - pad_y))

    x2 = min(frame_width, int(x + w + pad_x))
    y2 = min(frame_height, int(y + h + pad_y))

    return x1, y1, x2, y2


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


# =========================================================
# TRACKER
# =========================================================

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


def clamp_box(box, frame_width, frame_height):
    x, y, w, h = box

    x = max(0.0, float(x))
    y = max(0.0, float(y))

    w = min(float(w), frame_width - x)
    h = min(float(h), frame_height - y)

    if w <= 1 or h <= 1:
        return None

    return x, y, w, h


def parse_box(box_text):
    try:
        values = [
            float(part.strip())
            for part in box_text.split(",")
        ]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "Use o formato x,y,w,h."
        ) from exc

    if len(values) != 4:
        raise argparse.ArgumentTypeError(
            "Use o formato x,y,w,h."
        )

    return tuple(values)


def clamp_confidence(confidence):
    return min(
        0.99,
        max(0.01, float(confidence))
    )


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


def scale_face_detection(face, scale):
    if face is None:
        return None

    scaled_face = np.asarray(face, dtype=np.float32).reshape(-1).copy()

    if scale <= 0:
        return scaled_face

    coordinate_count = min(14, scaled_face.size)
    scaled_face[:coordinate_count] = scaled_face[:coordinate_count] / scale

    return scaled_face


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


def normalize_frame_windows(frame_windows, total_frames=None):
    if frame_windows is None:
        return None

    if total_frames is not None:
        total_frames = int(total_frames)

        if total_frames <= 0:
            return []

        max_frame = total_frames - 1

    else:
        max_frame = None

    normalized = []

    for window in frame_windows:
        if window is None:
            continue

        if isinstance(window, dict):
            start = window.get(
                "start_frame",
                window.get("start", None)
            )
            end = window.get(
                "end_frame",
                window.get("end", start)
            )

        else:
            try:
                start, end = window[:2]
            except (TypeError, ValueError):
                continue

        if start is None:
            continue

        if end is None:
            end = max_frame if max_frame is not None else start

        start = int(round(start))
        end = int(round(end))

        if end < start:
            start, end = end, start

        start = max(0, start)
        end = max(0, end)

        if max_frame is not None:
            start = min(start, max_frame)
            end = min(end, max_frame)

        if end < start:
            continue

        normalized.append((start, end))

    if len(normalized) == 0:
        return []

    normalized.sort()
    merged = [
        normalized[0]
    ]

    for start, end in normalized[1:]:
        last_start, last_end = merged[-1]

        if start <= last_end + 1:
            merged[-1] = (
                last_start,
                max(last_end, end)
            )

        else:
            merged.append((start, end))

    return merged


def build_encoder_args(encoder, encoder_preset, crf):
    if encoder == "libx264":
        return [
            "-c:v", "libx264",
            "-preset", encoder_preset,
            "-crf", str(crf)
        ]

    if encoder == "h264_amf":
        quality = "speed"

        if encoder_preset in ("fast", "medium", "slow"):
            quality = "quality"

        return [
            "-c:v", "h264_amf",
            "-quality", quality,
            "-rc", "qvbr",
            "-qvbr_quality_level", str(crf)
        ]

    if encoder == "h264_mf":
        quality = max(1, min(100, 100 - crf))

        return [
            "-c:v", "h264_mf",
            "-rate_control", "quality",
            "-quality", str(quality)
        ]

    raise ValueError(f"Encoder nao suportado: {encoder}")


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


def tracker_box(box):
    x, y, w, h = box

    return (
        int(round(x)),
        int(round(y)),
        max(1, int(round(w))),
        max(1, int(round(h)))
    )


def select_person_box(input_file, frame_number):
    selection_video = cv2.VideoCapture(input_file)

    if not selection_video.isOpened():
        raise RuntimeError(
            f"Nao foi possivel abrir: {input_file}"
        )

    selection_video.set(
        cv2.CAP_PROP_POS_FRAMES,
        max(0, frame_number)
    )

    ret, frame = selection_video.read()
    selection_video.release()

    if not ret:
        raise RuntimeError(
            f"Nao foi possivel ler o frame {frame_number}."
        )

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


# =========================================================
# CONVERSÃO DE COORDENADAS
# =========================================================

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


# =========================================================
# PROCESSAMENTO
# =========================================================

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

    video = cv2.VideoCapture(input_file)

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

    # =====================================================
    # ESCALA
    #
    # IMPORTANTE:
    # agora usamos o MAIOR lado.
    #
    # 1080x1920 -> aproximadamente 540x960
    # =====================================================

    scale = min(
        1.0,
        detection_max_side / max(width, height)
    )

    detect_width = max(
        1,
        int(width * scale)
    )

    detect_height = max(
        1,
        int(height * scale)
    )

    # =====================================================
    # YUNET
    # =====================================================

    detector = None

    if auto_detect:
        detector = cv2.FaceDetectorYN.create(
            MODEL,
            "",
            (detect_width, detect_height),
            confidence,
            0.3,
            5000
        )

        # Não precisa chamar setInputSize em todo frame,
        # porque o tamanho permanece sempre igual.

        detector.setInputSize(
            (
                detect_width,
                detect_height
            )
        )

    face_recognizer = None

    if identity_filter_enabled:
        face_recognizer = create_face_recognizer()

    # =====================================================
    # FFMPEG
    # =====================================================

    ffmpeg_command = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel", "error",

        # Frames enviados pelo Python
        "-f", "rawvideo",
        "-pix_fmt", "bgr24",
        "-s", f"{width}x{height}",
        "-r", str(fps),
        "-i", "pipe:0"
    ]

    if include_audio:
        ffmpeg_command.extend(
            [
                # Arquivo original para pegar áudio
                "-i", input_file
            ]
        )

    ffmpeg_command.extend(
        [
            "-map", "0:v:0"
        ]
    )

    if include_audio:
        ffmpeg_command.extend(
            [
                "-map", "1:a?"
            ]
        )

    else:
        ffmpeg_command.append("-an")

    ffmpeg_command.extend(
        [
            *build_encoder_args(
                encoder,
                encoder_preset,
                crf
            ),
            "-pix_fmt", "yuv420p"
        ]
    )

    if include_audio:
        ffmpeg_command.extend(
            [
                # Mantém áudio original
                "-c:a", "copy",
                "-shortest"
            ]
        )

    ffmpeg_command.append(output_file)

    ffmpeg = subprocess.Popen(
        ffmpeg_command,
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL
    )

    if ffmpeg_pid_callback is not None:
        ffmpeg_pid_callback(ffmpeg.pid)

    # =====================================================
    # ESTADO DO TRACKING
    # =====================================================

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

            # =================================================
            # FRAME REDUZIDO
            #
            # Tanto YuNet quanto KCF trabalham nessa versão.
            # O frame original fica reservado para o blur.
            # =================================================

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

            # =================================================
            # DECIDE SE PRECISA RODAR YUNET
            # =================================================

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

                # =============================================
                # DETECÇÃO FACIAL
                # =============================================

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

                            # =================================
                            # CRIA KCF PARA ESTE ROSTO
                            # =================================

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

                # =============================================
                # Se YuNet detectou rostos,
                # substitui os trackers antigos.
                # =============================================

                if len(new_boxes) > 0:

                    if auto_tracking:
                        trackers = new_trackers
                    else:
                        trackers = []

                    tracked_boxes = new_boxes

                # =============================================
                # Se YuNet não encontrou nada mas tínhamos
                # trackers ativos, damos uma chance aos
                # trackers em vez de apagar tudo imediatamente.
                # =============================================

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

                # =============================================
                # Tracker
                #
                # Nenhuma IA nesse frame.
                # Apenas segue os rostos existentes.
                # =============================================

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

            # =================================================
            # APLICA BLUR NO FRAME ORIGINAL
            # =================================================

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

            # =================================================
            # MANDA FRAME PARA FFMPEG
            # =================================================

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

    # =========================================================
    # RESULTADO
    # =========================================================

    if ffmpeg.returncode != 0:

        raise RuntimeError(
            f"FFmpeg terminou com código "
            f"{ffmpeg.returncode}"
        )


# =============================================================
# CLI
# =============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "input",
        help="Vídeo de entrada"
    )

    parser.add_argument(
        "output",
        nargs="?",
        default="video_blurred.mp4",
        help="Vídeo de saída"
    )

    parser.add_argument(
        "--select-person",
        action="store_true",
        help="Seleciona manualmente uma pessoa para blur extra"
    )

    parser.add_argument(
        "--person-frame",
        type=int,
        default=0,
        help="Frame usado para iniciar a selecao manual"
    )

    parser.add_argument(
        "--person-end-frame",
        type=int,
        default=None,
        help="Frame final opcional para a caixa manual"
    )

    parser.add_argument(
        "--person-box",
        type=parse_box,
        action="append",
        default=None,
        help="Caixa manual no formato x,y,w,h"
    )

    parser.add_argument(
        "--detect-every",
        type=int,
        default=DETECT_EVERY,
        help="Intervalo de frames entre deteccoes"
    )

    parser.add_argument(
        "--detection-max-side",
        type=int,
        default=DETECTION_MAX_SIDE,
        help="Maior lado usado pela deteccao/tracking"
    )

    parser.add_argument(
        "--hold",
        type=int,
        default=HOLD_LAST_BOX_FRAMES,
        help="Frames para manter blur automatico quando tracking falhar"
    )

    parser.add_argument(
        "--no-auto-detect",
        action="store_true",
        help="Desliga deteccao automatica e usa apenas caixas manuais"
    )

    parser.add_argument(
        "--no-auto-tracking",
        action="store_true",
        help="Desliga tracking automatico; usa detector + hold auto"
    )

    parser.add_argument(
        "--confidence",
        type=float,
        default=CONFIDENCE,
        help="Confianca minima do detector; menor detecta mais"
    )

    parser.add_argument(
        "--identity-threshold",
        type=float,
        default=FACE_MATCH_THRESHOLD,
        help="Similaridade minima para blur seletivo por pessoa"
    )

    parser.add_argument(
        "--preset",
        choices=(
            "ultrafast",
            "superfast",
            "veryfast",
            "faster",
            "fast",
            "medium",
            "slow"
        ),
        default="veryfast",
        help="Preset x264; ultrafast e mais rapido, mas gera arquivo maior"
    )

    parser.add_argument(
        "--encoder",
        choices=("libx264", "h264_amf", "h264_mf"),
        default="libx264",
        help="Encoder de video; h264_amf/h264_mf podem usar hardware"
    )

    parser.add_argument(
        "--crf",
        type=int,
        default=18,
        help="Qualidade x264; menor melhora qualidade e aumenta tamanho"
    )

    parser.add_argument(
        "--person-tracker",
        choices=("csrt", "kcf", "mosse"),
        default="csrt",
        help="Tracker usado na pessoa selecionada"
    )

    parser.add_argument(
        "--person-hold",
        type=int,
        default=MANUAL_HOLD_FRAMES,
        help="Frames para manter a mascara manual quando o tracker falhar"
    )

    args = parser.parse_args()

    manual_targets = []

    if args.select_person:
        selected_box = select_person_box(
            args.input,
            args.person_frame
        )

        if selected_box is not None:
            manual_targets.append(
                {
                    "box": selected_box,
                    "frame": args.person_frame,
                    "end_frame": args.person_end_frame,
                    "tracker_type": args.person_tracker,
                    "hold_frames": args.person_hold
                }
            )

    if args.person_box is not None:
        for box in args.person_box:
            manual_targets.append(
                {
                    "box": box,
                    "frame": args.person_frame,
                    "end_frame": args.person_end_frame,
                    "tracker_type": args.person_tracker,
                    "hold_frames": args.person_hold
                }
            )

    process_video(
        args.input,
        args.output,
        manual_targets=manual_targets,
        manual_tracker_type=args.person_tracker,
        manual_hold_frames=max(0, args.person_hold),
        detect_every=args.detect_every,
        auto_hold_frames=args.hold,
        auto_detect=not args.no_auto_detect,
        auto_tracking=not args.no_auto_tracking,
        identity_threshold=args.identity_threshold,
        confidence=args.confidence,
        detection_max_side=args.detection_max_side,
        encoder=args.encoder,
        encoder_preset=args.preset,
        crf=args.crf
    )
