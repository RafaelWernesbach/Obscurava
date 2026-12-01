"""Validação dos valores recebidos pela interface."""

from pathlib import Path
from types import SimpleNamespace

from ..settings import FACE_GROUP_THRESHOLD

TRACKERS = ("csrt", "kcf", "mosse")
PRESETS = ("ultrafast", "superfast", "veryfast", "faster", "fast", "medium", "slow", "slower", "veryslow")


def number(value, low, high):
    if type(value) not in (float, int) or not low <= value <= high:
        raise ValueError(f"Use um valor entre {low} e {high}.")
    return value


def integer(value, low, high):
    value = number(value, low, high)
    if value != int(value):
        raise ValueError("Use um número inteiro.")
    return int(value)


def flag(value):
    if not isinstance(value, bool):
        raise ValueError("Opção inválida.")
    return value


def choice(value, supported):
    if value not in supported:
        raise ValueError("Opção inválida.")
    return value


def video_options(raw):
    if not isinstance(raw, dict):
        raise ValueError("Configurações de vídeo inválidas.")
    return SimpleNamespace(
        auto_detect=flag(raw.get("auto_detect", True)),
        auto_tracking=flag(raw.get("auto_tracking", True)),
        selective=flag(raw.get("selective", True)),
        confidence=number(raw.get("confidence", .55), .01, .99),
        detection_max_side=integer(raw.get("detection_max_side", 640), 64, 4096),
        detect_every=integer(raw.get("detect_every", 10), 1, 1000),
        samples=integer(raw.get("samples", 80), 1, 300),
        auto_hold_frames=integer(raw.get("auto_hold_frames", 8), 0, 240),
        identity_threshold=number(raw.get("identity_threshold", FACE_GROUP_THRESHOLD), .05, .99),
        manual_tracker_type=choice(raw.get("manual_tracker_type", "csrt"), TRACKERS),
        manual_hold_frames=integer(raw.get("manual_hold_frames", 90), 0, 600),
        chunked=flag(raw.get("chunked", False)),
        chunk_seconds=number(raw.get("chunk_seconds", 300), 1, 3600),
        overlap_seconds=number(raw.get("overlap_seconds", 2), 0, 60),
        workers=integer(raw.get("workers", 2), 1, 16),
        opencv_threads=integer(raw.get("opencv_threads", 0), 0, 32),
        encoder=choice(raw.get("encoder", "libx264"), ("libx264", "h264_amf", "h264_mf")),
        encoder_preset=choice(raw.get("encoder_preset", "veryfast"), PRESETS),
        crf=integer(raw.get("crf", 18), 0, 51),
    )


def camera_options(raw, output):
    return SimpleNamespace(
        camera=integer(raw.get("camera", 0), 0, 32),
        width=integer(raw.get("width", 1280), 160, 3840),
        height=integer(raw.get("height", 720), 120, 2160),
        fps=number(raw.get("fps", 30), 1, 120),
        detect_max_side=integer(raw.get("detect_max_side", 480), 64, 4096),
        detect_every=integer(raw.get("detect_every", 5), 1, 1000),
        hold=integer(raw.get("hold", 8), 0, 240),
        person_hold=integer(raw.get("person_hold", 45), 0, 600),
        auto_tracker=choice(raw.get("auto_tracker", "mosse"), ("mosse", "kcf")),
        person_tracker=choice(raw.get("person_tracker", "kcf"), TRACKERS),
        show_fps=flag(raw.get("show_fps", False)),
        output=str(output) if flag(raw.get("record", False)) else None,
    )


def audit_options(raw):
    return SimpleNamespace(
        detect_max_side=integer(raw.get("detect_max_side", 960), 64, 4096),
        confidence=number(raw.get("confidence", .25), .01, .99),
        every=integer(raw.get("every", 1), 1, 1000),
        max_findings=integer(raw.get("max_findings", 300), 1, 2000),
        crop_padding=.35,
        overlap_threshold=.12,
        sharpness_ratio=.60,
        diff_threshold=14.,
        min_original_sharpness=20.,
        min_processed_sharpness=12.,
    )


def media_name(value, default):
    if not isinstance(value, str):
        raise ValueError("Nome de arquivo inválido.")
    name = Path(value.replace("\\", "/")).name.strip()
    if not name or name in (".", ".."):
        return default
    # The display name is never used as a server-side path.
    return "".join(c for c in name[:180] if c.isprintable()) or default


def percentage_box(value):
    if not isinstance(value, list) or len(value) != 4:
        raise ValueError("Desenhe uma região válida.")
    x, y, w, h = (number(v, 0, 100) for v in value)
    if not w or not h or x + w > 100.000001 or y + h > 100.000001:
        raise ValueError("A região precisa estar dentro do vídeo.")
    return x, y, w, h
