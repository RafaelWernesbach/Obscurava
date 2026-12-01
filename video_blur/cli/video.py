"""Comando para o processamento sequencial."""

import argparse

from ..settings import (
    CONFIDENCE,
    DETECT_EVERY,
    DETECTION_MAX_SIDE,
    FACE_MATCH_THRESHOLD,
    HOLD_LAST_BOX_FRAMES,
    MANUAL_HOLD_FRAMES,
)
from ..tracking import select_person_box
from ..video import process_video
from .common import parse_box


def main():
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
