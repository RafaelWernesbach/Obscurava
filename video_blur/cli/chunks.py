"""Comando para o processamento em partes."""

import argparse
import os
from pathlib import Path

from ..chunks import ChunkOptions, DEFAULT_CHUNK_SECONDS, DEFAULT_OVERLAP_SECONDS, process_chunks
from ..settings import (
    CONFIDENCE,
    DETECT_EVERY,
    DETECTION_MAX_SIDE,
    FACE_MATCH_THRESHOLD,
    HOLD_LAST_BOX_FRAMES,
    MANUAL_HOLD_FRAMES,
)
from .common import non_negative_float, parse_box, positive_float, positive_int


def default_output_path(input_path):
    return input_path.with_name(f"{input_path.stem}_blurred.mp4")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Processa o blur em partes e junta o video no fim."
    )

    parser.add_argument(
        "input",
        help="Video de entrada"
    )

    parser.add_argument(
        "output",
        nargs="?",
        default=None,
        help="Video de saida"
    )

    parser.add_argument(
        "--chunk-seconds",
        type=positive_float,
        default=DEFAULT_CHUNK_SECONDS,
        help="Duracao de cada parte em segundos"
    )

    parser.add_argument(
        "--overlap-seconds",
        type=non_negative_float,
        default=DEFAULT_OVERLAP_SECONDS,
        help="Segundos lidos antes de cada parte para aquecer o tracker"
    )

    parser.add_argument(
        "--workers",
        type=positive_int,
        default=max(1, min(2, os.cpu_count() or 1)),
        help="Partes processadas em paralelo"
    )

    parser.add_argument(
        "--opencv-threads",
        type=int,
        default=0,
        help="Threads OpenCV por worker; 0 calcula automaticamente"
    )

    parser.add_argument(
        "--detect-every",
        type=positive_int,
        default=DETECT_EVERY,
        help="Intervalo de frames entre deteccoes"
    )

    parser.add_argument(
        "--detection-max-side",
        type=positive_int,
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
        help="Usa apenas caixas manuais"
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
        "--encoder",
        choices=("libx264", "h264_amf", "h264_mf"),
        default="libx264",
        help="Encoder de video"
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
            "slow",
        ),
        default="veryfast",
        help="Preset do x264; em hardware vira qualidade/speed aproximado"
    )

    parser.add_argument(
        "--crf",
        type=int,
        default=18,
        help="Qualidade; menor melhora qualidade e aumenta tamanho"
    )

    parser.add_argument(
        "--person-box",
        type=parse_box,
        action="append",
        default=None,
        help="Caixa manual no formato x,y,w,h"
    )

    parser.add_argument(
        "--person-frame",
        type=int,
        default=0,
        help="Frame inicial da caixa manual"
    )

    parser.add_argument(
        "--person-end-frame",
        type=int,
        default=None,
        help="Frame final opcional da caixa manual"
    )

    parser.add_argument(
        "--person-tracker",
        choices=("csrt", "kcf", "mosse"),
        default="csrt",
        help="Tracker usado na pessoa manual"
    )

    parser.add_argument(
        "--person-hold",
        type=int,
        default=MANUAL_HOLD_FRAMES,
        help="Frames para manter a mascara manual quando o tracker falhar"
    )

    parser.add_argument(
        "--keep-temp",
        action="store_true",
        help="Mantem os chunks temporarios"
    )

    return parser.parse_args()


def main():
    args = parse_args()
    options = vars(args).copy()
    input_path = Path(options.pop("input"))
    output_path = options.pop("output") or default_output_path(input_path)
    process_chunks(ChunkOptions(**options), input_path, output_path)
