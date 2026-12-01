"""Comando para processar a câmera."""

import argparse

from ..camera import run_realtime

DETECT_MAX_SIDE = 480
DETECT_EVERY = 5
HOLD_LAST_BOX_FRAMES = 8
MANUAL_HOLD_FRAMES = 45


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="Indice da camera",
    )

    parser.add_argument(
        "--width",
        type=int,
        default=1280,
        help="Largura solicitada para captura",
    )

    parser.add_argument(
        "--height",
        type=int,
        default=720,
        help="Altura solicitada para captura",
    )

    parser.add_argument(
        "--fps",
        type=float,
        default=30.0,
        help="FPS usado ao gravar arquivo de saida",
    )

    parser.add_argument(
        "--detect-max-side",
        type=int,
        default=DETECT_MAX_SIDE,
        help="Maior lado usado pela deteccao facial",
    )

    parser.add_argument(
        "--detect-every",
        type=int,
        default=DETECT_EVERY,
        help="Intervalo de frames entre deteccoes",
    )

    parser.add_argument(
        "--hold",
        type=int,
        default=HOLD_LAST_BOX_FRAMES,
        help="Frames para manter blur automatico quando rastreio falhar",
    )

    parser.add_argument(
        "--person-hold",
        type=int,
        default=MANUAL_HOLD_FRAMES,
        help="Frames para manter blur manual quando rastreio falhar",
    )

    parser.add_argument(
        "--auto-tracker",
        choices=("kcf", "mosse"),
        default="mosse",
        help="Tracker usado nos rostos automaticos",
    )

    parser.add_argument(
        "--person-tracker",
        choices=("csrt", "kcf", "mosse"),
        default="kcf",
        help="Tracker usado na pessoa selecionada com a tecla s",
    )

    parser.add_argument(
        "--output",
        default=None,
        help="Arquivo MP4 opcional para gravar a saida sem audio",
    )

    parser.add_argument(
        "--show-fps",
        action="store_true",
        help="Mostra FPS sobre a imagem",
    )

    return parser.parse_args()


def main():
    run_realtime(parse_args())
