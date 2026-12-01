"""Validadores usados pelos comandos."""

import argparse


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


def positive_float(value):
    value = float(value)

    if value <= 0:
        raise argparse.ArgumentTypeError("Use um valor maior que zero.")

    return value


def non_negative_float(value):
    value = float(value)

    if value < 0:
        raise argparse.ArgumentTypeError("Use zero ou um valor positivo.")

    return value


def positive_int(value):
    value = int(value)

    if value <= 0:
        raise argparse.ArgumentTypeError("Use um valor maior que zero.")

    return value
