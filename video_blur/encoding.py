"""Codificação, concatenação e áudio via FFmpeg."""

import subprocess
import time

from .errors import ProcessingCancelled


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


def open_video_encoder(
    input_file, output_file, width, height, fps, encoder, preset, crf, include_audio
):
    """Abre o FFmpeg para receber frames BGR e, opcionalmente, copiar o áudio.

    O chamador escreve e fecha o stdin, aguarda o processo e verifica o
    código de saída.
    """
    command = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{width}x{height}", "-r", str(fps), "-i", "pipe:0",
    ]
    if include_audio:
        command.extend(["-i", str(input_file)])

    command.extend(["-map", "0:v:0"])
    command.extend(["-map", "1:a?"] if include_audio else ["-an"])
    command.extend(build_encoder_args(encoder, preset, crf))
    command.extend(["-pix_fmt", "yuv420p"])

    if include_audio:
        command.extend(["-c:a", "copy", "-shortest"])

    command.append(str(output_file))
    return subprocess.Popen(
        command,
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def concat_escape(path):
    return str(path.resolve()).replace("\\", "/").replace("'", "'\\''")


def run_ffmpeg(command, cancel_callback=None):
    """Executa um comando de arquivo e verifica a saída ou o cancelamento."""
    process = subprocess.Popen(
        command,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
    )

    while process.poll() is None:
        if (
            cancel_callback is not None
            and cancel_callback()
        ):
            process.terminate()

            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()

            raise ProcessingCancelled("Processamento interrompido.")

        time.sleep(0.2)

    _stdout, stderr = process.communicate()

    if process.returncode != 0:
        error = stderr.strip()

        if len(error) > 2000:
            error = error[-2000:]

        raise RuntimeError(error or "FFmpeg terminou com erro.")


def write_concat_list(chunk_paths, list_path):
    with list_path.open("w", encoding="utf-8") as file:
        for chunk_path in chunk_paths:
            file.write(f"file '{concat_escape(chunk_path)}'\n")


def concat_chunks(chunk_paths, concat_path, list_path, cancel_callback=None):
    write_concat_list(chunk_paths, list_path)

    run_ffmpeg(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(list_path),
            "-c",
            "copy",
            str(concat_path),
        ],
        cancel_callback
    )


def mux_original_audio(
    video_path,
    input_path,
    output_path,
    cancel_callback=None
):
    run_ffmpeg(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(video_path),
            "-i",
            str(input_path),
            "-map",
            "0:v:0",
            "-map",
            "1:a?",
            "-c:v",
            "copy",
            "-c:a",
            "copy",
            "-shortest",
            str(output_path),
        ],
        cancel_callback
    )
