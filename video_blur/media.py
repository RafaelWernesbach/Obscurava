"""Leitura de frames e metadados de vídeo."""

import cv2


def read_frame(input_file, frame_number):
    """Abre e fecha uma captura e devolve o frame solicitado junto com o FPS."""
    video = cv2.VideoCapture(str(input_file))

    if not video.isOpened():
        raise RuntimeError(f"Nao foi possivel abrir: {input_file}")

    video.set(cv2.CAP_PROP_POS_FRAMES, max(0, frame_number))
    ret, frame = video.read()
    fps = video.get(cv2.CAP_PROP_FPS) or 0
    video.release()

    if not ret:
        raise RuntimeError(f"Nao foi possivel ler o frame {frame_number}.")

    return frame, fps


def get_video_info(input_file):
    """Lê os metadados em uma captura temporária, sem devolver o handle."""
    video = cv2.VideoCapture(str(input_file))

    if not video.isOpened():
        raise RuntimeError(f"Nao foi possivel abrir: {input_file}")

    width = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = video.get(cv2.CAP_PROP_FPS) or 0
    total_frames = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
    video.release()

    duration = total_frames / fps if fps else 0

    return {
        "width": width,
        "height": height,
        "fps": fps,
        "total_frames": total_frames,
        "duration": duration
    }
