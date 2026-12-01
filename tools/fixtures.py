"""Generate deterministic clips without photos or personal data."""

import subprocess

import cv2
import numpy as np

FPS = 12


def scene(frame_number, faces=2):
    frame = np.full((360, 640, 3), 95, np.uint8)
    cv2.rectangle(frame, (10 + frame_number % 20, 280), (60 + frame_number % 20, 320), (200, 80, 60), -1)
    for i, (cx, cy) in enumerate(((165, 175), (445, 185))):
        if i >= faces or (i == 1 and frame_number % 24 in (8, 9, 10)):
            continue
        cx += frame_number % 8
        cv2.ellipse(frame, (cx, cy), (64, 83), 0, 0, 360, (130, 170, 205), -1, cv2.LINE_AA)
        for dx in (-24, 24):
            eye = (cx + dx, cy - 17)
            cv2.ellipse(frame, eye, (13, 7), 0, 0, 360, (210, 220, 223), -1, cv2.LINE_AA)
            cv2.circle(frame, eye, 5, (28, 34, 36), -1, cv2.LINE_AA)
            cv2.line(frame, (eye[0] - 12, cy - 31), (eye[0] + 9, cy - 32), (28, 34, 36), 4, cv2.LINE_AA)
        cv2.line(frame, (cx, cy - 11), (cx - 6, cy + 15), (85, 125, 160), 3, cv2.LINE_AA)
        cv2.ellipse(frame, (cx, cy + 34), (22, 5), 0, 0, 360, (65, 75, 140), -1, cv2.LINE_AA)
        cv2.ellipse(frame, (cx, cy - 46), (57, 38), 0, 180, 360, (33, 35, 39), -1, cv2.LINE_AA)
    return frame


def make_clip(path, width, height, frames, faces):
    command = [
        "ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{width}x{height}", "-r", str(FPS), "-i", "pipe:0",
        "-f", "lavfi", "-i", f"sine=frequency=440:duration={frames / FPS}",
        "-c:v", "libx264", "-preset", "ultrafast", "-threads", "2",
        "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(path),
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as proc:
        try:
            for n in range(frames):
                frame = scene(n, faces)
                if (width, height) != (640, 360):
                    frame = cv2.resize(frame, (width, height))
                proc.stdin.write(frame.tobytes())
        finally:
            proc.stdin.close()
        if proc.wait():
            raise RuntimeError(f"FFmpeg falhou ao criar {path}")
