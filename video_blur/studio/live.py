"""Adaptador da câmera OpenCV para prévia MJPEG no navegador."""

from threading import Condition, Event, Thread
from time import monotonic

import cv2

from ..camera import _run_realtime
from ..geometry import clamp_box
from .options import camera_options, percentage_box
from .project import jpeg


def validate_recording(path, expected_frames):
    """Verify the finalized file can be decoded completely, not just opened."""
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            return False
        decoded = 0
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if frame is None or frame.size == 0:
                return False
            decoded += 1
            if decoded > expected_frames:
                return False
        return decoded == expected_frames and decoded > 0
    finally:
        capture.release()


class LiveSession:
    def __init__(self, directory, options):
        self.recording = directory / "camera.mp4"
        self.id = directory.name
        self.args = camera_options(options, self.recording)
        directory.mkdir()
        self.condition = Condition()
        self.stop = Event()
        self.state = "starting"
        self.message = ""
        self.phase = "initialization"
        self.recording_state = "pending" if self.args.output else "not_requested"
        self.recording_message = ""
        self.written_frames = 0
        self.width = 0
        self.height = 0
        self.sequence = 0
        self.frame = None
        self.last_publish = 0
        self.pending = None
        self.roi = None
        self.thread = Thread(target=self.run, name="studio-camera", daemon=True)

    def run(self):
        error = None
        try:
            _run_realtime(self.args, self)
        except Exception as exc:
            error = str(exc) or type(exc).__name__
        finally:
            with self.condition:
                self.state = "error" if error else "stopped"
                self.message = error or ""
                self.frame = None
                if self.recording_state == "finalized":
                    self.recording_state = "validating"
                elif self.recording_state == "pending":
                    self.recording_state = "unavailable"
                self.condition.notify_all()
            if self.recording_state == "validating":
                try:
                    valid = validate_recording(self.recording, self.written_frames)
                except Exception:
                    valid = False
                with self.condition:
                    self.recording_state = ("partial" if error else "complete") if valid else "invalid"
                    if not valid:
                        self.recording_message = "A gravação não pôde ser validada."
                    self.condition.notify_all()

    def writer_started(self):
        with self.condition:
            self.recording_state = "recording"

    def frame_written(self):
        self.written_frames += 1

    def writer_finalized(self, error):
        with self.condition:
            if error is None:
                self.recording_state = "finalized"
            else:
                self.recording_state = "error"
                self.recording_message = "Não foi possível finalizar a gravação: " + (str(error) or type(error).__name__)

    def snapshot(self):
        with self.condition:
            saved = self.recording_state in ("complete", "partial")
            return {
                "state": self.state, "message": self.message, "phase": self.phase,
                "width": self.width, "height": self.height,
                "recording": {
                    "id": self.id, "state": self.recording_state,
                    "message": self.recording_message,
                    "download": f"api/live/recordings/{self.id}" if saved else None,
                },
            }

    def stop_capture(self):
        with self.condition:
            if self.state in ("starting", "running", "stopping"):
                self.stop.set()
                self.state = "stopping"
                self.frame = None
            self.condition.notify_all()

    def stop_requested(self):
        return self.stop.is_set()

    def initialized(self):
        with self.condition:
            self.phase = "capture"

    def show(self, frame):
        now = monotonic()
        if now - self.last_publish < 1 / 12:
            return

        data = jpeg(frame, max_side=960, quality=76)
        with self.condition:
            if self.state == "stopping":
                return
            self.last_publish = now
            self.height, self.width = frame.shape[:2]
            self.frame = data
            self.sequence += 1
            if self.state == "starting":
                self.state = "running"
            self.condition.notify_all()

    def next_frame(self, previous):
        with self.condition:
            self.condition.wait_for(
                lambda: self.sequence != previous or self.state in ("error", "stopped", "stopping"), timeout=5
            )
            if self.state in ("error", "stopped", "stopping"):
                return None, None
            if self.sequence == previous:
                return previous, None
            return self.sequence, self.frame

    def set_region(self, box):
        with self.condition:
            if self.state != "running":
                raise ValueError("A câmera precisa estar ativa.")
            self.pending = ord("c") if box is None else ord("s"), None if box is None else percentage_box(box)

    def key(self):
        if self.stop.is_set():
            return ord("q")
        with self.condition:
            if self.pending is None:
                return -1
            key, self.roi = self.pending
            self.pending = None
            return key

    def select_box(self, _frame, _scale, width, height):
        x, y, w, h = self.roi
        return clamp_box((x * width / 100, y * height / 100, w * width / 100, h * height / 100), width, height)
