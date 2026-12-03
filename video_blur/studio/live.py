"""Adaptador da câmera OpenCV para prévia MJPEG no navegador."""

from threading import Condition, Event, Thread
from time import monotonic

from ..camera import _run_realtime
from ..geometry import clamp_box
from .options import camera_options, percentage_box
from .project import jpeg


class LiveSession:
    def __init__(self, directory, options):
        directory.mkdir()
        self.recording = directory / "camera.mp4"
        self.args = camera_options(options, self.recording)
        self.condition = Condition()
        self.stop = Event()
        self.state = "starting"
        self.message = ""
        self.phase = "initialization"
        self.width = 0
        self.height = 0
        self.sequence = 0
        self.frame = None
        self.last_publish = 0
        self.pending = None
        self.roi = None
        self.thread = Thread(target=self.run, name="studio-camera", daemon=True)

    def run(self):
        try:
            _run_realtime(self.args, self)
            with self.condition:
                self.state = "stopped"
        except Exception as error:
            with self.condition:
                self.state = "error"
                self.message = str(error) or type(error).__name__
        finally:
            with self.condition:
                self.condition.notify_all()

    def snapshot(self):
        with self.condition:
            saved = (self.state == "stopped" and self.args.output and self.sequence
                     and self.recording.is_file() and self.recording.stat().st_size > 0)
            return {
                "state": self.state, "message": self.message, "phase": self.phase,
                "width": self.width, "height": self.height,
                "download": "api/live/recording" if saved else None,
            }

    def stop_capture(self):
        with self.condition:
            if self.state in ("starting", "running", "stopping"):
                self.stop.set()
                self.state = "stopping"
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
