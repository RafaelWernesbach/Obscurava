"""Execução em segundo plano, progresso e cancelamento."""

from threading import Event, Thread
from time import monotonic
from uuid import uuid4

from ..errors import ProcessingCancelled


class Job:
    def __init__(self, kind, lock):
        self.id = uuid4().hex
        self.kind = kind
        self.lock = lock
        self.cancelled = Event()
        self.thread = None
        self.state = "running"
        self.progress = 0
        self.last_update = 0
        self.message = ""
        self.result = None

    @property
    def active(self):
        return self.state in ("running", "cancelling")

    def snapshot(self):
        return {
            "id": self.id,
            "kind": self.kind,
            "state": self.state,
            "progress": self.progress,
            "message": self.message,
            "result": self.result,
        }

    def update(self, done, total):
        now = monotonic()
        if done >= total or now - self.last_update >= .1:
            with self.lock:
                self.progress = min(100, 100 * done / max(1, total))
                self.last_update = now
        return not self.cancelled.is_set()

    def checkpoint(self):
        if self.cancelled.is_set():
            raise ProcessingCancelled("Operação interrompida.")

    def status(self, message):
        with self.lock:
            self.message = message

    def cancel(self):
        if self.active:
            self.cancelled.set()
            self.state = "cancelling"

    def start(self, work, publish):
        def run():
            try:
                self.checkpoint()
                result = work(self)
                with self.lock:
                    self.checkpoint()
                    self.result = publish(result)
                    self.state = "done"
                    self.progress = 100
                    self.message = ""
            except Exception as error:
                with self.lock:
                    if isinstance(error, ProcessingCancelled) or self.cancelled.is_set():
                        self.state = "cancelled"
                        self.message = "Operação interrompida."
                    else:
                        self.state = "error"
                        self.message = str(error) or type(error).__name__

        self.thread = Thread(target=run, name=f"studio-{self.kind}", daemon=True)
        self.thread.start()
