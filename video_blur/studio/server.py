"""Servidor HTTP do Studio, acessível apenas no loopback."""

import argparse
import json
import mimetypes
import re
import secrets
import shutil
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import RLock, Thread
from urllib.parse import parse_qs, quote, unquote, urlsplit
from uuid import uuid4

from ..settings import FACE_GROUP_THRESHOLD
from .jobs import Job
from .live import LiveSession
from .options import media_name
from .project import Project

STATIC = Path(__file__).with_name("static")
CONNECTION_ERRORS = (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, TimeoutError)


class Studio:
    def __init__(self, directory):
        self.directory = directory
        self.lock = RLock()
        self.project = None
        self.job = None
        self.live = None
        self.live_recordings = {}
        self.uploading = False

    def upload(self, stream, length, name):
        with self.lock:
            if self.uploading or (self.job and self.job.active):
                raise ValueError("Interrompa a operação antes de abrir outro vídeo.")
            if length <= 0 or length > shutil.disk_usage(self.directory).free:
                raise ValueError("O arquivo está vazio ou não cabe no disco.")
            self.uploading = True
        directory = self.directory / uuid4().hex
        try:
            directory.mkdir()
            suffix = Path(name).suffix.lower()
            if not re.fullmatch(r"\.[a-z0-9]{1,9}", suffix):
                suffix = ".video"
            source = directory / f"input{suffix}"
            with source.open("wb") as file:
                remaining = length
                while remaining:
                    data = stream.read(min(remaining, 1024 * 1024))
                    if not data:
                        raise ValueError("A transferência do vídeo foi interrompida.")
                    file.write(data)
                    remaining -= len(data)
            project = Project(directory, source, name)
            with self.lock:
                previous = self.project
                self.project, self.job = project, None
            if previous:
                # A browser can still be closing an old range request on Windows.
                shutil.rmtree(previous.directory, ignore_errors=True)
            return project.state()
        except BaseException:
            shutil.rmtree(directory, ignore_errors=True)
            raise
        finally:
            with self.lock:
                self.uploading = False

    def start_job(self, body):
        with self.lock:
            if self.uploading or (self.job and self.job.active):
                raise ValueError("Já existe uma operação em andamento.")
            if self.project is None or body.get("project") != self.project.id:
                raise ValueError("Abra o vídeo antes de iniciar.")
            kind = body.get("kind")
            handlers = {
                "analyze": self.project.scan, "export": self.project.export,
                "audit": self.project.audit, "preview": self.project.make_preview,
            }
            if not isinstance(kind, str) or kind not in handlers:
                raise ValueError("Operação inválida.")
            options = body.get("options", {})
            if not isinstance(options, dict):
                raise ValueError("Opções inválidas.")
            work, publish = handlers[kind](options)
            self.job = Job(kind, self.lock)
            self.job.start(work, publish)
            return self.job.snapshot()

    def start_live(self, body):
        with self.lock:
            if self.live and self.live.thread.is_alive():
                raise ValueError("A câmera já está ativa.")
            previous = self.live
            session = LiveSession(self.directory / uuid4().hex, body)
            self.live = session
            try:
                session.thread.start()
            except BaseException:
                self.live = previous
                try:
                    session.recording.parent.rmdir()
                except OSError:
                    pass
                raise
            if previous:
                recording = previous.snapshot()["recording"]
                if recording["download"]:
                    self.live_recordings[previous.id] = (previous.recording, recording)
                else:
                    # Only remove an empty directory; never remove a recording file.
                    try:
                        previous.recording.parent.rmdir()
                    except OSError:
                        pass
            return self.live_snapshot()

    def live_snapshot(self):
        with self.lock:
            result = self.live.snapshot() if self.live else {"state": "stopped"}
            result["recordings"] = [recording for _, recording in self.live_recordings.values()]
            if self.live and result["recording"]["download"]:
                result["recordings"].append(result["recording"])
            return result

    def state(self):
        with self.lock:
            return {
                "project": self.project.state() if self.project else None,
                "job": self.job.snapshot() if self.job and self.job.active else None,
                "similarity": FACE_GROUP_THRESHOLD,
            }

    def close(self):
        with self.lock:
            job, live = self.job, self.live
            if job:
                job.cancel()
            if live:
                live.stop_capture()
        if job and job.thread:
            job.thread.join()
        if live:
            live.thread.join()


class StudioServer(ThreadingHTTPServer):
    def __init__(self, directory, port=0):
        super().__init__(("127.0.0.1", port), StudioHandler)
        self.studio = Studio(directory)
        self.prefix = f"/{secrets.token_urlsafe(24)}/"
        self.host = f"127.0.0.1:{self.server_port}"
        self.origin = f"http://{self.host}"
        self.url = self.origin + self.prefix


class StudioHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def setup(self):
        super().setup()
        self.connection.settimeout(30)

    def log_message(self, _format, *_args):
        # The session URL is a local capability and should stay out of logs.
        pass

    def do_GET(self):
        self.dispatch()

    def do_HEAD(self):
        self.dispatch()

    def do_POST(self):
        self.dispatch()

    def dispatch(self):
        parsed = urlsplit(self.path)
        path = unquote(parsed.path)
        if self.headers.get("Host") != self.server.host or not path.startswith(self.server.prefix):
            self.close_connection = True
            self.json({"error": "Endereço inválido."}, HTTPStatus.NOT_FOUND)
            return
        if self.command == "POST":
            origin = self.headers.get("Origin")
            if origin and origin != self.server.origin:
                self.close_connection = True
                self.json({"error": "Origem inválida."}, HTTPStatus.FORBIDDEN)
                return
        route = path[len(self.server.prefix):]
        try:
            if self.command == "POST":
                self.post(route)
            else:
                self.get(route, parse_qs(parsed.query))
        except CONNECTION_ERRORS:
            self.close_connection = True
        except (ValueError, RuntimeError, OSError) as error:
            self.close_connection = True
            try:
                self.json({"error": str(error)}, HTTPStatus.BAD_REQUEST)
            except CONNECTION_ERRORS:
                pass

    def send_headers(self, length, content_type, status=HTTPStatus.OK, extra=()):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        if length is not None:
            self.send_header("Content-Length", str(length))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("Content-Security-Policy",
                         "default-src 'self'; style-src 'self' 'unsafe-inline'; "
                         "img-src 'self' data: blob:; media-src 'self' blob:; "
                         "object-src 'none'; base-uri 'none'; frame-ancestors 'none'")
        for key, value in extra:
            self.send_header(key, value)
        self.end_headers()

    def bytes(self, content, content_type, status=HTTPStatus.OK):
        self.send_headers(len(content), content_type, status)
        if self.command != "HEAD":
            self.wfile.write(content)

    def json(self, payload, status=HTTPStatus.OK):
        self.bytes(json.dumps(payload, ensure_ascii=False).encode(), "application/json; charset=utf-8", status)

    def body(self):
        size = int(self.headers.get("Content-Length", "0"))
        if not 0 < size <= 1024 * 1024:
            raise ValueError("Dados da operação inválidos.")
        try:
            data = json.loads(self.rfile.read(size))
        except (ValueError, UnicodeError) as error:
            raise ValueError("Dados da operação inválidos.") from error
        if not isinstance(data, dict):
            raise ValueError("Dados da operação inválidos.")
        return data

    def post(self, route):
        app = self.server.studio
        if route == "api/project":
            name = media_name(unquote(self.headers.get("X-Video-Name", "")), "video.mp4")
            self.json(app.upload(self.rfile, int(self.headers.get("Content-Length", "0")), name))
            return

        body = self.body()
        if route == "api/jobs":
            self.json(app.start_job(body), HTTPStatus.ACCEPTED)
        elif route == "api/jobs/cancel":
            with app.lock:
                if app.job is None or body.get("id") != app.job.id:
                    raise ValueError("Operação indisponível.")
                app.job.cancel()
                self.json(app.job.snapshot())
        elif route == "api/live/start":
            self.json(app.start_live(body), HTTPStatus.ACCEPTED)
        elif route == "api/live/stop":
            with app.lock:
                if app.live:
                    app.live.stop_capture()
            self.json({})
        elif route == "api/live/region":
            with app.lock:
                if app.live is None:
                    raise ValueError("Inicie a câmera primeiro.")
                app.live.set_region(body.get("box"))
            self.json({})
        elif route == "api/shutdown":
            self.json({})
            Thread(target=self.server.shutdown, daemon=True).start()
        else:
            self.not_found()

    def get(self, route, query):
        app = self.server.studio
        if route in ("", "styles.css", "app.js", "api.js", "realtime.js", "logo.svg"):
            self.file(STATIC / (route or "index.html"))
        elif route == "api/state":
            self.json(app.state())
        elif route.startswith("api/jobs/"):
            with app.lock:
                job = app.job
                if job and route == f"api/jobs/{job.id}":
                    self.json(job.snapshot())
                else:
                    self.not_found()
        elif route == "api/live":
            self.json(app.live_snapshot())
        elif route == "api/live/stream":
            self.live_stream(app.live)
        elif route == "api/live/recording" or re.fullmatch(r"api/live/recordings/[0-9a-f]{32}", route):
            with app.lock:
                live = app.live
                key = route.rsplit("/", 1)[1]
                if live and (route == "api/live/recording" or key == live.id):
                    path = live.recording if live.snapshot()["recording"]["download"] else None
                else:
                    saved = app.live_recordings.get(key)
                    path = saved[0] if saved else None
            if path:
                self.file(path, "camera_anonimizada.mp4")
            else:
                self.not_found()
        elif route.startswith("media/"):
            with app.lock:
                project = app.project
            prefix = project.url("") if project else ""
            if project and route.startswith(prefix):
                self.media(project, route[len(prefix):], query)
            else:
                self.not_found()
        else:
            self.not_found()

    def not_found(self):
        self.json({"error": "Arquivo ou operação indisponível."}, HTTPStatus.NOT_FOUND)

    def media(self, project, asset, query):
        if asset == "frame":
            index = int(query.get("n", ["0"])[0])
            self.bytes(project.frame(index, query.get("processed") == ["1"]), "image/jpeg")
            return
        if asset in ("source", "output", "preview", "download"):
            name = project.output_name if asset == "download" else None
            path = getattr(project, "output" if asset == "download" else asset)
        elif re.fullmatch(r"[0-9a-f]{32}(?:-preview\.mp4|/(?:[0-9]+\.jpg|audit_report\.(?:html|csv)|relatorio\.zip|(?:crops|frames)/[a-z0-9_]+\.jpg))", asset):
            path = project.directory / asset
            name = path.name if path.suffix in (".zip", ".csv") else None
        else:
            self.not_found()
            return
        if path is not None and path.is_file():
            self.file(path, name)
        else:
            self.not_found()

    def file(self, path, download=None):
        with path.open("rb") as file:
            size = file.seek(0, 2)
            start, end = 0, size - 1
            status = HTTPStatus.OK
            extra = [("Accept-Ranges", "bytes")]
            header = self.headers.get("Range")
            if header:
                match = re.fullmatch(r"bytes=(\d{0,19})-(\d{0,19})", header)
                if match and any(match.groups()):
                    first, last = match.groups()
                    if first:
                        start = int(first)
                        end = min(end, int(last)) if last else end
                    else:
                        start = max(0, size - int(last))
                if not match or not any(match.groups()) or start > end:
                    self.send_headers(0, "text/plain", HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE,
                                 [("Content-Range", f"bytes */{size}")])
                    return
                status = HTTPStatus.PARTIAL_CONTENT
                extra.append(("Content-Range", f"bytes {start}-{end}/{size}"))
            if download:
                extra.append(("Content-Disposition", f"attachment; filename*=UTF-8''{quote(download, safe='')}"))
            content_type = {
                ".js": "text/javascript; charset=utf-8", ".html": "text/html; charset=utf-8",
                ".css": "text/css; charset=utf-8", ".svg": "image/svg+xml",
                ".mp4": "video/mp4", ".webm": "video/webm",
            }.get(path.suffix, mimetypes.guess_type(path.name)[0] or "application/octet-stream")
            remaining = end - start + 1
            self.send_headers(remaining, content_type, status, extra)
            if self.command == "HEAD":
                return
            file.seek(start)
            while remaining:
                data = file.read(min(remaining, 256 * 1024))
                if not data:
                    self.close_connection = True
                    break
                self.wfile.write(data)
                remaining -= len(data)

    def live_stream(self, live):
        if live is None or not live.thread.is_alive():
            self.not_found()
            return
        self.close_connection = True
        self.send_headers(None, "multipart/x-mixed-replace; boundary=frame", extra=[("Connection", "close")])
        if self.command == "HEAD":
            return
        sequence = 0
        while True:
            sequence, frame = live.next_frame(sequence)
            if sequence is None:
                return
            if frame is not None:
                self.wfile.write(f"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: {len(frame)}\r\n\r\n".encode())
                self.wfile.write(frame)
                self.wfile.write(b"\r\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Abre o Obscurava no navegador.")
    parser.add_argument("--port", type=int, default=0, help="Porta local; 0 escolhe uma porta livre.")
    parser.add_argument("--no-browser", action="store_true", help="Mostra o endereço sem abrir o navegador.")
    args = parser.parse_args(argv)
    with TemporaryDirectory(prefix="videoblur-studio-") as temporary:
        with StudioServer(Path(temporary), args.port) as server:
            print(f"Obscurava: {server.url}", flush=True)
            if not args.no_browser:
                Thread(target=webbrowser.open, args=(server.url,), daemon=True).start()
            try:
                server.serve_forever(poll_interval=.25)
            except KeyboardInterrupt:
                pass
            finally:
                server.studio.close()


if __name__ == "__main__":
    main()
