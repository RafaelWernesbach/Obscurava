"""Record observable behavior against whichever checkout is the cwd."""

import contextlib
import hashlib
import importlib
import inspect
import io
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

from fixtures import make_clip, scene

sys.path.insert(0, str(Path.cwd()))


def digest(value):
    return hashlib.sha256(value).hexdigest()


def report_files(directory):
    result = {}
    for file in sorted(directory.rglob("*")):
        if not file.is_file():
            continue
        data = file.read_bytes()
        if file.suffix == ".csv":
            # The CSV contract stores absolute image paths. Mask the run directory only.
            data = data.replace(str(directory).encode("utf-8"), b"<report-directory>")
        result[file.relative_to(directory).as_posix()] = digest(data)
    return result


def contracts():
    modules = (
        "blur", "blur_chunked", "blur_gui", "blur_realtime", "audit_blur",
        "video_blur.video", "video_blur.chunks", "video_blur.camera", "video_blur.geometry",
        "video_blur.effects", "video_blur.identity", "video_blur.tracking", "video_blur.timeline",
        "video_blur.media", "video_blur.encoding", "video_blur.detection", "video_blur.selection",
        "video_blur.audit.metrics", "video_blur.audit.scan", "video_blur.audit.report",
        "video_blur.gui.app", "video_blur.gui.layout", "video_blur.gui.widgets",
        "video_blur.cli.video", "video_blur.cli.chunks", "video_blur.cli.audit", "video_blur.cli.camera",
    )
    exports = {}
    for name in modules:
        module = importlib.import_module(name)
        for symbol, value in vars(module).items():
            if symbol.startswith("_") or not (inspect.isfunction(value) or inspect.isclass(value)):
                continue
            if name.startswith("video_blur.") and value.__module__ != name:
                continue
            try:
                exports[f"{name}.{symbol}"] = str(inspect.signature(value))
            except ValueError:
                pass

    def cli(script, args):
        result = subprocess.run(
            [sys.executable, "-X", "utf8", script, *args], capture_output=True, encoding="utf-8", timeout=30
        )
        return [result.returncode, result.stdout, result.stderr]

    scripts = ("blur.py", "blur_chunked.py", "audit_blur.py", "blur_realtime.py")
    return {
        "exports": exports,
        "cli": {script: [cli(script, ["--help"]), cli(script, ["--invalido"])] for script in scripts},
    }


def primitives():
    from video_blur.effects import blur_face
    from video_blur.geometry import clamp_box, small_box_to_original, choose_matching_box
    from video_blur.identity import create_face_descriptor, prepare_identity_descriptors, face_matches_identity
    from video_blur.timeline import build_ranges, normalize_frame_windows
    from video_blur.tracking import update_held_blur_boxes

    rng = np.random.default_rng(42)
    frame = rng.integers(0, 256, (60, 80, 3), dtype=np.uint8)
    view = frame[:, :, :]
    blurred = [blur_face(view, 0, 0, 16, 20), blur_face(view, 8, 7, 40, 34)]
    descriptor = create_face_descriptor(frame, (3, 8, 32, 34))
    box = (8, 7, 20, 24)
    held = []
    sequence = []
    for current in ([box], [], [], [], [box]):
        boxes, held = update_held_blur_boxes(current, held, 2)
        sequence.append((boxes, held))

    assert np.shares_memory(frame, view)
    return {
        "clamp": [clamp_box(item, 80, 60) for item in ((-3.1, -1, 5, 6), (79, 0, 4, 4), box)],
        "scale": small_box_to_original(box, 0.5, 80, 60),
        "match": choose_matching_box(box, [(35, 35, 2, 2), (9, 7, 20, 24)]),
        "windows": [
            normalize_frame_windows(None, 7),
            normalize_frame_windows([], 7),
            normalize_frame_windows([None, (-4, 0.5), (1.5, 4), (1, 1),
                                     {"start": 7, "end": 5}, (22, 23)], 7),
        ],
        "ranges": [build_ranges(count, 12, 1, 0.25) for count in (5, 12, 24, 27)],
        "blur": (blurred, digest(frame.tobytes())),
        "identity": [
            prepare_identity_descriptors(None), prepare_identity_descriptors([[], [0, 0]]),
            digest(descriptor.tobytes()), face_matches_identity(descriptor, [], 0.4),
            face_matches_identity(descriptor, [descriptor], 0.99),
        ],
        "hold": sequence,
    }


def encoder_cases():
    from video_blur import encoding
    from video_blur.errors import ProcessingCancelled

    commands = []
    for encoder, preset in (("libx264", "veryfast"), ("h264_amf", "fast"), ("h264_mf", "veryfast")):
        for audio in (False, True):
            with patch.object(encoding.subprocess, "Popen") as popen:
                encoding.open_video_encoder("in.mp4", "out.mp4", 320, 180, 12, encoder, preset, 18, audio)
                commands.append((popen.call_args.args, popen.call_args.kwargs))

    errors = []
    with patch.object(encoding.subprocess, "Popen") as popen:
        process = popen.return_value
        process.poll.return_value = 1
        process.returncode = 1
        process.communicate.return_value = (None, "erro de teste\n")
        try:
            encoding.run_ffmpeg(["ffmpeg"])
        except RuntimeError as error:
            errors.append(str(error))
        else:
            raise AssertionError("Expected FFmpeg error")

        process.poll.return_value = None
        try:
            encoding.run_ffmpeg(["ffmpeg"], lambda: True)
        except ProcessingCancelled as error:
            errors.extend((str(error), process.terminate.call_count, process.wait.call_args.kwargs))
        else:
            raise AssertionError("Expected FFmpeg cancellation")
    return {"commands": commands, "errors": errors}


def samples(source):
    from video_blur.selection import scan_video_faces

    candidates, _, complete = scan_video_faces(str(source), 6, 640, 0.55, 0.4, 100, lambda *_: None, True)
    assert candidates and complete, "A fixture precisa exercitar detecção e identidade reais"
    return candidates


class RecordingPipe:
    pid = 12
    returncode = 0

    def __init__(self, events):
        self.stdin = self
        self.events = events

    def write(self, value):
        self.events.append(("frame", digest(value)))

    def close(self):
        self.events.append("close")

    def wait(self):
        self.events.append("wait")


def video_cases(source, selected):
    from video_blur.errors import ProcessingCancelled
    from video_blur import video

    results = {}
    cases = {
        "automatic": dict(detect_every=3),
        "without-tracking": dict(detect_every=3, auto_tracking=False),
        "empty-window": dict(active_frame_windows=[]),
        "selected": dict(
            identity_descriptors=selected[0].descriptors, active_frame_windows=[(0, 5), (8, 13)],
            manual_targets=[{"box": (370, 115, 130, 150), "frame": 7, "end_frame": 11}],
            detect_every=3,
        ),
        "empty-identities": dict(identity_descriptors=[]),
        "trim": dict(start_frame=2, end_frame=7, write_start_frame=4),
    }
    for name, options in cases.items():
        events = []
        with patch.object(video, "open_video_encoder", return_value=RecordingPipe(events)):
            result = video.process_video(
                str(source), "unused.mp4", use_tqdm=False,
                progress_callback=lambda done, total: events.append((done, total)),
                ffmpeg_pid_callback=lambda pid: events.append(("pid", pid)),
                **options,
            )
        results[name] = (result, events)

    events = []
    checks = iter([False, True])
    with patch.object(video, "open_video_encoder", return_value=RecordingPipe(events)):
        try:
            video.process_video(source, "unused.mp4", use_tqdm=False, auto_detect=False,
                                cancel_callback=lambda: next(checks))
        except ProcessingCancelled as error:
            events.append(str(error))
        else:
            raise AssertionError("Expected cancellation")
    results["cancel"] = events
    return results


def camera_case(benchmark=False):
    from video_blur import camera

    class Capture:
        def __init__(self):
            self.n = -1

        def read(self):
            self.n += 1
            return True, scene(self.n)

        def release(self):
            events.append("capture released")

    events = []

    class Writer:
        def write(self, frame):
            if not benchmark:
                events.append(digest(frame.tobytes()))

        def release(self):
            events.append("writer released")

    keys = iter([ord("s"), -1, -1, ord("c"), -1, ord("q")])
    args = SimpleNamespace(camera=0, width=640, height=360, fps=12, output="unused.mp4",
                           detect_max_side=480, detect_every=2, hold=2, person_hold=2,
                           auto_tracker="mosse", person_tracker="kcf", show_fps=False)
    with (
        patch.object(camera, "open_capture", return_value=Capture()),
        patch.object(camera, "open_writer", return_value=Writer()),
        patch.object(camera.cv2, "selectROI", return_value=(99, 110, 120, 142)),
        patch.object(camera.cv2, "imshow", lambda *_: None),
        patch.object(camera.cv2, "waitKey", lambda *_: next(keys)),
        patch.object(camera.cv2, "destroyAllWindows", lambda: events.append("closed")),
    ):
        camera.run_realtime(args)
    return events


def gui_case(source, selected):
    import tkinter as tk
    from video_blur.gui import app

    root = tk.Tk()
    root.withdraw()
    try:
        gui = app.BlurGui(root)
        gui.load_video(str(source))
        gui.candidates = selected
        gui.sample_frame_numbers = [0, 3, 6, 9, 12, 15]
        gui.scan_completed = True
        gui.render_candidates()
        gui.set_timeline_seconds(0.75)
        gui.set_segment_start()
        gui.set_timeline_seconds(1.0)
        gui.set_segment_end()
        defaults = {name: var.get() for name, var in vars(gui).items()
                    if isinstance(var, tk.Variable) and not name.endswith("path_var")}
        defaults.pop("input_var", None)
        defaults.pop("output_var", None)
        with (
            patch.object(gui, "check_paths", return_value=("input.mp4", "output.mp4")),
            patch.object(app.threading, "Thread") as thread,
        ):
            gui.start_processing()
            thread.assert_called_once()
            args = thread.call_args.kwargs["args"]
            options = (*args[:3], [digest(d.tobytes()) for d in args[3]], *args[4:])
        gui.cancel_processing()
        return {
            "vars": defaults, "title": root.title(), "options": options,
            "timeline": (gui.current_timeline_frame(), gui.timeline_label_var.get()),
            "status": gui.status_var.get(), "cancel": gui.cancel_event.is_set(),
        }
    finally:
        root.destroy()


def audit_cases(source):
    from video_blur.audit import scan
    from video_blur.audit.report import write_csv, write_html
    from video_blur.cli import audit
    from video_blur.video import process_video

    output = source.with_name("blurred.mp4")
    process_video(source, output, detect_every=3, use_tqdm=False, active_frame_windows=[(0, 5)])

    result = {}
    for mode, argv in (
        ("pair", [str(source), str(output)]),
        ("processed", [str(source), "--processed-only"]),
    ):
        with patch.object(sys, "argv", ["audit_blur.py", *argv, "--every", "2", "--max-findings", "12"]):
            options = audit.parse_args()
        directory = source.parent / f"audit-{mode}"
        directory.mkdir()
        if mode == "pair":
            findings = scan.audit_pair(source, output, directory, options)
        else:
            findings = scan.audit_processed_only(source, directory, options)
        write_csv(directory, findings)
        write_html(directory, findings, mode)
        result[mode] = {
            "records": [{key: value.relative_to(directory).as_posix() if isinstance(value, Path) else value
                         for key, value in row.items()} for row in findings],
            "files": report_files(directory),
        }
    assert all(case["records"] for case in result.values()), "A fixture precisa gerar achados nos dois modos"
    return result


def snapshot(directory):
    cv2.setNumThreads(1)
    source = directory / "fixture.mp4"
    make_clip(source, 640, 360, 18, 2)
    selected = samples(source)
    return {
        "contracts": contracts(), "primitives": primitives(), "video": video_cases(source, selected),
        "encoder": encoder_cases(),
        "audit": audit_cases(source),
        "camera": camera_case(), "gui": gui_case(source, selected),
        "selection": [
            (c.frame, c.box, c.occurrence_frames, [digest(d.tobytes()) for d in c.descriptors])
            for c in selected
        ],
    }


def compare(directory, reference):
    from benchmark import ROOT, export_reference

    source = directory / "source"
    export_reference(reference, source)
    previous = None
    for name, checkout in (("reference", source), ("candidate", ROOT)):
        output = directory / name
        subprocess.run(
            [sys.executable, "-X", "utf8", __file__, str(output)], cwd=checkout, check=True
        )
        observations = json.loads((output / "observations.json").read_text(encoding="utf-8"))
        if previous is not None:
            different = [key for key in previous.keys() | observations.keys()
                         if previous.get(key) != observations.get(key)]
            if different:
                raise SystemExit(f"Comportamento divergente nas secoes: {', '.join(sorted(different))}")
        previous = observations
    print(f"Observacoes identicas da V2 e da candidata em {len(previous)} secoes.")


if __name__ == "__main__":
    if sys.argv[1] == "--compare":
        from benchmark import V2

        compare(Path(sys.argv[2]).resolve(), V2)
    else:
        directory = Path(sys.argv[1]).resolve()
        directory.mkdir(parents=True, exist_ok=True)
        with contextlib.redirect_stdout(io.StringIO()):
            data = snapshot(directory)
        (directory / "observations.json").write_text(
            json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8"
        )
