"""Benchmark and compare a git reference with the working tree."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time
from unittest.mock import patch
from zipfile import ZipFile

import cv2
import numpy as np
import tqdm

from fixtures import make_clip, FPS

ROOT = Path(__file__).resolve().parents[1]
V2 = "ccf2d5c5f4974c815766547f6d51b3dc78073852"

# Width, height, frames, maximum simultaneous synthetic faces.
CLIPS = {
    "720-short": (1280, 720, 12, 0),
    "720-long": (1280, 720, 96, 1),
    "1080-short": (1920, 1080, 12, 2),
    "1080-long": (1920, 1080, 96, 2),
    "audit": (640, 360, 24, 2),
}
SCENARIOS = {
    "sequencial-720-curto": ("video", "720-short"),
    "sequencial-720-longo": ("video", "720-long"),
    "sequencial-1080-curto": ("video", "1080-short"),
    "sequencial-1080-longo": ("video", "1080-long"),
    "seletivo-com-janelas": ("selective", "audit"),
    "chunks-1-worker": ("chunks1", "audit"),
    "chunks-2-workers": ("chunks2", "audit"),
    "auditoria-integral": ("audit", "audit"),
    "auditoria-amostrada": ("audit_sample", "audit"),
    "camera-simulada": ("camera", "audit"),
    "gui-inicializacao": ("gui", "audit"),
    "gui-analise": ("scan", "audit"),
}


def run(*args, **kwargs):
    return subprocess.check_output(args, **kwargs)


def file_sha(path):
    return sha256(path.read_bytes()).hexdigest()


def model_hashes(tree):
    return {p.name: file_sha(p) for p in sorted((tree / "video_blur/models").glob("*.onnx"))}


def source_fingerprint(tree):
    paths = sorted([*tree.glob("*.py"), *(tree / "video_blur").rglob("*.py"), tree / "pyproject.toml"])
    data = {p.relative_to(tree).as_posix(): file_sha(p) for p in paths}
    return sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def export_reference(reference, destination):
    destination.mkdir(parents=True, exist_ok=True)
    with ZipFile(BytesIO(run("git", "archive", "--format=zip", reference, cwd=ROOT))) as archive:
        archive.extractall(destination)


def cpu_name():
    if platform.system() == "Windows":
        import winreg

        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    return platform.processor()


def measure(kind, clip, out):
    # Multiprocessing workers inherit the checkout under test, including on Windows.
    sys.path.insert(0, str(Path.cwd()))
    cv2.setNumThreads(1)
    video_file = out / "output.mp4"

    if kind in ("video", "selective"):
        from video_blur.video import process_video

        options = {}
        if kind == "selective":
            from characterize import samples

            candidates = samples(clip)
            options = dict(
                identity_descriptors=candidates[0].descriptors,
                active_frame_windows=[(0, 8), (12, 22)],
                manual_targets=[{"box": (380, 120, 115, 140), "frame": 12, "end_frame": 18}],
            )

        def work():
            process_video(clip, video_file, use_tqdm=False, **options)

    elif kind in ("chunks1", "chunks2"):
        from video_blur.chunks import ChunkOptions, process_chunks

        options = ChunkOptions(
            chunk_seconds=3 if kind == "chunks1" else 0.75,
            overlap_seconds=0.25,
            workers=int(kind[-1]),
            opencv_threads=1,
        )

        def work():
            process_chunks(options, clip, video_file, progress_callback=lambda *_: None)

    elif kind in ("audit", "audit_sample"):
        from video_blur.cli.audit import main

        argv = ["audit_blur.py", str(clip)]
        if kind == "audit":
            argv.append(str(clip))
        else:
            argv += ["--processed-only", "--every", "3"]
        argv += ["--output-dir", str(out / "report")]

        def work():
            with patch.object(sys, "argv", argv):
                main()

    elif kind == "camera":
        from characterize import camera_case

        def work():
            camera_case(benchmark=True)

    elif kind == "gui":
        import tkinter as tk
        from video_blur.gui.app import BlurGui

        def work():
            root = tk.Tk()
            root.withdraw()
            try:
                BlurGui(root)
                root.update_idletasks()
            finally:
                root.destroy()

    else:
        from characterize import samples

        def work():
            samples(clip)

    cpu_start = time.process_time()
    start = time.perf_counter()
    work()
    seconds = time.perf_counter() - start
    return {"seconds": seconds, "cpu_seconds_python": time.process_time() - cpu_start}


def summarize(values):
    return {
        "median": statistics.median(values),
        "min": min(values),
        "max": max(values),
    }


def output_evidence(out):
    video = out / "output.mp4"
    if video.is_file():
        decoded = run(
            "ffmpeg", "-v", "error", "-i", str(video), "-map", "0:v", "-map", "0:a?",
            "-f", "framemd5", "-",
        )
        probe = run(
            "ffprobe", "-v", "error", "-show_entries",
            "format=duration:stream=codec_name,width,height,nb_frames,r_frame_rate,start_time,duration,sample_rate,channels",
            "-of", "json", str(video),
        )
        return {
            "decoded_frames_and_audio": sha256(decoded).hexdigest(),
            "metadata": json.loads(probe),
            "container_sha256": file_sha(video),
            "size_bytes": video.stat().st_size,
        }
    report = out / "report"
    if report.is_dir():
        from characterize import report_files

        return report_files(report)
    return None


def equivalent_outputs(reference, candidate):
    if reference is not None and "container_sha256" in reference:
        keys = ("decoded_frames_and_audio", "metadata")
        return candidate is not None and all(reference[key] == candidate.get(key) for key in keys)
    return reference == candidate


def sample_process_tree(command, cwd):
    """Sample only the unmeasured warm-up to keep polling out of time trials."""
    import psutil

    totals = {}
    peak = 0
    start = time.perf_counter()
    with subprocess.Popen(command, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as proc:
        root = psutil.Process(proc.pid)
        while proc.poll() is None:
            if time.perf_counter() - start > 120:
                proc.kill()
                raise subprocess.TimeoutExpired(command, 120)
            try:
                children = root.children(recursive=True)
            except psutil.NoSuchProcess:
                break
            resident = 0
            for item in (root, *children):
                try:
                    resident += item.memory_info().rss
                    cpu = item.cpu_times()
                    totals[(item.pid, item.create_time())] = cpu.user + cpu.system
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    continue
            peak = max(peak, resident)
            time.sleep(0.025)
        stdout, _ = proc.communicate()
        if proc.returncode:
            raise subprocess.CalledProcessError(proc.returncode, command, output=stdout)
    return stdout, {"peak_sampled_rss_bytes": peak,
                    "sampled_cpu_percent_of_one_core": 100 * sum(totals.values()) / (time.perf_counter() - start)}


def compare(reference, candidate, artifact, scenarios, repeats, reference_only, resources):
    artifact.mkdir(parents=True, exist_ok=True)
    baseline = artifact / "source"
    export_reference(reference, baseline)

    revisions = {"v2": baseline}
    if not reference_only:
        revisions["candidate"] = candidate
    hashes = {name: model_hashes(tree) for name, tree in revisions.items()}
    if len(hashes["v2"]) != 2 or any(value != hashes["v2"] for value in hashes.values()):
        raise RuntimeError("Modelos diferentes entre a referencia e a candidata.")

    report = {
        "reference": run("git", "rev-parse", reference, cwd=ROOT, text=True).strip(),
        "candidate_head": run("git", "rev-parse", "HEAD", cwd=candidate, text=True).strip(),
        "candidate_status": run("git", "status", "--short", cwd=candidate, text=True).splitlines(),
        "environment": {
            "python": platform.python_version(), "platform": platform.platform(),
            "cpu": cpu_name(), "logical_cpus": os.cpu_count(), "opencv": cv2.__version__,
            "numpy": np.__version__, "tqdm": tqdm.__version__,
            "ffmpeg": run("ffmpeg", "-version", text=True).splitlines()[0],
            "encoder": "libx264", "opencv_threads": 1,
            "command": sys.argv,
        },
        "models": hashes,
        "source_fingerprints": {name: source_fingerprint(tree) for name, tree in revisions.items()},
        "measurements": {},
    }
    filename = artifact / ("baseline.json" if reference_only else "comparison.json")
    output_differences = []
    for label in scenarios:
        kind, name = SCENARIOS[label]
        width, height, frames, faces = CLIPS[name]
        clip = artifact / f"{name}.mp4"
        if not clip.exists():
            make_clip(clip, width, height, frames, faces)

        result = {"clip": CLIPS[name], "fps": FPS, "runs": {name: [] for name in revisions}}
        report["measurements"][label] = result
        for iteration in range(repeats + 1):
            order = list(revisions.items())
            if iteration % 2:
                order.reverse()
            for version, tree in order:
                out = artifact / label / version / str(iteration)
                out.mkdir(parents=True)
                command = [sys.executable, "-X", "utf8", str(Path(__file__).resolve()),
                           "--measure", kind, str(clip), str(out)]
                if iteration == 0 and resources:
                    data, usage = sample_process_tree(command, tree)
                    result.setdefault("warmup_resource_samples", {})[version] = usage
                else:
                    try:
                        data = run(*command, cwd=tree, stderr=subprocess.PIPE, timeout=120)
                    except subprocess.CalledProcessError as error:
                        print(error.stderr.decode(errors="replace"), file=sys.stderr)
                        raise
                measurement = json.loads(data.decode().splitlines()[-1])
                if kind in ("video", "selective", "chunks1", "chunks2"):
                    measurement["frames_per_second"] = frames / measurement["seconds"]
                elif kind == "camera":
                    measurement["frames_per_second"] = 6 / measurement["seconds"]
                if iteration == 0:
                    result.setdefault("outputs", {})[version] = output_evidence(out)
                else:
                    result["runs"][version].append(measurement)
        result["summary"] = {
            version: summarize([item["seconds"] for item in runs])
            for version, runs in result["runs"].items()
        }
        if not reference_only:
            outputs = result["outputs"]
            result["equivalent_outputs"] = equivalent_outputs(outputs["v2"], outputs["candidate"])
            if not result["equivalent_outputs"]:
                output_differences.append(label)
        filename.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(label, result["summary"], flush=True)
    print(filename, flush=True)
    if output_differences:
        raise SystemExit(f"Saidas divergentes: {', '.join(output_differences)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", default=V2)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--scenarios", nargs="+", choices=SCENARIOS, default=list(SCENARIOS))
    parser.add_argument("--reference-only", action="store_true")
    parser.add_argument("--resources", action="store_true", help="Amostra CPU e RSS no aquecimento (requer psutil)")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats precisa ser positivo")
    if args.resources:
        try:
            import psutil
        except ImportError:
            parser.error("--resources precisa de psutil no ambiente de desenvolvimento")
    compare(args.reference, Path.cwd(), args.artifact.resolve(), args.scenarios, args.repeats,
            args.reference_only, args.resources)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--measure"]:
        kind, clip, out = sys.argv[2:]
        print(json.dumps(measure(kind, Path(clip), Path(out))))
    else:
        main()
