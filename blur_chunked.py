import argparse
import multiprocessing
import os
import queue as queue_module
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

import cv2
from tqdm import tqdm

from blur import (
    CONFIDENCE,
    DETECT_EVERY,
    DETECTION_MAX_SIDE,
    FACE_MATCH_THRESHOLD,
    HOLD_LAST_BOX_FRAMES,
    MANUAL_HOLD_FRAMES,
    ProcessingCancelled,
    parse_box,
    process_video,
)


DEFAULT_CHUNK_SECONDS = 300.0
DEFAULT_OVERLAP_SECONDS = 2.0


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


def default_output_path(input_path):
    return input_path.with_name(f"{input_path.stem}_blurred.mp4")


def read_video_info(input_path):
    video = cv2.VideoCapture(str(input_path))

    if not video.isOpened():
        raise RuntimeError(f"Nao foi possivel abrir: {input_path}")

    fps = video.get(cv2.CAP_PROP_FPS)
    total_frames = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))

    video.release()

    if fps <= 0 or total_frames <= 0:
        raise RuntimeError("Nao foi possivel ler FPS/frames do video.")

    return {
        "fps": fps,
        "total_frames": total_frames,
        "width": width,
        "height": height,
    }


def build_ranges(total_frames, fps, chunk_seconds, overlap_seconds):
    chunk_frames = max(1, int(round(chunk_seconds * fps)))
    overlap_frames = max(0, int(round(overlap_seconds * fps)))
    ranges = []
    start = 0
    index = 0

    while start < total_frames:
        end = min(total_frames - 1, start + chunk_frames - 1)
        read_start = max(0, start - overlap_frames)

        ranges.append(
            {
                "index": index,
                "start": start,
                "end": end,
                "read_start": read_start,
            }
        )

        start = end + 1
        index += 1

    return ranges


def build_manual_targets(args):
    targets = []

    if args.person_box is None:
        return targets

    for box in args.person_box:
        targets.append(
            {
                "box": box,
                "frame": args.person_frame,
                "end_frame": args.person_end_frame,
                "tracker_type": args.person_tracker,
                "hold_frames": args.person_hold,
            }
        )

    return targets


def concat_escape(path):
    return str(path.resolve()).replace("\\", "/").replace("'", "'\\''")


def run_ffmpeg(command, cancel_callback=None):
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


def terminate_pid_tree(pid):
    try:
        pid = int(pid)
    except (TypeError, ValueError):
        return

    if pid <= 0:
        return

    if os.name == "nt":
        subprocess.run(
            [
                "taskkill",
                "/PID",
                str(pid),
                "/T",
                "/F"
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False
        )

    else:
        try:
            os.kill(pid, 15)
        except OSError:
            pass


def terminate_executor_processes(executor):
    if executor is None:
        return

    processes = getattr(executor, "_processes", None)

    if not processes:
        return

    for process in processes.values():
        if process is not None and process.is_alive():
            process.terminate()

    for process in processes.values():
        if process is None:
            continue

        process.join(timeout=3)

        if process.is_alive() and hasattr(process, "kill"):
            process.kill()
            process.join(timeout=2)


def process_chunk(job):
    if job["opencv_threads"] > 0:
        cv2.setNumThreads(job["opencv_threads"])

    progress_queue = job.get("progress_queue")
    pid_queue = job.get("pid_queue")
    cancel_event = job.get("cancel_event")
    progress_interval = job.get("progress_interval", 0.5)
    last_progress_update = [0.0]

    def report_progress(done, total):
        if progress_queue is None:
            return

        now = time.perf_counter()

        if done == total or now - last_progress_update[0] >= progress_interval:
            last_progress_update[0] = now
            progress_queue.put(
                (
                    job["index"],
                    int(done),
                    int(total),
                )
            )

    def cancel_requested():
        return (
            cancel_event is not None
            and cancel_event.is_set()
        )

    def report_ffmpeg_pid(pid):
        if pid_queue is not None:
            pid_queue.put(int(pid))

    process_video(
        job["input_file"],
        job["output_file"],
        manual_targets=job["manual_targets"],
        manual_tracker_type=job["person_tracker"],
        manual_hold_frames=job["person_hold"],
        detect_every=job["detect_every"],
        auto_hold_frames=job["hold"],
        use_tqdm=False,
        progress_callback=report_progress if progress_queue is not None else None,
        cancel_callback=cancel_requested,
        auto_detect=job["auto_detect"],
        auto_tracking=job["auto_tracking"],
        identity_descriptors=job["identity_descriptors"],
        identity_threshold=job["identity_threshold"],
        active_frame_windows=job["active_frame_windows"],
        confidence=job["confidence"],
        detection_max_side=job["detection_max_side"],
        encoder=job["encoder"],
        encoder_preset=job["preset"],
        crf=job["crf"],
        start_frame=job["read_start"],
        end_frame=job["end"],
        write_start_frame=job["start"],
        include_audio=False,
        ffmpeg_pid_callback=report_ffmpeg_pid,
    )

    return job["index"], job["output_file"]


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


def process_chunks(
    args,
    input_path,
    output_path,
    manual_targets=None,
    identity_descriptors=None,
    identity_threshold=None,
    active_frame_windows=None,
    progress_callback=None,
    status_callback=None,
    cancel_callback=None
):
    info = read_video_info(input_path)
    ranges = build_ranges(
        info["total_frames"],
        info["fps"],
        args.chunk_seconds,
        args.overlap_seconds,
    )

    worker_count = min(args.workers, len(ranges))

    if args.opencv_threads > 0:
        opencv_threads = args.opencv_threads
    else:
        opencv_threads = max(1, (os.cpu_count() or 1) // worker_count)

    temp_root = output_path.parent
    temp_root.mkdir(parents=True, exist_ok=True)
    temp_dir = Path(
        tempfile.mkdtemp(
            prefix=f"{output_path.stem}_chunks_",
            dir=str(temp_root),
        )
    )

    if manual_targets is None:
        manual_targets = build_manual_targets(args)

    if identity_descriptors is None:
        identity_descriptors = getattr(args, "identity_descriptors", None)

    if identity_threshold is None:
        identity_threshold = getattr(
            args,
            "identity_threshold",
            FACE_MATCH_THRESHOLD
        )

    if active_frame_windows is None:
        active_frame_windows = getattr(args, "active_frame_windows", None)

    jobs = []

    for chunk_range in ranges:
        chunk_output = temp_dir / f"chunk_{chunk_range['index']:05d}.mp4"

        jobs.append(
            {
                **chunk_range,
                "input_file": str(input_path),
                "output_file": str(chunk_output),
                "manual_targets": manual_targets,
                "detect_every": args.detect_every,
                "hold": args.hold,
                "auto_detect": not args.no_auto_detect,
                "auto_tracking": not args.no_auto_tracking,
                "identity_descriptors": identity_descriptors,
                "identity_threshold": identity_threshold,
                "active_frame_windows": active_frame_windows,
                "confidence": args.confidence,
                "detection_max_side": args.detection_max_side,
                "encoder": args.encoder,
                "preset": args.preset,
                "crf": args.crf,
                "person_tracker": args.person_tracker,
                "person_hold": args.person_hold,
                "opencv_threads": opencv_threads,
                "output_frames": chunk_range["end"] - chunk_range["start"] + 1,
            }
        )

    final_units = 2
    total_units = sum(job["output_frames"] for job in jobs) + final_units
    final_done_units = 0
    chunk_done_frames = [0] * len(jobs)
    reported_units = [0]

    status_text = f"Processando chunks: {len(jobs)} | workers: {worker_count}"

    if active_frame_windows is not None:
        status_text += f" | janelas ativas: {len(active_frame_windows)}"

    if status_callback is not None:
        status_callback(status_text)
    else:
        print(status_text)

    manager = None
    progress_queue = None
    pid_queue = None
    cancel_event = None
    executor = None
    pending = set()
    ffmpeg_pids = set()
    progress = None
    cancelled = False

    if progress_callback is None:
        progress = tqdm(
            total=total_units,
            bar_format="{percentage:3.0f}%",
            mininterval=1.0,
            leave=False,
        )

    def report_total_progress():
        done_units = min(
            total_units,
            sum(chunk_done_frames) + final_done_units
        )
        delta = done_units - reported_units[0]

        if delta <= 0:
            return

        reported_units[0] = done_units

        if progress is not None:
            progress.update(delta)

        if progress_callback is not None:
            progress_callback(done_units, total_units)

    def request_cancel():
        if (
            cancel_callback is not None
            and cancel_callback()
        ):
            if cancel_event is not None:
                cancel_event.set()

            return True

        return (
            cancel_event is not None
            and cancel_event.is_set()
        )

    def raise_if_cancelled():
        if request_cancel():
            raise ProcessingCancelled("Processamento interrompido.")

    def drain_progress_queue():
        if progress_queue is None:
            return

        while True:
            try:
                index, done, total = progress_queue.get_nowait()
            except queue_module.Empty:
                break

            max_frames = jobs[index]["output_frames"]
            done = max(0, min(int(done), int(total), max_frames))

            if done > chunk_done_frames[index]:
                chunk_done_frames[index] = done
                report_total_progress()

    def drain_pid_queue():
        if pid_queue is None:
            return

        while True:
            try:
                pid = pid_queue.get_nowait()
            except queue_module.Empty:
                break

            try:
                ffmpeg_pids.add(int(pid))
            except (TypeError, ValueError):
                pass

    def cancel_running_work():
        nonlocal cancelled

        cancelled = True

        if cancel_event is not None:
            cancel_event.set()

        if status_callback is not None:
            status_callback("Interrompendo chunks...")

        for future in list(pending):
            future.cancel()

        drain_pid_queue()

        for pid in list(ffmpeg_pids):
            terminate_pid_tree(pid)

        terminate_executor_processes(executor)

        raise ProcessingCancelled("Processamento interrompido.")

    try:
        chunk_paths = [None] * len(jobs)
        manager = multiprocessing.Manager()
        progress_queue = manager.Queue()
        pid_queue = manager.Queue()
        cancel_event = manager.Event()

        for job in jobs:
            job["progress_queue"] = progress_queue
            job["pid_queue"] = pid_queue
            job["cancel_event"] = cancel_event
            job["progress_interval"] = 0.5

        executor = ProcessPoolExecutor(max_workers=worker_count)
        pending = {
            executor.submit(process_chunk, job)
            for job in jobs
        }

        while len(pending) > 0:
            if request_cancel():
                cancel_running_work()

            done_futures, pending = wait(
                pending,
                timeout=0.2,
                return_when=FIRST_COMPLETED
            )

            drain_pid_queue()
            drain_progress_queue()

            if request_cancel():
                cancel_running_work()

            for future in done_futures:
                index, chunk_output = future.result()
                chunk_paths[index] = Path(chunk_output)
                chunk_done_frames[index] = jobs[index]["output_frames"]
                report_total_progress()

        drain_pid_queue()
        drain_progress_queue()
        raise_if_cancelled()

        executor.shutdown(wait=True, cancel_futures=True)
        executor = None

        concat_path = temp_dir / "video_concat.mp4"
        list_path = temp_dir / "chunks.txt"

        if status_callback is not None:
            status_callback("Juntando chunks...")

        raise_if_cancelled()
        concat_chunks(chunk_paths, concat_path, list_path, request_cancel)
        final_done_units += 1
        report_total_progress()

        if status_callback is not None:
            status_callback("Copiando audio original...")

        raise_if_cancelled()
        mux_original_audio(concat_path, input_path, output_path, request_cancel)
        final_done_units += 1
        report_total_progress()

    except ProcessingCancelled:
        cancelled = True

        if cancel_event is not None:
            cancel_event.set()

        for future in list(pending):
            future.cancel()

        drain_pid_queue()

        for pid in list(ffmpeg_pids):
            terminate_pid_tree(pid)

        terminate_executor_processes(executor)

        if status_callback is not None:
            status_callback("Interrompido. Limpando temporarios...")

        raise

    except Exception:
        if status_callback is not None:
            status_callback(f"Temporarios mantidos em: {temp_dir}")
        else:
            print(f"Temporarios mantidos em: {temp_dir}", file=sys.stderr)

        raise

    finally:
        if executor is not None:
            executor.shutdown(wait=not cancelled, cancel_futures=True)

        if progress is not None:
            progress.close()

        if manager is not None:
            manager.shutdown()

        if cancelled:
            shutil.rmtree(temp_dir, ignore_errors=True)

    if not args.keep_temp:
        shutil.rmtree(temp_dir, ignore_errors=True)

    if status_callback is not None:
        status_callback("Concluido.")
    else:
        print(f"Saida: {output_path}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Processa o blur em partes e junta o video no fim."
    )

    parser.add_argument(
        "input",
        help="Video de entrada"
    )

    parser.add_argument(
        "output",
        nargs="?",
        default=None,
        help="Video de saida"
    )

    parser.add_argument(
        "--chunk-seconds",
        type=positive_float,
        default=DEFAULT_CHUNK_SECONDS,
        help="Duracao de cada parte em segundos"
    )

    parser.add_argument(
        "--overlap-seconds",
        type=non_negative_float,
        default=DEFAULT_OVERLAP_SECONDS,
        help="Segundos lidos antes de cada parte para aquecer o tracker"
    )

    parser.add_argument(
        "--workers",
        type=positive_int,
        default=max(1, min(2, os.cpu_count() or 1)),
        help="Partes processadas em paralelo"
    )

    parser.add_argument(
        "--opencv-threads",
        type=int,
        default=0,
        help="Threads OpenCV por worker; 0 calcula automaticamente"
    )

    parser.add_argument(
        "--detect-every",
        type=positive_int,
        default=DETECT_EVERY,
        help="Intervalo de frames entre deteccoes"
    )

    parser.add_argument(
        "--detection-max-side",
        type=positive_int,
        default=DETECTION_MAX_SIDE,
        help="Maior lado usado pela deteccao/tracking"
    )

    parser.add_argument(
        "--hold",
        type=int,
        default=HOLD_LAST_BOX_FRAMES,
        help="Frames para manter blur automatico quando tracking falhar"
    )

    parser.add_argument(
        "--no-auto-detect",
        action="store_true",
        help="Usa apenas caixas manuais"
    )

    parser.add_argument(
        "--no-auto-tracking",
        action="store_true",
        help="Desliga tracking automatico; usa detector + hold auto"
    )

    parser.add_argument(
        "--confidence",
        type=float,
        default=CONFIDENCE,
        help="Confianca minima do detector; menor detecta mais"
    )

    parser.add_argument(
        "--identity-threshold",
        type=float,
        default=FACE_MATCH_THRESHOLD,
        help="Similaridade minima para blur seletivo por pessoa"
    )

    parser.add_argument(
        "--encoder",
        choices=("libx264", "h264_amf", "h264_mf"),
        default="libx264",
        help="Encoder de video"
    )

    parser.add_argument(
        "--preset",
        choices=(
            "ultrafast",
            "superfast",
            "veryfast",
            "faster",
            "fast",
            "medium",
            "slow",
        ),
        default="veryfast",
        help="Preset do x264; em hardware vira qualidade/speed aproximado"
    )

    parser.add_argument(
        "--crf",
        type=int,
        default=18,
        help="Qualidade; menor melhora qualidade e aumenta tamanho"
    )

    parser.add_argument(
        "--person-box",
        type=parse_box,
        action="append",
        default=None,
        help="Caixa manual no formato x,y,w,h"
    )

    parser.add_argument(
        "--person-frame",
        type=int,
        default=0,
        help="Frame inicial da caixa manual"
    )

    parser.add_argument(
        "--person-end-frame",
        type=int,
        default=None,
        help="Frame final opcional da caixa manual"
    )

    parser.add_argument(
        "--person-tracker",
        choices=("csrt", "kcf", "mosse"),
        default="csrt",
        help="Tracker usado na pessoa manual"
    )

    parser.add_argument(
        "--person-hold",
        type=int,
        default=MANUAL_HOLD_FRAMES,
        help="Frames para manter a mascara manual quando o tracker falhar"
    )

    parser.add_argument(
        "--keep-temp",
        action="store_true",
        help="Mantem os chunks temporarios"
    )

    return parser.parse_args()


def main():
    args = parse_args()

    input_path = Path(args.input).resolve()

    if args.output is None:
        output_path = default_output_path(input_path).resolve()
    else:
        output_path = Path(args.output).resolve()

    if output_path == input_path:
        raise RuntimeError("A saida nao pode ser o mesmo arquivo da entrada.")

    process_chunks(args, input_path, output_path)


if __name__ == "__main__":
    main()
