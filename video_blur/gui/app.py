"""Fluxo da interface gráfica e coordenação do trabalho em segundo plano."""

import queue
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import cv2

from ..chunks import ChunkOptions, DEFAULT_CHUNK_SECONDS, DEFAULT_OVERLAP_SECONDS
from ..chunks import process_chunks as process_video_chunks
from ..detection import clamp_confidence
from ..errors import ProcessingCancelled
from ..geometry import clamp_box
from ..identity import clamp_similarity
from ..media import get_video_info, read_frame
from ..selection import FaceCandidate, crop_thumbnail, scan_video_faces
from ..settings import (
    CONFIDENCE,
    DETECTION_MAX_SIDE,
    FACE_GROUP_THRESHOLD,
    FACE_MATCH_THRESHOLD,
    HOLD_LAST_BOX_FRAMES,
    MANUAL_HOLD_FRAMES,
)
from ..timeline import (
    build_identity_active_windows,
    build_manual_active_windows,
    clamp_seconds,
    format_seconds,
    normalize_frame_windows,
    seconds_to_frame,
)
from ..tracking import select_person_box
from ..video import process_video
from .layout import build_ui
from .widgets import PREVIEW_MAX_HEIGHT, PREVIEW_MAX_WIDTH, format_candidate_time, photo_from_bgr

DEFAULT_SAMPLE_COUNT = 80
MAX_CANDIDATES = 2000


def _selective_windows(selected_people, sample_frames, scan_completed, manual_windows, total_frames):
    """Combina as janelas conhecidas da seleção em uma análise completa."""
    identity_windows = None
    if len(selected_people) > 0 and scan_completed:
        identity_windows = build_identity_active_windows(selected_people, sample_frames, total_frames)

    if len(selected_people) == 0:
        return normalize_frame_windows(manual_windows, total_frames)
    if identity_windows is not None:
        return normalize_frame_windows([*identity_windows, *manual_windows], total_frames)
    return None


class BlurGui:
    def __init__(self, root):
        self.root = root
        self.root.title("Blur de rostos")
        self.root.geometry("1060x840")

        self.messages = queue.Queue()
        self.candidates = []
        self.candidate_vars = []
        self.candidate_images = []
        self.sample_frame_numbers = []
        self.scan_completed = True
        self.preview_image = None
        self.preview_image_id = None
        self.preview_frame = None
        self.preview_box_id = None
        self.preview_box_original = None
        self.preview_drag_start = None
        self.preview_scale_x = 1.0
        self.preview_scale_y = 1.0
        self.preview_after_id = None
        self.loaded_input_file = None
        self.video_fps = 0
        self.video_total_frames = 0
        self.video_duration = 0
        self.busy = False
        self.processing = False
        self.cancel_event = threading.Event()
        self.syncing_seek_fields = False

        self.input_var = tk.StringVar()
        self.output_var = tk.StringVar()
        self.status_var = tk.StringVar(value="Escolha um video.")
        self.progress_var = tk.DoubleVar(value=0)
        self.timeline_var = tk.DoubleVar(value=0)
        self.timeline_label_var = tk.StringVar(value="00:00.00 / 00:00.00")
        self.seek_minute_var = tk.StringVar(value="0")
        self.seek_second_var = tk.StringVar(value="0.00")
        self.start_second_var = tk.DoubleVar(value=0)
        self.end_second_var = tk.DoubleVar(value=0)
        self.auto_detect_var = tk.BooleanVar(value=True)
        self.auto_tracking_var = tk.BooleanVar(value=True)
        self.selective_blur_var = tk.BooleanVar(value=True)

        self.sample_count_var = tk.IntVar(value=DEFAULT_SAMPLE_COUNT)
        self.detect_side_var = tk.IntVar(value=DETECTION_MAX_SIDE)
        self.confidence_var = tk.DoubleVar(value=CONFIDENCE)
        self.identity_threshold_var = tk.DoubleVar(value=FACE_GROUP_THRESHOLD)
        self.detect_every_var = tk.IntVar(value=10)
        self.auto_hold_var = tk.IntVar(value=HOLD_LAST_BOX_FRAMES)
        self.person_hold_var = tk.IntVar(value=90)
        self.manual_frame_var = tk.IntVar(value=0)
        self.person_tracker_var = tk.StringVar(value="csrt")
        self.encoder_var = tk.StringVar(value="libx264")
        self.preset_var = tk.StringVar(value="veryfast")
        self.crf_var = tk.IntVar(value=18)
        self.chunked_var = tk.BooleanVar(value=False)
        self.chunk_seconds_var = tk.DoubleVar(value=DEFAULT_CHUNK_SECONDS)
        self.overlap_seconds_var = tk.DoubleVar(value=DEFAULT_OVERLAP_SECONDS)
        self.workers_var = tk.IntVar(value=2)
        self.opencv_threads_var = tk.IntVar(value=0)

        build_ui(self)
        self.root.after(100, self.poll_messages)

    def update_scrollregion(self, _event=None):
        self.canvas.configure(scrollregion=self.canvas.bbox("all"))

    def update_canvas_width(self, event):
        self.canvas.itemconfigure(
            self.candidate_window,
            width=event.width
        )

    def render_segment_timeline(self):
        if not hasattr(self, "segment_canvas"):
            return

        width = max(1, self.segment_canvas.winfo_width())
        height = max(1, self.segment_canvas.winfo_height())

        self.segment_canvas.delete("all")
        self.segment_canvas.create_rectangle(
            0,
            0,
            width,
            height,
            fill="#222222",
            outline=""
        )

        if self.video_duration <= 0:
            return

        for candidate in self.candidates:
            if candidate.end_seconds is None:
                continue

            start = clamp_seconds(candidate.seconds, self.video_duration)
            end = clamp_seconds(candidate.end_seconds, self.video_duration)
            x1 = int(width * start / self.video_duration)
            x2 = int(width * end / self.video_duration)
            fill = "#00a6d6" if candidate.selected else "#6f7782"

            self.segment_canvas.create_rectangle(
                x1,
                4,
                max(x1 + 2, x2),
                height - 4,
                fill=fill,
                outline=""
            )

        current_x = int(
            width * self.current_timeline_seconds() / self.video_duration
        )
        self.segment_canvas.create_line(
            current_x,
            0,
            current_x,
            height,
            fill="#ffffff",
            width=2
        )

    def seek_segment_timeline(self, event):
        if self.video_duration <= 0:
            return

        width = max(1, self.segment_canvas.winfo_width())
        seconds = clamp_seconds(
            event.x / width * self.video_duration,
            self.video_duration
        )

        self.set_timeline_seconds(seconds)

    def choose_input(self):
        filename = filedialog.askopenfilename(
            title="Escolher video",
            filetypes=(
                ("Videos", "*.mp4 *.mov *.mkv *.avi *.webm"),
                ("Todos", "*.*"),
            )
        )

        if not filename:
            return

        self.input_var.set(filename)

        if not self.output_var.get():
            path = Path(filename)
            self.output_var.set(
                str(path.with_name(f"{path.stem}_blurred.mp4"))
            )

        self.load_video(filename)

    def choose_output(self):
        filename = filedialog.asksaveasfilename(
            title="Salvar video",
            defaultextension=".mp4",
            filetypes=(
                ("MP4", "*.mp4"),
                ("Todos", "*.*"),
            )
        )

        if filename:
            self.output_var.set(filename)

    def load_video(self, filename):
        try:
            info = get_video_info(filename)
        except Exception as exc:
            messagebox.showerror("Video", str(exc))
            return

        self.video_fps = info["fps"]
        self.video_total_frames = info["total_frames"]
        self.video_duration = info["duration"]
        self.loaded_input_file = filename

        self.timeline_scale.configure(
            to=max(self.video_duration, 0.001)
        )
        self.timeline_var.set(0)
        self.start_second_var.set(0)
        self.end_second_var.set(round(self.video_duration, 2))
        self.update_timeline_label()
        self.update_preview()
        self.render_segment_timeline()

        self.status_var.set(
            f"Video carregado: {info['width']}x{info['height']} | "
            f"{self.video_duration:.1f}s"
        )

    def get_float(self, variable, fallback, minimum):
        try:
            value = float(variable.get())
        except (TypeError, ValueError, tk.TclError):
            return fallback

        return max(minimum, value)

    def parse_time_value(self, value, fallback=0.0):
        try:
            return float(str(value).strip().replace(",", "."))
        except (TypeError, ValueError):
            return fallback

    def sync_seek_time_fields(self, seconds):
        if self.syncing_seek_fields:
            return

        seconds = clamp_seconds(seconds, self.video_duration)
        minutes = int(seconds // 60)
        remainder = seconds - minutes * 60
        self.syncing_seek_fields = True

        try:
            self.seek_minute_var.set(str(minutes))
            self.seek_second_var.set(f"{remainder:.2f}")

        finally:
            self.syncing_seek_fields = False

    def seek_exact_time(self, _event=None):
        if self.syncing_seek_fields:
            return "break"

        if self.busy or self.video_duration <= 0:
            return "break"

        minutes = max(
            0,
            int(self.parse_time_value(self.seek_minute_var.get(), 0))
        )
        seconds = max(
            0.0,
            self.parse_time_value(self.seek_second_var.get(), 0.0)
        )
        self.set_timeline_seconds(
            minutes * 60 + seconds
        )

        return "break"

    def set_timeline_seconds(self, seconds):
        seconds = clamp_seconds(seconds, self.video_duration)
        self.timeline_var.set(seconds)
        self.update_timeline_label()
        self.render_segment_timeline()

        if self.preview_after_id is not None:
            self.root.after_cancel(self.preview_after_id)
            self.preview_after_id = None

        self.update_preview()

    def current_timeline_seconds(self):
        return clamp_seconds(
            float(self.timeline_var.get()),
            self.video_duration
        )

    def current_timeline_frame(self):
        return seconds_to_frame(
            self.current_timeline_seconds(),
            self.video_fps,
            self.video_total_frames
        )

    def update_timeline_label(self):
        current = self.current_timeline_seconds()
        total = max(0.0, self.video_duration)
        frame_number = self.current_timeline_frame()
        self.timeline_label_var.set(
            f"{format_seconds(current)} / {format_seconds(total)} "
            f"| frame {frame_number}"
        )
        self.sync_seek_time_fields(current)

    def on_timeline_move(self, _value=None):
        self.update_timeline_label()
        self.render_segment_timeline()

        if self.preview_after_id is not None:
            self.root.after_cancel(self.preview_after_id)

        self.preview_after_id = self.root.after(
            120,
            self.update_preview
        )

    def update_preview(self):
        self.preview_after_id = None
        input_file = self.input_var.get().strip()

        if not input_file or not Path(input_file).exists():
            return

        try:
            frame, _fps = read_frame(
                input_file,
                self.current_timeline_frame()
            )
        except Exception as exc:
            self.status_var.set(str(exc))
            return

        self.preview_frame = frame
        frame_height, frame_width = frame.shape[:2]
        self.preview_image = photo_from_bgr(
            frame,
            PREVIEW_MAX_WIDTH,
            PREVIEW_MAX_HEIGHT
        )

        preview_width = self.preview_image.width()
        preview_height = self.preview_image.height()
        self.preview_scale_x = preview_width / frame_width
        self.preview_scale_y = preview_height / frame_height

        self.preview_canvas.configure(
            width=preview_width,
            height=preview_height
        )
        self.preview_canvas.delete("all")
        self.preview_image_id = self.preview_canvas.create_image(
            0,
            0,
            anchor="nw",
            image=self.preview_image
        )
        self.preview_box_id = None
        self.preview_box_original = None

    def set_segment_start(self):
        current = self.current_timeline_seconds()
        self.start_second_var.set(round(current, 2))

        if self.get_float(self.end_second_var, 0, 0) < current:
            self.end_second_var.set(round(current, 2))

    def set_segment_end(self):
        current = self.current_timeline_seconds()
        self.end_second_var.set(round(current, 2))

        if self.get_float(self.start_second_var, 0, 0) > current:
            self.start_second_var.set(round(current, 2))

    def clamp_canvas_point(self, event):
        width = max(1, int(self.preview_canvas["width"]))
        height = max(1, int(self.preview_canvas["height"]))

        return (
            min(max(0, event.x), width),
            min(max(0, event.y), height)
        )

    def start_preview_drag(self, event):
        if self.preview_frame is None:
            return

        self.clear_preview_box()
        x, y = self.clamp_canvas_point(event)
        self.preview_drag_start = (x, y)
        self.preview_box_id = self.preview_canvas.create_rectangle(
            x,
            y,
            x,
            y,
            outline="#00d1ff",
            width=2
        )

    def move_preview_drag(self, event):
        if self.preview_box_id is None or self.preview_drag_start is None:
            return

        x1, y1 = self.preview_drag_start
        x2, y2 = self.clamp_canvas_point(event)
        self.preview_canvas.coords(
            self.preview_box_id,
            x1,
            y1,
            x2,
            y2
        )

    def end_preview_drag(self, event):
        if self.preview_box_id is None or self.preview_drag_start is None:
            return

        x1, y1 = self.preview_drag_start
        x2, y2 = self.clamp_canvas_point(event)
        left = min(x1, x2)
        top = min(y1, y2)
        right = max(x1, x2)
        bottom = max(y1, y2)

        if right - left < 4 or bottom - top < 4:
            self.clear_preview_box()
            return

        self.preview_canvas.coords(
            self.preview_box_id,
            left,
            top,
            right,
            bottom
        )

        self.preview_box_original = (
            left / self.preview_scale_x,
            top / self.preview_scale_y,
            (right - left) / self.preview_scale_x,
            (bottom - top) / self.preview_scale_y
        )
        self.preview_drag_start = None

    def clear_preview_box(self):
        if self.preview_box_id is not None:
            self.preview_canvas.delete(self.preview_box_id)

        self.preview_box_id = None
        self.preview_box_original = None
        self.preview_drag_start = None

    def get_int(self, variable, fallback, minimum):
        try:
            value = int(variable.get())
        except (TypeError, ValueError):
            return fallback

        return max(minimum, value)

    def check_paths(self):
        input_file = self.input_var.get().strip()
        output_file = self.output_var.get().strip()

        if not input_file:
            messagebox.showwarning(
                "Video",
                "Escolha um video de entrada."
            )
            return None, None

        if not Path(input_file).exists():
            messagebox.showwarning(
                "Video",
                "O video de entrada nao foi encontrado."
            )
            return None, None

        if input_file != self.loaded_input_file:
            self.load_video(input_file)

            if input_file != self.loaded_input_file:
                return None, None

        if not output_file:
            path = Path(input_file)
            output_file = str(path.with_name(f"{path.stem}_blurred.mp4"))
            self.output_var.set(output_file)

        return input_file, output_file

    def set_busy(self, busy):
        self.busy = busy
        state = "disabled" if busy else "normal"

        for button in (
            self.auto_detect_check,
            self.auto_tracking_check,
            self.seek_minute_spinbox,
            self.seek_second_spinbox,
            self.seek_button,
            self.scan_button,
            self.manual_button,
            self.mark_start_button,
            self.mark_end_button,
            self.add_segment_button,
            self.clear_box_button,
            self.all_button,
            self.clear_button,
            self.process_button,
            self.chunked_check,
            self.selective_blur_check,
        ):
            button.configure(state=state)

        if hasattr(self, "cancel_button"):
            cancel_state = (
                "normal"
                if busy and self.processing
                else "disabled"
            )
            self.cancel_button.configure(state=cancel_state)

    def cancel_processing(self):
        if not self.busy or not self.processing:
            return

        self.cancel_event.set()
        self.status_var.set("Interrompendo...")
        self.cancel_button.configure(state="disabled")

    def start_scan(self):
        input_file, _output_file = self.check_paths()

        if not input_file or self.busy:
            return

        self.processing = False
        self.cancel_event.clear()
        self.candidates = []
        self.sample_frame_numbers = []
        self.scan_completed = True
        self.render_candidates()
        self.progress_var.set(0)
        self.status_var.set("Analisando pessoas...")
        self.set_busy(True)

        sample_count = self.get_int(
            self.sample_count_var,
            DEFAULT_SAMPLE_COUNT,
            1
        )
        detect_side = self.get_int(
            self.detect_side_var,
            DETECTION_MAX_SIDE,
            64
        )
        confidence = clamp_confidence(
            self.get_float(
                self.confidence_var,
                CONFIDENCE,
                0.01
            )
        )
        similarity_threshold = clamp_similarity(
            self.get_float(
                self.identity_threshold_var,
                FACE_GROUP_THRESHOLD,
                0.05
            )
        )

        thread = threading.Thread(
            target=self.scan_worker,
            args=(
                input_file,
                sample_count,
                detect_side,
                confidence,
                similarity_threshold
            ),
            daemon=True
        )
        thread.start()

    def scan_worker(
        self,
        input_file,
        sample_count,
        detect_side,
        confidence,
        similarity_threshold
    ):
        try:
            candidates, sample_frame_numbers, scan_completed = scan_video_faces(
                input_file,
                sample_count,
                detect_side,
                confidence,
                similarity_threshold,
                MAX_CANDIDATES,
                lambda done, total: self.messages.put(
                    ("scan_progress", done, total)
                ),
                return_scan_info=True
            )
        except Exception as exc:
            self.messages.put(("error", str(exc)))
            return

        self.messages.put(
            (
                "scan_done",
                candidates,
                sample_frame_numbers,
                scan_completed
            )
        )

    def add_manual_candidate(self):
        input_file, _output_file = self.check_paths()

        if not input_file or self.busy:
            return

        frame_number = self.get_int(
            self.manual_frame_var,
            0,
            0
        )

        try:
            box = select_person_box(input_file, frame_number)

            if box is None:
                return

            frame, fps = read_frame(input_file, frame_number)
            seconds = frame_number / fps if fps else 0

        except Exception as exc:
            messagebox.showerror("Caixa manual", str(exc))
            return

        self.candidates.append(
            FaceCandidate(
                frame=frame_number,
                seconds=seconds,
                box=box,
                thumbnail=crop_thumbnail(frame, box),
                source="manual",
                selected=True
            )
        )
        self.render_candidates()
        self.status_var.set("Caixa manual adicionada.")

    def add_segment_candidate(self):
        input_file, _output_file = self.check_paths()

        if not input_file or self.busy:
            return

        if self.preview_box_original is None or self.preview_frame is None:
            messagebox.showwarning(
                "Trecho manual",
                "Desenhe uma caixa no preview antes de adicionar o trecho."
            )
            return

        start_seconds = clamp_seconds(
            self.get_float(
                self.start_second_var,
                self.current_timeline_seconds(),
                0
            ),
            self.video_duration
        )
        end_seconds = clamp_seconds(
            self.get_float(
                self.end_second_var,
                self.video_duration,
                0
            ),
            self.video_duration
        )

        if end_seconds <= start_seconds:
            messagebox.showwarning(
                "Trecho manual",
                "O fim precisa ser maior que o inicio."
            )
            return

        start_frame = seconds_to_frame(
            start_seconds,
            self.video_fps,
            self.video_total_frames
        )
        end_frame = seconds_to_frame(
            end_seconds,
            self.video_fps,
            self.video_total_frames
        )
        current_frame = self.current_timeline_frame()
        tolerance = max(2, int(round(self.video_fps * 0.25)))

        if abs(current_frame - start_frame) > tolerance:
            use_current = messagebox.askyesno(
                "Trecho manual",
                "A caixa foi desenhada em outro tempo. "
                "Usar o tempo atual como inicio do trecho?"
            )

            if not use_current:
                return

            start_seconds = self.current_timeline_seconds()
            start_frame = current_frame
            self.start_second_var.set(round(start_seconds, 2))

            if end_seconds <= start_seconds:
                end_seconds = min(
                    self.video_duration,
                    start_seconds + 1.0
                )
                end_frame = seconds_to_frame(
                    end_seconds,
                    self.video_fps,
                    self.video_total_frames
                )
                self.end_second_var.set(round(end_seconds, 2))

        box = self.preview_box_original

        self.candidates.append(
            FaceCandidate(
                frame=start_frame,
                seconds=start_seconds,
                box=box,
                thumbnail=crop_thumbnail(self.preview_frame, box),
                source="trecho",
                end_frame=end_frame,
                end_seconds=end_seconds,
                selected=True
            )
        )
        self.render_candidates()
        self.status_var.set("Trecho manual adicionado.")

    def start_processing(self):
        input_file, output_file = self.check_paths()

        if not input_file or not output_file or self.busy:
            return

        selected = [
            candidate
            for candidate in self.candidates
            if candidate.selected
        ]
        person_candidates = [
            candidate
            for candidate in self.candidates
            if candidate.source == "pessoa"
        ]
        selected_people = [
            candidate
            for candidate in person_candidates
            if candidate.selected
        ]
        selected_manual = [
            candidate
            for candidate in selected
            if candidate.source != "pessoa"
        ]

        if not self.auto_detect_var.get() and len(selected_manual) == 0:
            messagebox.showwarning(
                "Processamento",
                "Com a deteccao automatica desligada, selecione ao menos "
                "um trecho ou caixa manual."
            )
            return

        use_identity_filter = (
            self.auto_detect_var.get()
            and self.selective_blur_var.get()
            and len(person_candidates) > 0
        )

        identity_descriptors = None

        if use_identity_filter:
            identity_descriptors = []

            for candidate in selected_people:
                if candidate.descriptors is not None:
                    identity_descriptors.extend(candidate.descriptors)

            if len(identity_descriptors) == 0 and len(selected_manual) == 0:
                messagebox.showwarning(
                    "Processamento",
                    "Com blur seletivo ligado, selecione ao menos uma "
                    "pessoa ou trecho manual."
                )
                return

        person_tracker = self.person_tracker_var.get()
        person_hold = self.get_int(
            self.person_hold_var,
            MANUAL_HOLD_FRAMES,
            0
        )

        manual_targets = [
            {
                "box": candidate.box,
                "frame": candidate.frame,
                "end_frame": candidate.end_frame,
                "tracker_type": person_tracker,
                "hold_frames": person_hold
            }
            for candidate in selected_manual
        ]

        manual_windows = build_manual_active_windows(
            manual_targets,
            self.video_total_frames
        )
        active_frame_windows = None

        if use_identity_filter:
            active_frame_windows = _selective_windows(
                selected_people,
                self.sample_frame_numbers,
                self.scan_completed,
                manual_windows,
                self.video_total_frames,
            )

        elif (
            not self.auto_detect_var.get()
            and len(manual_windows) > 0
        ):
            active_frame_windows = manual_windows

        self.progress_var.set(0)

        if active_frame_windows is not None:
            active_frames = sum(
                end - start + 1
                for start, end in active_frame_windows
            )
            active_seconds = (
                active_frames / self.video_fps
                if self.video_fps
                else 0
            )
            self.status_var.set(
                f"Processando {len(active_frame_windows)} janela(s) "
                f"ativa(s), {format_seconds(active_seconds)} com analise..."
            )

        else:
            self.status_var.set("Processando...")

        self.cancel_event.clear()
        self.processing = True
        self.set_busy(True)

        detect_every = self.get_int(self.detect_every_var, 10, 1)
        detect_side = self.get_int(
            self.detect_side_var,
            DETECTION_MAX_SIDE,
            64
        )
        auto_hold = self.get_int(
            self.auto_hold_var,
            HOLD_LAST_BOX_FRAMES,
            0
        )
        confidence = clamp_confidence(
            self.get_float(
                self.confidence_var,
                CONFIDENCE,
                0.01
            )
        )
        crf = self.get_int(self.crf_var, 18, 0)
        auto_tracking = self.auto_tracking_var.get()
        identity_threshold = clamp_similarity(
            self.get_float(
                self.identity_threshold_var,
                FACE_MATCH_THRESHOLD,
                0.05
            )
        )
        chunked = self.chunked_var.get()
        chunk_seconds = self.get_float(
            self.chunk_seconds_var,
            DEFAULT_CHUNK_SECONDS,
            1.0
        )
        overlap_seconds = self.get_float(
            self.overlap_seconds_var,
            DEFAULT_OVERLAP_SECONDS,
            0.0
        )
        workers = self.get_int(self.workers_var, 2, 1)
        opencv_threads = self.get_int(self.opencv_threads_var, 0, 0)

        thread = threading.Thread(
            target=self.process_worker,
            args=(
                input_file,
                output_file,
                manual_targets,
                identity_descriptors,
                identity_threshold,
                detect_every,
                detect_side,
                auto_hold,
                self.auto_detect_var.get(),
                auto_tracking,
                confidence,
                self.encoder_var.get(),
                self.preset_var.get(),
                crf,
                person_tracker,
                person_hold,
                chunked,
                chunk_seconds,
                overlap_seconds,
                workers,
                opencv_threads,
                active_frame_windows
            ),
            daemon=True
        )
        thread.start()

    def process_worker(
        self,
        input_file,
        output_file,
        manual_targets,
        identity_descriptors,
        identity_threshold,
        detect_every,
        detect_side,
        auto_hold,
        auto_detect,
        auto_tracking,
        confidence,
        encoder,
        preset,
        crf,
        person_tracker,
        person_hold,
        chunked,
        chunk_seconds,
        overlap_seconds,
        workers,
        opencv_threads,
        active_frame_windows
    ):
        last_update = [0.0]

        def progress(done, total):
            now = time.perf_counter()

            if done == total or now - last_update[0] >= 0.2:
                last_update[0] = now
                self.messages.put(("process_progress", done, total))

        def status(text):
            self.messages.put(("process_status", text))

        def cancel_requested():
            return self.cancel_event.is_set()

        try:
            if chunked:
                chunk_args = ChunkOptions(
                    chunk_seconds=chunk_seconds,
                    overlap_seconds=overlap_seconds,
                    workers=workers,
                    opencv_threads=opencv_threads,
                    detect_every=detect_every,
                    hold=auto_hold,
                    no_auto_detect=not auto_detect,
                    no_auto_tracking=not auto_tracking,
                    confidence=confidence,
                    detection_max_side=detect_side,
                    encoder=encoder,
                    preset=preset,
                    crf=crf,
                    person_tracker=person_tracker,
                    person_hold=person_hold,
                )

                process_video_chunks(
                    chunk_args,
                    Path(input_file),
                    Path(output_file),
                    manual_targets=manual_targets,
                    identity_descriptors=identity_descriptors,
                    identity_threshold=identity_threshold,
                    active_frame_windows=active_frame_windows,
                    progress_callback=progress,
                    status_callback=status,
                    cancel_callback=cancel_requested
                )

            else:
                process_video(
                    input_file,
                    output_file,
                    manual_targets=manual_targets,
                    manual_tracker_type=person_tracker,
                    manual_hold_frames=person_hold,
                    detect_every=detect_every,
                    auto_hold_frames=auto_hold,
                    use_tqdm=False,
                    progress_callback=progress,
                    auto_detect=auto_detect,
                    auto_tracking=auto_tracking,
                    identity_descriptors=identity_descriptors,
                    identity_threshold=identity_threshold,
                    confidence=confidence,
                    detection_max_side=detect_side,
                    encoder=encoder,
                    encoder_preset=preset,
                    crf=crf,
                    active_frame_windows=active_frame_windows,
                    cancel_callback=cancel_requested
                )

        except ProcessingCancelled:
            self.messages.put(("process_cancelled", output_file))
            return

        except Exception as exc:
            self.messages.put(("error", str(exc)))
            return

        self.messages.put(("process_done", output_file))

    def poll_messages(self):
        while True:
            try:
                message = self.messages.get_nowait()
            except queue.Empty:
                break

            kind = message[0]

            if kind == "scan_progress":
                _kind, done, total = message
                percent = 100 * done / max(total, 1)
                self.progress_var.set(percent)
                self.status_var.set(f"Analisando: {percent:.0f}%")

            elif kind == "scan_done":
                if len(message) >= 4:
                    _kind, candidates, sample_frame_numbers, scan_completed = message
                else:
                    _kind, candidates = message
                    sample_frame_numbers = []
                    scan_completed = True

                self.candidates = candidates
                self.sample_frame_numbers = sample_frame_numbers
                self.scan_completed = scan_completed
                self.render_candidates()
                self.progress_var.set(100)

                if scan_completed:
                    self.status_var.set(
                        f"{len(candidates)} pessoa(s)/trecho(s) encontrado(s)."
                    )

                else:
                    self.status_var.set(
                        f"{len(candidates)} pessoa(s) carregada(s); "
                        "limite de candidatos atingido."
                    )

                self.processing = False
                self.cancel_event.clear()
                self.set_busy(False)

            elif kind == "process_progress":
                _kind, done, total = message
                percent = 100 * done / max(total, 1)
                self.progress_var.set(percent)
                self.status_var.set(f"Processando: {percent:.0f}%")

            elif kind == "process_status":
                _kind, text = message
                self.status_var.set(text)

            elif kind == "process_done":
                _kind, output_file = message
                self.progress_var.set(100)
                self.status_var.set("Concluido.")
                self.processing = False
                self.cancel_event.clear()
                self.set_busy(False)
                messagebox.showinfo(
                    "Concluido",
                    f"Arquivo gerado:\n{output_file}"
                )

            elif kind == "process_cancelled":
                self.progress_var.set(0)
                self.status_var.set("Interrompido.")
                self.processing = False
                self.set_busy(False)
                self.cancel_event.clear()
                messagebox.showinfo(
                    "Interrompido",
                    "Processamento interrompido. Pastas temporarias de "
                    "chunks foram apagadas quando existiam."
                )

            elif kind == "error":
                _kind, text = message
                self.status_var.set("Erro.")
                self.processing = False
                self.cancel_event.clear()
                self.set_busy(False)
                messagebox.showerror("Erro", text)

        self.root.after(100, self.poll_messages)

    def render_candidates(self):
        for child in self.candidate_frame.winfo_children():
            child.destroy()

        self.candidate_vars = []
        self.candidate_images = []

        if len(self.candidates) == 0:
            ttk.Label(
                self.candidate_frame,
                text="Nenhuma pessoa ou trecho carregado ainda."
            ).grid(row=0, column=0, sticky="w", padx=8, pady=8)
            self.update_scrollregion()
            self.render_segment_timeline()
            return

        columns = 4

        for index, candidate in enumerate(self.candidates):
            row = index // columns
            column = index % columns

            cell = ttk.Frame(
                self.candidate_frame,
                padding=8,
                relief="ridge"
            )
            cell.grid(
                row=row,
                column=column,
                sticky="nsew",
                padx=6,
                pady=6
            )

            thumbnails = candidate.thumbnails

            if thumbnails is None:
                thumbnails = [candidate.thumbnail]

            thumb_frame = ttk.Frame(cell)
            thumb_frame.grid(row=0, column=0)

            if candidate.source == "pessoa":
                for thumb_index, thumbnail in enumerate(thumbnails[:4]):
                    photo = photo_from_bgr(
                        thumbnail,
                        max_width=70,
                        max_height=56
                    )
                    self.candidate_images.append(photo)

                    ttk.Label(thumb_frame, image=photo).grid(
                        row=thumb_index // 2,
                        column=thumb_index % 2,
                        padx=1,
                        pady=1
                    )

            else:
                photo = photo_from_bgr(candidate.thumbnail)
                self.candidate_images.append(photo)

                ttk.Label(thumb_frame, image=photo).grid(row=0, column=0)

            var = tk.BooleanVar(value=candidate.selected)
            var.trace_add(
                "write",
                lambda _name, _index, _mode, i=index, v=var: (
                    self.set_candidate_selected(i, v.get())
                )
            )
            self.candidate_vars.append(var)

            if candidate.source == "pessoa":
                label = (
                    f"Pessoa {candidate.group_id} | "
                    f"{candidate.occurrences} ocorr. | "
                    f"{format_candidate_time(candidate)}"
                )

            else:
                label = (
                    f"{candidate.source} | "
                    f"frame {candidate.frame} | "
                    f"{format_candidate_time(candidate)}"
                )

            ttk.Checkbutton(
                cell,
                text=label,
                variable=var
            ).grid(row=1, column=0, sticky="w", pady=(6, 0))

        for column in range(columns):
            self.candidate_frame.columnconfigure(column, weight=1)

        self.update_scrollregion()
        self.render_segment_timeline()

    def set_candidate_selected(self, index, selected):
        if 0 <= index < len(self.candidates):
            self.candidates[index].selected = selected

        self.render_segment_timeline()

    def select_all_candidates(self):
        for candidate, variable in zip(self.candidates, self.candidate_vars):
            candidate.selected = True
            variable.set(True)

        self.render_segment_timeline()

    def clear_selection(self):
        for candidate, variable in zip(self.candidates, self.candidate_vars):
            candidate.selected = False
            variable.set(False)

        self.render_segment_timeline()


def main():
    root = tk.Tk()
    BlurGui(root)
    root.mainloop()
