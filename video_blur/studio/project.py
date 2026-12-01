"""Arquivos e tarefas de um projeto do Studio."""

from math import isfinite
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile

import cv2

from ..audit.report import write_csv, write_html
from ..audit.scan import _audit_pair, _audit_processed_only
from ..chunks import ChunkOptions, process_chunks
from ..encoding import run_ffmpeg
from ..media import get_video_info, read_frame
from ..selection import scan_video_faces
from ..timeline import (
    build_identity_active_windows,
    build_manual_active_windows,
    normalize_frame_windows,
    seconds_to_frame,
)
from ..video import process_video
from .options import audit_options, flag, integer, media_name, number, percentage_box, video_options


def jpeg(frame, max_side=960, quality=82):
    height, width = frame.shape[:2]
    if max(width, height) > max_side:
        scale = max_side / max(width, height)
        frame = cv2.resize(
            frame, (max(1, round(width * scale)), max(1, round(height * scale))),
            interpolation=cv2.INTER_AREA,
        )
    ok, data = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("Não foi possível gerar a prévia.")
    return data.tobytes()


class Project:
    def __init__(self, directory, source, name):
        self.id = directory.name
        self.directory = directory
        self.source = source
        self.name = name
        self.info = get_video_info(source)
        if (not isfinite(self.info["fps"]) or self.info["fps"] <= 0
                or min(self.info[key] for key in ("total_frames", "width", "height")) <= 0):
            raise ValueError("Não foi possível ler os frames e o FPS do vídeo.")
        self.people = []
        self.candidates = []
        self.sample_frames = []
        self.scan_completed = False
        self.preview = None
        self.output = None
        self.output_name = None
        self.report = None

    def url(self, asset):
        return f"media/{self.id}/{asset}"

    def state(self):
        return {
            "id": self.id, "name": self.name, **self.info, "people": self.people,
            "source": self.url("source"), "preview": self.url("preview") if self.preview else None,
            "output": self.url("output") if self.output else None, "output_name": self.output_name,
            "report": self.report,
        }

    def frame(self, index, processed=False):
        source = self.output if processed else self.source
        if source is None:
            raise ValueError("Exporte um vídeo antes de abrir o resultado.")
        index = integer(index, 0, self.info["total_frames"] - 1)
        frame, _ = read_frame(source, index)
        return jpeg(frame)

    def scan(self, raw):
        options = video_options(raw)

        def work(job):
            def progress(done, total):
                job.update(done, total)
                job.checkpoint()

            candidates, samples, complete = scan_video_faces(
                str(self.source), options.samples, options.detection_max_side, options.confidence,
                options.identity_threshold, 2000, progress, return_scan_info=True,
            )
            thumbnails = self.directory / job.id
            thumbnails.mkdir()
            people = []
            width, height, fps = (self.info[key] for key in ("width", "height", "fps"))
            for index, candidate in enumerate(candidates, start=1):
                job.checkpoint()
                windows = build_identity_active_windows([candidate], samples, self.info["total_frames"]) or []
                x, y, w, h = candidate.box
                thumbnail = thumbnails / f"{index}.jpg"
                thumbnail.write_bytes(jpeg(candidate.thumbnail, max_side=120))
                people.append({
                    "id": index, "frame": candidate.frame, "count": candidate.occurrences,
                    "selected": True, "thumbnail": self.url(f"{job.id}/{index}.jpg"),
                    "box": [100 * x / width, 100 * y / height, 100 * w / width, 100 * h / height],
                    "spans": [[start / fps, (end + 1) / fps] for start, end in windows],
                })
            return candidates, samples, complete, people

        def publish(result):
            self.candidates, self.sample_frames, self.scan_completed, self.people = result
            return {"people": self.people, "complete": self.scan_completed}

        return work, publish

    def make_preview(self, raw):
        processed = flag(raw.get("processed", False))
        source = self.output if processed else self.source
        if source is None:
            raise ValueError("Nenhum resultado disponível.")

        def work(job):
            preview = self.directory / f"{job.id}-preview.mp4"
            run_ffmpeg([
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(source),
                "-map", "0:v:0", "-map", "0:a:0?",
                "-vf", "scale='min(960,iw)':'min(960,ih)':force_original_aspect_ratio=decrease:force_divisible_by=2",
                "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-movflags", "+faststart", str(preview),
            ], job.cancelled.is_set)
            return preview

        def publish(preview):
            if not processed:
                self.preview = preview
            return {"url": self.url(preview.name)}

        return work, publish

    def manual_targets(self, regions, options):
        if not isinstance(regions, list) or len(regions) > 1000:
            raise ValueError("O projeto aceita até 1000 regiões manuais.")
        width, height, fps, total = (self.info[key] for key in ("width", "height", "fps", "total_frames"))
        targets = []
        for region in regions:
            if not isinstance(region, dict):
                raise ValueError("Região inválida.")
            x, y, w, h = percentage_box(region.get("box"))
            start = number(region.get("start"), 0, self.info["duration"])
            end = region.get("end")
            if end is not None:
                end = number(end, start, self.info["duration"])
            targets.append({
                "box": (x * width / 100, y * height / 100, w * width / 100, h * height / 100),
                "frame": seconds_to_frame(start, fps, total),
                "end_frame": None if end is None else seconds_to_frame(end, fps, total),
                "tracker_type": options.manual_tracker_type, "hold_frames": options.manual_hold_frames,
            })
        return targets

    def export(self, raw):
        options = video_options(raw.get("settings", {}))
        name = media_name(raw.get("name", ""), "video_anonimizado.mp4")
        if not name.lower().endswith(".mp4"):
            name += ".mp4"
        regions = self.manual_targets(raw.get("regions", []), options)
        if not options.auto_detect and not regions:
            raise ValueError("Adicione uma região manual ou ligue a detecção automática.")

        chosen = raw.get("people", [])
        if not isinstance(chosen, list) or any(type(i) is not int or not 1 <= i <= len(self.candidates) for i in chosen):
            raise ValueError("Seleção de pessoas inválida.")
        chosen = set(chosen)
        selected = [candidate for i, candidate in enumerate(self.candidates, 1) if i in chosen]
        identities = None
        windows = None
        total = self.info["total_frames"]
        manual_windows = build_manual_active_windows(regions, total)
        if options.auto_detect and options.selective and self.candidates:
            identities = [descriptor for item in selected for descriptor in (item.descriptors or [])]
            if not identities and not regions:
                raise ValueError("Selecione uma pessoa, adicione uma região manual ou desligue o blur seletivo.")
            if not selected:
                windows = normalize_frame_windows(manual_windows, total)
            elif self.scan_completed:
                identity_windows = build_identity_active_windows(selected, self.sample_frames, total)
                if identity_windows is not None:
                    windows = normalize_frame_windows([*identity_windows, *manual_windows], total)
        elif not options.auto_detect and manual_windows:
            windows = manual_windows

        def work(job):
            output = self.directory / f"{job.id}-output.mp4"
            common = dict(
                manual_targets=regions, identity_descriptors=identities,
                identity_threshold=options.identity_threshold, active_frame_windows=windows,
                progress_callback=job.update, cancel_callback=job.cancelled.is_set,
            )
            if options.chunked:
                chunk = ChunkOptions(
                    chunk_seconds=options.chunk_seconds, overlap_seconds=options.overlap_seconds,
                    workers=options.workers, opencv_threads=options.opencv_threads,
                    detect_every=options.detect_every, hold=options.auto_hold_frames,
                    no_auto_detect=not options.auto_detect, no_auto_tracking=not options.auto_tracking,
                    confidence=options.confidence, detection_max_side=options.detection_max_side,
                    encoder=options.encoder, preset=options.encoder_preset, crf=options.crf,
                    person_tracker=options.manual_tracker_type, person_hold=options.manual_hold_frames,
                )
                process_chunks(chunk, self.source, output, status_callback=job.status, **common)
            else:
                process_video(
                    self.source, output, detect_every=options.detect_every,
                    auto_hold_frames=options.auto_hold_frames, auto_detect=options.auto_detect,
                    auto_tracking=options.auto_tracking, confidence=options.confidence,
                    detection_max_side=options.detection_max_side,
                    manual_tracker_type=options.manual_tracker_type, manual_hold_frames=options.manual_hold_frames,
                    encoder=options.encoder, encoder_preset=options.encoder_preset, crf=options.crf,
                    use_tqdm=False, **common,
                )
            if not output.is_file() or output.stat().st_size == 0:
                raise RuntimeError("O processamento não gerou um vídeo.")
            return output

        def publish(output):
            self.output, self.output_name, self.report = output, name, None
            return {"output": self.url("output"), "output_name": name}

        return work, publish

    def audit(self, raw):
        if self.output is None:
            raise ValueError("Exporte um vídeo antes de executar a auditoria.")
        mode = flag(raw.get("processed_only", False))
        options = audit_options(raw)

        def work(job):
            directory = self.directory / job.id
            directory.mkdir()
            if mode:
                findings = _audit_processed_only(self.output, directory, options, job.update)
            else:
                findings = _audit_pair(self.source, self.output, directory, options, job.update)
            job.checkpoint()
            summary = f"{len(findings)} suspeita(s) no vídeo exportado. Revise as imagens para confirmar."
            write_html(directory, findings, summary)
            rows = [
                {key: value.relative_to(directory).as_posix() if isinstance(value, Path) else value
                 for key, value in finding.items()}
                for finding in findings
            ]
            write_csv(directory, rows)
            files = list(directory.rglob("*"))
            with ZipFile(directory / "relatorio.zip", "w", compression=ZIP_STORED) as archive:
                for file in files:
                    job.checkpoint()
                    if file.is_file():
                        archive.write(file, file.relative_to(directory))
            return {
                "count": len(findings), "html": self.url(f"{job.id}/audit_report.html"),
                "zip": self.url(f"{job.id}/relatorio.zip"), "csv": self.url(f"{job.id}/audit_report.csv"),
            }

        def publish(report):
            self.report = report
            return report

        return work, publish
