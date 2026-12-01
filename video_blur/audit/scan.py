"""Varredura de um vídeo processado ou de um par original/processado."""

import cv2
from tqdm import tqdm

from ..detection import FaceDetector
from .metrics import (
    best_overlap,
    classify_finding,
    crop,
    mean_abs_difference,
    padded_box,
    scale_box,
    sharpness,
)
from .report import save_finding_images


def format_time(seconds):
    minutes = int(seconds // 60)
    remaining = seconds - minutes * 60

    return f"{minutes:02d}:{remaining:05.2f}"


def audit_processed_only(processed_file, output_dir, args):
    """Sinaliza rostos detectáveis na saída, em ordem de leitura dos frames."""
    return _audit_processed_only(processed_file, output_dir, args)


def _audit_processed_only(processed_file, output_dir, args, progress_callback=None):
    capture = cv2.VideoCapture(str(processed_file))

    if not capture.isOpened():
        raise RuntimeError(f"Nao foi possivel abrir: {processed_file}")

    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = capture.get(cv2.CAP_PROP_FPS) or 0
    ret, first_frame = capture.read()

    if not ret:
        capture.release()
        raise RuntimeError("Nao foi possivel ler o primeiro frame.")

    detector = FaceDetector(
        first_frame,
        args.detect_max_side,
        args.confidence
    )
    capture.set(cv2.CAP_PROP_POS_FRAMES, 0)

    findings = []

    with tqdm(
        total=total_frames,
        bar_format="{percentage:3.0f}%",
        mininterval=1.0,
        leave=False,
        disable=progress_callback is not None,
    ) as progress:
        frame_number = 0

        while len(findings) < args.max_findings:
            ret, frame = capture.read()

            if not ret:
                break

            if frame_number % args.every == 0:
                boxes = detector.detect(frame)

                for box in boxes:
                    frame_height, frame_width = frame.shape[:2]
                    audit_box = padded_box(
                        box,
                        frame_width,
                        frame_height,
                        args.crop_padding
                    )

                    if audit_box is None:
                        continue

                    images = save_finding_images(
                        output_dir,
                        len(findings) + 1,
                        frame_number,
                        frame,
                        frame,
                        audit_box,
                        audit_box
                    )
                    crop_image = crop(frame, audit_box)
                    processed_sharpness = sharpness(crop_image)

                    findings.append(
                        {
                            "severity": "alta",
                            "frame": frame_number,
                            "time": format_time(frame_number / fps if fps else 0),
                            "reason": "rosto detectado no video processado",
                            "box": ",".join(f"{value:.1f}" for value in audit_box),
                            "original_sharpness": processed_sharpness,
                            "processed_sharpness": processed_sharpness,
                            "sharpness_ratio": 1.0,
                            "mean_abs_diff": 0.0,
                            "processed_overlap": 1.0,
                            **images
                        }
                    )

                    if len(findings) >= args.max_findings:
                        break

            frame_number += 1
            progress.update(1)
            if progress_callback is not None and progress_callback(frame_number, total_frames) is False:
                break

    capture.release()

    return findings


def audit_pair(original_file, processed_file, output_dir, args):
    """Compara regiões correspondentes em pares de frames na ordem de leitura."""
    return _audit_pair(original_file, processed_file, output_dir, args)


def _audit_pair(original_file, processed_file, output_dir, args, progress_callback=None):
    original = cv2.VideoCapture(str(original_file))
    processed = cv2.VideoCapture(str(processed_file))

    if not original.isOpened():
        raise RuntimeError(f"Nao foi possivel abrir: {original_file}")

    if not processed.isOpened():
        raise RuntimeError(f"Nao foi possivel abrir: {processed_file}")

    total_frames = min(
        int(original.get(cv2.CAP_PROP_FRAME_COUNT)),
        int(processed.get(cv2.CAP_PROP_FRAME_COUNT))
    )
    fps = original.get(cv2.CAP_PROP_FPS) or processed.get(cv2.CAP_PROP_FPS) or 0

    ret_original, first_original = original.read()
    ret_processed, first_processed = processed.read()

    if not ret_original or not ret_processed:
        original.release()
        processed.release()
        raise RuntimeError("Nao foi possivel ler o primeiro frame.")

    original_detector = FaceDetector(
        first_original,
        args.detect_max_side,
        args.confidence
    )
    processed_detector = FaceDetector(
        first_processed,
        args.detect_max_side,
        args.confidence
    )

    original.set(cv2.CAP_PROP_POS_FRAMES, 0)
    processed.set(cv2.CAP_PROP_POS_FRAMES, 0)

    findings = []

    with tqdm(
        total=total_frames,
        bar_format="{percentage:3.0f}%",
        mininterval=1.0,
        leave=False,
        disable=progress_callback is not None,
    ) as progress:
        frame_number = 0

        while len(findings) < args.max_findings:
            ret_original, original_frame = original.read()
            ret_processed, processed_frame = processed.read()

            if not ret_original or not ret_processed:
                break

            if frame_number % args.every == 0:
                original_boxes = original_detector.detect(original_frame)
                processed_boxes = processed_detector.detect(processed_frame)
                original_height, original_width = original_frame.shape[:2]
                processed_height, processed_width = processed_frame.shape[:2]
                x_scale = processed_width / original_width
                y_scale = processed_height / original_height

                for original_box in original_boxes:
                    padded_original_box = padded_box(
                        original_box,
                        original_width,
                        original_height,
                        args.crop_padding
                    )

                    if padded_original_box is None:
                        continue

                    processed_box = scale_box(
                        padded_original_box,
                        x_scale,
                        y_scale,
                        processed_width,
                        processed_height
                    )

                    if processed_box is None:
                        continue

                    original_crop = crop(original_frame, padded_original_box)
                    processed_crop = crop(processed_frame, processed_box)
                    original_sharpness = sharpness(original_crop)
                    processed_sharpness = sharpness(processed_crop)
                    sharpness_ratio = (
                        processed_sharpness / max(original_sharpness, 1.0)
                    )
                    difference = mean_abs_difference(
                        original_crop,
                        processed_crop
                    )
                    overlap = best_overlap(
                        processed_box,
                        processed_boxes
                    )
                    severity, reasons = classify_finding(
                        original_sharpness,
                        processed_sharpness,
                        sharpness_ratio,
                        difference,
                        overlap,
                        args
                    )

                    if severity is None:
                        continue

                    images = save_finding_images(
                        output_dir,
                        len(findings) + 1,
                        frame_number,
                        original_frame,
                        processed_frame,
                        padded_original_box,
                        processed_box
                    )

                    findings.append(
                        {
                            "severity": severity,
                            "frame": frame_number,
                            "time": format_time(frame_number / fps if fps else 0),
                            "reason": "; ".join(reasons),
                            "box": ",".join(f"{value:.1f}" for value in processed_box),
                            "original_sharpness": original_sharpness,
                            "processed_sharpness": processed_sharpness,
                            "sharpness_ratio": sharpness_ratio,
                            "mean_abs_diff": difference,
                            "processed_overlap": overlap,
                            **images
                        }
                    )

                    if len(findings) >= args.max_findings:
                        break

            frame_number += 1
            progress.update(1)
            if progress_callback is not None and progress_callback(frame_number, total_frames) is False:
                break

    original.release()
    processed.release()

    return findings
