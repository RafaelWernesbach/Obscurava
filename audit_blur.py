import argparse
import csv
import html
import time
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from blur import MODEL, clamp_box, clamp_confidence


DEFAULT_OUTPUT_DIR = "audit_report"
DEFAULT_CONFIDENCE = 0.25
DEFAULT_DETECT_MAX_SIDE = 960


def resize_for_detection(frame, max_side):
    height, width = frame.shape[:2]
    scale = min(1.0, max_side / max(width, height))
    detect_width = max(1, int(width * scale))
    detect_height = max(1, int(height * scale))

    if scale == 1.0:
        return frame, scale, detect_width, detect_height

    small_frame = cv2.resize(
        frame,
        (detect_width, detect_height),
        interpolation=cv2.INTER_LINEAR
    )

    return small_frame, scale, detect_width, detect_height


class FaceDetector:
    def __init__(self, frame, max_side, confidence):
        self.max_side = max(64, int(max_side))
        self.confidence = clamp_confidence(confidence)
        _small, _scale, width, height = resize_for_detection(
            frame,
            self.max_side
        )
        self.input_size = (width, height)
        self.detector = cv2.FaceDetectorYN.create(
            MODEL,
            "",
            self.input_size,
            self.confidence,
            0.3,
            5000
        )

    def detect(self, frame):
        small_frame, scale, width, height = resize_for_detection(
            frame,
            self.max_side
        )

        if self.input_size != (width, height):
            self.input_size = (width, height)
            self.detector.setInputSize(self.input_size)

        _ok, faces = self.detector.detect(small_frame)
        boxes = []

        if faces is None:
            return boxes

        frame_height, frame_width = frame.shape[:2]

        for face in faces:
            small_box = clamp_box(
                face[:4],
                width,
                height
            )

            if small_box is None:
                continue

            x, y, w, h = small_box
            box = clamp_box(
                (
                    x / scale,
                    y / scale,
                    w / scale,
                    h / scale
                ),
                frame_width,
                frame_height
            )

            if box is not None:
                boxes.append(box)

        return boxes


def unique_output_dir(base_dir):
    base_path = Path(base_dir)

    if not base_path.exists():
        base_path.mkdir(parents=True)
        return base_path

    suffix = time.strftime("%Y%m%d_%H%M%S")
    output_path = base_path.with_name(f"{base_path.name}_{suffix}")
    output_path.mkdir(parents=True)

    return output_path


def padded_box(box, frame_width, frame_height, padding):
    x, y, w, h = box
    pad_x = w * padding
    pad_y = h * padding

    return clamp_box(
        (
            x - pad_x,
            y - pad_y,
            w + pad_x * 2,
            h + pad_y * 2
        ),
        frame_width,
        frame_height
    )


def scale_box(box, x_scale, y_scale, frame_width, frame_height):
    x, y, w, h = box

    return clamp_box(
        (
            x * x_scale,
            y * y_scale,
            w * x_scale,
            h * y_scale
        ),
        frame_width,
        frame_height
    )


def crop(frame, box):
    x, y, w, h = box
    x1 = max(0, int(round(x)))
    y1 = max(0, int(round(y)))
    x2 = min(frame.shape[1], int(round(x + w)))
    y2 = min(frame.shape[0], int(round(y + h)))

    if x2 <= x1 or y2 <= y1:
        return frame[0:1, 0:1].copy()

    return frame[y1:y2, x1:x2].copy()


def sharpness(image):
    if image.size == 0:
        return 0.0

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def mean_abs_difference(first_image, second_image):
    if first_image.size == 0 or second_image.size == 0:
        return 255.0

    if first_image.shape[:2] != second_image.shape[:2]:
        second_image = cv2.resize(
            second_image,
            (first_image.shape[1], first_image.shape[0]),
            interpolation=cv2.INTER_LINEAR
        )

    return float(cv2.absdiff(first_image, second_image).mean())


def box_iou(first_box, second_box):
    ax, ay, aw, ah = first_box
    bx, by, bw, bh = second_box

    left = max(ax, bx)
    top = max(ay, by)
    right = min(ax + aw, bx + bw)
    bottom = min(ay + ah, by + bh)

    if right <= left or bottom <= top:
        return 0.0

    intersection = (right - left) * (bottom - top)
    union = aw * ah + bw * bh - intersection

    if union <= 0:
        return 0.0

    return intersection / union


def best_overlap(box, boxes):
    if len(boxes) == 0:
        return 0.0

    return max(box_iou(box, candidate) for candidate in boxes)


def format_time(seconds):
    minutes = int(seconds // 60)
    remaining = seconds - minutes * 60

    return f"{minutes:02d}:{remaining:05.2f}"


def draw_box(frame, box, color):
    x, y, w, h = box
    output = frame.copy()
    cv2.rectangle(
        output,
        (int(round(x)), int(round(y))),
        (int(round(x + w)), int(round(y + h))),
        color,
        2
    )

    return output


def save_finding_images(
    output_dir,
    index,
    frame_number,
    original_frame,
    processed_frame,
    original_box,
    processed_box
):
    crops_dir = output_dir / "crops"
    frames_dir = output_dir / "frames"
    crops_dir.mkdir(exist_ok=True)
    frames_dir.mkdir(exist_ok=True)

    prefix = f"{index:04d}_frame_{frame_number:06d}"
    original_crop_file = crops_dir / f"{prefix}_original.jpg"
    processed_crop_file = crops_dir / f"{prefix}_processed.jpg"
    processed_frame_file = frames_dir / f"{prefix}_processed_box.jpg"

    cv2.imwrite(str(original_crop_file), crop(original_frame, original_box))
    cv2.imwrite(str(processed_crop_file), crop(processed_frame, processed_box))
    cv2.imwrite(
        str(processed_frame_file),
        draw_box(processed_frame, processed_box, (0, 0, 255))
    )

    return {
        "original_crop": original_crop_file,
        "processed_crop": processed_crop_file,
        "processed_frame": processed_frame_file
    }


def classify_finding(
    original_sharpness,
    processed_sharpness,
    sharpness_ratio,
    difference,
    processed_overlap,
    args
):
    reasons = []

    if processed_overlap >= args.overlap_threshold:
        reasons.append("rosto detectado no processado")

    if (
        original_sharpness >= args.min_original_sharpness
        and processed_sharpness >= args.min_processed_sharpness
        and sharpness_ratio >= args.sharpness_ratio
    ):
        reasons.append("regiao processada ainda nitida")

    if difference <= args.diff_threshold:
        reasons.append("original e processado muito parecidos")

    if len(reasons) == 0:
        return None, []

    if (
        processed_overlap >= args.overlap_threshold
        or (
            sharpness_ratio >= args.sharpness_ratio
            and difference <= args.diff_threshold
        )
    ):
        return "alta", reasons

    return "media", reasons


def write_csv(output_dir, findings):
    csv_file = output_dir / "audit_report.csv"

    with csv_file.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "severity",
                "frame",
                "time",
                "reason",
                "box",
                "original_sharpness",
                "processed_sharpness",
                "sharpness_ratio",
                "mean_abs_diff",
                "processed_overlap",
                "original_crop",
                "processed_crop",
                "processed_frame"
            ]
        )
        writer.writeheader()

        for finding in findings:
            writer.writerow(finding)

    return csv_file


def relative_path(path, base_dir):
    return Path(path).relative_to(base_dir).as_posix()


def write_html(output_dir, findings, summary):
    html_file = output_dir / "audit_report.html"

    rows = []

    for finding in findings:
        reason = html.escape(finding["reason"])
        rows.append(
            "\n".join(
                [
                    "<article>",
                    (
                        f"<h2>{html.escape(finding['severity'].upper())} "
                        f"- frame {finding['frame']} "
                        f"({html.escape(finding['time'])})</h2>"
                    ),
                    f"<p>{reason}</p>",
                    "<div class='images'>",
                    (
                        f"<figure><img src='{relative_path(finding['original_crop'], output_dir)}'>"
                        "<figcaption>original</figcaption></figure>"
                    ),
                    (
                        f"<figure><img src='{relative_path(finding['processed_crop'], output_dir)}'>"
                        "<figcaption>processado</figcaption></figure>"
                    ),
                    (
                        f"<figure><img src='{relative_path(finding['processed_frame'], output_dir)}'>"
                        "<figcaption>frame processado</figcaption></figure>"
                    ),
                    "</div>",
                    (
                        "<p class='scores'>"
                        f"nitidez original: {finding['original_sharpness']:.1f} | "
                        f"nitidez processado: {finding['processed_sharpness']:.1f} | "
                        f"ratio: {finding['sharpness_ratio']:.2f} | "
                        f"diff: {finding['mean_abs_diff']:.1f} | "
                        f"overlap: {finding['processed_overlap']:.2f}"
                        "</p>"
                    ),
                    "</article>"
                ]
            )
        )

    page = f"""<!doctype html>
<html lang="pt-BR">
<head>
<meta charset="utf-8">
<title>Relatorio de possiveis vazamentos</title>
<style>
body {{
    font-family: Arial, sans-serif;
    margin: 24px;
    background: #f5f5f5;
    color: #222;
}}
article {{
    background: #fff;
    border: 1px solid #ddd;
    border-radius: 6px;
    margin: 0 0 16px;
    padding: 12px;
}}
h1, h2 {{
    margin: 0 0 8px;
}}
h2 {{
    font-size: 16px;
}}
.images {{
    display: flex;
    gap: 12px;
    flex-wrap: wrap;
}}
figure {{
    margin: 0;
}}
img {{
    max-width: 320px;
    max-height: 220px;
    border: 1px solid #ccc;
}}
figcaption, .scores, .summary {{
    color: #555;
    font-size: 13px;
}}
</style>
</head>
<body>
<h1>Relatorio de possiveis vazamentos</h1>
<p class="summary">{html.escape(summary)}</p>
{''.join(rows)}
</body>
</html>
"""

    html_file.write_text(page, encoding="utf-8")

    return html_file


def audit_processed_only(processed_file, output_dir, args):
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
        leave=False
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

    capture.release()

    return findings


def audit_pair(original_file, processed_file, output_dir, args):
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
        leave=False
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

    original.release()
    processed.release()

    return findings


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "input",
        help="Video original, ou video processado com --processed-only"
    )
    parser.add_argument(
        "processed",
        nargs="?",
        default=None,
        help="Video processado"
    )
    parser.add_argument(
        "--processed-only",
        action="store_true",
        help="Procura rostos detectaveis apenas no video processado"
    )
    parser.add_argument(
        "--output-dir",
        default=DEFAULT_OUTPUT_DIR,
        help="Pasta para salvar CSV, HTML e miniaturas"
    )
    parser.add_argument(
        "--every",
        type=int,
        default=1,
        help="Analisa um frame a cada N frames"
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=DEFAULT_CONFIDENCE,
        help="Confianca do detector; menor encontra mais suspeitas"
    )
    parser.add_argument(
        "--detect-max-side",
        type=int,
        default=DEFAULT_DETECT_MAX_SIDE,
        help="Maior lado usado na deteccao"
    )
    parser.add_argument(
        "--max-findings",
        type=int,
        default=300,
        help="Limite de suspeitas salvas"
    )
    parser.add_argument(
        "--crop-padding",
        type=float,
        default=0.35,
        help="Margem ao redor da caixa detectada no relatorio"
    )
    parser.add_argument(
        "--overlap-threshold",
        type=float,
        default=0.12,
        help="Overlap minimo para considerar rosto detectado no processado"
    )
    parser.add_argument(
        "--sharpness-ratio",
        type=float,
        default=0.60,
        help="Ratio de nitidez processado/original considerado suspeito"
    )
    parser.add_argument(
        "--diff-threshold",
        type=float,
        default=14.0,
        help="Diferenca media maxima para considerar parecido demais"
    )
    parser.add_argument(
        "--min-original-sharpness",
        type=float,
        default=20.0,
        help="Nitidez minima do original para comparar blur"
    )
    parser.add_argument(
        "--min-processed-sharpness",
        type=float,
        default=12.0,
        help="Nitidez minima do processado para suspeitar"
    )

    args = parser.parse_args()
    args.every = max(1, int(args.every))
    args.max_findings = max(1, int(args.max_findings))
    args.confidence = clamp_confidence(args.confidence)

    if not args.processed_only and args.processed is None:
        parser.error("informe o video processado ou use --processed-only")

    return args


def main():
    args = parse_args()
    output_dir = unique_output_dir(args.output_dir)

    if args.processed_only:
        findings = audit_processed_only(
            Path(args.input),
            output_dir,
            args
        )
        summary = (
            f"{len(findings)} suspeita(s) encontradas no modo processed-only. "
            "Nesse modo, qualquer rosto ainda detectavel no processado vira suspeita."
        )

    else:
        findings = audit_pair(
            Path(args.input),
            Path(args.processed),
            output_dir,
            args
        )
        summary = (
            f"{len(findings)} suspeita(s) encontradas comparando original e processado. "
            "Revise as miniaturas antes de decidir se houve vazamento real."
        )

    csv_file = write_csv(output_dir, findings)
    html_file = write_html(output_dir, findings, summary)
    print(f"CSV: {csv_file}")
    print(f"HTML: {html_file}")


if __name__ == "__main__":
    main()
