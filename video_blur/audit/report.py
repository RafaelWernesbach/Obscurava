"""Exportação de evidências em imagens, CSV e HTML."""

import csv
import html
import time
from pathlib import Path

import cv2

from .metrics import crop


def unique_output_dir(base_dir):
    base_path = Path(base_dir)

    if not base_path.exists():
        base_path.mkdir(parents=True)
        return base_path

    suffix = time.strftime("%Y%m%d_%H%M%S")
    output_path = base_path.with_name(f"{base_path.name}_{suffix}")
    output_path.mkdir(parents=True)

    return output_path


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
