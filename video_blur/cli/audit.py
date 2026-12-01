"""Comando para gerar relatórios de auditoria."""

import argparse
from pathlib import Path

from ..audit.report import unique_output_dir, write_csv, write_html
from ..audit.scan import audit_pair, audit_processed_only
from ..detection import clamp_confidence

DEFAULT_OUTPUT_DIR = "audit_report"
DEFAULT_CONFIDENCE = 0.25
DEFAULT_DETECT_MAX_SIDE = 960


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
