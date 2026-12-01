"""Atalho para executar a ferramenta a partir do repositório."""

from video_blur.cli.audit import main
from video_blur.audit.scan import audit_pair as audit_pair
from video_blur.audit.scan import audit_processed_only as audit_processed_only


if __name__ == "__main__":
    main()
