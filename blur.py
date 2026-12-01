"""Atalho para executar a ferramenta a partir do repositório."""

from video_blur.cli.video import main
from video_blur.errors import ProcessingCancelled as ProcessingCancelled
from video_blur.video import process_video as process_video


if __name__ == "__main__":
    main()
