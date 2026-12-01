"""Atalho para executar a ferramenta a partir do repositório."""

from video_blur.studio.server import main


def __getattr__(name):
    if name == "BlurGui":
        from video_blur.gui.app import BlurGui

        return BlurGui
    raise AttributeError(name)


if __name__ == "__main__":
    main()
