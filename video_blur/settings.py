"""Modelos e parâmetros padrão de processamento."""

from pathlib import Path


MODEL_DIR = Path(__file__).resolve().parent / "models"
MODEL = str(MODEL_DIR / "face_detection_yunet_2026may.onnx")
FACE_RECOGNITION_MODEL_NAMES = (
    "face_recognition_sface_2021dec.onnx",
    "face_recognition_sface_2021dec_int8.onnx",
    "face_recognition_sface_2021dec_int8bq.onnx"
)
FACE_RECOGNITION_MODEL = next(
    (
        str(MODEL_DIR / model_name)
        for model_name in FACE_RECOGNITION_MODEL_NAMES
        if (MODEL_DIR / model_name).exists()
    ),
    None
)

# Maior dimensão da imagem usada pela IA/tracking.
# Seu 1080x1920 vira aproximadamente 360x640.
DETECTION_MAX_SIDE = 640

# Roda YuNet novamente a cada N frames.
# 10 em ~30 FPS = cerca de 3 detecções por segundo.
DETECT_EVERY = 10

# Quanto menor, mais agressivo o detector.
CONFIDENCE = 0.55

# Quanto aumentar a região borrada ao redor do rosto.
PADDING = 0.45

# Reduz a região do rosto antes de borrar; é muito mais rápido
# do que aplicar GaussianBlur grande direto no frame original.
BLUR_DOWNSCALE = 12

# Evita piscadas de um frame quando detector/tracker perdem o rosto
# por pose, olhos fechados ou movimento rapido.
HOLD_LAST_BOX_FRAMES = 8

# Para uma pessoa dificil: segura a ultima mascara manual por mais tempo.
MANUAL_HOLD_FRAMES = 45
SELECT_MAX_SIDE = 960

# Similaridade usada para identificar a mesma pessoa.
# SFace usa uma escala diferente do fallback visual.
SFACE_GROUP_THRESHOLD = 0.40
SFACE_MATCH_THRESHOLD = 0.36
FALLBACK_FACE_GROUP_THRESHOLD = 0.62
FALLBACK_FACE_MATCH_THRESHOLD = 0.58
FACE_GROUP_THRESHOLD = (
    SFACE_GROUP_THRESHOLD
    if FACE_RECOGNITION_MODEL is not None
    else FALLBACK_FACE_GROUP_THRESHOLD
)
FACE_MATCH_THRESHOLD = (
    SFACE_MATCH_THRESHOLD
    if FACE_RECOGNITION_MODEL is not None
    else FALLBACK_FACE_MATCH_THRESHOLD
)
FACE_DESCRIPTOR_SIZE = 64
