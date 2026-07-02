"""Carga configuración desde config.yaml y variables de entorno."""

from __future__ import annotations

import os
from pathlib import Path

import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")


def _load_yaml() -> dict:
    config_path = ROOT / "config.yaml"
    with open(config_path, encoding="utf-8") as f:
        return yaml.safe_load(f)


_cfg = _load_yaml()

MODELO = _cfg.get("modelo", "yolo12m.pt")
IMGSZ = int(_cfg.get("imgsz", 1280))
CONF = float(_cfg.get("conf", 0.45))
IOU = float(_cfg.get("iou", 0.5))
CLASE_PERSONA = int(_cfg.get("clase_persona", 0))
TRACKER = _cfg.get("tracker", "bytetrack.yaml")
PERSIST_TRACKING = bool(_cfg.get("persist_tracking", True))
FRAMES_CONFIRMACION = int(_cfg.get("frames_confirmacion", 3))
CONF_MINIMA_ALERTA = float(_cfg.get("conf_minima_alerta", 0.55))
FRAMES_MOSTRAR_ID = int(_cfg.get("frames_mostrar_id", 1))
MOSTRAR_METRICAS = bool(_cfg.get("mostrar_metricas", True))
GUARDAR_REPORTE_SESION = bool(_cfg.get("guardar_reporte_sesion", True))
REPORTE_DIR = ROOT / _cfg.get("reporte_dir", "reportes")
EVAL_DATASET = _cfg.get("eval_dataset", "coco8.yaml")
EVAL_SPLIT = _cfg.get("eval_split", "val")

REID_HABILITADO = bool(_cfg.get("reid_habilitado", True))
REID_UMBRAL = float(_cfg.get("reid_umbral_similitud", 0.42))
REID_MARGEN = float(_cfg.get("reid_margen_segundo", 0.06))
REID_PERSISTIR = bool(_cfg.get("reid_persistir_identidades", True))
REID_ARCHIVO = ROOT / _cfg.get("reid_archivo", "identidades/personas.json")
REID_MAX_EMBEDDINGS = int(_cfg.get("face_max_embeddings", 8))

FACE_MODEL = _cfg.get("face_model", "buffalo_l")
FACE_DET_THRESH = float(_cfg.get("face_det_thresh", 0.5))
FACE_MIN_DET_SCORE = float(_cfg.get("face_min_det_score", 0.45))
FACE_MIN_SIZE = int(_cfg.get("face_min_size", 36))
FACE_MODELS_ROOT = ROOT / _cfg.get("face_models_dir", "modelos_insightface")

TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN", "")
CHAT_ID = os.getenv("CHAT_ID", "")

_origen = os.getenv("ORIGEN_CAMARA", "0")
ORIGEN_CAMARA = int(_origen) if _origen.isdigit() else _origen
