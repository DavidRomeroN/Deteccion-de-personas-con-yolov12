"""
Sistema residencial — Zona pruebas
Registro guiado multi-pose | Detección multi-persona
Reconocimiento: rostro + cuerpo (ReID) + esqueleto → funciona con distinta ropa
"""

from __future__ import annotations

import json
import os
import platform
import threading
import time
import tkinter as tk
import urllib.request
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from tkinter import messagebox, ttk

import cv2
import numpy as np
import yaml
from dotenv import load_dotenv
from ultralytics import YOLO

from face_embedder import FaceEmbedder, orientacion_desde_landmarks

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")
with open(ROOT / "config.yaml", encoding="utf-8") as f:
    CFG = yaml.safe_load(f)

MODELO = CFG.get("modelo", "yolo12s.pt")
IMGSZ = int(CFG.get("imgsz", 416))
CONF = float(CFG.get("conf", 0.32))
IOU = float(CFG.get("iou", 0.45))
HALF = bool(CFG.get("half", True))
MAX_PERSONAS = int(CFG.get("max_personas", 8))
YOLO_ESCALA = float(CFG.get("yolo_escala_inferencia", 0.6))
YOLO_CADA_N = int(CFG.get("yolo_cada_n_frames", 2))
REGISTRO_YOLO_CADA_N = int(CFG.get("registro_yolo_cada_n_frames", 3))
UMBRAL_ROSTRO = float(CFG.get("umbral_rostro", 0.42))
UMBRAL_REID = float(CFG.get("umbral_reid", 0.62))
UMBRAL_ESQ = float(CFG.get("umbral_esqueleto", 0.75))
UMBRAL_FUSION = float(CFG.get("umbral_fusion", 0.55))
UMBRAL_FUSION_CUERPO = float(CFG.get("umbral_fusion_cuerpo", 0.62))
MARGEN_SEGUNDO = float(CFG.get("margen_segundo", 0.06))
EXIGIR_ROSTRO = bool(CFG.get("exigir_rostro_si_visible", True))
PESO_R = float(CFG.get("peso_rostro", 1.0))
PESO_D = float(CFG.get("peso_reid", 0.95))
PESO_S = float(CFG.get("peso_esqueleto", 0.90))
MUESTRAS_POSE = int(CFG.get("muestras_por_pose", 5))
INTERVALO_CAP = float(CFG.get("intervalo_captura_seg", 0.25))
CADA_N_FRAMES = int(CFG.get("cada_n_frames_reconocer", 10))
ORIENT_ESTABLE = int(CFG.get("orientacion_estable_frames", 4))
ALERTA_WHATSAPP = bool(CFG.get("alerta_whatsapp", True))
ALERTA_COOLDOWN = int(CFG.get("alerta_cooldown_seg", 180))
ALERTA_CONFIRMAR = int(CFG.get("alerta_confirmar_frames", 4))
CAPTURAS_DIR = ROOT / CFG.get("capturas_dir", "capturas")
GUARDAR_CAPTURA_LOCAL = bool(CFG.get("alerta_guardar_local", True))
RECON_DEBUG = bool(CFG.get("recon_debug", False))
REGISTRO_PATH = ROOT / CFG.get("registro_archivo", "registrados/personas.json")
MODELOS_DIR = ROOT / CFG.get("modelos_dir", "modelos")
FACE_MODEL = CFG.get("face_model", "buffalo_l")
FACE_DET_THRESH = float(CFG.get("face_det_thresh", 0.5))
FACE_MIN_DET_SCORE = float(CFG.get("face_min_det_score", 0.45))
FACE_MIN_SIZE = int(CFG.get("face_min_size", 36))
FACE_DET_SIZE = int(CFG.get("face_det_size", 320))
FACE_MAX_CROP = int(CFG.get("face_max_crop", 384))
FACE_MIN_AREA_RATIO = float(CFG.get("face_min_area_ratio", 0.012))
FACE_MODELS_ROOT = ROOT / CFG.get("face_models_dir", "modelos_insightface")
ARCFACE_DIM = int(CFG.get("arcface_dim", 512))
RECON_CONFIRMAR = int(CFG.get("reconocer_confirmar_frames", 3))
CLAVES_ROSTRO = frozenset({"rostro_frente", "rostro_perfil_izq", "rostro_perfil_der"})
CLAVES_CUERPO = frozenset({"cuerpo_frente", "cuerpo_perfil", "cuerpo_espalda"})
ORI_CARA_A_CUERPO = {"frente": "frente", "izquierdo": "perfil", "derecho": "perfil"}
_origen_env = os.getenv("ORIGEN_CAMARA", str(CFG.get("camara", 0)))
CAMARA: int | str = int(_origen_env) if str(_origen_env).isdigit() else _origen_env

POSE_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
)

COLOR_OK = (0, 255, 0)
COLOR_ACTUAL = (0, 220, 255)
COLOR_PEND = (120, 120, 120)
COLOR_CONOCIDO = (255, 255, 0)
COLOR_DESCONOCIDO = (0, 0, 255)

PASOS_REGISTRO = [
    {"id": "rostro_frente", "titulo": "Rostro FRONTAL", "instruccion": "Mira directo a la camara.", "tipo": "rostro", "orientacion": "frente"},
    {"id": "rostro_perfil_izq", "titulo": "Perfil IZQUIERDO", "instruccion": "Gira la cabeza a tu izquierda.", "tipo": "rostro", "orientacion": "izquierdo"},
    {"id": "rostro_perfil_der", "titulo": "Perfil DERECHO", "instruccion": "Gira la cabeza a tu derecha.", "tipo": "rostro", "orientacion": "derecho"},
    {"id": "cuerpo_frente", "titulo": "Cuerpo COMPLETO frente", "instruccion": "Cuerpo entero de frente. Cualquier ropa.", "tipo": "cuerpo", "orientacion": "frente", "min_ratio": 0.22},
    {"id": "cuerpo_perfil", "titulo": "Cuerpo PERFIL", "instruccion": "Cuerpo entero de lado.", "tipo": "cuerpo", "orientacion": "perfil", "min_ratio": 0.20},
]


def _backend_cam() -> int:
    return cv2.CAP_DSHOW if platform.system() == "Windows" else cv2.CAP_ANY


def listar_camaras(n: int = 5) -> list[int]:
    """Igual que proyecto principal: prueba indices 0..n y devuelve los que abren."""
    ok: list[int] = []
    for i in range(n):
        cap = cv2.VideoCapture(i, _backend_cam())
        if cap.isOpened() and cap.read()[0]:
            ok.append(i)
        cap.release()
    return ok


def _abrir_indice(origen: int | str) -> cv2.VideoCapture:
    if isinstance(origen, str) and not str(origen).isdigit():
        return cv2.VideoCapture(origen)
    if isinstance(origen, str):
        origen = int(origen)
    cap = cv2.VideoCapture(origen, _backend_cam())
    if cap.isOpened():
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    return cap


def abrir_camara(idx=None) -> cv2.VideoCapture:
    """Misma logica que proyecto ia YOLO V12/app.py."""
    if idx is None:
        idx = CAMARA
    if isinstance(idx, str) and not str(idx).isdigit():
        return _abrir_indice(idx)

    disponibles = listar_camaras()
    origen = int(idx)
    if disponibles:
        if origen not in disponibles:
            print(f"[AVISO] Camara #{origen} no disponible. Detectadas: {disponibles}. Usando #{disponibles[0]}")
            origen = disponibles[0]
    else:
        print(f"[AVISO] Sin camaras detectadas; intentando #{origen}")

    cap = _abrir_indice(origen)
    if cap.isOpened():
        print(f"[INFO] Camara activa: #{origen}")
    else:
        print(f"[ERROR] No se pudo abrir camara #{origen}")
    return cap


def _frame_valido(frame: np.ndarray | None, umbral: float = 5.0) -> bool:
    return frame is not None and frame.size > 0 and float(np.mean(frame)) > umbral


def _descargar(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        print(f"Descargando {dest.name}...")
        urllib.request.urlretrieve(url, dest)


def leer_frame(cam, descartar: int = 1) -> tuple[bool, np.ndarray | None]:
    ret, frame = False, None
    for _ in range(max(1, descartar)):
        ret, frame = cam.read()
        if not ret:
            break
    for _ in range(6):
        if ret and frame is not None and frame.size > 0:
            return True, frame
        time.sleep(0.04)
        ret, frame = cam.read()
    return bool(ret and frame is not None), frame


def _preview_camara(cap: cv2.VideoCapture, ventana: str, mensaje: str = "Iniciando camara...") -> bool:
    """Muestra la camara de inmediato mientras cargan los modelos."""
    for i in range(50):
        ret, frame = leer_frame(cap, 1)
        if not ret or frame is None:
            time.sleep(0.05)
            continue
        vista = frame.copy()
        cv2.putText(
            vista, mensaje, (16, 40),
            cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 220, 255), 2, cv2.LINE_AA,
        )
        cv2.imshow(ventana, vista)
        if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
            return False
        if i >= 2 and _frame_valido(frame):
            return True
    return False


def dibujar_marco(frame, x1, y1, x2, y2, texto: str, color, *, rapido: bool = False):
    h, w = frame.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    if x2 <= x1 or y2 <= y1:
        return
    grosor = 2 if rapido else 3
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, grosor)
    if rapido:
        cv2.putText(frame, texto, (x1 + 4, max(18, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
        return
    overlay = frame.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)
    cv2.addWeighted(overlay, 0.12, frame, 0.88, 0, frame)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
    largo = max(14, int((x2 - x1) * 0.1))
    for a, b, c in [
        ((x1, y1), (x1 + largo, y1), (x1, y1 + largo)),
        ((x2, y1), (x2 - largo, y1), (x2, y1 + largo)),
        ((x1, y2), (x1 + largo, y2), (x1, y2 - largo)),
        ((x2, y2), (x2 - largo, y2), (x2, y2 - largo)),
    ]:
        cv2.line(frame, a, b, color, 4, cv2.LINE_AA)
        cv2.line(frame, a, c, color, 4, cv2.LINE_AA)
    escala, g = 0.58, 2
    (tw, th), baseline = cv2.getTextSize(texto, cv2.FONT_HERSHEY_DUPLEX, escala, g)
    ty = max(0, y1 - th - baseline - 10)
    cv2.rectangle(frame, (x1, ty), (x1 + tw + 14, y1), (15, 15, 15), -1)
    cv2.rectangle(frame, (x1, ty), (x1 + tw + 14, y1), color, 2)
    cv2.putText(frame, texto, (x1 + 7, y1 - 6), cv2.FONT_HERSHEY_DUPLEX, escala, color, g, cv2.LINE_AA)


def _hud_barra(frame, titulo: str, stats: str) -> None:
    h, w = frame.shape[:2]
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 50), (18, 18, 18), -1)
    cv2.addWeighted(overlay, 0.78, frame, 0.22, 0, frame)
    cv2.line(frame, (0, 50), (w, 50), COLOR_ACTUAL, 1)
    cv2.putText(frame, titulo, (12, 22), cv2.FONT_HERSHEY_DUPLEX, 0.5, COLOR_ACTUAL, 1, cv2.LINE_AA)
    cv2.putText(frame, stats, (12, 42), cv2.FONT_HERSHEY_DUPLEX, 0.4, (190, 190, 190), 1, cv2.LINE_AA)


def _barra_inferior(frame, texto: str) -> None:
    h, w = frame.shape[:2]
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, h - 26), (w, h), (18, 18, 18), -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)
    cv2.putText(frame, texto, (12, h - 8), cv2.FONT_HERSHEY_DUPLEX, 0.38, (150, 150, 150), 1, cv2.LINE_AA)


def _norm(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    return v / n if n > 1e-8 else v


def _promediar(vectores: list[np.ndarray]) -> np.ndarray:
    return _norm(np.mean(vectores, axis=0))


def _sim(a: np.ndarray, b: np.ndarray) -> float | None:
    va = np.asarray(a, dtype=np.float32).flatten()
    vb = np.asarray(b, dtype=np.float32).flatten()
    if va.shape != vb.shape:
        return None
    return float(np.dot(_norm(va), _norm(vb)))


# =============================================================================
# Persona — plantillas multi-modal (no depende del color de ropa)
# =============================================================================
@dataclass
class Persona:
    id: str
    nombre: str
    apellidos: str
    registrado: str
    rostros: dict[str, list[float]] = field(default_factory=dict)
    reid_cuerpos: dict[str, list[float]] = field(default_factory=dict)
    esqueletos: dict[str, list[float]] = field(default_factory=dict)
    cuerpos: dict[str, list[float]] = field(default_factory=dict)  # legacy
    encoding: list[float] = field(default_factory=list)

    @property
    def nombre_completo(self) -> str:
        return f"{self.nombre} {self.apellidos}".strip()


class Registro:
    def __init__(self):
        self.personas: dict[str, Persona] = {}
        self._contador = 0
        if REGISTRO_PATH.exists():
            self._cargar()

    def _cargar(self) -> None:
        with open(REGISTRO_PATH, encoding="utf-8") as f:
            data = json.load(f)
        legacy = 0
        sin_rostro_valido: list[str] = []
        for item in data.get("personas", []):
            if "rostros" not in item and item.get("encoding"):
                item["rostros"] = {"rostro_frente": item["encoding"]}
            for k in ("rostros", "reid_cuerpos", "esqueletos", "cuerpos"):
                item.setdefault(k, {})
            rostros_validos = 0
            for k, emb in item.get("rostros", {}).items():
                if k not in CLAVES_ROSTRO or not emb:
                    continue
                if len(emb) != ARCFACE_DIM:
                    legacy += 1
                else:
                    rostros_validos += 1
            if rostros_validos == 0:
                nombre = f"{item.get('nombre', '')} {item.get('apellidos', '')}".strip()
                sin_rostro_valido.append(nombre or item.get("id", "?"))
            p = Persona(**{k: v for k, v in item.items() if k in Persona.__dataclass_fields__})
            self.personas[p.id] = p
            self._contador = max(self._contador, int(p.id.split("-")[-1]))
        if legacy:
            print(
                f"[AVISO] {legacy} plantilla(s) facial(es) antigua(s) (128D). "
                f"Re-registra con ArcFace ({ARCFACE_DIM}D) para mejor precision."
            )
        if sin_rostro_valido:
            print(
                "[AVISO] Sin rostro ArcFace valido — re-registra: "
                + ", ".join(sin_rostro_valido)
            )

    def guardar(self) -> None:
        REGISTRO_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(REGISTRO_PATH, "w", encoding="utf-8") as f:
            json.dump(
                {"actualizado": datetime.now().isoformat(timespec="seconds"),
                 "personas": [asdict(p) for p in self.personas.values()]},
                f, indent=2, ensure_ascii=False,
            )

    def nuevo_id(self) -> str:
        self._contador += 1
        return f"REG-{self._contador:04d}"

    def agregar_completo(
        self, nombre: str, apellidos: str,
        rostros: dict[str, np.ndarray],
        reid_cuerpos: dict[str, np.ndarray],
        esqueletos: dict[str, np.ndarray],
    ) -> Persona:
        pid = self.nuevo_id()
        tolist = lambda d: {k: _norm(v).tolist() for k, v in d.items()}
        p = Persona(
            id=pid, nombre=nombre.strip(), apellidos=apellidos.strip(),
            registrado=datetime.now().isoformat(timespec="seconds"),
            rostros=tolist(rostros), reid_cuerpos=tolist(reid_cuerpos),
            esqueletos=tolist(esqueletos),
            encoding=tolist(rostros).get("rostro_frente", []),
        )
        self.personas[pid] = p
        self.guardar()
        return p

    def _sims_compatibles(self, vec: np.ndarray, embeddings: list) -> list[float]:
        sims: list[float] = []
        for e in embeddings:
            s = _sim(vec, np.array(e, dtype=np.float32))
            if s is not None:
                sims.append(s)
        return sims

    def _max_sim_tipo(self, p: Persona, vec: np.ndarray, tipo: str, claves: list[str] | None = None) -> float:
        if tipo == "rostro":
            fuente = {k: v for k, v in p.rostros.items() if k in CLAVES_ROSTRO}
        elif tipo == "reid":
            fuente = {k: v for k, v in p.reid_cuerpos.items() if k in CLAVES_CUERPO}
        elif tipo == "esq":
            fuente = {k: v for k, v in p.esqueletos.items() if k in CLAVES_CUERPO}
        else:
            fuente = {}
        if not fuente:
            return 0.0
        if claves:
            vals = [fuente[k] for k in claves if k in fuente]
            if vals:
                sims = self._sims_compatibles(vec, vals)
                return max(sims) if sims else 0.0
        sims = self._sims_compatibles(vec, list(fuente.values()))
        return max(sims) if sims else 0.0

    def _max_sim_rostro(self, p: Persona, vec: np.ndarray, ori_cara: str | None = None) -> float:
        clave_pose = {
            "frente": "rostro_frente",
            "izquierdo": "rostro_perfil_izq",
            "derecho": "rostro_perfil_der",
        }.get(ori_cara or "")
        base = self._max_sim_tipo(p, vec, "rostro")
        if clave_pose and clave_pose in p.rostros:
            s_pose = _sim(vec, np.array(p.rostros[clave_pose], dtype=np.float32))
            if s_pose is not None:
                base = max(base, min(1.0, s_pose + 0.03))
        return base

    def _tiene_esq(self, p: Persona) -> bool:
        return any(k in CLAVES_CUERPO and v for k, v in p.esqueletos.items())

    def mejor_similitud(
        self,
        feat_r: np.ndarray | None,
        feat_reid: np.ndarray | None,
        hay_rostro: bool,
    ) -> tuple[str, float, str]:
        """Devuelve mejor candidato aunque no supere umbral (para debug en pantalla)."""
        mejor_nombre, mejor_sim, mejor_det = "", 0.0, ""
        for p in self.personas.values():
            sr = self._max_sim_rostro(p, feat_r) if feat_r is not None else 0.0
            sd = self._max_sim_tipo(p, feat_reid, "reid") if feat_reid is not None else 0.0
            if hay_rostro and sr > 0:
                sim, det = sr, f"R{sr:.0%}"
            elif sd > 0:
                sim, det = sd, f"C{sd:.0%}"
            else:
                continue
            if sim > mejor_sim:
                mejor_sim, mejor_nombre, mejor_det = sim, p.nombre_completo, det
        return mejor_nombre, mejor_sim, mejor_det

    def identificar_fusion(
        self,
        feat_r: np.ndarray | None,
        feat_reid: np.ndarray | None,
        feat_esq: np.ndarray | None,
        ori_cuerpo: str | None = None,
        hay_rostro: bool = False,
        ori_cara: str | None = None,
    ) -> tuple[Persona | None, float, str]:
        """Rostro obligatorio si es visible; cuerpo solo sin cara."""
        claves_cuerpo = {
            "frente": ["cuerpo_frente", "rostro_frente"],
            "perfil": ["cuerpo_perfil", "rostro_perfil_izq", "rostro_perfil_der"],
            "espalda": ["cuerpo_espalda"],
        }.get(ori_cuerpo or "", [])

        candidatos: list[tuple[float, Persona, float, float, float]] = []
        for p in self.personas.values():
            sr = self._max_sim_rostro(p, feat_r, ori_cara) if feat_r is not None else 0.0
            sd = self._max_sim_tipo(p, feat_reid, "reid", claves_cuerpo or None) if feat_reid is not None else 0.0
            ss = self._max_sim_tipo(p, feat_esq, "esq", claves_cuerpo or None) if feat_esq is not None else 0.0
            tiene_esq = self._tiene_esq(p)

            if hay_rostro and EXIGIR_ROSTRO and sr >= UMBRAL_ROSTRO:
                score = sr
                if sd >= UMBRAL_REID:
                    score += 0.03
                if tiene_esq and ss >= UMBRAL_ESQ:
                    score += 0.02
                score = min(1.0, score)
                umbral = UMBRAL_ROSTRO
            elif feat_r is not None and sr >= UMBRAL_ROSTRO:
                score = sr
                if sd >= UMBRAL_REID:
                    score += 0.03
                if tiene_esq and ss >= UMBRAL_ESQ:
                    score += 0.02
                score = min(1.0, score)
                umbral = UMBRAL_ROSTRO
            else:
                cuerpo_ok = sd >= UMBRAL_REID
                if feat_esq is not None and tiene_esq:
                    cuerpo_ok = sd >= UMBRAL_REID and ss >= UMBRAL_ESQ
                elif feat_reid is None:
                    continue
                if ori_cuerpo == "espalda" and feat_esq is not None and tiene_esq:
                    cuerpo_ok = sd >= UMBRAL_REID and ss >= UMBRAL_ESQ * 0.90
                if not cuerpo_ok:
                    continue
                if feat_esq is not None and tiene_esq:
                    score = (sd * PESO_D + ss * PESO_S) / (PESO_D + PESO_S)
                else:
                    score = sd
                umbral = UMBRAL_FUSION_CUERPO

            if score >= umbral:
                candidatos.append((score, p, sr, sd, ss))

        if not candidatos:
            return None, 0.0, ""

        candidatos.sort(key=lambda x: x[0], reverse=True)
        score, mejor_p, sr, sd, ss = candidatos[0]

        if len(candidatos) > 1:
            segundo_p = candidatos[1][1]
            if segundo_p.id != mejor_p.id and (score - candidatos[1][0]) < MARGEN_SEGUNDO:
                return None, score, "ambiguo"

        partes = []
        if sr > 0.3:
            partes.append(f"R{sr:.0%}")
        if sd > 0.3:
            partes.append(f"C{sd:.0%}")
        if ss > 0.3:
            partes.append(f"S{ss:.0%}")
        return mejor_p, score, "+".join(partes)


# =============================================================================
# Motores
# =============================================================================
class MotorRostro:
    """RetinaFace + ArcFace (InsightFace buffalo_l) para registro y detección."""

    def __init__(self):
        self._face = FaceEmbedder(
            model_name=FACE_MODEL,
            det_thresh=FACE_DET_THRESH,
            min_det_score=FACE_MIN_DET_SCORE,
            min_face_size=FACE_MIN_SIZE,
            det_size=(FACE_DET_SIZE, FACE_DET_SIZE),
            max_crop_side=FACE_MAX_CROP,
            models_root=FACE_MODELS_ROOT,
        )

    @staticmethod
    def orientacion(cara: np.ndarray) -> str:
        if cara is not None and cara.shape == (5, 2):
            return orientacion_desde_landmarks(cara)
        return "frente"

    def analizar(self, frame):
        result = self._face.analyze_frame(frame)
        if result is None:
            return None, None, None
        x1, y1, x2, y2 = result.bbox
        return result.embedding, result.kps, (x1, y1, x2 - x1, y2 - y1)

    def en_bbox(self, frame, bbox):
        result = self._face.analyze_in_bbox(
            frame, bbox, min_area_ratio=FACE_MIN_AREA_RATIO,
        )
        if result is None:
            return None, None
        return result.embedding, result.kps


class MotorReID:
    """Embedding de cuerpo (forma/proporciones) — menos sensible a color de ropa."""

    def __init__(self):
        self._model = None
        self._tf = None
        self._dev = "cpu"

    def _init(self):
        if self._model:
            return
        import torch
        import torchvision.transforms as T
        from torchvision.models import ResNet18_Weights, resnet18
        self._model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        self._model.fc = torch.nn.Identity()
        self._model.eval()
        self._dev = "cuda" if torch.cuda.is_available() else "cpu"
        self._model.to(self._dev)
        self._tf = T.Compose([
            T.ToPILImage(), T.Resize((256, 128)), T.ToTensor(),
            T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

    def extraer(self, crop: np.ndarray) -> np.ndarray | None:
        import torch
        if crop.size == 0 or crop.shape[0] < 40 or crop.shape[1] < 20:
            return None
        self._init()
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        t = self._tf(rgb).unsqueeze(0).to(self._dev)
        with torch.no_grad():
            f = self._model(t).cpu().numpy().flatten()
        return _norm(f)


class MotorEsqueleto:
    """Pose MediaPipe Tasks API — robusto a cambio de ropa (compatible mp >= 0.10.31)."""

    def __init__(self):
        from mediapipe import Image, ImageFormat
        from mediapipe.tasks import python as mp_tasks
        from mediapipe.tasks.python import vision

        self._Image = Image
        self._ImageFormat = ImageFormat
        modelo = MODELOS_DIR / "pose_landmarker_lite.task"
        _descargar(POSE_URL, modelo)
        opts = vision.PoseLandmarkerOptions(
            base_options=mp_tasks.BaseOptions(model_asset_path=str(modelo)),
            running_mode=vision.RunningMode.IMAGE,
            num_poses=1,
            min_pose_detection_confidence=0.45,
            min_pose_presence_confidence=0.45,
            min_tracking_confidence=0.45,
        )
        self._landmarker = vision.PoseLandmarker.create_from_options(opts)

    def _puntos(self, crop: np.ndarray) -> np.ndarray | None:
        if crop.size == 0:
            return None
        rgb = np.ascontiguousarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
        mp_img = self._Image(image_format=self._ImageFormat.SRGB, data=rgb)
        res = self._landmarker.detect(mp_img)
        if not res.pose_landmarks:
            return None
        return np.array([[lm.x, lm.y, lm.z] for lm in res.pose_landmarks[0]], dtype=np.float32)

    @staticmethod
    def orientacion_cuerpo(pts: np.ndarray, hay_rostro: bool) -> str:
        """Clasifica frente / perfil / espalda según hombros, cadera y nariz."""
        hombro_i, hombro_d = pts[11], pts[12]
        cadera_i, cadera_d = pts[23], pts[24]
        nariz = pts[0]

        ancho_h = abs(hombro_i[0] - hombro_d[0])
        alto = abs((hombro_i[1] + hombro_d[1]) / 2 - (cadera_i[1] + cadera_d[1])) + 1e-6
        centro_h = (hombro_i[0] + hombro_d[0]) / 2
        nariz_off = abs(nariz[0] - centro_h) / (ancho_h + 1e-6)
        profundidad = abs(hombro_i[2] - hombro_d[2])

        if not hay_rostro and ancho_h > 0.12 and nariz[2] > min(hombro_i[2], hombro_d[2]) + 0.06:
            return "espalda"
        if not hay_rostro and ancho_h < 0.13:
            return "espalda"

        if ancho_h / alto > 0.42 and nariz_off < 0.20 and profundidad < 0.06:
            return "frente"
        if ancho_h < 0.15 or profundidad > 0.05 or nariz_off > 0.30:
            return "perfil"
        if hay_rostro and nariz_off < 0.25:
            return "frente"
        return "perfil"

    def orientacion(self, crop: np.ndarray, hay_rostro: bool = False) -> str | None:
        pts = self._puntos(crop)
        if pts is None:
            return None
        return self.orientacion_cuerpo(pts, hay_rostro)

    def analizar(self, crop: np.ndarray, hay_rostro: bool = False) -> tuple[np.ndarray | None, str | None]:
        """Una sola pasada MediaPipe: embedding + orientación."""
        pts = self._puntos(crop)
        if pts is None:
            return None, None
        ori = self.orientacion_cuerpo(pts, hay_rostro)
        hombros = (pts[11] + pts[12]) / 2
        cadera = (pts[23] + pts[24]) / 2
        centro = (hombros + cadera) / 2
        escala = np.linalg.norm(pts[11] - pts[12]) + 1e-6
        feat = _norm(((pts - centro) / escala).flatten())
        return feat, ori

    def extraer(self, crop: np.ndarray) -> np.ndarray | None:
        feat, _ = self.analizar(crop)
        return feat

    def cerrar(self):
        self._landmarker.close()


class MotorYOLO:
    def __init__(self):
        self.modelo: YOLO | None = None
        try:
            import torch
            self.device = 0 if torch.cuda.is_available() else "cpu"
            self.half = HALF and torch.cuda.is_available()
        except ImportError:
            self.device, self.half = "cpu", False

    def _m(self) -> YOLO:
        if self.modelo is None:
            print(f"Cargando {MODELO}...")
            self.modelo = YOLO(MODELO)
        return self.modelo

    def detectar_todas(self, frame) -> list[tuple[list[float], float]]:
        fh, fw = frame.shape[:2]
        area_f = fh * fw
        escala = YOLO_ESCALA if 0.4 <= YOLO_ESCALA < 1.0 else 1.0
        infer = frame
        inv = 1.0
        if escala < 1.0:
            infer = cv2.resize(
                frame,
                (int(fw * escala), int(fh * escala)),
                interpolation=cv2.INTER_LINEAR,
            )
            inv = 1.0 / escala
        results = self._m().predict(
            infer, classes=[0], conf=CONF, iou=IOU, imgsz=IMGSZ,
            device=self.device, half=self.half, verbose=False,
        )
        personas: list[tuple[list[float], float]] = []
        for r in results:
            if r.boxes is None:
                continue
            for box, c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist()):
                x1, y1, x2, y2 = (v * inv for v in box)
                if (x2 - x1) * (y2 - y1) / area_f < 0.015:
                    continue
                personas.append(([x1, y1, x2, y2], float(c)))
        personas.sort(key=lambda x: (x[0][2] - x[0][0]) * (x[0][3] - x[0][1]), reverse=True)
        return personas[:MAX_PERSONAS]

    @staticmethod
    def crop(frame, box) -> np.ndarray:
        x1, y1, x2, y2 = (int(v) for v in box)
        h, w = frame.shape[:2]
        return frame[max(0, y1):min(h, y2), max(0, x1):min(w, x2)]

    def principal(self, frame):
        todas = self.detectar_todas(frame)
        if not todas:
            return None, 0.0
        fh, fw = frame.shape[:2]
        box, conf = todas[0]
        ratio = (box[2] - box[0]) * (box[3] - box[1]) / (fh * fw)
        return box, ratio


# =============================================================================
# Registro guiado
# =============================================================================
@dataclass
class BufferPaso:
    rostros: list[np.ndarray] = field(default_factory=list)
    reids: list[np.ndarray] = field(default_factory=list)
    esqueletos: list[np.ndarray] = field(default_factory=list)


def _dibujar_panel(frame, nombre, paso_idx, completados, n_cap, valido, msg=""):
    h, w = frame.shape[:2]
    paso = PASOS_REGISTRO[paso_idx]
    _hud_barra(
        frame,
        f"REGISTRO: {nombre}",
        f"Paso {paso_idx + 1}/{len(PASOS_REGISTRO)} — {paso['titulo']}",
    )

    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 52), (w, 118), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
    cv2.putText(frame, paso["instruccion"], (12, 78), cv2.FONT_HERSHEY_DUPLEX, 0.48, (210, 210, 210), 1, cv2.LINE_AA)
    cv2.putText(
        frame, "Tip: registras con cualquier ropa; detecta con otra distinta",
        (12, 102), cv2.FONT_HERSHEY_DUPLEX, 0.38, (140, 190, 140), 1, cv2.LINE_AA,
    )
    if valido:
        cv2.putText(frame, "Capturando muestras...", (12, 128), cv2.FONT_HERSHEY_DUPLEX, 0.45, COLOR_OK, 1, cv2.LINE_AA)

    x0 = w - 290
    cv2.rectangle(frame, (x0, 58), (w - 8, h - 34), (12, 12, 12), -1)
    cv2.rectangle(frame, (x0, 58), (w - 8, h - 34), COLOR_ACTUAL, 2)
    cv2.putText(frame, "CHECKLIST", (x0 + 10, 82), cv2.FONT_HERSHEY_DUPLEX, 0.52, COLOR_ACTUAL, 1, cv2.LINE_AA)
    y = 108
    faltan = []
    for p in PASOS_REGISTRO:
        ok = p["id"] in completados
        activo = p["id"] == paso["id"]
        marca = "OK" if ok else ("..." if activo else "  ")
        color = COLOR_OK if ok else (COLOR_ACTUAL if activo else COLOR_PEND)
        cv2.putText(
            frame, f"[{marca}] {p['titulo'][:24]}", (x0 + 8, y),
            cv2.FONT_HERSHEY_DUPLEX, 0.42, color, 1, cv2.LINE_AA,
        )
        y += 26
        if not ok:
            faltan.append(p["titulo"])
    prog = min(1.0, n_cap / MUESTRAS_POSE)
    bar_w = w - 24 - x0
    cv2.rectangle(frame, (x0 + 10, h - 52), (w - 18, h - 36), (45, 45, 45), -1)
    cv2.rectangle(frame, (x0 + 10, h - 52), (x0 + 10 + int(bar_w * prog), h - 36), COLOR_OK, -1)
    cv2.putText(frame, f"Muestras {n_cap}/{MUESTRAS_POSE}", (x0 + 10, h - 58),
                cv2.FONT_HERSHEY_DUPLEX, 0.4, (175, 175, 175), 1, cv2.LINE_AA)
    if faltan:
        cv2.putText(frame, "Falta: " + ", ".join(faltan[:2]), (12, h - 62),
                    cv2.FONT_HERSHEY_DUPLEX, 0.42, (0, 180, 255), 1, cv2.LINE_AA)
    if msg:
        cv2.putText(frame, msg, (12, h - 88), cv2.FONT_HERSHEY_DUPLEX, 0.48, (0, 140, 255), 1, cv2.LINE_AA)
    _barra_inferior(frame, "Q = cancelar   ESPACIO = saltar paso")


def modo_registro(nombre: str, apellidos: str) -> bool:
    if not nombre.strip():
        messagebox.showerror("Error", "Escribe el nombre.")
        return False

    motor_r: MotorRostro | None = None
    motor_y: MotorYOLO | None = None
    motor_d: MotorReID | None = None
    motor_s: MotorEsqueleto | None = None
    cap = abrir_camara(CAMARA)
    if not cap.isOpened():
        messagebox.showerror("Error", "No se abrio la camara.")
        return False

    ventana = f"Registro: {nombre} {apellidos}"
    cv2.namedWindow(ventana, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(ventana, 960, 540)
    if not _preview_camara(cap, ventana, "Iniciando camara..."):
        cap.release()
        cv2.destroyAllWindows()
        cams = listar_camaras()
        messagebox.showerror(
            "Camara no disponible",
            "No se recibio imagen de la camara.\n\n"
            f"Indices detectados: {cams or 'ninguno'}\n"
            f"Configurado en .env: ORIGEN_CAMARA={CAMARA}\n\n"
            "Prueba cambiar ORIGEN_CAMARA a otro indice (0 o 1).",
        )
        return False

    motor_r = MotorRostro()
    motor_y = MotorYOLO()

    paso_idx = 0
    completados: set[str] = set()
    buf = BufferPaso()
    ultima_cap = 0.0
    t_paso = time.time()
    frame_idx = 0
    box_cache: tuple | None = None

    out_rostros: dict[str, np.ndarray] = {}
    out_reid: dict[str, np.ndarray] = {}
    out_esq: dict[str, np.ndarray] = {}
    ori_estable = 0

    try:
        while paso_idx < len(PASOS_REGISTRO):
            ret, frame = leer_frame(cap, 1)
            if not ret or frame is None:
                break
            frame_idx += 1
            paso = PASOS_REGISTRO[paso_idx]
            vista = frame
            valido, msg = False, ""

            if paso["tipo"] == "rostro":
                if frame_idx % REGISTRO_YOLO_CADA_N == 0 or box_cache is None:
                    box_cache = motor_y.principal(frame)
                ybox, ratio = box_cache if box_cache else (None, 0.0)
                feat, kps = None, None

                if ybox is not None and ratio >= 0.08:
                    feat, kps = motor_r.en_bbox(frame, ybox)
                    if feat is not None:
                        x1, y1, x2, y2 = map(int, ybox)
                        dibujar_marco(vista, x1, y1, x2, y2, "cuerpo", COLOR_OK, rapido=True)

                if feat is None:
                    feat, kps, cara_box = motor_r.analizar(frame)
                    if cara_box:
                        x, y, bw, bh = cara_box
                        cv2.rectangle(vista, (x, y), (x + bw, y + bh), COLOR_OK, 2)

                if feat is not None and kps is not None:
                    ori = motor_r.orientacion(kps)
                    cv2.putText(vista, f"Pose: {ori}", (12, 100),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_ACTUAL, 1)
                    if ori == paso["orientacion"]:
                        ori_estable += 1
                    else:
                        ori_estable = 0
                    if ori_estable >= ORIENT_ESTABLE:
                        valido = True
                        ahora = time.time()
                        if ahora - ultima_cap >= INTERVALO_CAP:
                            buf.rostros.append(feat.copy())
                            ultima_cap = ahora
                    else:
                        msg = f"Mira {paso['orientacion']} (detectado: {ori})"
                else:
                    ori_estable = 0
                    msg = "Parate frente a la camara (cuerpo visible)"
            else:
                if motor_d is None:
                    motor_d = MotorReID()
                if frame_idx % REGISTRO_YOLO_CADA_N == 0 or box_cache is None:
                    box_cache = motor_y.principal(frame)
                box, ratio = box_cache if box_cache else (None, 0.0)
                min_r = paso.get("min_ratio", 0.2)
                if box is None:
                    msg = "No se ve cuerpo completo"
                elif ratio < min_r:
                    msg = f"Alejate mas (cuerpo {ratio:.0%})"
                else:
                    x1, y1, x2, y2 = map(int, box)
                    dibujar_marco(vista, x1, y1, x2, y2, "cuerpo", COLOR_OK, rapido=True)
                    crop = motor_y.crop(frame, box)
                    fd = motor_d.extraer(crop)
                    esperada = paso.get("orientacion", "frente")
                    cv2.putText(vista, f"Pose: {esperada}", (x1, max(0, y1 - 8)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_ACTUAL, 1)
                    if fd is None:
                        msg = "Ajusta posicion del cuerpo"
                        ori_estable = 0
                    else:
                        if motor_s is None:
                            motor_s = MotorEsqueleto()
                        fe, _ = motor_s.analizar(crop, hay_rostro=False)
                        fr, _ = motor_r.en_bbox(frame, box)
                        ori_estable += 1
                        if ori_estable >= ORIENT_ESTABLE:
                            valido = True
                            ahora = time.time()
                            if ahora - ultima_cap >= INTERVALO_CAP:
                                buf.reids.append(fd.copy())
                                if fe is not None:
                                    buf.esqueletos.append(fe.copy())
                                if fr is not None:
                                    buf.rostros.append(fr.copy())
                                ultima_cap = ahora
                        else:
                            msg = f"Mantente de {esperada}..."

            n_cap = len(buf.rostros) if paso["tipo"] == "rostro" else len(buf.reids)

            if (paso["tipo"] == "rostro" and len(buf.rostros) >= MUESTRAS_POSE) or (
                paso["tipo"] == "cuerpo" and len(buf.reids) >= MUESTRAS_POSE
            ):
                pid = paso["id"]
                if buf.rostros:
                    if paso["tipo"] == "rostro":
                        out_rostros[pid] = _promediar(buf.rostros)
                    else:
                        rostro_key = (
                            "rostro_frente" if "frente" in pid
                            else "rostro_perfil_izq" if "perfil" in pid
                            else "rostro_frente"
                        )
                        nuevo = _promediar(buf.rostros)
                        if rostro_key in out_rostros:
                            out_rostros[rostro_key] = _promediar([out_rostros[rostro_key], nuevo])
                        else:
                            out_rostros[rostro_key] = nuevo
                if buf.reids:
                    out_reid[pid] = _promediar(buf.reids)
                if buf.esqueletos:
                    out_esq[pid] = _promediar(buf.esqueletos)
                completados.add(pid)
                buf = BufferPaso()
                paso_idx += 1
                ultima_cap = 0
                ori_estable = 0
                box_cache = None
                t_paso = time.time()
                print(f"  OK {paso['titulo']}")
                if paso_idx >= len(PASOS_REGISTRO):
                    break

            if paso_idx >= len(PASOS_REGISTRO):
                break

            if time.time() - t_paso > 120:
                if not messagebox.askyesno("Tiempo", f"¿Saltar '{paso['titulo']}'?"):
                    return False
                paso_idx += 1
                buf = BufferPaso()
                t_paso = time.time()
                if paso_idx >= len(PASOS_REGISTRO):
                    break

            if paso_idx < len(PASOS_REGISTRO):
                _dibujar_panel(vista, f"{nombre} {apellidos}", paso_idx, completados, n_cap, valido, msg)
                cv2.imshow(ventana, vista)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    return False
                if key == 32 and messagebox.askyesno("Saltar", "¿Saltar paso?"):
                    paso_idx += 1
                    buf = BufferPaso()
                    if paso_idx >= len(PASOS_REGISTRO):
                        break

        if len(completados) < 3:
            messagebox.showerror("Error", "Registro muy incompleto. Repite el proceso.")
            return False

        p = Registro().agregar_completo(nombre, apellidos, out_rostros, out_reid, out_esq)
        messagebox.showinfo("Listo",
            f"{p.nombre_completo}\n{p.id}\n\n"
            f"Rostros: {len(out_rostros)}\nReID: {len(out_reid)}\n"
            f"Esqueleto: {len(out_esq)}\n\n"
            "Detectara aun con ropa diferente.")
        return True
    finally:
        cap.release()
        cv2.destroyAllWindows()
        if motor_s is not None:
            motor_s.cerrar()


# =============================================================================
# Alertas WhatsApp
# =============================================================================
class GestorAlertasWhatsApp:
    def __init__(self):
        self._ultimo_envio: dict[str, float] = {}
        self._confirmando: dict[str, int] = {}
        self._lock = threading.Lock()

    @staticmethod
    def _recortar_persona(frame, box: list[int], pad_ratio: float = 0.15) -> np.ndarray:
        x1, y1, x2, y2 = box
        h, w = frame.shape[:2]
        bw, bh = x2 - x1, y2 - y1
        pad_x = int(bw * pad_ratio)
        pad_y = int(bh * pad_ratio)
        return frame[
            max(0, y1 - pad_y):min(h, y2 + pad_y),
            max(0, x1 - pad_x):min(w, x2 + pad_x),
        ].copy()

    def _guardar_captura_local(
        self, persona: Persona, recorte: np.ndarray, frame: np.ndarray, box: list[int],
    ) -> None:
        if not GUARDAR_CAPTURA_LOCAL:
            return
        try:
            CAPTURAS_DIR.mkdir(parents=True, exist_ok=True)
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            cv2.imwrite(
                str(CAPTURAS_DIR / f"{persona.id}_{ts}_recorte.jpg"),
                recorte, [cv2.IMWRITE_JPEG_QUALITY, 90],
            )
            completo = frame.copy()
            x1, y1, x2, y2 = box
            dibujar_marco(completo, x1, y1, x2, y2, persona.nombre_completo, COLOR_CONOCIDO, rapido=True)
            cv2.imwrite(
                str(CAPTURAS_DIR / f"{persona.id}_{ts}_completo.jpg"),
                completo, [cv2.IMWRITE_JPEG_QUALITY, 85],
            )
        except OSError as e:
            print(f"[AVISO] No se pudo guardar captura local: {e}")

    def registrar_deteccion(
        self, persona: Persona, score: float, frame, box: list[int]
    ) -> None:
        if not ALERTA_WHATSAPP:
            return
        from whatsapp_utils import enviar_alerta_whatsapp, whatsapp_configurado

        if not whatsapp_configurado():
            return

        pid = persona.id
        ahora = time.time()
        with self._lock:
            if pid in self._ultimo_envio and ahora - self._ultimo_envio[pid] < ALERTA_COOLDOWN:
                return
            self._confirmando[pid] = self._confirmando.get(pid, 0) + 1
            if self._confirmando[pid] < ALERTA_CONFIRMAR:
                return
            self._confirmando[pid] = 0
            self._ultimo_envio[pid] = ahora

        recorte = self._recortar_persona(frame, box)
        vista = recorte.copy()
        cv2.putText(
            vista, f"{persona.nombre_completo} {score:.0%}",
            (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, COLOR_CONOCIDO, 2,
        )
        self._guardar_captura_local(persona, vista, frame, box)

        threading.Thread(
            target=enviar_alerta_whatsapp,
            args=(persona.id, persona.nombre_completo, vista, score),
            daemon=True,
        ).start()
        print(f"Enviando alerta WhatsApp: {persona.nombre_completo}")


# =============================================================================
# Detección multi-persona
# =============================================================================
class DetectorVivo:
    def __init__(self, registro: Registro):
        self.registro = registro
        self.yolo = MotorYOLO()
        self.rostro = MotorRostro()
        self._reid: MotorReID | None = None
        self._esq: MotorEsqueleto | None = None
        self.alertas = GestorAlertasWhatsApp()
        self._n = 0
        self._cache: dict[str, tuple] = {}
        self._confirmando_id: dict[str, int] = {}
        self._debug_n = 0
        self._fps_ema = 0.0
        self._ultimas_personas: list[tuple[list[float], float]] = []

    def _motor_reid(self) -> MotorReID:
        if self._reid is None:
            self._reid = MotorReID()
        return self._reid

    def _motor_esq(self) -> MotorEsqueleto:
        if self._esq is None:
            self._esq = MotorEsqueleto()
        return self._esq

    @staticmethod
    def _key(box) -> str:
        cx = int((box[0] + box[2]) / 2 // 35)
        cy = int((box[1] + box[3]) / 2 // 45)
        return f"{cx}_{cy}"

    def _reconocer(self, frame, box) -> tuple:
        crop = self.yolo.crop(frame, box)
        fr, kps = self.rostro.en_bbox(frame, box)
        hay_rostro = fr is not None
        ori_cara = self.rostro.orientacion(kps) if hay_rostro and kps is not None else None

        fd = self._motor_reid().extraer(crop)
        fe, ori_c = self._motor_esq().analizar(crop, hay_rostro=hay_rostro)
        if ori_c is None and ori_cara:
            ori_c = ORI_CARA_A_CUERPO.get(ori_cara)

        persona, score, det = self.registro.identificar_fusion(
            fr, fd, fe,
            ori_cuerpo=ori_c,
            hay_rostro=hay_rostro,
            ori_cara=ori_cara,
        )
        if persona is None and RECON_DEBUG and self._debug_n < 30:
            nombre, sim, det_dbg = self.registro.mejor_similitud(fr, fd, hay_rostro)
            if sim > 0.20:
                print(f"[DEBUG] Sin match — mejor: {nombre} {det_dbg} (umbral rostro {UMBRAL_ROSTRO:.0%})")
                self._debug_n += 1
        return persona, score, det, ori_c, hay_rostro, fr, fd

    def procesar(self, frame) -> np.ndarray:
        self._n += 1
        reconocer = self._n % CADA_N_FRAMES == 0
        t0 = time.perf_counter()

        if self._n % YOLO_CADA_N == 0 or not self._ultimas_personas:
            self._ultimas_personas = self.yolo.detectar_todas(frame)
        personas = self._ultimas_personas

        out = frame
        n_conocidos = n_desconocidos = 0

        for box, conf in personas:
            x1, y1, x2, y2 = map(int, box)
            k = self._key(box)
            persona, score, det = None, 0.0, ""

            if reconocer:
                raw, score, det, ori_c, hay_rostro, fr, fd = self._reconocer(out, box)
                if raw:
                    self._confirmando_id[raw.id] = self._confirmando_id.get(raw.id, 0) + 1
                    for pid in list(self._confirmando_id):
                        if pid != raw.id:
                            self._confirmando_id[pid] = max(0, self._confirmando_id[pid] - 1)
                else:
                    for pid in list(self._confirmando_id):
                        self._confirmando_id[pid] = max(0, self._confirmando_id[pid] - 1)

                n_conf = self._confirmando_id.get(raw.id, 0) if raw else 0
                persona = raw if raw and n_conf >= RECON_CONFIRMAR else None
                mejor_n, mejor_s, _ = ("", 0.0, "")
                if not persona:
                    mejor_n, mejor_s, _ = self.registro.mejor_similitud(fr, fd, hay_rostro)
                self._cache[k] = (persona, score, det, ori_c, raw, n_conf, mejor_n, mejor_s)
            else:
                cached = self._cache.get(k, (None, 0.0, "", None, None, 0, "", 0.0))
                persona, score, det = cached[0], cached[1], cached[2]

            if persona:
                texto = f"{persona.nombre} {score:.0%}"
                if det:
                    texto += f" [{det}]"
                color = COLOR_CONOCIDO
                n_conocidos += 1
                if reconocer:
                    self.alertas.registrar_deteccion(persona, score, out, [x1, y1, x2, y2])
            else:
                cached = self._cache.get(k, (None, 0.0, "", None, None, 0, "", 0.0))
                candidato, n_conf, mejor_n, mejor_s = cached[4], cached[5], cached[6], cached[7]
                if candidato and 0 < n_conf < RECON_CONFIRMAR:
                    texto = f"? {candidato.nombre} ({n_conf}/{RECON_CONFIRMAR})"
                    color = COLOR_ACTUAL
                elif mejor_s >= UMBRAL_ROSTRO * 0.85 and mejor_n:
                    texto = f"~ {mejor_n.split()[0]} {mejor_s:.0%}"
                    color = COLOR_ACTUAL
                else:
                    texto = "Desconocido"
                    color = COLOR_DESCONOCIDO
                n_desconocidos += 1
            dibujar_marco(out, x1, y1, x2, y2, texto, color, rapido=True)

        ms = (time.perf_counter() - t0) * 1000
        fps = 1000.0 / ms if ms > 0 else 0
        self._fps_ema = fps if self._fps_ema == 0 else 0.85 * self._fps_ema + 0.15 * fps
        wa = "ON" if ALERTA_WHATSAPP else "OFF"
        _hud_barra(
            out,
            "DETECCION RESIDENCIAL",
            f"FPS {self._fps_ema:.0f}  |  Personas {len(personas)}  |  Conocidos {n_conocidos}  |  Desconocidos {n_desconocidos}  |  Residentes {len(self.registro.personas)}  |  WA {wa}",
        )
        _barra_inferior(out, "Q = salir   Cian = residente   Rojo = desconocido")
        return out

    def cerrar(self):
        if self._esq is not None:
            self._esq.cerrar()


def modo_deteccion():
    reg = Registro()
    if not reg.personas and not messagebox.askyesno("Aviso", "Sin residentes registrados. ¿Continuar?"):
        return
    from whatsapp_utils import whatsapp_configurado
    if ALERTA_WHATSAPP and not whatsapp_configurado():
        print("[AVISO] WhatsApp sin configurar — anade GREEN_API_INSTANCE y GREEN_API_TOKEN en .env")
    cap = abrir_camara(CAMARA)
    if not cap.isOpened():
        messagebox.showerror("Error", f"No se abrio la camara: {CAMARA}")
        return
    cv2.namedWindow("Deteccion Residencia", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Deteccion Residencia", 1000, 600)
    if not _preview_camara(cap, "Deteccion Residencia", "Iniciando camara..."):
        cap.release()
        cv2.destroyAllWindows()
        cams = listar_camaras()
        messagebox.showerror(
            "Camara no disponible",
            "No se recibio imagen de la camara.\n\n"
            f"Indices detectados: {cams or 'ninguno'}\n"
            f"Configurado en .env: ORIGEN_CAMARA={CAMARA}\n\n"
            "Prueba cambiar ORIGEN_CAMARA a otro indice (0 o 1).",
        )
        return
    print("Cargando modelos de deteccion...")
    det = DetectorVivo(reg)
    validos = sum(
        1 for p in reg.personas.values()
        if any(
            k in CLAVES_ROSTRO and emb and len(emb) == ARCFACE_DIM
            for k, emb in p.rostros.items()
        )
    )
    print(f"\nResidentes: {len(reg.personas)} total | {validos} con rostro ArcFace valido")
    if validos < len(reg.personas):
        print("[AVISO] Re-registra residentes sin rostro 512D para que te detecte bien.\n")
    print("Deteccion activa | Cian=residente | Amarillo=candidato | Rojo=desconocido | Q=salir\n")
    try:
        while True:
            ret, frame = leer_frame(cap, 1)
            if not ret or frame is None:
                break
            frame = det.procesar(frame)
            cv2.imshow("Deteccion Residencia", frame)
            if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        det.cerrar()


# =============================================================================
# Interfaz simple
# =============================================================================
class App:
    def __init__(self):
        self.registro = Registro()
        self.root = tk.Tk()
        self.root.title("Residencia IA — Zona pruebas")
        self.root.geometry("520x520")
        self.root.resizable(False, False)
        self.historial = None
        self._aplicar_tema()
        self._centrar()
        self._ui()

    def _aplicar_tema(self) -> None:
        self._bg = "#14171c"
        self._fg = "#e8eaed"
        self._muted = "#9aa0a6"
        self._accent = "#00c8b4"
        self._card = "#1e232b"
        self.root.configure(bg=self._bg)
        style = ttk.Style()
        style.theme_use("clam")
        style.configure(".", background=self._bg, foreground=self._fg, font=("Segoe UI", 10))
        style.configure("TFrame", background=self._bg)
        style.configure("Card.TFrame", background=self._card)
        style.configure("TLabel", background=self._bg, foreground=self._fg)
        style.configure("Muted.TLabel", background=self._bg, foreground=self._muted, font=("Segoe UI", 9))
        style.configure("Title.TLabel", background=self._bg, foreground=self._fg, font=("Segoe UI", 16, "bold"))
        style.configure("Subtitle.TLabel", background=self._bg, foreground=self._accent, font=("Segoe UI", 9))
        style.configure("Card.TLabel", background=self._card, foreground=self._fg)
        style.configure("CardMuted.TLabel", background=self._card, foreground=self._muted)
        style.configure("TLabelframe", background=self._card, foreground=self._accent, bordercolor="#2a313c")
        style.configure("TLabelframe.Label", background=self._card, foreground=self._accent, font=("Segoe UI", 10, "bold"))
        style.configure("TEntry", fieldbackground="#0f1217", foreground=self._fg, insertcolor=self._fg, bordercolor="#2a313c")
        style.configure("Accent.TButton", background=self._accent, foreground="#0b0d10", font=("Segoe UI", 10, "bold"), padding=(12, 10))
        style.map("Accent.TButton", background=[("active", "#00e0c8"), ("pressed", "#00a896")])
        style.configure("Secondary.TButton", background="#2a313c", foreground=self._fg, padding=(12, 8))
        style.map("Secondary.TButton", background=[("active", "#353d4a")])

    def _centrar(self):
        self.root.update_idletasks()
        w, h = 520, 520
        x = (self.root.winfo_screenwidth() - w) // 2
        y = (self.root.winfo_screenheight() - h) // 2
        self.root.geometry(f"{w}x{h}+{x}+{y}")

    def _ui(self):
        pad = {"padx": 24, "pady": 4}
        header = ttk.Frame(self.root)
        header.pack(fill="x", padx=24, pady=(20, 8))
        ttk.Label(header, text="Sistema de vigilancia residencial", style="Title.TLabel").pack(anchor="w")
        ttk.Label(header, text="Registro multi-pose + detección en tiempo real", style="Subtitle.TLabel").pack(anchor="w", pady=(2, 0))

        info_card = ttk.Frame(self.root, style="Card.TFrame", padding=12)
        info_card.pack(fill="x", padx=24, pady=(8, 12))
        self.lbl_info = ttk.Label(info_card, text="", style="Card.TLabel")
        self.lbl_info.pack(anchor="w")
        self._actualizar_info()

        frm = ttk.LabelFrame(self.root, text="  Registrar residente  ", padding=14)
        frm.pack(fill="x", padx=24, pady=4)
        f1 = ttk.Frame(frm, style="Card.TFrame"); f1.pack(fill="x", pady=3)
        ttk.Label(f1, text="Nombre", width=11, style="Card.TLabel").pack(side="left")
        self.en = ttk.Entry(f1); self.en.pack(side="left", fill="x", expand=True, ipady=4)
        f2 = ttk.Frame(frm, style="Card.TFrame"); f2.pack(fill="x", pady=3)
        ttk.Label(f2, text="Apellidos", width=11, style="Card.TLabel").pack(side="left")
        self.ea = ttk.Entry(f2); self.ea.pack(side="left", fill="x", expand=True, ipady=4)
        ttk.Button(
            frm, text="Iniciar registro con cámara (5 poses)",
            style="Secondary.TButton", command=self._registrar,
        ).pack(fill="x", pady=(10, 0))

        ttk.Button(
            self.root, text="Prender cámara — detectar residentes",
            style="Accent.TButton", command=self._detectar,
        ).pack(fill="x", padx=24, pady=(16, 4))

        pasadizo = ttk.LabelFrame(self.root, text="  Vigilancia pasadizo nocturna (22:00 — 05:00)  ", padding=12)
        pasadizo.pack(fill="x", padx=24, pady=(8, 4))
        ttk.Label(
            pasadizo,
            text="Detecta cualquier persona, envía captura al regente y guarda video.",
            style="CardMuted.TLabel",
        ).pack(anchor="w", pady=(0, 8))
        ttk.Button(
            pasadizo, text="Activar vigilancia del pasadizo",
            style="Accent.TButton", command=self._vigilancia_pasadizo,
        ).pack(fill="x", pady=(0, 6))
        ttk.Button(
            pasadizo, text="Historial de sucesos",
            style="Secondary.TButton", command=self._historial,
        ).pack(fill="x")

        from whatsapp_utils import WHATSAPP_DESTINO, whatsapp_configurado
        wa = f"+{''.join(c for c in WHATSAPP_DESTINO if c.isdigit())}"
        estado = "configurado" if whatsapp_configurado() else "sin configurar"
        footer = ttk.Frame(self.root)
        footer.pack(fill="x", padx=24, pady=(8, 16))
        ttk.Label(footer, text=f"WhatsApp ({estado})", style="Muted.TLabel").pack(anchor="w")
        ttk.Label(footer, text=wa, style="Muted.TLabel").pack(anchor="w")

    def _actualizar_info(self):
        n = len(self.registro.personas)
        self.lbl_info.config(
            text=f"{n} residente(s) registrado(s)\nCámara activa: {CAMARA}"
        )

    def _registrar(self):
        n, a = self.en.get().strip(), self.ea.get().strip()
        if not n:
            messagebox.showerror("Error", "Escribe el nombre.")
            return
        self.root.withdraw()
        try:
            if modo_registro(n, a):
                self.en.delete(0, tk.END)
                self.ea.delete(0, tk.END)
                self.registro = Registro()
                self._actualizar_info()
        finally:
            self.root.deiconify()
            self.root.lift()

    def _detectar(self):
        self.root.withdraw()
        try:
            modo_deteccion()
            self.registro = Registro()
            self._actualizar_info()
        finally:
            self.root.deiconify()
            self.root.lift()

    def _vigilancia_pasadizo(self):
        from vigilancia_pasadizo import modo_vigilancia_pasadizo
        from whatsapp_utils import whatsapp_configurado

        if not whatsapp_configurado():
            if not messagebox.askyesno(
                "WhatsApp",
                "WhatsApp no está configurado.\n"
                "Se guardará el historial local pero no se enviará al regente.\n¿Continuar?",
            ):
                return
        self.root.withdraw()
        try:
            modo_vigilancia_pasadizo(self.registro)
        finally:
            self.root.deiconify()
            self.root.lift()

    def _historial(self):
        from historial_sucesos import HistorialSucesos, VentanaHistorial
        from vigilancia_pasadizo import SUCESOS_DIR

        if self.historial is None:
            self.historial = HistorialSucesos(SUCESOS_DIR)
        VentanaHistorial(self.historial, self.root)

    def run(self):
        self.root.mainloop()


def main():
    App().run()


if __name__ == "__main__":
    main()
