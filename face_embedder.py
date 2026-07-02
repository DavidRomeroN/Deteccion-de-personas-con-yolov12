"""
RetinaFace + ArcFace vía InsightFace (pack buffalo_l por defecto).

Pipeline: recorte persona (YOLO) → detección/alineación RetinaFace → embedding ArcFace 512D.
Si la cara está muy ocluida o el score de detección es bajo, devuelve None (no forzar match).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np


@dataclass
class FaceResult:
    embedding: np.ndarray
    det_score: float
    bbox: tuple[int, int, int, int]
    kps: np.ndarray
    crop_offset: tuple[int, int] = (0, 0)


def orientacion_desde_landmarks(kps: np.ndarray) -> str:
    """Yaw aproximado desde 5 landmarks InsightFace (ojos, nariz, boca)."""
    le, re, nose = kps[0], kps[1], kps[2]
    centro_ojos = (le + re) / 2.0
    sep_ojos = float(np.linalg.norm(re - le)) + 1e-6
    yaw = (nose[0] - centro_ojos[0]) / sep_ojos
    dist_der = float(np.linalg.norm(nose - re)) / sep_ojos
    dist_izq = float(np.linalg.norm(nose - le)) / sep_ojos
    asimetria = abs(dist_der - dist_izq)

    if asimetria < 0.20 and abs(yaw) < 0.16:
        return "frente"
    if yaw < -0.18 or dist_der < dist_izq * 0.72:
        return "izquierdo"
    if yaw > 0.18 or dist_izq < dist_der * 0.72:
        return "derecho"
    return "frente"


def _normalizar(vec: np.ndarray) -> np.ndarray | None:
    n = float(np.linalg.norm(vec))
    if n < 1e-6:
        return None
    return (vec / n).astype(np.float32)


class FaceEmbedder:
    """RetinaFace (detección + landmarks) + ArcFace (embedding) con InsightFace."""

    def __init__(
        self,
        model_name: str = "buffalo_l",
        det_thresh: float = 0.5,
        min_det_score: float = 0.45,
        min_face_size: int = 36,
        head_ratio: float = 0.65,
        det_size: tuple[int, int] = (320, 320),
        max_crop_side: int = 384,
        models_root: Path | str | None = None,
    ):
        self.model_name = model_name
        self.det_thresh = det_thresh
        self.min_det_score = min_det_score
        self.min_face_size = min_face_size
        self.head_ratio = head_ratio
        self.det_size = det_size
        self.max_crop_side = max_crop_side
        self._models_root = Path(models_root) if models_root else Path.home() / ".insightface"
        self._app: Any = None

    def _ensure_loaded(self) -> None:
        if self._app is not None:
            return
        from insightface.app import FaceAnalysis

        try:
            import onnxruntime as ort

            providers = ort.get_available_providers()
            use_cuda = "CUDAExecutionProvider" in providers
        except ImportError:
            use_cuda = False

        prov = (
            ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if use_cuda
            else ["CPUExecutionProvider"]
        )
        ctx_id = 0 if use_cuda else -1

        print(f"[INFO] Cargando InsightFace '{self.model_name}' ({'GPU' if use_cuda else 'CPU'})...")
        self._app = FaceAnalysis(
            name=self.model_name,
            root=str(self._models_root),
            providers=prov,
            allowed_modules=["detection", "recognition"],
        )
        self._app.prepare(ctx_id=ctx_id, det_size=self.det_size)

        for model in self._app.models.values():
            if hasattr(model, "det_thresh"):
                model.det_thresh = self.det_thresh

    def _mejor_cara(self, faces: list) -> Any | None:
        validas = []
        for f in faces:
            if float(f.det_score) < self.min_det_score:
                continue
            x1, y1, x2, y2 = f.bbox.astype(int)
            if min(x2 - x1, y2 - y1) < self.min_face_size:
                continue
            validas.append(f)
        if not validas:
            return None
        return max(
            validas,
            key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]),
        )

    def _analizar_imagen(
        self,
        img: np.ndarray,
        offset: tuple[int, int] = (0, 0),
        scale: float = 1.0,
    ) -> FaceResult | None:
        self._ensure_loaded()
        if img is None or img.size == 0:
            return None

        work = img
        work_scale = 1.0
        h, w = img.shape[:2]
        max_side = max(h, w)
        if max_side > self.max_crop_side:
            work_scale = self.max_crop_side / max_side
            work = cv2.resize(
                img,
                (int(w * work_scale), int(h * work_scale)),
                interpolation=cv2.INTER_LINEAR,
            )

        caras = self._app.get(work)
        cara = self._mejor_cara(caras)
        if cara is None or cara.embedding is None:
            return None

        emb = _normalizar(np.asarray(cara.embedding, dtype=np.float32))
        if emb is None:
            return None

        inv = scale / work_scale
        bx = cara.bbox.astype(np.float32) * inv
        ox, oy = offset
        bbox = (
            int(bx[0] + ox),
            int(bx[1] + oy),
            int(bx[2] + ox),
            int(bx[3] + oy),
        )
        kps = np.asarray(cara.kps, dtype=np.float32) * inv
        kps[:, 0] += ox
        kps[:, 1] += oy

        return FaceResult(
            embedding=emb,
            det_score=float(cara.det_score),
            bbox=bbox,
            kps=kps,
            crop_offset=offset,
        )

    @staticmethod
    def _recorte_cabeza(
        frame: np.ndarray,
        bbox: tuple[float, float, float, float],
        head_ratio: float,
    ) -> tuple[np.ndarray, tuple[int, int]]:
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = (int(max(0, v)) for v in bbox)
        x2, y2 = min(w, x2), min(h, y2)
        if x2 <= x1 or y2 <= y1:
            return np.array([]), (0, 0)
        y_head = min(h, y1 + int((y2 - y1) * head_ratio))
        ox, oy = max(0, x1), max(0, y1)
        crop = frame[oy:y_head, ox:x2]
        return crop, (ox, oy)

    def analyze_frame(self, frame: np.ndarray) -> FaceResult | None:
        return self._analizar_imagen(frame)

    def analyze_in_bbox(
        self,
        frame: np.ndarray,
        bbox: tuple[float, float, float, float],
        *,
        min_area_ratio: float = 0.015,
    ) -> FaceResult | None:
        crop, offset = self._recorte_cabeza(frame, bbox, self.head_ratio)
        if crop.size < 100:
            return None
        result = self._analizar_imagen(crop, offset, scale=1.0)
        if result is None:
            return None

        x1, y1, x2, y2 = (int(v) for v in bbox)
        area_persona = max((x2 - x1) * (y2 - y1), 1)
        fx1, fy1, fx2, fy2 = result.bbox
        area_cara = max((fx2 - fx1) * (fy2 - fy1), 1)
        if area_cara / area_persona < min_area_ratio:
            return None
        return result

    def extract(self, frame: np.ndarray, bbox: tuple[float, float, float, float]) -> np.ndarray | None:
        result = self.analyze_in_bbox(frame, bbox)
        return result.embedding if result else None

    def extract_from_frame(self, frame: np.ndarray) -> np.ndarray | None:
        result = self.analyze_frame(frame)
        return result.embedding if result else None
