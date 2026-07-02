"""Recolección de métricas en tiempo real y reportes de sesión."""

from __future__ import annotations

import json
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Deque

import numpy as np


@dataclass
class FrameStats:
    fps: float = 0.0
    num_detecciones: int = 0
    confianza_media: float = 0.0
    confianza_max: float = 0.0
    inferencia_ms: float = 0.0


@dataclass
class SessionReport:
    inicio: str
    fin: str
    duracion_seg: float
    frames_procesados: int
    fps_promedio: float
    total_detecciones: int
    detecciones_por_frame_promedio: float
    confianza_media_global: float
    confianza_min: float
    confianza_max: float
    alertas_enviadas: int
    ids_unicos_detectados: int
    identidades_unicas: int
    modelo: str
    imgsz: int
    conf_umbral: float


class MetricsCollector:
    """Métricas rolling para overlay y reporte final."""

    def __init__(self, ventana_fps: int = 30):
        self._t_prev = time.perf_counter()
        self._dts: Deque[float] = deque(maxlen=ventana_fps)
        self.frames = 0
        self.total_detecciones = 0
        self._confianzas: list[float] = []
        self.alertas_enviadas = 0
        self.ids_vistos: set[int] = set()
        self.identidades_vistas: set[str] = set()
        self._ultimo_frame = FrameStats()
        self._t_inicio = time.perf_counter()

    def registrar_frame(
        self,
        num_detecciones: int,
        confianzas: list[float],
        inferencia_ms: float = 0.0,
        track_ids: list[int] | None = None,
        identity_ids: list[str] | None = None,
    ) -> FrameStats:
        ahora = time.perf_counter()
        dt = ahora - self._t_prev
        self._t_prev = ahora
        if dt > 0:
            self._dts.append(dt)

        self.frames += 1
        self.total_detecciones += num_detecciones
        self._confianzas.extend(confianzas)

        if track_ids:
            self.ids_vistos.update(track_ids)
        if identity_ids:
            self.identidades_vistas.update(identity_ids)

        fps = len(self._dts) / sum(self._dts) if self._dts else 0.0
        conf_media = float(np.mean(confianzas)) if confianzas else 0.0
        conf_max = float(max(confianzas)) if confianzas else 0.0

        self._ultimo_frame = FrameStats(
            fps=fps,
            num_detecciones=num_detecciones,
            confianza_media=conf_media,
            confianza_max=conf_max,
            inferencia_ms=inferencia_ms,
        )
        return self._ultimo_frame

    def registrar_alerta(self) -> None:
        self.alertas_enviadas += 1

    @property
    def ultimo(self) -> FrameStats:
        return self._ultimo_frame

    def resumen_sesion(self, modelo: str, imgsz: int, conf: float) -> SessionReport:
        duracion = time.perf_counter() - self._t_inicio
        confs = self._confianzas
        return SessionReport(
            inicio=datetime.fromtimestamp(self._t_inicio).isoformat(timespec="seconds"),
            fin=datetime.now().isoformat(timespec="seconds"),
            duracion_seg=round(duracion, 2),
            frames_procesados=self.frames,
            fps_promedio=round(self.frames / duracion, 2) if duracion > 0 else 0.0,
            total_detecciones=self.total_detecciones,
            detecciones_por_frame_promedio=round(
                self.total_detecciones / self.frames, 3
            )
            if self.frames
            else 0.0,
            confianza_media_global=round(float(np.mean(confs)), 4) if confs else 0.0,
            confianza_min=round(float(min(confs)), 4) if confs else 0.0,
            confianza_max=round(float(max(confs)), 4) if confs else 0.0,
            alertas_enviadas=self.alertas_enviadas,
            ids_unicos_detectados=len(self.ids_vistos),
            identidades_unicas=len(self.identidades_vistas),
            modelo=modelo,
            imgsz=imgsz,
            conf_umbral=conf,
        )

    def guardar_reporte(self, reporte: SessionReport, directorio: Path) -> Path:
        directorio.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = directorio / f"sesion_{stamp}.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(asdict(reporte), f, indent=2, ensure_ascii=False)
        return path


def formatear_metricas_overlay(
    stats: FrameStats, alertas: int, identidades: int
) -> list[str]:
    return [
        f"FPS: {stats.fps:.1f}  |  {stats.inferencia_ms:.0f} ms/frame",
        f"En escena: {stats.num_detecciones} persona(s)",
        f"IDs unicos sesion: {identidades}",
        f"Alertas: {alertas}",
    ]


def dibujar_overlay(frame, lineas: list[str]) -> None:
    import cv2

    y = 28
    for i, linea in enumerate(lineas):
        cv2.putText(
            frame,
            linea,
            (12, y + i * 26),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 0, 0),
            3,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            linea,
            (12, y + i * 26),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 180),
            1,
            cv2.LINE_AA,
        )


def dibujar_barra_estado(
    frame,
    *,
    pausado: bool,
    telegram_on: bool,
    reid_on: bool,
) -> None:
    import cv2

    h, w = frame.shape[:2]
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, h - 36), (w, h), (30, 30, 30), -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

    estado = "PAUSADO" if pausado else "EN VIVO"
    color_estado = (0, 140, 255) if pausado else (0, 220, 0)
    tg = "Telegram ON" if telegram_on else "Telegram OFF"
    reid = "Re-ID ON" if reid_on else "Re-ID OFF"

    texto = f"  {estado}  |  {tg}  |  {reid}  |  H = ayuda  |  Q = salir"
    cv2.putText(
        frame,
        texto,
        (12, h - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        color_estado,
        2,
        cv2.LINE_AA,
    )


def dibujar_panel_ayuda(frame) -> None:
    import cv2

    h, w = frame.shape[:2]
    lineas = [
        "CONTROLES",
        "Q Salir  P Pausa  T Telegram",
        "S Captura  H Ayuda  F Full",
    ]
    alto = 20 + len(lineas) * 24
    x2 = w - 10
    x1 = x2 - 250
    y2 = h - 46
    y1 = y2 - alto
    overlay = frame.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.85, frame, 0.15, 0, frame)
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 200, 180), 1)

    for i, linea in enumerate(lineas):
        color = (0, 255, 200) if i == 0 else (220, 220, 220)
        grosor = 2 if i == 0 else 1
        cv2.putText(
            frame,
            linea,
            (x1 + 12, y1 + 28 + i * 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            grosor,
            cv2.LINE_AA,
        )
