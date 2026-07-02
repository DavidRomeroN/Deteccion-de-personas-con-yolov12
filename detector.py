"""Detector de personas con tracking, identidad única y confirmación anti-falsos positivos."""

from __future__ import annotations

import time
from dataclasses import dataclass

import cv2
from ultralytics import YOLO

import config_loader as cfg
from identity_manager import IdentityManager
from visual import dibujar_barra_inferior, dibujar_hud_superior, dibujar_lista_personas, dibujar_persona


@dataclass
class DeteccionPersona:
    track_id: int
    identity_id: str | None
    confianza: float
    bbox: tuple[float, float, float, float]
    es_identidad_nueva: bool = False
    similitud_reid: float = 0.0
    frames_confirmados: int = 0


@dataclass
class AlertaConfirmada:
    track_id: int
    identity_id: str
    confianza: float
    es_identidad_nueva: bool
    similitud: float


@dataclass
class ResultadoFrame:
    frame_anotado: object
    detecciones: list[DeteccionPersona]
    inferencia_ms: float
    alertas_confirmadas: list[AlertaConfirmada]
    nuevas_identidades: list[str]


class PersonDetector:
    def __init__(self):
        self.model = YOLO(cfg.MODELO)
        self._contador_frames: dict[int, int] = {}
        self._tracks_resueltos: set[int] = set()
        self._frame_idx = 0
        self.identity_mgr = IdentityManager() if cfg.REID_HABILITADO else None
        self._device = 0 if self._tiene_gpu() else "cpu"

    @staticmethod
    def _tiene_gpu() -> bool:
        try:
            import torch
            return torch.cuda.is_available()
        except ImportError:
            return False

    def procesar_frame(self, frame) -> ResultadoFrame:
        self._frame_idx += 1
        t0 = time.perf_counter()
        results = self.model.track(
            frame,
            persist=cfg.PERSIST_TRACKING,
            classes=[cfg.CLASE_PERSONA],
            conf=cfg.CONF,
            iou=cfg.IOU,
            imgsz=cfg.IMGSZ,
            tracker=cfg.TRACKER,
            device=self._device,
            verbose=False,
        )
        inferencia_ms = (time.perf_counter() - t0) * 1000

        detecciones: list[DeteccionPersona] = []
        alertas: list[AlertaConfirmada] = []
        nuevas_ids: list[str] = []
        frame_anotado = frame.copy()
        ids_nuevos_flash: set[str] = set()

        for r in results:
            if r.boxes is None:
                continue

            boxes = r.boxes.xyxy.float().tolist()
            confs = r.boxes.conf.float().tolist()
            track_ids = (
                r.boxes.id.int().tolist()
                if r.boxes.id is not None
                else [-1] * len(boxes)
            )

            for track_id, conf, box in zip(track_ids, confs, boxes):
                bbox = tuple(box)
                identity_id = None
                es_nueva = False
                similitud = 0.0
                frames_ok = 0

                if track_id >= 0:
                    if conf >= cfg.CONF_MINIMA_ALERTA:
                        self._contador_frames[track_id] = (
                            self._contador_frames.get(track_id, 0) + 1
                        )
                    else:
                        self._contador_frames[track_id] = max(
                            0, self._contador_frames.get(track_id, 0) - 1
                        )
                    frames_ok = self._contador_frames.get(track_id, 0)

                confirmado_alerta = frames_ok >= cfg.FRAMES_CONFIRMACION
                mostrar_id = frames_ok >= cfg.FRAMES_MOSTRAR_ID

                if mostrar_id and track_id >= 0 and self.identity_mgr:
                    if track_id not in self._tracks_resueltos:
                        identity_id, es_nueva, similitud = self.identity_mgr.resolver(
                            frame, track_id, bbox
                        )
                        if identity_id:
                            self._tracks_resueltos.add(track_id)
                            if es_nueva:
                                ids_nuevos_flash.add(identity_id)
                    else:
                        identity_id = self.identity_mgr.get_identity_for_track(track_id)
                        self.identity_mgr.actualizar_apariencia(frame, track_id, bbox)

                elif mostrar_id and track_id >= 0 and not cfg.REID_HABILITADO:
                    identity_id = f"P-{track_id:04d}"
                    es_nueva = track_id not in self._tracks_resueltos
                    if es_nueva:
                        self._tracks_resueltos.add(track_id)
                        ids_nuevos_flash.add(identity_id)

                det = DeteccionPersona(
                    track_id=track_id,
                    identity_id=identity_id,
                    confianza=conf,
                    bbox=bbox,
                    es_identidad_nueva=es_nueva,
                    similitud_reid=similitud,
                    frames_confirmados=frames_ok,
                )
                detecciones.append(det)

                if confirmado_alerta and identity_id:
                    enviar = False
                    if self.identity_mgr:
                        if self.identity_mgr.debe_alertar(identity_id):
                            enviar = True
                        elif not es_nueva:
                            print(
                                f"🔁 Persona ya conocida ({identity_id}) — sin nueva alerta"
                            )
                    else:
                        if not hasattr(self, "_ids_alertados_fallback"):
                            self._ids_alertados_fallback = set()
                        if track_id not in self._ids_alertados_fallback:
                            self._ids_alertados_fallback.add(track_id)
                            enviar = True

                    if enviar:
                        alertas.append(
                            AlertaConfirmada(
                                track_id=track_id,
                                identity_id=identity_id,
                                confianza=conf,
                                es_identidad_nueva=es_nueva,
                                similitud=similitud,
                            )
                        )
                        if es_nueva:
                            nuevas_ids.append(identity_id)

        for det in detecciones:
            dibujar_persona(
                frame_anotado,
                det,
                frame_idx=self._frame_idx,
                frames_confirmados=det.frames_confirmados,
                frames_necesarios=cfg.FRAMES_CONFIRMACION,
                es_nuevo_flash=bool(
                    det.identity_id and det.identity_id in ids_nuevos_flash
                ),
            )
        dibujar_lista_personas(frame_anotado, detecciones, frame_idx=self._frame_idx)
        fps = 1000.0 / inferencia_ms if inferencia_ms > 0 else 0.0
        dibujar_hud_superior(
            frame_anotado,
            fps,
            len(detecciones),
            self.total_identidades,
        )
        dibujar_barra_inferior(frame_anotado)

        return ResultadoFrame(
            frame_anotado=frame_anotado,
            detecciones=detecciones,
            inferencia_ms=inferencia_ms,
            alertas_confirmadas=alertas,
            nuevas_identidades=nuevas_ids,
        )

    def guardar_identidades(self) -> None:
        if self.identity_mgr:
            self.identity_mgr.guardar()

    @property
    def total_identidades(self) -> int:
        if self.identity_mgr:
            return self.identity_mgr.total_identidades
        return len(getattr(self, "_ids_alertados_fallback", set()))
